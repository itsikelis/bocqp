#ifndef SRC_CPU_RICCATI_SINGLE_H_
#define SRC_CPU_RICCATI_SINGLE_H_
// Per-batch-item square-root Riccati recursion, Eigen version of
// src/cuda/riccati_single.cuh. Each item is processed by a single thread. The
// functions take a single-item view, r.Item(i).
//
// With P_k = F_k F_k^T the cost-to-go matrix and H_k x + h_k = 0 the
// constraint-to-go (docs/sqrt_eq_riccati_math.tex), stage k first splits the
// stacked constraints
//   Dbar u + Cbar x + dbar = 0,  Dbar = [H+ B; D], Cbar = [H+ A; C],
//   dbar = [H+ b + h+; d]
// with a pivoted QR of Dbar^T (instead of the SVD of the notes):
//   Pi^T Dbar [Q1 Q2] = [L1 0; L2 0],  L1 lower triangular, rho x rho.
// With T = [L1^-1 0; -L2 L1^-1 I] Pi^T, Y = -Q1 and Z = Q2:
//   T Dbar [Y Z] = [-I 0; 0 0],  T Cbar = [Ct; H],  T dbar = [dt; h],
// so that u = Y (Ct x + dt) + Z u_B = Ky x + uy + Z u_B with u_B free, and
// H x + h = 0 is the constraint-to-go of stage k. The multipliers follow from
//   [eta+; nu] = T^T [nu_t; eta] = Pi [L1^-T (nu_t - L2^T eta); eta].
// One Cholesky factorization of the reduced Hessian in (u_B, x) then gives
// [Lam 0; L^T F].
//
// x_0 = 0 is fixed, so H_0 x_0 + h_0 = 0 reads h_0 = 0 (else the problem is
// infeasible) and its multiplier eta_0 can be taken as 0. F is never inverted,
// so P only has to be semidefinite.
#include <algorithm>
#include <cmath>
#include <cstddef>

#include "bocqp/riccati.h"
#include "common/math_util.h"
#include "common/riccati_util.h"
#include "cpu/linalg.h"

namespace bocqp {
namespace cpu {

namespace internal {

// out = F F^T v + c, with F lower triangular; tmp [n] is scratch.
template <class T, class V>
void ApplyCostToGo(const T* f, int n, int ld, const V& v, const T* c, T* tmp,
                   T* out) {
    ConstBlockMap<T> F(f, n, n, Eigen::OuterStride<>(ld));
    VecMap<T> t(tmp, n), o(out, n);
    t.setZero();
    for (int i = 0; i < n; ++i)
        t.head(i + 1) += v[i] * F.row(i).head(i + 1).transpose();
    for (int i = 0; i < n; ++i)
        o[i] = c[i] + F.row(i).head(i + 1).dot(t.head(i + 1));
}

// G = F^T E, with F [n, n] lower triangular and E, G [n, n_e].
template <class T>
void MulFactorT(const T* f, int n, int ld, const T* e, int n_e, T* g) {
    MatMap<T> G(g, n, n_e);
    ConstMatMap<T> E(e, n, n_e);
    G.setZero();
    for (int l = 0; l < n; ++l) {
        const T* fl = f + static_cast<ptrdiff_t>(l) * ld;
        for (int i = 0; i <= l; ++i)
            if (fl[i] != T(0)) G.row(i) += fl[i] * E.row(l);
    }
}

// The lower triangle of N += G^T G, with G [n, n_n].
template <class T>
void AddGramLower(const T* g, int n, int n_n, int ld, T* a) {
    for (int l = 0; l < n; ++l) {
        const T* gl = g + static_cast<ptrdiff_t>(l) * n_n;
        for (int i = 0; i < n_n; ++i) {
            VecMap<T> row(a + static_cast<ptrdiff_t>(i) * ld, i + 1);
            row += gl[i] * ConstVecMap<T>(gl, i + 1);
        }
    }
}

// F_K in the last slot of factors.fac.
template <class T>
bool FactorizeTerminal(const RiccatiItem<T>& r, T* diag) {
    const int n_x = r.n_x, n_ux = r.n_u + r.n_x;
    T* f = r.factors.fac + r.horizon * n_ux * n_ux;
    BlockMap<T>(f, n_x, n_x, Eigen::OuterStride<>(n_ux)) =
        ConstMatMap<T>(r.Q + r.horizon * n_x * n_x, n_x, n_x);
    return la::SemiCholFactor(f, n_x, n_ux, 0, diag);
}

}  // namespace internal

template <class T>
RiccatiStatus RiccatiFactorizeItem(const RiccatiItem<T>& r) {
    const RiccatiFactors<T>& s = r.factors;
    const int horizon = r.horizon, n_x = r.n_x, n_u = r.n_u, n_ux = n_u + n_x;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_uu = static_cast<size_t>(n_u) * n_u,
                 sz_nn = static_cast<size_t>(n_ux) * n_ux;
    T* G = s.work;
    T* diag = G + static_cast<size_t>(n_x) * n_ux;

    if (!internal::FactorizeTerminal(r, diag))
        return RiccatiStatus::kNotPositiveDefinite;
    int nz_next = 0;
    for (int k = horizon - 1; k >= 0; --k) {
        const T* Fnext =
            s.fac + (k + 1) * sz_nn + static_cast<size_t>(nz_next) * (n_ux + 1);
        T* fac = s.fac + k * sz_nn;
        MatMap<T> N(fac, n_ux, n_ux);

        // G = F+^T [B A], from products with the two blocks.
        MatMap<T> Gm(G, n_x, n_ux);
        Gm.setZero();
        ConstMatMap<T> A(r.A + k * sz_xx, n_x, n_x),
            B(r.B + k * sz_xu, n_x, n_u);
        for (int l = 0; l < n_x; ++l) {
            const T* fl = Fnext + static_cast<ptrdiff_t>(l) * n_ux;
            for (int i = 0; i <= l; ++i) {
                Gm.row(i).head(n_u) += fl[i] * B.row(l);
                Gm.row(i).tail(n_x) += fl[i] * A.row(l);
            }
        }

        N.topLeftCorner(n_u, n_u) = ConstMatMap<T>(r.R + k * sz_uu, n_u, n_u);
        N.diagonal().head(n_u).array() += r.gamma;
        N.bottomLeftCorner(n_x, n_u) =
            ConstMatMap<T>(r.S + k * sz_xu, n_u, n_x).transpose();
        N.bottomRightCorner(n_x, n_x) =
            ConstMatMap<T>(r.Q + k * sz_xx, n_x, n_x);
        internal::AddGramLower(G, n_x, n_ux, n_ux, fac);
        if (!la::SemiCholFactor(fac, n_ux, n_ux, n_u, diag))
            return RiccatiStatus::kNotPositiveDefinite;
        nz_next = n_u;
    }
    return RiccatiStatus::kSuccess;
}

template <class T>
RiccatiStatus RiccatiFactorizeItemEq(const RiccatiItem<T>& r) {
    const RiccatiFactors<T>& s = r.factors;
    const int horizon = r.horizon, n_x = r.n_x, n_u = r.n_u, n_ux = n_u + n_x;
    const int n_h = r.n_h, n_h_K = r.n_h_K, n_s = n_x + n_h;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_uu = static_cast<size_t>(n_u) * n_u,
                 sz_hx = static_cast<size_t>(n_h) * n_x,
                 sz_hu = static_cast<size_t>(n_h) * n_u,
                 sz_su = static_cast<size_t>(n_s) * n_u,
                 sz_nn = static_cast<size_t>(n_ux) * n_ux;
    const T rank_tol = RankTol(r.rank_tol);
    // Scratch
    T* G = s.work;
    T* E = G + static_cast<size_t>(n_x) * n_ux;
    T* RV = E + static_cast<size_t>(n_x) * n_ux;
    T* Cb = RV + static_cast<size_t>(n_u) * n_ux;
    T* vec = Cb + static_cast<size_t>(n_s) * n_x;

    if (!internal::FactorizeTerminal(r, vec))
        return RiccatiStatus::kNotPositiveDefinite;
    s.m[horizon] = n_h_K;
    MatMap<T>(s.Hc + horizon * sz_xx, n_h_K, n_x) =
        ConstMatMap<T>(r.C_K, n_h_K, n_x);

    int nz_next = 0;
    for (int k = horizon - 1; k >= 0; --k) {
        const T* Fnext =
            s.fac + (k + 1) * sz_nn + static_cast<size_t>(nz_next) * (n_ux + 1);
        T* fac = s.fac + k * sz_nn;
        T* ld = s.Ld + k * sz_su;
        T* qd = s.Qd + k * sz_uu;
        int* perm = s.perm + static_cast<size_t>(k) * n_s;
        ConstMatMap<T> A(r.A + k * sz_xx, n_x, n_x),
            B(r.B + k * sz_xu, n_x, n_u), R(r.R + k * sz_uu, n_u, n_u),
            S(r.S + k * sz_xu, n_u, n_x);

        // 1. Split the stacked constraints.
        const int m_next = s.m[k + 1], n_rows = m_next + n_h;
        ConstMatMap<T> Hnext(s.Hc + (k + 1) * sz_xx, m_next, n_x);
        MatMap<T> L(ld, n_rows, n_u);
        L.topRows(m_next).noalias() = Hnext * B;
        L.bottomRows(n_h) = ConstMatMap<T>(r.D + k * sz_hu, n_h, n_u);
        const int rho = la::PivotedQr(ld, n_rows, n_u, rank_tol, qd, perm, vec);
        const int m = n_rows - rho, nz = n_u - rho, n = nz + n_x;
        s.rho[k] = rho;
        s.m[k] = m;
        // H_0 is not needed, see above.
        if (k > 0 && m > n_x) return RiccatiStatus::kDependentConstraints;

        MatMap<T> C(Cb, n_rows, n_x);  // Pi^T Cbar, then T Cbar
        for (int i = 0; i < n_rows; ++i) {
            if (perm[i] < m_next)
                C.row(i).noalias() = Hnext.row(perm[i]) * A;
            else
                C.row(i) = ConstVecMap<T>(
                    r.C + k * sz_hx +
                        static_cast<size_t>(perm[i] - m_next) * n_x,
                    n_x);
        }
        auto Ct = C.topRows(rho);
        L.topLeftCorner(rho, rho)
            .template triangularView<Eigen::Lower>()
            .solveInPlace(Ct);
        if (k > 0) {
            MatMap<T> H(s.Hc + k * sz_xx, m, n_x);
            H = C.bottomRows(m);
            H.noalias() -= L.bottomLeftCorner(m, rho) * Ct;
        }

        // 2. Reduced variables: u = Z u_B + Ky x + uy.
        ConstMatMap<T> Q12(qd, n_u, n_u);
        const auto Z = Q12.rightCols(nz);
        MatMap<T> Ky(s.Ky + k * sz_xu, n_u, n_x);
        Ky.noalias() = -Q12.leftCols(rho) * Ct;
        MatMap<T> Em(E, n_x, n), RVm(RV, n_u, n);
        Em.leftCols(nz).noalias() = B * Z;
        Em.rightCols(n_x) = A;
        Em.rightCols(n_x).noalias() += B * Ky;
        internal::MulFactorT(Fnext, n_x, n_ux, E, n, G);
        // RV = [(R + gamma I) Z, S + (R + gamma I) Ky]
        RVm.leftCols(nz).noalias() = R * Z;
        RVm.leftCols(nz) += r.gamma * Z;
        RVm.rightCols(n_x) = S + r.gamma * Ky;
        RVm.rightCols(n_x).noalias() += R * Ky;

        // 3. One Cholesky gives Lam, L and the factor of P.
        BlockMap<T> N(fac, n, n, Eigen::OuterStride<>(n_ux));
        N.topLeftCorner(nz, nz).noalias() = Z.transpose() * RVm.leftCols(nz);
        N.bottomLeftCorner(n_x, nz).noalias() =
            RVm.rightCols(n_x).transpose() * Z;
        N.bottomRightCorner(n_x, n_x) =
            ConstMatMap<T>(r.Q + k * sz_xx, n_x, n_x);
        N.bottomRightCorner(n_x, n_x).noalias() += S.transpose() * Ky;
        N.bottomRightCorner(n_x, n_x).noalias() +=
            Ky.transpose() * RVm.rightCols(n_x);
        internal::AddGramLower(G, n_x, n, n_ux, fac);
        if (!la::SemiCholFactor(fac, n, n_ux, nz, vec))
            return RiccatiStatus::kNotPositiveDefinite;
        nz_next = nz;
    }
    return RiccatiStatus::kSuccess;
}

template <class T>
RiccatiStatus RiccatiSolveItem(const RiccatiItem<T>& r) {
    const RiccatiFactors<T>& s = r.factors;
    const int horizon = r.horizon, n_x = r.n_x, n_u = r.n_u, n_ux = n_u + n_x;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_nn = static_cast<size_t>(n_ux) * n_ux;
    T* tmp = s.work;
    VecMap<T> w(s.work + n_x, n_x);

    // Backward pass on the vectors.
    VecMap<T>(s.p + horizon * n_x, n_x) =
        ConstVecMap<T>(r.q + horizon * n_x, n_x);
    for (int k = horizon - 1; k >= 0; --k) {
        const int nz_next = k + 1 < horizon ? n_u : 0;
        internal::ApplyCostToGo(
            s.fac + (k + 1) * sz_nn + static_cast<size_t>(nz_next) * (n_ux + 1),
            n_x, n_ux, ConstVecMap<T>(r.b + k * n_x, n_x), s.p + (k + 1) * n_x,
            tmp, w.data());
        ConstMatMap<T> N(s.fac + k * sz_nn, n_ux, n_ux);
        VecMap<T> l(s.l + k * n_u, n_u), p(s.p + k * n_x, n_x);
        l = ConstVecMap<T>(r.r + k * n_u, n_u);
        l.noalias() +=
            ConstMatMap<T>(r.B + k * sz_xu, n_x, n_u).transpose() * w;
        N.topLeftCorner(n_u, n_u)
            .template triangularView<Eigen::Lower>()
            .solveInPlace(l);
        p = ConstVecMap<T>(r.q + k * n_x, n_x);
        p.noalias() +=
            ConstMatMap<T>(r.A + k * sz_xx, n_x, n_x).transpose() * w;
        p.noalias() -= N.bottomLeftCorner(n_x, n_u) * l;
    }

    // Forward pass.
    VecMap<T>(r.x, n_x).setZero();
    VecMap<T>(r.mu, n_x) = ConstVecMap<T>(s.p, n_x);
    for (int k = 0; k < horizon; ++k) {
        const int nz_next = k + 1 < horizon ? n_u : 0;
        ConstMatMap<T> N(s.fac + k * sz_nn, n_ux, n_ux);
        ConstVecMap<T> x(r.x + k * n_x, n_x);
        VecMap<T> u(r.u + k * n_u, n_u), x_next(r.x + (k + 1) * n_x, n_x);
        u = -ConstVecMap<T>(s.l + k * n_u, n_u);
        u.noalias() -= N.bottomLeftCorner(n_x, n_u).transpose() * x;
        N.topLeftCorner(n_u, n_u)
            .transpose()
            .template triangularView<Eigen::Upper>()
            .solveInPlace(u);
        x_next = ConstVecMap<T>(r.b + k * n_x, n_x);
        x_next.noalias() += ConstMatMap<T>(r.A + k * sz_xx, n_x, n_x) * x;
        x_next.noalias() += ConstMatMap<T>(r.B + k * sz_xu, n_x, n_u) * u;
        internal::ApplyCostToGo(
            s.fac + (k + 1) * sz_nn + static_cast<size_t>(nz_next) * (n_ux + 1),
            n_x, n_ux, x_next, s.p + (k + 1) * n_x, tmp, r.mu + (k + 1) * n_x);
    }
    return RiccatiStatus::kSuccess;
}

template <class T>
RiccatiStatus RiccatiSolveItemEq(const RiccatiItem<T>& r) {
    const RiccatiFactors<T>& s = r.factors;
    const int horizon = r.horizon, n_x = r.n_x, n_u = r.n_u, n_ux = n_u + n_x;
    const int n_h = r.n_h, n_h_K = r.n_h_K, n_s = n_x + n_h;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_uu = static_cast<size_t>(n_u) * n_u,
                 sz_su = static_cast<size_t>(n_s) * n_u,
                 sz_nn = static_cast<size_t>(n_ux) * n_ux;
    T* tmp = s.work;
    VecMap<T> w(s.work + n_x, n_x), e(s.work + 2 * n_x, n_x),
        rr(s.work + 3 * n_x, n_u);
    T* v = s.work + 3 * n_x + n_u;  // [n_s]
    T* eta = v + n_s;               // [n_s]
    auto cost_to_go = [&](int k) {
        const int nz = k < horizon ? n_u - s.rho[k] : 0;
        return s.fac + k * sz_nn + static_cast<size_t>(nz) * (n_ux + 1);
    };

    // Backward pass on the vectors.
    VecMap<T>(s.p + horizon * n_x, n_x) =
        ConstVecMap<T>(r.q + horizon * n_x, n_x);
    VecMap<T>(s.h + horizon * n_x, n_h_K) = ConstVecMap<T>(r.d_K, n_h_K);
    T scale = T(0), h0 = T(0);
    for (int k = horizon - 1; k >= 0; --k) {
        const int m_next = s.m[k + 1], n_rows = m_next + n_h, rho = s.rho[k],
                  m = s.m[k], nz = n_u - rho;
        const int* perm = s.perm + static_cast<size_t>(k) * n_s;
        ConstMatMap<T> L(s.Ld + k * sz_su, n_rows, n_u),
            Q12(s.Qd + k * sz_uu, n_u, n_u), Ky(s.Ky + k * sz_xu, n_u, n_x),
            B(r.B + k * sz_xu, n_x, n_u),
            Hnext(s.Hc + (k + 1) * sz_xx, m_next, n_x);
        ConstBlockMap<T> N(s.fac + k * sz_nn, nz + n_x, nz + n_x,
                           Eigen::OuterStride<>(n_ux));
        ConstVecMap<T> b(r.b + k * n_x, n_x);

        // [dt; h] = T dbar
        VecMap<T> db(v, n_rows);
        for (int i = 0; i < n_rows; ++i) {
            const int j = perm[i];
            db[i] = j < m_next ? Hnext.row(j).dot(b) + s.h[(k + 1) * n_x + j]
                               : r.d[k * n_h + j - m_next];
            scale = Max(scale, std::abs(db[i]));
        }
        auto dt = db.head(rho);
        L.topLeftCorner(rho, rho)
            .template triangularView<Eigen::Lower>()
            .solveInPlace(dt);
        db.tail(m).noalias() -= L.bottomLeftCorner(m, rho) * dt;
        if (k > 0) {
            VecMap<T>(s.h + k * n_x, m) = db.tail(m);
        } else {
            for (int i = rho; i < n_rows; ++i)
                h0 = std::max(h0, NanToInf(std::abs(db[i])));
        }

        VecMap<T> uy(s.uy + k * n_u, n_u), l(s.l + k * n_u, nz),
            p(s.p + k * n_x, n_x);
        uy.noalias() = -Q12.leftCols(rho) * dt;
        // Residual gradients at u = uy, x = 0.
        e = b;
        e.noalias() += B * uy;
        internal::ApplyCostToGo(cost_to_go(k + 1), n_x, n_ux, e,
                                s.p + (k + 1) * n_x, tmp, w.data());
        rr = ConstVecMap<T>(r.r + k * n_u, n_u) + r.gamma * uy;
        rr.noalias() += ConstMatMap<T>(r.R + k * sz_uu, n_u, n_u) * uy;
        rr.noalias() += B.transpose() * w;
        l.noalias() = Q12.rightCols(nz).transpose() * rr;
        N.topLeftCorner(nz, nz)
            .template triangularView<Eigen::Lower>()
            .solveInPlace(l);
        p = ConstVecMap<T>(r.q + k * n_x, n_x);
        p.noalias() +=
            ConstMatMap<T>(r.S + k * sz_xu, n_u, n_x).transpose() * uy;
        p.noalias() +=
            ConstMatMap<T>(r.A + k * sz_xx, n_x, n_x).transpose() * w;
        p.noalias() += Ky.transpose() * rr;
        p.noalias() -= N.bottomLeftCorner(n_x, nz) * l;
    }

    // Forward pass.
    VecMap<T>(r.x, n_x).setZero();
    VecMap<T>(r.mu, n_x) = ConstVecMap<T>(s.p, n_x);
    VecMap<T>(eta, n_s).setZero();
    for (int k = 0; k < horizon; ++k) {
        const int m_next = s.m[k + 1], n_rows = m_next + n_h, rho = s.rho[k],
                  m = s.m[k], nz = n_u - rho;
        const int* perm = s.perm + static_cast<size_t>(k) * n_s;
        ConstMatMap<T> L(s.Ld + k * sz_su, n_rows, n_u),
            Q12(s.Qd + k * sz_uu, n_u, n_u), B(r.B + k * sz_xu, n_x, n_u);
        ConstBlockMap<T> N(s.fac + k * sz_nn, nz + n_x, nz + n_x,
                           Eigen::OuterStride<>(n_ux));
        ConstVecMap<T> x(r.x + k * n_x, n_x);
        VecMap<T> u(r.u + k * n_u, n_u), x_next(r.x + (k + 1) * n_x, n_x),
            mu_next(r.mu + (k + 1) * n_x, n_x);

        // u = Ky x + uy + Z u_B,  u_B = -Lam^-T (L x + l)
        auto ub = rr.head(nz);
        ub = -ConstVecMap<T>(s.l + k * n_u, nz);
        ub.noalias() -= N.bottomLeftCorner(n_x, nz).transpose() * x;
        N.topLeftCorner(nz, nz)
            .transpose()
            .template triangularView<Eigen::Upper>()
            .solveInPlace(ub);
        u = ConstVecMap<T>(s.uy + k * n_u, n_u);
        u.noalias() += ConstMatMap<T>(s.Ky + k * sz_xu, n_u, n_x) * x;
        u.noalias() += Q12.rightCols(nz) * ub;
        x_next = ConstVecMap<T>(r.b + k * n_x, n_x);
        x_next.noalias() += ConstMatMap<T>(r.A + k * sz_xx, n_x, n_x) * x;
        x_next.noalias() += B * u;
        internal::ApplyCostToGo(cost_to_go(k + 1), n_x, n_ux, x_next,
                                s.p + (k + 1) * n_x, tmp, mu_next.data());

        // xi = [nu_t; eta], then [eta+; nu] = T^T xi
        rr = ConstVecMap<T>(r.r + k * n_u, n_u) + r.gamma * u;
        rr.noalias() += ConstMatMap<T>(r.R + k * sz_uu, n_u, n_u) * u;
        rr.noalias() += ConstMatMap<T>(r.S + k * sz_xu, n_u, n_x) * x;
        rr.noalias() += B.transpose() * mu_next;
        VecMap<T> xi(v, n_rows);
        xi.tail(m) = ConstVecMap<T>(eta, m);
        auto nu_t = xi.head(rho);
        nu_t.noalias() = -Q12.leftCols(rho).transpose() * rr;
        nu_t.noalias() -= L.bottomLeftCorner(m, rho).transpose() * xi.tail(m);
        L.topLeftCorner(rho, rho)
            .transpose()
            .template triangularView<Eigen::Upper>()
            .solveInPlace(nu_t);
        for (int i = 0; i < n_rows; ++i) {
            const int j = perm[i];
            if (j < m_next)
                eta[j] = xi[i];
            else
                r.nu[k * n_h + j - m_next] = xi[i];
        }
        mu_next.noalias() +=
            ConstMatMap<T>(s.Hc + (k + 1) * sz_xx, m_next, n_x).transpose() *
            ConstVecMap<T>(eta, m_next);
    }
    VecMap<T>(r.nu_K, n_h_K) = ConstVecMap<T>(eta, n_h_K);
    return IsFeasible(h0, scale) ? RiccatiStatus::kSuccess
                                 : RiccatiStatus::kInfeasible;
}

template <class T>
RiccatiStatus RiccatiFactorize(const RiccatiItem<T>& r) {
    return r.HasEq() ? RiccatiFactorizeItemEq(r) : RiccatiFactorizeItem(r);
}

template <class T>
RiccatiStatus RiccatiSolve(const RiccatiItem<T>& r) {
    return r.HasEq() ? RiccatiSolveItemEq(r) : RiccatiSolveItem(r);
}

}  // namespace cpu
}  // namespace bocqp

#endif  // SRC_CPU_RICCATI_SINGLE_H_
