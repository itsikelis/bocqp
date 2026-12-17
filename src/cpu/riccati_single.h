#ifndef SRC_CPU_RICCATI_SINGLE_H_
#define SRC_CPU_RICCATI_SINGLE_H_
// Per-batch-item Riccati recursion (solver_math.tex, Sec. 3), Eigen version of
// src/cuda/riccati_single.cuh. Each item is processed by a single thread.
//
// The functions take a single-item view, r.Item(i).
//
// has_eq = false : typical recursion, Cholesky on R'.
// has_eq = true  : stage equality constraints C x + D u + d = 0, LU on R_ext
// = [R' D^T; D -eps I].
#include <cstddef>

#include "bocqp/riccati.h"
#include "cpu/linalg.h"

namespace bocqp {
namespace cpu {

// Backward pass: Ku, ku, P, p (and Knu, knu); keeps the factor of R_ext of
// stage k in r.fac (pivots in r.piv) for RiccatiBackwardLinearItem. Returns
// false if a stage factorization failed (see la::CholFactor, la::LuFactor), in
// which case the outputs are unusable. With has_eq the LU does not notice an
// R' that is not positive definite.
template <class T>
bool RiccatiBackwardItem(const RiccatiItem<T>& r) {
    bool has_eq = r.n_h > 0;
    bool ok = true;

    const int horizon = r.horizon;
    const int n_x = r.n_x;
    const int n_u = r.n_u;
    const int n_h = has_eq ? r.n_h : 0;
    const int n_ext = n_u + n_h, n_cols = n_x + 1;

    const size_t sz_xx = static_cast<size_t>(n_x) * n_x;
    const size_t sz_xu = static_cast<size_t>(n_x) * n_u;
    const size_t sz_uu = static_cast<size_t>(n_u) * n_u;
    const size_t sz_ux = static_cast<size_t>(n_u) * n_x;
    const size_t sz_hx = static_cast<size_t>(n_h) * n_x;
    const size_t sz_hu = static_cast<size_t>(n_h) * n_u;
    const size_t sz_ee = static_cast<size_t>(n_ext) * n_ext;

    MatMap<T> PA(r.PA, n_x, n_x), PB(r.PB, n_x, n_u);
    VecMap<T> lin(r.lin, n_x);
    MatMap<T> W(r.W, n_ext, n_cols), Ws(r.Ws, n_ext, n_cols);

    MatMap<T>(r.P + horizon * sz_xx, n_x, n_x) =
        ConstMatMap<T>(r.Q + horizon * sz_xx, n_x, n_x);
    VecMap<T>(r.p + horizon * n_x, n_x) =
        ConstVecMap<T>(r.q + horizon * n_x, n_x);

    for (int k = horizon - 1; k >= 0; --k) {
        ConstMatMap<T> Ak(r.A + k * sz_xx, n_x, n_x),
            Bk(r.B + k * sz_xu, n_x, n_u);
        ConstMatMap<T> Pn(r.P + (k + 1) * sz_xx, n_x, n_x);
        MatMap<T> Pk(r.P + k * sz_xx, n_x, n_x);
        VecMap<T> pk(r.p + k * n_x, n_x);
        T* rext_k = r.fac + k * sz_ee;
        int* pv = r.piv + static_cast<size_t>(k) * n_ext;
        MatMap<T> Rext(rext_k, n_ext, n_ext);

        PA.noalias() = Pn * Ak;
        PB.noalias() = Pn * Bk;
        lin.noalias() = Pn * ConstVecMap<T>(r.b + k * n_x, n_x);
        lin += ConstVecMap<T>(r.p + (k + 1) * n_x, n_x);

        Pk = ConstMatMap<T>(r.Q + k * sz_xx, n_x,
                            n_x);  // Q' accumulates into P_k
        Pk.noalias() += Ak.transpose() * PA;
        pk = ConstVecMap<T>(r.q + k * n_x,
                            n_x);  // q' accumulates into p_k
        pk.noalias() += Ak.transpose() * lin;

        // R_ext = [R' D^T; D -eps I], W = [S_ext | r_ext] = [S' r'; C d]
        auto Rp = Rext.topLeftCorner(n_u, n_u);
        Rp = ConstMatMap<T>(r.R + k * sz_uu, n_u, n_u);
        Rp.diagonal().array() += r.gamma;
        Rp.noalias() += Bk.transpose() * PB;
        W.topLeftCorner(n_u, n_x) = ConstMatMap<T>(r.S + k * sz_ux, n_u, n_x);
        W.topLeftCorner(n_u, n_x).noalias() += Bk.transpose() * PA;
        W.col(n_x).head(n_u) = ConstVecMap<T>(r.r + k * n_u, n_u);
        W.col(n_x).head(n_u).noalias() += Bk.transpose() * lin;
        if (has_eq) {
            ConstMatMap<T> Dk(r.D + k * sz_hu, n_h, n_u);
            Rext.topRightCorner(n_u, n_h) = Dk.transpose();
            Rext.bottomLeftCorner(n_h, n_u) = Dk;
            Rext.bottomRightCorner(n_h, n_h).setZero();
            Rext.bottomRightCorner(n_h, n_h).diagonal().setConstant(-r.eps);
            W.bottomLeftCorner(n_h, n_x) =
                ConstMatMap<T>(r.C + k * sz_hx, n_h, n_x);
            W.col(n_x).tail(n_h) = ConstVecMap<T>(r.d + k * n_h, n_h);
        }
        Ws = W;

        // [K_ext | k_ext] = -R_ext^{-1} [S_ext | r_ext]
        if (has_eq) {
            ok = la::LuFactor(rext_k, n_ext, pv) && ok;
            la::LuSolve(rext_k, pv, n_ext, W);
        } else {
            ok = la::CholFactor(rext_k, n_u) && ok;
            la::CholSolve(rext_k, n_u, W);
        }
        W = -W;

        Pk.noalias() += Ws.leftCols(n_x).transpose() * W.leftCols(n_x);
        pk.noalias() += Ws.leftCols(n_x).transpose() * W.col(n_x);

        // Ensure symmetricity of P_k (lost from rounding errors).
        for (int a = 0; a < n_x; ++a)
            for (int c = a + 1; c < n_x; ++c)
                Pk(a, c) = Pk(c, a) = T(0.5) * (Pk(a, c) + Pk(c, a));

        MatMap<T>(r.Ku + k * sz_ux, n_u, n_x) = W.topLeftCorner(n_u, n_x);
        VecMap<T>(r.ku + k * n_u, n_u) = W.col(n_x).head(n_u);
        if (has_eq) {
            MatMap<T>(r.Knu + k * sz_hx, n_h, n_x) =
                W.bottomLeftCorner(n_h, n_x);
            VecMap<T>(r.knu + k * n_h, n_h) = W.col(n_x).tail(n_h);
        }
    }
    return ok;
}

// Forward pass from x_0 = 0, then mu_k = P_k x_k + p_k (and nu_k = Knu_k
// x_k + knu_k).
template <class T>
void RiccatiForwardItem(const RiccatiItem<T>& r) {
    bool has_eq = r.n_h > 0;

    const int horizon = r.horizon;
    const int n_x = r.n_x;
    const int n_u = r.n_u;
    const int n_h = has_eq ? r.n_h : 0;

    const size_t sz_xx = static_cast<size_t>(n_x) * n_x;
    const size_t sz_xu = static_cast<size_t>(n_x) * n_u;
    const size_t sz_ux = static_cast<size_t>(n_u) * n_x;
    const size_t sz_hx = static_cast<size_t>(n_h) * n_x;

    VecMap<T>(r.x, n_x).setZero();
    for (int k = 0; k < horizon; ++k) {
        VecMap<T> xk(r.x + k * n_x, n_x), xn(r.x + (k + 1) * n_x, n_x),
            uk(r.u + k * n_u, n_u);
        uk = ConstVecMap<T>(r.ku + k * n_u, n_u);
        uk.noalias() += ConstMatMap<T>(r.Ku + k * sz_ux, n_u, n_x) * xk;
        if (has_eq) {
            VecMap<T> nk(r.nu + k * n_h, n_h);
            nk = ConstVecMap<T>(r.knu + k * n_h, n_h);
            nk.noalias() += ConstMatMap<T>(r.Knu + k * sz_hx, n_h, n_x) * xk;
        }
        xn = ConstVecMap<T>(r.b + k * n_x, n_x);
        xn.noalias() += ConstMatMap<T>(r.A + k * sz_xx, n_x, n_x) * xk;
        xn.noalias() += ConstMatMap<T>(r.B + k * sz_xu, n_x, n_u) * uk;
    }
    for (int k = 0; k <= horizon; ++k) {
        VecMap<T> muk(r.mu + k * n_x, n_x);
        muk = ConstVecMap<T>(r.p + k * n_x, n_x);
        muk.noalias() += ConstMatMap<T>(r.P + k * sz_xx, n_x, n_x) *
                         ConstVecMap<T>(r.x + k * n_x, n_x);
    }
}

// Backward pass for the linear terms only (p, ku, knu), reusing P, Ku, Knu
// and the per-stage factors stored in `r` by a
// previous RiccatiBackwardItem with the same Q, R, S (only q, r changed).
// Uses S_ext^T k_ext = K_ext^T r_ext (from S_ext = -R_ext K_ext, R_ext
// symmetric).
template <class T>
void RiccatiBackwardLinearItem(const RiccatiItem<T>& r) {
    bool has_eq = r.n_h > 0;

    const int horizon = r.horizon;
    const int n_x = r.n_x;
    const int n_u = r.n_u;
    const int n_h = has_eq ? r.n_h : 0;
    const int n_ext = n_u + n_h;

    const size_t sz_xx = static_cast<size_t>(n_x) * n_x;
    const size_t sz_xu = static_cast<size_t>(n_x) * n_u;
    const size_t sz_ux = static_cast<size_t>(n_u) * n_x;
    const size_t sz_hx = static_cast<size_t>(n_h) * n_x;
    const size_t sz_ee = static_cast<size_t>(n_ext) * n_ext;

    VecMap<T> lin(r.lin, n_x);
    VecMap<T> rext(r.W, n_ext);  // r_ext = [r'; d]
    VecMap<T> kext(r.Ws, n_ext);

    VecMap<T>(r.p + horizon * n_x, n_x) =
        ConstVecMap<T>(r.q + horizon * n_x, n_x);
    for (int k = horizon - 1; k >= 0; --k) {
        ConstMatMap<T> Ak(r.A + k * sz_xx, n_x, n_x),
            Bk(r.B + k * sz_xu, n_x, n_u);
        VecMap<T> pk(r.p + k * n_x, n_x);
        const T* fac_k = r.fac + k * sz_ee;

        lin.noalias() = ConstMatMap<T>(r.P + (k + 1) * sz_xx, n_x, n_x) *
                        ConstVecMap<T>(r.b + k * n_x, n_x);
        lin += ConstVecMap<T>(r.p + (k + 1) * n_x, n_x);
        pk = ConstVecMap<T>(r.q + k * n_x, n_x);
        pk.noalias() += Ak.transpose() * lin;
        rext.head(n_u) = ConstVecMap<T>(r.r + k * n_u, n_u);
        rext.head(n_u).noalias() += Bk.transpose() * lin;
        if (has_eq) rext.tail(n_h) = ConstVecMap<T>(r.d + k * n_h, n_h);

        kext = rext;
        if (has_eq)
            la::LuSolve(fac_k, r.piv + static_cast<size_t>(k) * n_ext, n_ext,
                        kext);
        else
            la::CholSolve(fac_k, n_u, kext);
        kext = -kext;

        pk.noalias() += ConstMatMap<T>(r.Ku + k * sz_ux, n_u, n_x).transpose() *
                        rext.head(n_u);
        VecMap<T>(r.ku + k * n_u, n_u) = kext.head(n_u);
        if (has_eq) {
            pk.noalias() +=
                ConstMatMap<T>(r.Knu + k * sz_hx, n_h, n_x).transpose() *
                rext.tail(n_h);
            VecMap<T>(r.knu + k * n_h, n_h) = kext.tail(n_h);
        }
    }
}

}  // namespace cpu
}  // namespace bocqp

#endif  // SRC_CPU_RICCATI_SINGLE_H_
