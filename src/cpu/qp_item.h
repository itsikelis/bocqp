#ifndef SRC_CPU_QP_ITEM_H_
#define SRC_CPU_QP_ITEM_H_
// Method-agnostic per-item building blocks for the inequality-constrained QP,
// Eigen version of src/cuda/qp_item.cuh.
#include <algorithm>
#include <cmath>
#include <limits>

#include "cpu/riccati_single.h"
#include "diffsqp/qp.h"

namespace diffsqp {
namespace cpu {

// Item / EqItem are kept only for the ADMM helpers below, until ADMM moves to
// LqrProblem::AtBatchIdx / LqrSolution::AtBatchIdx.
// Per-item views into the batch-major problem / solution arrays.
template <class T>
struct Item {
    const T *A, *B, *b, *Q, *q, *R, *r, *S;
    T *dx, *du, *Ku, *ku, *P, *p, *mu;
    Item(const LqrProblem<T>& prob, const LqrSolution<T>& sol, size_t i) {
        const size_t horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u;
        A = prob.A + i * (horizon - 1) * n_x * n_x;
        B = prob.B + i * (horizon - 1) * n_x * n_u;
        b = prob.b + i * (horizon - 1) * n_x;

        Q = prob.Q + i * horizon * n_x * n_x;
        q = prob.q + i * horizon * n_x;
        R = prob.R + i * (horizon - 1) * n_u * n_u;
        r = prob.r + i * (horizon - 1) * n_u;
        S = prob.S + i * (horizon - 1) * n_u * n_x;

        dx = sol.dx + i * horizon * n_x;
        du = sol.du + i * (horizon - 1) * n_u;

        Ku = sol.Ku + i * (horizon - 1) * n_u * n_x;
        ku = sol.ku + i * (horizon - 1) * n_u;

        P = sol.P + i * horizon * n_x * n_x;
        p = sol.p + i * horizon * n_x;

        mu = sol.mu + i * horizon * n_x;
    }
};

// Per-item views of the equality-constraint data; empty (n_h = 0) for the
// typical recursion.
template <class T>
struct EqItem {
    int n_h = 0;
    const T *C = nullptr, *D = nullptr, *d = nullptr;
    T *Knu = nullptr, *knu = nullptr, *nu = nullptr;
    EqItem() = default;
    EqItem(const LqrProblem<T>& prob, const LqrSolution<T>& sol, size_t i) {
        const size_t horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u;
        n_h = prob.n_h;
        C = prob.C + i * (horizon - 1) * n_h * n_x;
        D = prob.D + i * (horizon - 1) * n_h * n_u;
        d = prob.d + i * (horizon - 1) * n_h;
        Knu = sol.Knu + i * (horizon - 1) * n_h * n_x;
        knu = sol.knu + i * (horizon - 1) * n_h;
        nu = sol.nu + i * (horizon - 1) * n_h;
    }
};

// Per-item views of the inequality data.
template <class T>
struct IneqItem {
    int n_c;
    const T *M, *N, *n, *lb, *ub;
    IneqItem(const InequalityConstraints<T>& c, const LqrProblem<T>& prob,
             size_t i) {
        const size_t horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u;
        n_c = c.n_c;
        M = c.M + i * horizon * n_c * n_x;
        N = c.N + i * (horizon - 1) * n_c * n_u;
        n = c.n + i * horizon * n_c;
        lb = c.lb + i * horizon * n_c;
        ub = c.ub + i * horizon * n_c;
    }
};

// Augmented cost matrices (Q_c, q_c, R_c, r_c, S_c); same shapes as Q, q, R, r,
// S. Holds batch-level pointers, or per-item ones after item().
template <class T>
struct AugBuffers {
    T *Qc, *qc, *Rc, *rc, *Sc;
    AugBuffers ForItem(const LqrProblem<T>& prob, size_t i) const {
        const size_t horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u;
        return {Qc + i * horizon * n_x * n_x, qc + i * horizon * n_x,
                Rc + i * (horizon - 1) * n_u * n_u,
                rc + i * (horizon - 1) * n_u,
                Sc + i * (horizon - 1) * n_u * n_x};
    }
};

// Copy of `prob` whose cost pointers point at the (batch-level) augmented
// buffers.
template <class T>
LqrProblem<T> MakeAugProblem(const LqrProblem<T>& prob,
                             const AugBuffers<T>& aug) {
    LqrProblem<T> a = prob;
    a.Q = aug.Qc;
    a.q = aug.qc;
    a.R = aug.Rc;
    a.r = aug.rc;
    a.S = aug.Sc;
    return a;
}

// Q_c = Q + M^T diag(w) M + sigma I,  R_c = R + N^T diag(w) N + sigma I,  S_c =
// S + N^T diag(w) M.
template <class T>
void AugmentQuadratic(const LqrProblem<T>& prob, const Item<T>& nom,
                      const IneqItem<T>& c, const T* w, T sigma,
                      const AugBuffers<T>& aug) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = c.n_c;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_uu = static_cast<size_t>(n_u) * n_u,
                 sz_ux = static_cast<size_t>(n_u) * n_x,
                 sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (int k = 0; k < horizon; ++k) {
        ConstMatMap<T> Mk(c.M + k * sz_cx, n_c, n_x);
        auto Wk = ConstVecMap<T>(w + k * n_c, n_c).asDiagonal();
        MatMap<T> Qc(aug.Qc + k * sz_xx, n_x, n_x);
        Qc = ConstMatMap<T>(nom.Q + k * sz_xx, n_x, n_x);
        Qc.diagonal().array() += sigma;
        Qc.noalias() += Mk.transpose() * (Wk * Mk);
        if (k == horizon - 1) break;
        ConstMatMap<T> Nk(c.N + k * sz_cu, n_c, n_u);
        MatMap<T> Rc(aug.Rc + k * sz_uu, n_u, n_u),
            Sc(aug.Sc + k * sz_ux, n_u, n_x);
        Rc = ConstMatMap<T>(nom.R + k * sz_uu, n_u, n_u);
        Rc.diagonal().array() += sigma;
        Rc.noalias() += Nk.transpose() * (Wk * Nk);
        Sc = ConstMatMap<T>(nom.S + k * sz_ux, n_u, n_x);
        Sc.noalias() += Nk.transpose() * (Wk * Mk);
    }
}

// q_c = q + M^T g - sigma dx_ref,  r_c = r + N^T g - sigma du_ref,  g per row
// [horizon, n_c].
template <class T>
void AugmentLinear(const LqrProblem<T>& prob, const Item<T>& nom,
                   const IneqItem<T>& c, const T* g, T sigma, const T* dx_ref,
                   const T* du_ref, const AugBuffers<T>& aug) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = c.n_c;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (int k = 0; k < horizon; ++k) {
        ConstVecMap<T> gk(g + k * n_c, n_c);
        VecMap<T> qc(aug.qc + k * n_x, n_x);
        qc = ConstVecMap<T>(nom.q + k * n_x, n_x) -
             sigma * ConstVecMap<T>(dx_ref + k * n_x, n_x);
        qc.noalias() +=
            ConstMatMap<T>(c.M + k * sz_cx, n_c, n_x).transpose() * gk;
        if (k == horizon - 1) break;
        VecMap<T> rc(aug.rc + k * n_u, n_u);
        rc = ConstVecMap<T>(nom.r + k * n_u, n_u) -
             sigma * ConstVecMap<T>(du_ref + k * n_u, n_u);
        rc.noalias() +=
            ConstMatMap<T>(c.N + k * sz_cu, n_c, n_u).transpose() * gk;
    }
}

// out_k = M_k dx_k + N_k du_k (no offset n; terminal stage: M only), out
// [horizon, n_c].
template <class T>
void ConstraintEval(const LqrProblem<T>& prob, const IneqItem<T>& c,
                    const T* dx, const T* du, T* out) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = c.n_c;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (int k = 0; k < horizon; ++k) {
        VecMap<T> o(out + k * n_c, n_c);
        o.noalias() = ConstMatMap<T>(c.M + k * sz_cx, n_c, n_x) *
                      ConstVecMap<T>(dx + k * n_x, n_x);
        if (k < horizon - 1)
            o.noalias() += ConstMatMap<T>(c.N + k * sz_cu, n_c, n_u) *
                           ConstVecMap<T>(du + k * n_u, n_u);
    }
}

template <class T>
struct Stationarity {
    T res;   // || H x + q + A^T y ||_inf
    T norm;  // max(||H x||, ||q||, ||A^T y||)_inf (OSQP-style normalizer)
};

// Stationarity of the original QP at (dx, du, mu, nu, xi); see
// src/cuda/qp_item.cuh.
template <class T, bool has_eq>
Stationarity<T> QpStationarity(const LqrParameters<T>& params,
                               const LqrProblem<T>& prob, const Item<T>& nom,
                               const EqItem<T>& eq, const IneqItem<T>& c,
                               const T* dx, const T* du, const T* mu,
                               const T* nu, const T* xi) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = c.n_c, n_h = has_eq ? eq.n_h : 0;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_uu = static_cast<size_t>(n_u) * n_u,
                 sz_ux = static_cast<size_t>(n_u) * n_x,
                 sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u,
                 sz_hx = static_cast<size_t>(n_h) * n_x,
                 sz_hu = static_cast<size_t>(n_h) * n_u;
    Stationarity<T> out{T(0), T(0)};
    Vec<T> hx(n_x), ay(n_x), hu(n_u), au(n_u);
    auto acc = [&](const Vec<T>& h, const T* lin, const Vec<T>& a) {
        for (int j = 0; j < h.size(); ++j) {
            const T res = std::abs(h[j] + lin[j] + a[j]);
            out.res = std::max(out.res, std::isnan(res)
                                            ? std::numeric_limits<T>::infinity()
                                            : res);
            out.norm = std::max(
                out.norm, std::max(std::abs(h[j]),
                                   std::max(std::abs(lin[j]), std::abs(a[j]))));
        }
    };
    for (int k = 1; k < horizon; ++k) {
        const bool last = k == horizon - 1;
        ConstVecMap<T> dxk(dx + k * n_x, n_x), xk(xi + k * n_c, n_c);
        hx.noalias() = ConstMatMap<T>(nom.Q + k * sz_xx, n_x, n_x) * dxk;
        ay = -ConstVecMap<T>(mu + k * n_x, n_x);
        ay.noalias() +=
            ConstMatMap<T>(c.M + k * sz_cx, n_c, n_x).transpose() * xk;
        if (!last) {
            hx.noalias() +=
                ConstMatMap<T>(nom.S + k * sz_ux, n_u, n_x).transpose() *
                ConstVecMap<T>(du + k * n_u, n_u);
            ay.noalias() +=
                ConstMatMap<T>(nom.A + k * sz_xx, n_x, n_x).transpose() *
                ConstVecMap<T>(mu + (k + 1) * n_x, n_x);
            if constexpr (has_eq)
                ay.noalias() +=
                    ConstMatMap<T>(eq.C + k * sz_hx, n_h, n_x).transpose() *
                    ConstVecMap<T>(nu + k * n_h, n_h);
        }
        acc(hx, nom.q + k * n_x, ay);
    }
    for (int k = 0; k < horizon - 1; ++k) {
        ConstVecMap<T> duk(du + k * n_u, n_u);
        hu.noalias() = ConstMatMap<T>(nom.R + k * sz_uu, n_u, n_u) * duk;
        hu += params.gamma * duk;
        hu.noalias() += ConstMatMap<T>(nom.S + k * sz_ux, n_u, n_x) *
                        ConstVecMap<T>(dx + k * n_x, n_x);
        au.noalias() = ConstMatMap<T>(nom.B + k * sz_xu, n_x, n_u).transpose() *
                       ConstVecMap<T>(mu + (k + 1) * n_x, n_x);
        au.noalias() += ConstMatMap<T>(c.N + k * sz_cu, n_c, n_u).transpose() *
                        ConstVecMap<T>(xi + k * n_c, n_c);
        if constexpr (has_eq)
            au.noalias() +=
                ConstMatMap<T>(eq.D + k * sz_hu, n_h, n_u).transpose() *
                ConstVecMap<T>(nu + k * n_h, n_h);
        acc(hu, nom.r + k * n_u, au);
    }
    return out;
}

}  // namespace cpu
}  // namespace diffsqp

#endif  // SRC_CPU_QP_ITEM_H_
