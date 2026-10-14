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

// Augmented cost matrices (Q_c, q_c, R_c, r_c, S_c); same shapes as Q, q, R, r,
// S. Holds batch-level pointers, or per-item ones after ForItem().
template <class T>
struct AugBuffers {
    T *Qc, *qc, *Rc, *rc, *Sc;
    AugBuffers ForItem(const QpProblem<T>& prob, size_t i) const {
        const size_t horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u;
        return {Qc + i * horizon * n_x * n_x, qc + i * horizon * n_x,
                Rc + i * (horizon - 1) * n_u * n_u,
                rc + i * (horizon - 1) * n_u,
                Sc + i * (horizon - 1) * n_u * n_x};
    }
};

// Inner LQR of the QP: the dynamics and equalities of `prob` with the
// (batch-level) augmented cost.
template <class T>
LqrProblem<T> MakeAugProblem(const QpProblem<T>& prob,
                             const AugBuffers<T>& aug) {
    LqrProblem<T> a{};
    a.n_batch = prob.n_batch;
    a.horizon = prob.horizon;
    a.n_x = prob.n_x;
    a.n_u = prob.n_u;
    a.A = prob.A;
    a.B = prob.B;
    a.b = prob.b;
    a.Q = aug.Qc;
    a.q = aug.qc;
    a.R = aug.Rc;
    a.r = aug.rc;
    a.S = aug.Sc;
    a.n_h = prob.n_h;
    a.C = prob.C;
    a.D = prob.D;
    a.d = prob.d;
    return a;
}

// Solution of the inner LQR: dx, du, mu, nu are those of the QP solution, the
// rest (Ku, ku, P, p, Knu, knu) is taken from `buf`.
template <class T>
LqrSolution<T> MakeLqrSolution(const QpSolution<T>& sol, LqrSolution<T> buf) {
    buf.dx = sol.dx;
    buf.du = sol.du;
    buf.mu = sol.mu;
    buf.nu = sol.nu;
    return buf;
}

// Q_c = Q + M^T diag(w) M + sigma I,  R_c = R + N^T diag(w) N + sigma I,  S_c =
// S + N^T diag(w) M.
template <class T>
void AugmentQuadratic(const QpProblemSingle<T>& prob, const T* w, T sigma,
                      const AugBuffers<T>& aug) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_uu = static_cast<size_t>(n_u) * n_u,
                 sz_ux = static_cast<size_t>(n_u) * n_x,
                 sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (int k = 0; k < horizon; ++k) {
        ConstMatMap<T> Mk(prob.M + k * sz_cx, n_c, n_x);
        auto Wk = ConstVecMap<T>(w + k * n_c, n_c).asDiagonal();
        MatMap<T> Qc(aug.Qc + k * sz_xx, n_x, n_x);
        Qc = ConstMatMap<T>(prob.Q + k * sz_xx, n_x, n_x);
        Qc.diagonal().array() += sigma;
        Qc.noalias() += Mk.transpose() * (Wk * Mk);
        if (k == horizon - 1) break;
        ConstMatMap<T> Nk(prob.N + k * sz_cu, n_c, n_u);
        MatMap<T> Rc(aug.Rc + k * sz_uu, n_u, n_u),
            Sc(aug.Sc + k * sz_ux, n_u, n_x);
        Rc = ConstMatMap<T>(prob.R + k * sz_uu, n_u, n_u);
        Rc.diagonal().array() += sigma;
        Rc.noalias() += Nk.transpose() * (Wk * Nk);
        Sc = ConstMatMap<T>(prob.S + k * sz_ux, n_u, n_x);
        Sc.noalias() += Nk.transpose() * (Wk * Mk);
    }
}

// q_c = q + M^T g - sigma dx_ref,  r_c = r + N^T g - sigma du_ref,  g per row
// [horizon, n_c].
template <class T>
void AugmentLinear(const QpProblemSingle<T>& prob, const T* g, T sigma,
                   const T* dx_ref, const T* du_ref, const AugBuffers<T>& aug) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (int k = 0; k < horizon; ++k) {
        ConstVecMap<T> gk(g + k * n_c, n_c);
        VecMap<T> qc(aug.qc + k * n_x, n_x);
        qc = ConstVecMap<T>(prob.q + k * n_x, n_x) -
             sigma * ConstVecMap<T>(dx_ref + k * n_x, n_x);
        qc.noalias() +=
            ConstMatMap<T>(prob.M + k * sz_cx, n_c, n_x).transpose() * gk;
        if (k == horizon - 1) break;
        VecMap<T> rc(aug.rc + k * n_u, n_u);
        rc = ConstVecMap<T>(prob.r + k * n_u, n_u) -
             sigma * ConstVecMap<T>(du_ref + k * n_u, n_u);
        rc.noalias() +=
            ConstMatMap<T>(prob.N + k * sz_cu, n_c, n_u).transpose() * gk;
    }
}

// out_k = M_k dx_k + N_k du_k (no offset n; terminal stage: M only), out
// [horizon, n_c].
template <class T>
void ConstraintEval(const QpProblemSingle<T>& prob, const T* dx, const T* du,
                    T* out) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (int k = 0; k < horizon; ++k) {
        VecMap<T> o(out + k * n_c, n_c);
        o.noalias() = ConstMatMap<T>(prob.M + k * sz_cx, n_c, n_x) *
                      ConstVecMap<T>(dx + k * n_x, n_x);
        if (k < horizon - 1)
            o.noalias() += ConstMatMap<T>(prob.N + k * sz_cu, n_c, n_u) *
                           ConstVecMap<T>(du + k * n_u, n_u);
    }
}

template <class T>
struct Stationarity {
    T res;   // || H x + q + A^T y ||_inf
    T norm;  // max(||H x||, ||q||, ||A^T y||)_inf (OSQP-style normalizer)
};

// Stationarity of the original QP at the (dx, du, mu, nu, xi = ineq_mult) of
// `sol`; see src/cuda/qp_item.cuh.
template <class T, bool has_eq>
Stationarity<T> QpStationarity(const QpParameters<T>& params,
                               const QpProblemSingle<T>& prob,
                               const QpSolutionSingle<T>& sol) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c, n_h = has_eq ? prob.n_h : 0;
    const T *dx = sol.dx, *du = sol.du, *mu = sol.mu, *nu = sol.nu,
            *xi = sol.ineq_mult;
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
        hx.noalias() = ConstMatMap<T>(prob.Q + k * sz_xx, n_x, n_x) * dxk;
        ay = -ConstVecMap<T>(mu + k * n_x, n_x);
        ay.noalias() +=
            ConstMatMap<T>(prob.M + k * sz_cx, n_c, n_x).transpose() * xk;
        if (!last) {
            hx.noalias() +=
                ConstMatMap<T>(prob.S + k * sz_ux, n_u, n_x).transpose() *
                ConstVecMap<T>(du + k * n_u, n_u);
            ay.noalias() +=
                ConstMatMap<T>(prob.A + k * sz_xx, n_x, n_x).transpose() *
                ConstVecMap<T>(mu + (k + 1) * n_x, n_x);
            if constexpr (has_eq)
                ay.noalias() +=
                    ConstMatMap<T>(prob.C + k * sz_hx, n_h, n_x).transpose() *
                    ConstVecMap<T>(nu + k * n_h, n_h);
        }
        acc(hx, prob.q + k * n_x, ay);
    }
    for (int k = 0; k < horizon - 1; ++k) {
        ConstVecMap<T> duk(du + k * n_u, n_u);
        hu.noalias() = ConstMatMap<T>(prob.R + k * sz_uu, n_u, n_u) * duk;
        hu += params.lqr.gamma * duk;
        hu.noalias() += ConstMatMap<T>(prob.S + k * sz_ux, n_u, n_x) *
                        ConstVecMap<T>(dx + k * n_x, n_x);
        au.noalias() =
            ConstMatMap<T>(prob.B + k * sz_xu, n_x, n_u).transpose() *
            ConstVecMap<T>(mu + (k + 1) * n_x, n_x);
        au.noalias() +=
            ConstMatMap<T>(prob.N + k * sz_cu, n_c, n_u).transpose() *
            ConstVecMap<T>(xi + k * n_c, n_c);
        if constexpr (has_eq)
            au.noalias() +=
                ConstMatMap<T>(prob.D + k * sz_hu, n_h, n_u).transpose() *
                ConstVecMap<T>(nu + k * n_h, n_h);
        acc(hu, prob.r + k * n_u, au);
    }
    return out;
}

}  // namespace cpu
}  // namespace diffsqp

#endif  // SRC_CPU_QP_ITEM_H_
