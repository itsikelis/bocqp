#ifndef SRC_COMMON_QP_ITEM_H_
#define SRC_COMMON_QP_ITEM_H_
// Method-agnostic QP data shared by the CPU and CUDA backends: the augmented
// cost buffers, the inner LQR built from them and the stationarity result.
#include <cstddef>

#include "bsqp/qp.h"
#include "bsqp/riccati.h"

namespace bsqp {

// Augmented cost matrices (Q_c, q_c, R_c, r_c, S_c); same shapes as Q, q, R, r,
// S. Holds batch-level pointers, after AtBatchIdx().
template <class T>
struct AugBuffers {
    T *Qc, *qc, *Rc, *rc, *Sc;

    BSQP_HD AugBuffers AtBatchIdx(const QpProblem<T>& prob, size_t i) const {
        const size_t horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u;
        return {Qc + i * (horizon + 1) * n_x * n_x,
                qc + i * (horizon + 1) * n_x, Rc + i * horizon * n_u * n_u,
                rc + i * horizon * n_u, Sc + i * horizon * n_u * n_x};
    }
};

// Problem of the inner LQR: `lqr` with the dimensions, dynamics and equalities
// of `prob` and the (batch-level) augmented cost.
template <class T>
BSQP_HD RiccatiBatch<T> MakeAugProblem(const QpProblem<T>& prob,
                                       const AugBuffers<T>& aug,
                                       RiccatiBatch<T> lqr) {
    lqr.n_batch = prob.n_batch;
    lqr.horizon = prob.horizon;
    lqr.n_x = prob.n_x;
    lqr.n_u = prob.n_u;
    lqr.A = prob.A;
    lqr.B = prob.B;
    lqr.b = prob.b;
    lqr.Q = aug.Qc;
    lqr.q = aug.qc;
    lqr.R = aug.Rc;
    lqr.r = aug.rc;
    lqr.S = aug.Sc;
    lqr.n_h = prob.n_h;
    lqr.C = prob.C;
    lqr.D = prob.D;
    lqr.d = prob.d;
    return lqr;
}

// Solution of the inner LQR: `lqr` with dx, du, mu, nu those of the QP
// solution; the rest (Ku, ku, P, p, Knu, knu and the state) stays in `lqr`.
template <class T>
BSQP_HD RiccatiBatch<T> MakeLqrSolution(const QpSolution<T>& sol,
                                        RiccatiBatch<T> lqr) {
    lqr.dx = sol.dx;
    lqr.du = sol.du;
    lqr.mu = sol.mu;
    lqr.nu = sol.nu;
    return lqr;
}

// Result of QpStationarity (both backends).
template <class T>
struct Stationarity {
    T res;   // || H x + q + A^T y ||_inf
    T norm;  // max(||H x||, ||q||, ||A^T y||)_inf (OSQP-style normalizer)
};

}  // namespace bsqp

#endif  // SRC_COMMON_QP_ITEM_H_
