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

// Inner LQR of the QP: the dynamics and equalities of `prob` with the
// (batch-level) augmented cost.
template <class T>
BSQP_HD LqrProblem<T> MakeAugProblem(const QpProblem<T>& prob,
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
BSQP_HD LqrSolution<T> MakeLqrSolution(const QpSolution<T>& sol,
                                       LqrSolution<T> buf) {
    buf.dx = sol.dx;
    buf.du = sol.du;
    buf.mu = sol.mu;
    buf.nu = sol.nu;
    return buf;
}

// Result of QpStationarity (both backends).
template <class T>
struct Stationarity {
    T res;   // || H x + q + A^T y ||_inf
    T norm;  // max(||H x||, ||q||, ||A^T y||)_inf (OSQP-style normalizer)
};

}  // namespace bsqp

#endif  // SRC_COMMON_QP_ITEM_H_
