#ifndef DIFFSQP_QP_H_
#define DIFFSQP_QP_H_
#include <cstdint>

// Method-agnostic pieces of the constrained QP subproblem (solver_math.tex,
// Sec. 2), shared by every inequality method (ADMM now, interior point later).
// Same layout rules as common.h.

namespace diffsqp {

// Stage inequalities lb_k <= M_k dx_k + N_k du_k + n_k <= ub_k. The terminal
// stage (k = horizon-1) has no control, so only M is used there. Infinite
// bounds are allowed.
template <class T>
struct InequalityConstraints {
    int n_c;      // rows per stage (may be 0)
    const T* M;   // [n_batch, horizon, n_c, n_x]
    const T* N;   // [n_batch, horizon-1, n_c, n_u]
    const T* n;   // [n_batch, horizon, n_c]
    const T* lb;  // [n_batch, horizon, n_c]
    const T* ub;  // [n_batch, horizon, n_c]
};

enum class QpStatus : int32_t {
    kRunning = 0,
    kSolved = 1,
    kMaxIter = 2,
    kFailed = 3
};

// Inequality part of the QP result; the primal / dynamics outputs
// (dx, du, mu, nu) are in the LqrSolution / EqLqrSolution passed alongside.
template <class T>
struct QpSolution {
    T* ineq_mult;    // [n_batch, horizon, n_c] signed multiplier (> 0 pushes on
                     // ub, < 0 on lb); in/out (warm start)
    int8_t* active;  // [n_batch, horizon, n_c] +1 upper-active, -1
                     // lower-active, 0 inactive
    int32_t* iters;  // [n_batch] iterations performed
    int32_t* status;  // [n_batch] QpStatus
    T* r_prim;        // [n_batch] last primal residual (inf-norm)
    T* r_dual;        // [n_batch] last dual residual (inf-norm)
};

}  // namespace diffsqp

#endif  // DIFFSQP_QP_H_
