#ifndef BSQP_QP_H_
#define BSQP_QP_H_
#include <cstddef>
#include <cstdint>

#include "bsqp/riccati.h"

// Method-agnostic pieces of the constrained QP subproblem (solver_math.tex,
// Sec. 2), shared by every inequality method (ADMM now, interior point later).
// Same layout rules as riccati.h.

namespace bsqp {

enum class QpStatus : int32_t {
    kRunning = 0,
    kSolved = 1,
    kMaxIter = 2,
    kFailed = 3
};

// How the inner LQR is solved at each iteration. Full: complete Riccati
// recursion. Cached: factorize only when the augmented quadratic cost changes
// (for ADMM, when rho changes), otherwise only recompute the linear terms
// (p, ku) with the stored stage factors.
enum class LqrMode : int { kFull = 0, kCached = 1 };

// Regularization of the inner LQR solves, copied into the Riccati object.
template <class T>
struct LqrRegularization {
    // Tikhonov regularization on R'
    T gamma = T(0);
    // dual regularization of the extended KKT system (in the equality
    // constrained version)
    T eps = T(0);
};

// Parameters common to every QP method.
template <class T>
struct QpParameters {
    LqrRegularization<T> lqr;  // regularization of the inner LQR solves
    LqrMode lqr_mode = LqrMode::kCached;
    T eps_abs = T(1e-4), eps_rel = T(1e-4);  // stopping tolerances
    int max_iter = 4000;
    T active_tol = T(1e-8);  // |ineq_mult| above which a row at its bound is
                             // reported active
};

// LQR with optional stage equalities (same fields as Riccati) and the stage
// inequalities lb_k <= M_k dx_k + N_k du_k + n_k <= ub_k. The terminal stage
// (k = horizon) has no control, so only M is used there. Infinite bounds are
// allowed.
template <class T, bool is_batched = true>
struct QpProblem {
    size_t n_batch;
    size_t horizon;
    size_t n_x;
    size_t n_u;
    // Dynamics
    T* A;  // [n_batch, horizon, n_x, n_x]
    T* B;  // [n_batch, horizon, n_x, n_u]
    T* b;  // [n_batch, horizon, n_x]
    // Cost
    T* Q;  // [n_batch, horizon+1, n_x, n_x]
    T* q;  // [n_batch, horizon+1, n_x]
    T* R;  // [n_batch, horizon, n_u, n_u]
    T* r;  // [n_batch, horizon, n_u]
    T* S;  // [n_batch, horizon, n_u, n_x]
    // Optional stage equalities C dx + D du + d = 0, only read when n_h > 0;
    // n_h = 0 and nullptrs when absent.
    size_t n_h = 0;  // 0, or 1 <= n_h <= n_u
    T* C = nullptr;  // [n_batch, horizon, n_h, n_x]
    T* D = nullptr;  // [n_batch, horizon, n_h, n_u]
    T* d = nullptr;  // [n_batch, horizon, n_h]
    // Stage inequalities
    size_t n_c;  // rows per stage (may be 0)
    T* M;        // [n_batch, horizon+1, n_c, n_x]
    T* N;        // [n_batch, horizon, n_c, n_u]
    T* n;        // [n_batch, horizon+1, n_c]
    T* lb;       // [n_batch, horizon+1, n_c]
    T* ub;       // [n_batch, horizon+1, n_c]

    // View of batch item i.
    BSQP_HD QpProblem<T, false> AtBatchIdx(size_t i) const {
        static_assert(is_batched, "AtBatchIdx on a single-item problem");
        const size_t H = horizon, nx = n_x, nu = n_u, nh = n_h, nc = n_c;
        QpProblem<T, false> s{};
        s.n_batch = 1;
        s.horizon = horizon;
        s.n_x = n_x;
        s.n_u = n_u;
        s.A = A + i * H * nx * nx;
        s.B = B + i * H * nx * nu;
        s.b = b + i * H * nx;
        s.Q = Q + i * (H + 1) * nx * nx;
        s.q = q + i * (H + 1) * nx;
        s.R = R + i * H * nu * nu;
        s.r = r + i * H * nu;
        s.S = S + i * H * nu * nx;
        s.n_h = n_h;
        s.C = C + i * H * nh * nx;
        s.D = D + i * H * nh * nu;
        s.d = d + i * H * nh;
        s.n_c = n_c;
        s.M = M + i * (H + 1) * nc * nx;
        s.N = N + i * H * nc * nu;
        s.n = n + i * (H + 1) * nc;
        s.lb = lb + i * (H + 1) * nc;
        s.ub = ub + i * (H + 1) * nc;
        return s;
    }
};

// Primal-dual result of the QP. dx, du, mu, nu, ineq_mult are also read on
// entry (warm start).
template <class T, bool is_batched = true>
struct QpSolution {
    T* dx;  // [n_batch, horizon+1, n_x]
    T* du;  // [n_batch, horizon, n_u]
    T* mu;  // [n_batch, horizon+1, n_x] dynamics multipliers
    // Equality multipliers, only with the stage equalities; nullptr otherwise.
    T* nu = nullptr;  // [n_batch, horizon, n_h]
    T* ineq_mult;     // [n_batch, horizon+1, n_c] signed multiplier (> 0 pushes
                      // on ub, < 0 on lb)
    int8_t* active;   // [n_batch, horizon+1, n_c] +1 upper-active, -1
                      // lower-active, 0 inactive
    int32_t* iters;   // [n_batch] iterations performed
    int32_t* status;  // [n_batch] QpStatus
    T* r_prim;        // [n_batch] last primal residual (inf-norm)
    T* r_dual;        // [n_batch] last dual residual (inf-norm)

    // View of batch item i; the dimensions are taken from `prob`.
    BSQP_HD QpSolution<T, false> AtBatchIdx(const QpProblem<T>& prob,
                                               size_t i) const {
        static_assert(is_batched, "AtBatchIdx on a single-item solution");
        const size_t H = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
                     n_h = prob.n_h, n_c = prob.n_c;
        QpSolution<T, false> s{};
        s.dx = dx + i * (H + 1) * n_x;
        s.du = du + i * H * n_u;
        s.mu = mu + i * (H + 1) * n_x;
        s.nu = nu + i * H * n_h;
        s.ineq_mult = ineq_mult + i * (H + 1) * n_c;
        s.active = active + i * (H + 1) * n_c;
        s.iters = iters + i;
        s.status = status + i;
        s.r_prim = r_prim + i;
        s.r_dual = r_dual + i;
        return s;
    }
};

template <class T>
using QpProblemSingle = QpProblem<T, false>;
template <class T>
using QpSolutionSingle = QpSolution<T, false>;

}  // namespace bsqp

#endif  // BSQP_QP_H_
