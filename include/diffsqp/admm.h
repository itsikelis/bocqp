#ifndef DIFFSQP_ADMM_H_
#define DIFFSQP_ADMM_H_
#include "diffsqp/riccati.h"
#include "diffsqp/qp.h"

namespace diffsqp {

// Batched ADMM for the inequality-constrained LQR (solver_math.tex, Sec. 2).
// Each iteration solves the LQR with the augmented matrices (Q_c, q_c, R_c,
// r_c, S_c) using the Riccati recursion; the *Eq* variants use the
// equality-constrained recursion for C, D, d (same requirements as
// RiccatiEq*).

enum class RhoStrategy : int { kFixed = 0, kResidualBalancing = 1, kOsqp = 2 };

// Full: complete Riccati recursion every iteration. Cached: factorize only when
// rho changes, otherwise only recompute the linear terms (p, ku) with the
// stored stage factors.
enum class LqrMode : int { kFull = 0, kCached = 1 };

template <class T>
struct AdmmSettings {
    T rho0;  // initial rho_bar when not warm-started (rho_bar <= 0 on entry)
    T rho_min, rho_max;  // bounds on rho_bar; rho_min is also the weight of
                         // rows with no finite bound
    T sigma;             // proximal weight
    T alpha;             // relaxation parameter
    T eps_abs, eps_rel;  // stopping tolerances
    int max_iter;
    int check_every;       // residual / convergence check period
    int rho_update_every;  // rho adaptation period (ignored for Fixed)
    RhoStrategy rho_strategy;
    T rb_mu, rb_tau;   // residual balancing: rescale by tau when one residual
                       // exceeds mu x the other
    T osqp_thr;        // OSQP: only apply a rho change outside [1/thr, thr]
    bool row_scaling;  // rows with lb == ub get rho_bar * rho_eq_scale, rows
                       // without finite bounds rho_min
    T rho_eq_scale;
    LqrMode lqr_mode;
    T active_tol;  // |ineq_mult| above which a row at its bound is reported
                   // active
};

// ADMM-specific state, in/out (warm start). The multiplier xi is
// QpSolution::ineq_mult.
template <class T>
struct AdmmState {
    T* z;  // [n_batch, horizon, n_c] slack, in the shifted space lb - n <= z <=
           // ub - n
    T* rho;      // [n_batch, horizon, n_c] per-row penalty (output)
    T* rho_bar;  // [n_batch] scalar penalty; <= 0 on entry means "use
                 // settings.rho0"
};

// dx, du of the solution are read on entry as the proximal / warm-start point.
template <class T>
void AdmmCpu(const LqrParameters<T>&, const LqrProblem<T>&,
             const InequalityConstraints<T>&, const AdmmSettings<T>&,
             const LqrSolution<T>&, const QpSolution<T>&, const AdmmState<T>&);
template <class T>
void AdmmEqCpu(const LqrParameters<T>&, const LqrProblem<T>&,
               const InequalityConstraints<T>&, const AdmmSettings<T>&,
               const LqrSolution<T>&, const QpSolution<T>&,
               const AdmmState<T>&);

#ifdef DIFFSQP_HAVE_CUDA
// Device pointers; `stream` is a cudaStream_t (0 = default stream).
template <class T>
void AdmmCuda(const LqrParameters<T>&, const LqrProblem<T>&,
              const InequalityConstraints<T>&, const AdmmSettings<T>&,
              const LqrSolution<T>&, const QpSolution<T>&, const AdmmState<T>&,
              void* stream);
template <class T>
void AdmmEqCuda(const LqrParameters<T>&, const LqrProblem<T>&,
                const InequalityConstraints<T>&, const AdmmSettings<T>&,
                const LqrSolution<T>&, const QpSolution<T>&,
                const AdmmState<T>&, void* stream);
#endif

}  // namespace diffsqp

#endif  // DIFFSQP_ADMM_H_
