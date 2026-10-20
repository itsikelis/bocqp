#ifndef DIFFSQP_ADMM_H_
#define DIFFSQP_ADMM_H_
#include "diffsqp/qp.h"
#include "diffsqp/riccati.h"

namespace diffsqp {

// Batched ADMM for the inequality-constrained LQR (solver_math.tex, Sec. 2).
// Each iteration solves the LQR with the augmented matrices (Q_c, q_c, R_c,
// r_c, S_c) using the Riccati recursion; the *Eq* variants use the
// equality-constrained recursion for C, D, d (same requirements as
// RiccatiEq*).

enum class RhoStrategy : int { kFixed = 0, kResidualBalancing = 1, kOsqp = 2 };

template <class T>
struct AdmmParameters : QpParameters<T> {
    // Initial rho_bar when not warm-started (rho_bar <= 0 on entry).
    T rho0 = T(0.1);
    // Bounds on rho_bar; rho_min is also the weight of rows with no finite
    // bound.
    T rho_min = T(1e-6), rho_max = T(1e6);
    T sigma = T(1e-6);          // proximal weight
    T alpha = T(1.6);           // relaxation parameter, in (0, 2)
    int check_every = 10;       // residual / convergence check period
    int rho_update_every = 25;  // rho adaptation period (ignored for Fixed)
    RhoStrategy rho_strategy = RhoStrategy::kOsqp;
    // Residual balancing: rescale by tau when one residual exceeds mu x the
    // other.
    T rb_mu = T(10), rb_tau = T(2);
    T osqp_thr = T(5);  // OSQP: only apply a rho change outside [1/thr, thr]
    // Rows with lb == ub get rho_bar * rho_eq_scale, rows without finite
    // bounds rho_min.
    bool row_scaling = true;
    T rho_eq_scale = T(1e3);
};

// ADMM has no problem data of its own; a single item is a QpProblemSingle.
template <class T>
struct AdmmProblem : QpProblem<T> {};

// QP solution plus the ADMM state, in/out (warm start). The multiplier xi is
// QpSolution::ineq_mult; dx, du are read on entry as the proximal / warm-start
// point.
template <class T, bool is_batched = true>
struct AdmmSolution : QpSolution<T, is_batched> {
    T* z;  // [n_batch, horizon+1, n_c] slack, in the shifted space lb - n <= z
           // <= ub - n
    T* rho;      // [n_batch, horizon+1, n_c] per-row penalty (output)
    T* rho_bar;  // [n_batch] scalar penalty; <= 0 on entry means "use
                 // params.rho0"

    // View of batch item i; the dimensions are taken from `prob`.
    DIFFSQP_HD AdmmSolution<T, false> AtBatchIdx(const QpProblem<T>& prob,
                                                 size_t i) const {
        static_assert(is_batched, "AtBatchIdx on a single-item solution");
        const size_t n_rows = (prob.horizon + 1) * prob.n_c;
        AdmmSolution<T, false> s{};
        static_cast<QpSolution<T, false>&>(s) =
            QpSolution<T, is_batched>::AtBatchIdx(prob, i);
        s.z = z + i * n_rows;
        s.rho = rho + i * n_rows;
        s.rho_bar = rho_bar + i;
        return s;
    }
};

template <class T>
using AdmmSolutionSingle = AdmmSolution<T, false>;

// Host pointers.
template <class T>
void AdmmCpu(const AdmmParameters<T>&, const AdmmProblem<T>&,
             const AdmmSolution<T>&);
template <class T>
void AdmmEqCpu(const AdmmParameters<T>&, const AdmmProblem<T>&,
               const AdmmSolution<T>&);

#ifdef DIFFSQP_HAVE_CUDA
// Device pointers; `stream` is a cudaStream_t (0 = default stream).
template <class T>
void AdmmCuda(const AdmmParameters<T>&, const AdmmProblem<T>&,
              const AdmmSolution<T>&, void* stream);
template <class T>
void AdmmEqCuda(const AdmmParameters<T>&, const AdmmProblem<T>&,
                const AdmmSolution<T>&, void* stream);
#endif

}  // namespace diffsqp

#endif  // DIFFSQP_ADMM_H_
