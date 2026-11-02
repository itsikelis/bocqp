#ifndef BSQP_ADMM_H_
#define BSQP_ADMM_H_
#include "bsqp/riccati.h"

namespace bsqp {

// Batched ADMM for the inequality-constrained LQR (solver_math.tex, Sec. 2).
// Each iteration solves the LQR with the augmented matrices (Q_c, q_c, R_c,
// r_c, S_c) using the Riccati recursion; with n_h > 0 it is the
// equality-constrained recursion for C, D, d (same requirements as Riccati,
// except that the solution only needs nu).

enum class AdmmStatus : int32_t {
    kRunning = 0,
    kSolved = 1,
    kMaxIter = 2,
    kFailed = 3
};

enum class RhoStrategy : int { kFixed = 0, kResidualBalancing = 1, kOsqp = 2 };

// How the inner LQR is solved at each iteration. Full: complete Riccati
// recursion. Cached: factorize only when the augmented quadratic cost changes
// (for ADMM, when rho changes), otherwise only recompute the linear terms
// (p, ku) with the stored stage factors.
enum class LqrMode : int { kFull = 0, kCached = 1 };

template <class T>
struct AdmmParameters {
    // Riccati Solver Parameters //
    // Tikhonov regularization on R'
    T riccati_gamma = T(0);
    // dual regularization of the extended KKT system (in the equality
    // constrained version)
    T riccati_eps = T(0);
    LqrMode lqr_mode = LqrMode::kCached;

    // Tolerances
    T abs_tol = T(1e-4);     // Absoulute stopping tolerance
    T rel_tol = T(1e-4);     // Relative stopping tolerance
    int max_iter = 4000;     // Max. QP solver iterations
    T active_tol = T(1e-8);  // |ksi| above which a row at its bound is
                             // reported active

    int check_convergence_every = 1;  // residual / convergence check period

    // ADMM Update
    T sigma = T(1e-6);  // proximal weight
    T alpha = T(1.6);   // relaxation parameter, in (0, 2)

    // Rho
    // Initial rho_bar when not warm-started (rho_bar <= 0 on entry).
    T rho_init = T(0.1);
    // Bounds on rho_bar; rho_min is also the weight of rows with no finite
    // bound.
    T rho_min = T(1e-6);
    T rho_max = T(1e6);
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

// QP problem plus the ADMM state, in/out (warm start). dx, du are read on entry
// as the proximal / warm-start point.
template <class T, bool is_batched = true>
struct AdmmProblem {
    size_t n_batch;
    size_t horizon;
    size_t n_x;
    size_t n_u;
    size_t n_h = 0;  // 0, or 1 <= n_h <= n_u
    size_t n_c;      // rows per stage (may be 0)

    // Problem Matrices //
    // LQR with optional stage equalities (same fields as Riccati) and the stage
    // inequalities lb_k <= M_k dx_k + N_k du_k + n_k <= ub_k. The terminal
    // stage (k = horizon) has no control, so only M is used there. Infinite
    // bounds are allowed.
    //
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
    T* C = nullptr;  // [n_batch, horizon, n_h, n_x]
    T* D = nullptr;  // [n_batch, horizon, n_h, n_u]
    T* d = nullptr;  // [n_batch, horizon, n_h]
    // Stage inequalities
    T* M;   // [n_batch, horizon+1, n_c, n_x]
    T* N;   // [n_batch, horizon, n_c, n_u]
    T* n;   // [n_batch, horizon+1, n_c]
    T* lb;  // [n_batch, horizon+1, n_c]
    T* ub;  // [n_batch, horizon+1, n_c]

    // Solution //
    // Primal-dual result of the QP. dx, du, mu, nu, ksi are also read on
    // entry (warm start).
    T* dx;  // [n_batch, horizon+1, n_x]
    T* du;  // [n_batch, horizon, n_u]
    T* mu;  // [n_batch, horizon+1, n_x] dynamics multipliers
    // Equality multipliers, only with the stage equalities; nullptr otherwise.
    T* nu = nullptr;  // [n_batch, horizon, n_h]
    T* ksi;           // [n_batch, horizon+1, n_c] signed multiplier (> 0 pushes
                      // on ub, < 0 on lb)
    T* z;  // [n_batch, horizon+1, n_c] slack, in the shifted space lb - n <= z
           // <= ub - n

    // Rho
    T* rho;      // [n_batch, horizon+1, n_c] per-row penalty (output)
    T* rho_bar;  // [n_batch] scalar penalty; <= 0 on entry means "use

    // Residuals
    T* r_prim;  // [n_batch] last primal residual (inf-norm)
    T* r_dual;  // [n_batch] last dual residual (inf-norm)

    // Logging
    int8_t* active;   // [n_batch, horizon+1, n_c] +1 upper-active, -1
                      // lower-active, 0 inactive
    int32_t* iters;   // [n_batch] iterations performed
    int32_t* status;  // [n_batch] QpStatus

    // Riccati buffers
    Riccati<T, is_batched> riccati;

    // Pre-allocated buffers
    T* dx_prev;   // [n_batch, horizon+1, n_x]
    T* du_prev;   // [n_batch, horizon, n_u]
    T* mu_prev;   // [n_batch, horizon+1, n_x]
    T* nu_prev;   // [n_batch, horizon, n_h]
    T* ksi_prev;  // [n_batch, horizon+1, n_c]
    T* tmp;       // [n_batch, horizon+1, n_c]

    // View of batch item i; the dimensions are taken from `prob`.
    BSQP_HD AdmmProblem<T, false> Item(size_t i) const {
        const size_t H = horizon;

        AdmmProblem<T, false> s{};
        s.n_batch = 1;
        s.horizon = horizon;
        s.n_x = n_x;
        s.n_u = n_u;
        s.n_c = n_c;

        s.A = A + i * H * n_x * n_x;
        s.B = B + i * H * n_x * n_u;
        s.b = b + i * H * n_x;
        s.Q = Q + i * (H + 1) * n_x * n_x;
        s.q = q + i * (H + 1) * n_x;
        s.R = R + i * H * n_u * n_u;
        s.r = r + i * H * n_u;
        s.S = S + i * H * n_u * n_x;
        s.n_h = n_h;
        s.C = C + i * H * nh * n_x;
        s.D = D + i * H * nh * n_u;
        s.d = d + i * H * nh;
        s.M = M + i * (H + 1) * nc * n_x;
        s.N = N + i * H * nc * n_u;
        s.n = n + i * (H + 1) * nc;
        s.lb = lb + i * (H + 1) * nc;
        s.ub = ub + i * (H + 1) * nc;

        // Solution
        s.dx = dx + i * (H + 1) * n_x;
        s.du = du + i * H * n_u;
        s.mu = mu + i * (H + 1) * n_x;
        s.nu = nu + i * H * n_h;
        s.ksi = ksi + i * (H + 1) * n_c;
        s.z = z + i * (H + 1) * n_c;

        // Rho
        s.rho = rho + i * (H + 1) * n_c;
        s.rho_bar = rho_bar + i;

        // Residuals
        s.r_prim = r_prim + i;
        s.r_dual = r_dual + i;

        // Logs
        s.active = active + i * (H + 1) * n_c;
        s.iters = iters + i;
        s.status = status + i;

        // Riccati buffers
        s.riccati = riccati.Item(i);

        // Pre-allocated buffers batch view
        s.dx_prev = dx_prev + i * (H + 1) * n_x;
        s.du_prev = du_prev + i * H * n_u;
        s.mu_prev = mu_prev + i * (H + 1) * n_x;
        s.nu_prev = nu_prev + i * H * n_h;
        s.ksi_prev = ksi_prev + i * (H + 1) * n_c;

        return s;
    }
};

template <class T>
using AdmmProblemBatched = AdmmSolution<T, true>;
template <class T>
using AdmmProblemItem = AdmmSolution<T, false>;

// Host pointers.
template <class T>
void Admm(const AdmmParameters<T>&, const AdmmProblemBatched<T>&);

#ifdef BSQP_HAVE_CUDA
// Device pointers, asynchronous on `stream` (nullptr = default stream); no
// default argument, as for Riccati.
template <class T>
void Admm(const AdmmParameters<T>&, const AdmmProblemBatched<T>&,
          cudaStream_t stream);
#endif

}  // namespace bsqp

#endif  // BSQP_ADMM_H_
