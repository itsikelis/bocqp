#ifndef BOCQP_ADMM_H_
#define BOCQP_ADMM_H_
#include <cstddef>
#include <cstdint>

#include "bocqp/riccati.h"
#include "bocqp/scaling.h"

namespace bocqp {

// Batched ADMM for the inequality-constrained LQR.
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

template <class T>
struct AdmmParameters {
    // Riccati Solver Parameters //
    // Extra proximal weight on u, added to R' by the Riccati recursion. Like
    // sigma, it changes the iterates, not the solution.
    T riccati_gamma = T(0);
    // Rank tolerance of the equality constraints (see Riccati::rank_tol)
    T riccati_rank_tol = T(0);

    // Tolerances
    // An item is solved when every residual is at most abs_tol + rel_tol x its
    // scale: the largest term of the stationarity rows for r_dual, the largest
    // of |x|, |u| for r_prim_eq and of |M x + N u|, |z| for r_prim_ineq.
    T abs_tol = T(1e-4);
    T rel_tol = T(1e-4);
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

    // Iterations of the Ruiz equilibration of the problem (see QpScaling), >=
    // 0; 0 turns it off. For problems whose states, controls or inequality rows
    // have very different sizes; 10 is a good value. sigma, riccati_gamma and
    // the rho parameters then apply to the scaled problem, the tolerances still
    // to the original one.
    int ruiz_iters = 0;
};

// QP problem plus the ADMM state, in/out (warm start). x, u are read on entry
// as the proximal / warm-start point. Build it with MakeAdmmCpu / MakeAdmmCuda,
// which check the dimensions and size every array, and don't change the
// dimensions afterwards: Admm does not re-check them.
template <class T, bool is_batched = true>
struct AdmmProblem {
    size_t n_batch;
    size_t horizon;
    size_t n_x;
    size_t n_u;
    size_t n_h = 0;    // at most n_x + n_u, see Riccati
    size_t n_h_K = 0;  // terminal equalities, at most n_x
    size_t n_c;        // rows per stage (may be 0)

    // Problem Matrices //
    // LQR with optional stage equalities (same fields as Riccati) and the stage
    // inequalities lb_k <= M_k x_k + N_k u_k + n_k <= ub_k. The terminal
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
    // Optional stage equalities C x + D u + d = 0, only read when n_h > 0;
    // n_h = 0 and nullptrs when absent.
    T* C = nullptr;  // [n_batch, horizon, n_h, n_x]
    T* D = nullptr;  // [n_batch, horizon, n_h, n_u]
    T* d = nullptr;  // [n_batch, horizon, n_h]
    // Optional terminal equalities C_K x + d_K = 0, only read when n_h_K > 0;
    // n_h_K = 0 and nullptrs when absent.
    T* C_K = nullptr;  // [n_batch, n_h_K, n_x]
    T* d_K = nullptr;  // [n_batch, n_h_K]
    // Stage inequalities
    T* M;   // [n_batch, horizon+1, n_c, n_x]
    T* N;   // [n_batch, horizon, n_c, n_u]
    T* n;   // [n_batch, horizon+1, n_c]
    T* lb;  // [n_batch, horizon+1, n_c]
    T* ub;  // [n_batch, horizon+1, n_c]

    // Solution //
    // Primal-dual result of the QP. x, u, mu, nu, nu_K, ksi are also read on
    // entry (warm start).
    T* x;   // [n_batch, horizon+1, n_x]
    T* u;   // [n_batch, horizon, n_u]
    T* mu;  // [n_batch, horizon+1, n_x] dynamics multipliers
    // Equality multipliers, only with the equalities; nullptr otherwise.
    T* nu = nullptr;    // [n_batch, horizon, n_h]
    T* nu_K = nullptr;  // [n_batch, n_h_K]
    T* ksi;  // [n_batch, horizon+1, n_c] signed multiplier (> 0 pushes
             // on ub, < 0 on lb)
    T* z;  // [n_batch, horizon+1, n_c] slack, in the shifted space lb - n <= z
           // <= ub - n

    // Rho
    T* rho;      // [n_batch, horizon+1, n_c] per-row penalty (output)
    T* rho_bar;  // [n_batch] scalar penalty, of the scaled problem with
                 // ruiz_iters > 0; <= 0 on entry means "use
                 // params.rho_init"

    // Residuals at the last check (inf-norms)
    T* r_dual;       // [n_batch] stationarity
    T* r_prim_eq;    // [n_batch] dynamics and equalities
    T* r_prim_ineq;  // [n_batch] inequalities, |M x + N u - z|

    // Logging
    int8_t* active;   // [n_batch, horizon+1, n_c] +1 upper-active, -1
                      // lower-active, 0 inactive
    int32_t* iters;   // [n_batch] iterations performed
    int32_t* status;  // [n_batch] AdmmStatus

    // Pre-allocated buffers
    T* Qc;  // [n_batch, horizon+1, n_x, n_x]
    T* qc;  // [n_batch, horizon+1, n_x]
    T* Rc;  // [n_batch, horizon, n_u, n_u]
    T* rc;  // [n_batch, horizon, n_u]
    T* Sc;  // [n_batch, horizon, n_u, n_x]

    // Inner LQR (see Riccati). The factors are kept between iterations: the
    // factorization is only recomputed when rho changes.
    RiccatiFactors<T> factors;

    // Scaling of the last solve. The buffers above and below belong to the
    // scaled problem.
    QpScaling<T> scaling;

    T* x_prev;     // [n_batch, horizon+1, n_x]
    T* u_prev;     // [n_batch, horizon, n_u]
    T* mu_prev;    // [n_batch, horizon+1, n_x]
    T* nu_prev;    // [n_batch, horizon, n_h]
    T* nu_K_prev;  // [n_batch, n_h_K]
    T* z_prev;     // [n_batch, horizon+1, n_c]
    T* tmp;        // [n_batch, horizon+1, n_c] scratch, one value per
                   // constraint row. Carries nothing between steps: each step
                   // writes it before reading it (ksi - rho z for the linear
                   // augmented terms, M x + N u for the z update and the
                   // residuals).
    // Stationarity terms of one stage, rewritten at every stage of every
    // convergence check: H x = stat_hess, A^T y = stat_mult, for the state rows
    // (n_x) and the control rows (n_u) of the KKT gradient H x + q + A^T y.
    T* stat_hess_x;  // [n_batch, n_x]
    T* stat_mult_x;  // [n_batch, n_x]
    T* stat_hess_u;  // [n_batch, n_u]
    T* stat_mult_u;  // [n_batch, n_u]

    // View of batch item i.
    BOCQP_HD AdmmProblem<T, false> Item(size_t i) const {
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
        s.n_h_K = n_h_K;
        s.C = OffsetPtr(C, i * H * n_h * n_x);
        s.D = OffsetPtr(D, i * H * n_h * n_u);
        s.d = OffsetPtr(d, i * H * n_h);
        s.C_K = OffsetPtr(C_K, i * n_h_K * n_x);
        s.d_K = OffsetPtr(d_K, i * n_h_K);
        s.M = M + i * (H + 1) * n_c * n_x;
        s.N = N + i * H * n_c * n_u;
        s.n = n + i * (H + 1) * n_c;
        s.lb = lb + i * (H + 1) * n_c;
        s.ub = ub + i * (H + 1) * n_c;

        // Solution
        s.x = x + i * (H + 1) * n_x;
        s.u = u + i * H * n_u;
        s.mu = mu + i * (H + 1) * n_x;
        s.nu = OffsetPtr(nu, i * H * n_h);
        s.nu_K = OffsetPtr(nu_K, i * n_h_K);
        s.ksi = ksi + i * (H + 1) * n_c;
        s.z = z + i * (H + 1) * n_c;

        // Rho
        s.rho = rho + i * (H + 1) * n_c;
        s.rho_bar = rho_bar + i;

        // Residuals
        s.r_dual = r_dual + i;
        s.r_prim_eq = r_prim_eq + i;
        s.r_prim_ineq = r_prim_ineq + i;

        // Logs
        s.active = active + i * (H + 1) * n_c;
        s.iters = iters + i;
        s.status = status + i;

        // Pre-allocated buffers batch view
        s.Qc = Qc + i * (H + 1) * n_x * n_x;
        s.qc = qc + i * (H + 1) * n_x;
        s.Rc = Rc + i * H * n_u * n_u;
        s.rc = rc + i * H * n_u;
        s.Sc = Sc + i * H * n_u * n_x;

        s.factors = factors.Item(i, H, n_x, n_u, n_h);
        s.scaling = scaling.Item(i, H, n_x, n_u, n_c, n_h, n_h_K);

        s.x_prev = x_prev + i * (H + 1) * n_x;
        s.u_prev = u_prev + i * H * n_u;
        s.mu_prev = mu_prev + i * (H + 1) * n_x;
        s.nu_prev = nu_prev + i * H * n_h;
        s.nu_K_prev = OffsetPtr(nu_K_prev, i * n_h_K);
        s.z_prev = z_prev + i * (H + 1) * n_c;
        s.tmp = tmp + i * (H + 1) * n_c;
        s.stat_hess_x = stat_hess_x + i * n_x;
        s.stat_mult_x = stat_mult_x + i * n_x;
        s.stat_hess_u = stat_hess_u + i * n_u;
        s.stat_mult_u = stat_mult_u + i * n_u;

        return s;
    }
};

template <class T>
using AdmmProblemBatched = AdmmProblem<T, true>;
template <class T>
using AdmmProblemItem = AdmmProblem<T, false>;

// Calls f(field, n) for every array of a batched AdmmProblem, n being its
// number of elements (0 for the equality fields when n_h == 0 and for the
// inequality rows when n_c == 0). The factories use it to allocate and free all
// fields alike.
template <class T, class F>
void ForEachAdmmArray(AdmmProblemBatched<T>& p, F&& f) {
    const size_t N = p.n_batch, H = p.horizon, nx = p.n_x, nu = p.n_u,
                 nh = p.n_h, nh_K = p.n_h_K, nc = p.n_c;
    // Problem
    f(p.A, N * H * nx * nx);
    f(p.B, N * H * nx * nu);
    f(p.b, N * H * nx);
    f(p.Q, N * (H + 1) * nx * nx);
    f(p.q, N * (H + 1) * nx);
    f(p.R, N * H * nu * nu);
    f(p.r, N * H * nu);
    f(p.S, N * H * nu * nx);
    f(p.C, N * H * nh * nx);
    f(p.D, N * H * nh * nu);
    f(p.d, N * H * nh);
    f(p.C_K, N * nh_K * nx);
    f(p.d_K, N * nh_K);
    f(p.M, N * (H + 1) * nc * nx);
    f(p.N, N * H * nc * nu);
    f(p.n, N * (H + 1) * nc);
    f(p.lb, N * (H + 1) * nc);
    f(p.ub, N * (H + 1) * nc);
    // Solution, rho, residuals, logs
    f(p.x, N * (H + 1) * nx);
    f(p.u, N * H * nu);
    f(p.mu, N * (H + 1) * nx);
    f(p.nu, N * H * nh);
    f(p.nu_K, N * nh_K);
    f(p.ksi, N * (H + 1) * nc);
    f(p.z, N * (H + 1) * nc);
    f(p.rho, N * (H + 1) * nc);
    f(p.rho_bar, N);
    f(p.r_dual, N);
    f(p.r_prim_eq, N);
    f(p.r_prim_ineq, N);
    f(p.active, N * (H + 1) * nc);
    f(p.iters, N);
    f(p.status, N);
    // Augmented cost
    f(p.Qc, N * (H + 1) * nx * nx);
    f(p.qc, N * (H + 1) * nx);
    f(p.Rc, N * H * nu * nu);
    f(p.rc, N * H * nu);
    f(p.Sc, N * H * nu * nx);
    // Inner LQR
    ForEachFactorsArray(p.factors, N, H, nx, nu, nh, nh > 0 || nh_K > 0, f);
    ForEachScalingArray(p.scaling, N, H, nx, nu, nc, nh, nh_K, f);
    // Previous iterates and scratch
    f(p.x_prev, N * (H + 1) * nx);
    f(p.u_prev, N * H * nu);
    f(p.mu_prev, N * (H + 1) * nx);
    f(p.nu_prev, N * H * nh);
    f(p.nu_K_prev, N * nh_K);
    f(p.z_prev, N * (H + 1) * nc);
    f(p.tmp, N * (H + 1) * nc);
    f(p.stat_hess_x, N * nx);
    f(p.stat_mult_x, N * nx);
    f(p.stat_hess_u, N * nu);
    f(p.stat_mult_u, N * nu);
}

// Generate a Riccati object with the augmented ADMM buffers
template <class T, bool is_batched>
BOCQP_HD Riccati<T, is_batched> MakeRiccati(
    const AdmmParameters<T>& params, const AdmmProblem<T, is_batched>& prob) {
    Riccati<T, is_batched> r{};
    r.n_batch = prob.n_batch;
    r.horizon = prob.horizon;
    r.n_x = prob.n_x;
    r.n_u = prob.n_u;
    r.n_h = prob.n_h;
    r.n_h_K = prob.n_h_K;
    r.gamma = params.riccati_gamma;
    r.rank_tol = params.riccati_rank_tol;

    r.A = prob.A;
    r.B = prob.B;
    r.b = prob.b;
    r.Q = prob.Qc;
    r.q = prob.qc;
    r.R = prob.Rc;
    r.r = prob.rc;
    r.S = prob.Sc;
    r.C = prob.C;
    r.D = prob.D;
    r.C_K = prob.C_K;
    r.d = prob.d;
    r.d_K = prob.d_K;

    r.x = prob.x;
    r.u = prob.u;
    r.mu = prob.mu;
    r.nu = prob.nu;
    r.nu_K = prob.nu_K;
    r.factors = prob.factors;

    return r;
}

// Host pointers.
template <class T>
void Admm(const AdmmParameters<T>&, const AdmmProblemBatched<T>&);

// Allocates (zero-initialized) every array of an AdmmProblem in host memory;
// the user then fills the problem fields. The zeros are a cold start. n_h > 0
// adds the stage equality fields, n_h_K > 0 the terminal ones. Throws
// std::invalid_argument if n_h > n_x + n_u or n_h_K > n_x. Release with
// FreeAdmmCpu, once.
template <class T>
AdmmProblemBatched<T> MakeAdmmCpu(size_t n_batch, size_t horizon, size_t n_x,
                                  size_t n_u, size_t n_c, size_t n_h = 0,
                                  size_t n_h_K = 0);
// Frees the arrays of an object from MakeAdmmCpu and sets them to nullptr.
template <class T>
void FreeAdmmCpu(AdmmProblemBatched<T>& p);

#ifdef BOCQP_HAVE_CUDA
// Device pointers, asynchronous on `stream` (nullptr = default stream); no
// default argument, as for Riccati.
template <class T>
void Admm(const AdmmParameters<T>&, const AdmmProblemBatched<T>&,
          cudaStream_t stream);

// As MakeAdmmCpu / FreeAdmmCpu, in device memory: the problem fields are filled
// with cudaMemcpy.
template <class T>
AdmmProblemBatched<T> MakeAdmmCuda(size_t n_batch, size_t horizon, size_t n_x,
                                   size_t n_u, size_t n_c, size_t n_h = 0,
                                   size_t n_h_K = 0);
template <class T>
void FreeAdmmCuda(AdmmProblemBatched<T>& p);
#endif

}  // namespace bocqp

#endif  // BOCQP_ADMM_H_
