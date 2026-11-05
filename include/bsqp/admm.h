#ifndef BSQP_ADMM_H_
#define BSQP_ADMM_H_
#include <cstddef>
#include <cstdint>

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
// as the proximal / warm-start point. Build it with MakeAdmmCpu / MakeAdmmCuda,
// which check the dimensions and size every array, and don't change the
// dimensions afterwards: Admm does not re-check them.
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
                 // params.rho_init"

    // Residuals
    T* r_prim;  // [n_batch] last primal residual (inf-norm)
    T* r_dual;  // [n_batch] last dual residual (inf-norm)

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

    // Inner LQR outputs and state (see Riccati). P, Ku and fac are kept between
    // iterations for LqrMode::kCached.
    T* Ku;             // [n_batch, horizon, n_u, n_x]
    T* ku;             // [n_batch, horizon, n_u]
    T* P;              // [n_batch, horizon+1, n_x, n_x]
    T* p;              // [n_batch, horizon+1, n_x]
    T* Knu = nullptr;  // [n_batch, horizon, n_h, n_x]
    T* knu = nullptr;  // [n_batch, horizon, n_h]
    T* PA;             // [n_batch, n_x, n_x]
    T* PB;             // [n_batch, n_x, n_u]
    T* lin;            // [n_batch, n_x]
    T* W;              // [n_batch, n_u+n_h, n_x+1]
    T* Ws;             // [n_batch, n_u+n_h, n_x+1]
    T* fac;            // [n_batch, horizon, n_u+n_h, n_u+n_h]
    int* piv;          // [n_batch, horizon, n_u+n_h]

    T* dx_prev;  // [n_batch, horizon+1, n_x]
    T* du_prev;  // [n_batch, horizon, n_u]
    T* mu_prev;  // [n_batch, horizon+1, n_x]
    T* nu_prev;  // [n_batch, horizon, n_h]
    T* z_prev;   // [n_batch, horizon+1, n_c]
    T* tmp;      // [n_batch, horizon+1, n_c] scratch, one value per
                 // constraint row. Carries nothing between steps: each step
                 // writes it before reading it (ksi - rho z for the linear
                 // augmented terms, M dx + N du for the z update and the
                 // residuals).
    // Stationarity terms of one stage, rewritten at every stage of every
    // convergence check: H x = stat_hess, A^T y = stat_mult, for the state rows
    // (n_x) and the control rows (n_u) of the KKT gradient H x + q + A^T y.
    T* stat_hess_x;  // [n_batch, n_x]
    T* stat_mult_x;  // [n_batch, n_x]
    T* stat_hess_u;  // [n_batch, n_u]
    T* stat_mult_u;  // [n_batch, n_u]

    // View of batch item i.
    BSQP_HD AdmmProblem<T, false> Item(size_t i) const {
        const size_t H = horizon;
        const size_t n_ext = n_u + n_h;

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
        s.C = C + i * H * n_h * n_x;
        s.D = D + i * H * n_h * n_u;
        s.d = d + i * H * n_h;
        s.M = M + i * (H + 1) * n_c * n_x;
        s.N = N + i * H * n_c * n_u;
        s.n = n + i * (H + 1) * n_c;
        s.lb = lb + i * (H + 1) * n_c;
        s.ub = ub + i * (H + 1) * n_c;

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

        // Pre-allocated buffers batch view
        s.Qc = Qc + i * (H + 1) * n_x * n_x;
        s.qc = qc + i * (H + 1) * n_x;
        s.Rc = Rc + i * H * n_u * n_u;
        s.rc = rc + i * H * n_u;
        s.Sc = Sc + i * H * n_u * n_x;

        s.Ku = Ku + i * H * n_u * n_x;
        s.ku = ku + i * H * n_u;
        s.P = P + i * (H + 1) * n_x * n_x;
        s.p = p + i * (H + 1) * n_x;
        s.Knu = Knu + i * H * n_h * n_x;
        s.knu = knu + i * H * n_h;
        s.PA = PA + i * n_x * n_x;
        s.PB = PB + i * n_x * n_u;
        s.lin = lin + i * n_x;
        s.W = W + i * n_ext * (n_x + 1);
        s.Ws = Ws + i * n_ext * (n_x + 1);
        s.fac = fac + i * H * n_ext * n_ext;
        s.piv = piv + i * H * n_ext;

        s.dx_prev = dx_prev + i * (H + 1) * n_x;
        s.du_prev = du_prev + i * H * n_u;
        s.mu_prev = mu_prev + i * (H + 1) * n_x;
        s.nu_prev = nu_prev + i * H * n_h;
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
                 nh = p.n_h, nc = p.n_c, ne = p.n_u + p.n_h;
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
    f(p.M, N * (H + 1) * nc * nx);
    f(p.N, N * H * nc * nu);
    f(p.n, N * (H + 1) * nc);
    f(p.lb, N * (H + 1) * nc);
    f(p.ub, N * (H + 1) * nc);
    // Solution, rho, residuals, logs
    f(p.dx, N * (H + 1) * nx);
    f(p.du, N * H * nu);
    f(p.mu, N * (H + 1) * nx);
    f(p.nu, N * H * nh);
    f(p.ksi, N * (H + 1) * nc);
    f(p.z, N * (H + 1) * nc);
    f(p.rho, N * (H + 1) * nc);
    f(p.rho_bar, N);
    f(p.r_prim, N);
    f(p.r_dual, N);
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
    f(p.Ku, N * H * nu * nx);
    f(p.ku, N * H * nu);
    f(p.P, N * (H + 1) * nx * nx);
    f(p.p, N * (H + 1) * nx);
    f(p.Knu, N * H * nh * nx);
    f(p.knu, N * H * nh);
    f(p.PA, N * nx * nx);
    f(p.PB, N * nx * nu);
    f(p.lin, N * nx);
    f(p.W, N * ne * (nx + 1));
    f(p.Ws, N * ne * (nx + 1));
    f(p.fac, N * H * ne * ne);
    f(p.piv, N * H * ne);
    // Previous iterates and scratch
    f(p.dx_prev, N * (H + 1) * nx);
    f(p.du_prev, N * H * nu);
    f(p.mu_prev, N * (H + 1) * nx);
    f(p.nu_prev, N * H * nh);
    f(p.z_prev, N * (H + 1) * nc);
    f(p.tmp, N * (H + 1) * nc);
    f(p.stat_hess_x, N * nx);
    f(p.stat_mult_x, N * nx);
    f(p.stat_hess_u, N * nu);
    f(p.stat_mult_u, N * nu);
}

// Convergence measures of one ADMM iterate (all inf-norms, NaN -> inf):
//   r_prim = |M dx + N du - z|,  norm_p = max(|M dx + N du|, |z|),
//   r_dual = |H x + q + A^T y| (Stationarity::res),
//   norm_d = max(|H x|, |q|, |A^T y|) (Stationarity::norm).
template <class T>
struct Residuals {
    T r_prim, r_dual, norm_p, norm_d;
};

// Stationarity of the original QP at an ADMM iterate.
template <class T>
struct Stationarity {
    T res;   // || H x + q + A^T y ||_inf
    T norm;  // max(||H x||, ||q||, ||A^T y||)_inf (OSQP-style normalizer)
};

// Generate a Riccati object with the augmented ADMM buffers
template <class T, bool is_batched>
BSQP_HD Riccati<T, is_batched> MakeRiccati(
    const AdmmParameters<T>& params, const AdmmProblem<T, is_batched>& prob) {
    Riccati<T, is_batched> r{};
    r.n_batch = prob.n_batch;
    r.horizon = prob.horizon;
    r.n_x = prob.n_x;
    r.n_u = prob.n_u;
    r.n_h = prob.n_h;
    r.gamma = params.riccati_gamma;
    r.eps = params.riccati_eps;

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
    r.d = prob.d;

    r.dx = prob.dx;
    r.du = prob.du;
    r.mu = prob.mu;
    r.nu = prob.nu;
    r.Ku = prob.Ku;
    r.ku = prob.ku;
    r.P = prob.P;
    r.p = prob.p;
    r.Knu = prob.Knu;
    r.knu = prob.knu;
    r.PA = prob.PA;
    r.PB = prob.PB;
    r.lin = prob.lin;
    r.W = prob.W;
    r.Ws = prob.Ws;
    r.fac = prob.fac;
    r.piv = prob.piv;

    return r;
}

// Host pointers.
template <class T>
void Admm(const AdmmParameters<T>&, const AdmmProblemBatched<T>&);

// Allocates (zero-initialized) every array of an AdmmProblem in host memory;
// the user then fills the problem fields. The zeros are a cold start. n_h > 0
// adds the stage equality fields. Throws std::invalid_argument if n_h > n_u.
// Release with FreeAdmmCpu, once.
template <class T>
AdmmProblemBatched<T> MakeAdmmCpu(size_t n_batch, size_t horizon, size_t n_x,
                                  size_t n_u, size_t n_c, size_t n_h = 0);
// Frees the arrays of an object from MakeAdmmCpu and sets them to nullptr.
template <class T>
void FreeAdmmCpu(AdmmProblemBatched<T>& p);

#ifdef BSQP_HAVE_CUDA
// Device pointers, asynchronous on `stream` (nullptr = default stream); no
// default argument, as for Riccati.
template <class T>
void Admm(const AdmmParameters<T>&, const AdmmProblemBatched<T>&,
          cudaStream_t stream);

// As MakeAdmmCpu / FreeAdmmCpu, in device memory: the problem fields are filled
// with cudaMemcpy.
template <class T>
AdmmProblemBatched<T> MakeAdmmCuda(size_t n_batch, size_t horizon, size_t n_x,
                                   size_t n_u, size_t n_c, size_t n_h = 0);
template <class T>
void FreeAdmmCuda(AdmmProblemBatched<T>& p);
#endif

}  // namespace bsqp

#endif  // BSQP_ADMM_H_
