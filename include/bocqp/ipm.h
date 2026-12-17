#ifndef BOCQP_IPM_H_
#define BOCQP_IPM_H_
#include <cstddef>
#include <cstdint>

#include "bocqp/riccati.h"

namespace bocqp {

// Batched primal-dual interior point method for the inequality-constrained LQR
// (the QP of AdmmProblem), after HPIPM (Frison and Diehl, 2020): Mehrotra's
// predictor-corrector from an infeasible start. Each Newton step is the
// solution of an LQR with the augmented matrices (Q_c, R_c, S_c), computed with
// the Riccati recursion; with n_h > 0 it is the equality-constrained recursion
// for C, D, d (same requirements as Riccati).

// The first four values are those of AdmmStatus.
enum class IpmStatus : int32_t {
    kRunning = 0,
    kSolved = 1,
    kMaxIter = 2,
    kFailed = 3,  // non-finite residuals or failed factorization
    kMinStep = 4  // step length below alpha_min, e.g. on an infeasible problem
};

// What is read from the solution fields on entry.
enum class IpmWarmStart : int {
    kCold = 0,       // nothing
    kPrimal = 1,     // x, u
    kPrimalDual = 2  // x, u, mu, nu, lam_l, lam_u, t_l, t_u
};

template <class T>
struct IpmParameters {
    // Riccati Solver Parameters //
    // Regularization of the factorizations (see Riccati). The Newton residuals
    // are those of the original problem, so these do not bias the solution.
    T riccati_gamma = T(0);
    T riccati_eps = T(0);

    // Tolerances
    // Absolute, on the inf-norm of each residual.
    T tol_stat = T(1e-6);  // stationarity
    T tol_eq = T(1e-6);    // dynamics and stage equalities
    T tol_ineq = T(1e-6);  // lb <= M x + N u + n <= ub, with slacks
    T tol_comp = T(1e-6);  // products multiplier * slack
    // Relative part, added to the first three: rel_tol x the largest term of
    // the stationarity rows (tol_stat) or the largest of |x|, |u| and
    // |M x + N u + n| (tol_eq, tol_ineq). float problems usually need it.
    T rel_tol = T(0);
    int max_iter = 50;

    T alpha_min = T(1e-12);  // smallest step length
    T mu0 = T(10);           // initial multiplier * slack
    // Smallest target for multiplier * slack. <= 0 means 1e-16 in double and
    // tol_comp / 10 in float, where driving the products further down only
    // costs accuracy in the stationarity.
    T tau_min = T(0);
    // Lower bounds on the multipliers and slacks, which limit the conditioning
    // of the late iterations. <= 0 means 1e-16 in double, 1e-8 in float.
    T lam_min = T(0);
    T t_min = T(0);

    // Rows with lb == ub have no interior, and their two sides together make
    // the late iterations ill-conditioned. With this option, once both products
    // multiplier * slack of such a row are small, only the side its net
    // multiplier pushes on is kept (as HPIPM). On random problems this solves
    // nearly all items in double, but only about half in float. C, D, d remain
    // the robust way to impose equalities.
    bool mask_equal_bounds = false;

    IpmWarmStart warm_start = IpmWarmStart::kCold;
    // kPrimalDual: the multipliers and slacks read on entry are raised to this
    // value.
    T warm_start_min = T(0.1);
};

// QP problem plus the IPM state. Build it with MakeIpmCpu / MakeIpmCuda, which
// check the dimensions and size every array, and don't change the dimensions
// afterwards: Ipm does not re-check them.
template <class T, bool is_batched = true>
struct IpmProblem {
    size_t n_batch;
    size_t horizon;
    size_t n_x;
    size_t n_u;
    size_t n_h = 0;  // 0, or 1 <= n_h <= n_u
    size_t n_c;      // rows per stage (may be 0)

    // Problem Matrices //
    // Same fields as AdmmProblem: LQR with optional stage equalities and the
    // stage inequalities lb_k <= M_k x_k + N_k u_k + n_k <= ub_k. The terminal
    // stage (k = horizon) has no control, so only M is used there. Infinite
    // bounds are allowed. Rows with lb == ub are not solved reliably, above all
    // in float: use C, D, d, or see IpmParameters::mask_equal_bounds.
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
    // Stage inequalities
    T* M;   // [n_batch, horizon+1, n_c, n_x]
    T* N;   // [n_batch, horizon, n_c, n_u]
    T* n;   // [n_batch, horizon+1, n_c]
    T* lb;  // [n_batch, horizon+1, n_c]
    T* ub;  // [n_batch, horizon+1, n_c]

    // Solution //
    // Primal-dual result of the QP, read on entry according to
    // IpmParameters::warm_start.
    T* x;   // [n_batch, horizon+1, n_x]
    T* u;   // [n_batch, horizon, n_u]
    T* mu;  // [n_batch, horizon+1, n_x] dynamics multipliers
    // Equality multipliers, only with the stage equalities; nullptr otherwise.
    T* nu = nullptr;  // [n_batch, horizon, n_h]
    T* ksi;           // [n_batch, horizon+1, n_c] lam_u - lam_l, the signed
                      // multiplier of AdmmProblem (output only)
    // Multipliers (> 0) and slacks (> 0) of the two sides of each row; 0 and 1
    // on a side with an infinite bound (or masked, see mask_equal_bounds).
    T* lam_l;  // [n_batch, horizon+1, n_c]
    T* lam_u;  // [n_batch, horizon+1, n_c]
    T* t_l;    // [n_batch, horizon+1, n_c] M x + N u + n - lb
    T* t_u;    // [n_batch, horizon+1, n_c] ub - (M x + N u + n)

    // Residuals (inf-norms) at the returned iterate, see the tolerances
    T* r_stat;  // [n_batch]
    T* r_eq;    // [n_batch]
    T* r_ineq;  // [n_batch]
    T* r_comp;  // [n_batch]
    T* gap;     // [n_batch] mean of multiplier * slack

    // Logging
    int32_t* iters;   // [n_batch] iterations performed
    int32_t* status;  // [n_batch] IpmStatus

    // Pre-allocated buffers
    // LQR of the Newton step
    T* Qc;  // [n_batch, horizon+1, n_x, n_x]
    T* qc;  // [n_batch, horizon+1, n_x]
    T* Rc;  // [n_batch, horizon, n_u, n_u]
    T* rc;  // [n_batch, horizon, n_u]
    T* Sc;  // [n_batch, horizon, n_u, n_x]

    // Inner LQR outputs and state (see Riccati). P, Ku and fac are reused by
    // the corrector.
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

    // Residuals of the KKT conditions
    T* res_x;    // [n_batch, horizon+1, n_x] stationarity, state rows
    T* res_u;    // [n_batch, horizon, n_u] stationarity, control rows
    T* res_dyn;  // [n_batch, horizon, n_x] A x + B u + b - x_next
    T* res_eq;   // [n_batch, horizon, n_h] C x + D u + d
    T* res_lb;   // [n_batch, horizon+1, n_c] M x + N u + n - lb - t_l
    T* res_ub;   // [n_batch, horizon+1, n_c] M x + N u + n - ub + t_u
    // Right-hand sides of the linearized complementarity conditions
    T* comp_l;  // [n_batch, horizon+1, n_c]
    T* comp_u;  // [n_batch, horizon+1, n_c]
    // Newton step
    T* dx;          // [n_batch, horizon+1, n_x]
    T* du;          // [n_batch, horizon, n_u]
    T* dmu;         // [n_batch, horizon+1, n_x]
    T* dnu;         // [n_batch, horizon, n_h]
    T* dt_l;        // [n_batch, horizon+1, n_c]
    T* dt_u;        // [n_batch, horizon+1, n_c]
    T* dlam_l;      // [n_batch, horizon+1, n_c]
    T* dlam_u;      // [n_batch, horizon+1, n_c]
    int8_t* sides;  // [n_batch, horizon+1, n_c] active sides of each row: bit 0
                    // lower, bit 1 upper
    // Scratch, one value per constraint row
    T* weight;  // [n_batch, horizon+1, n_c] lam_l / t_l + lam_u / t_u
    T* tmp;     // [n_batch, horizon+1, n_c]
    // Stationarity terms of one stage (see AdmmProblem)
    T* stat_hess_x;  // [n_batch, n_x]
    T* stat_mult_x;  // [n_batch, n_x]
    T* stat_hess_u;  // [n_batch, n_u]
    T* stat_mult_u;  // [n_batch, n_u]

    // View of batch item i.
    BOCQP_HD IpmProblem<T, false> Item(size_t i) const {
        const size_t H = horizon;
        const size_t n_ext = n_u + n_h;

        IpmProblem<T, false> s{};
        s.n_batch = 1;
        s.horizon = horizon;
        s.n_x = n_x;
        s.n_u = n_u;
        s.n_h = n_h;
        s.n_c = n_c;

        // Problem
        s.A = A + i * H * n_x * n_x;
        s.B = B + i * H * n_x * n_u;
        s.b = b + i * H * n_x;
        s.Q = Q + i * (H + 1) * n_x * n_x;
        s.q = q + i * (H + 1) * n_x;
        s.R = R + i * H * n_u * n_u;
        s.r = r + i * H * n_u;
        s.S = S + i * H * n_u * n_x;
        s.C = C + i * H * n_h * n_x;
        s.D = D + i * H * n_h * n_u;
        s.d = d + i * H * n_h;
        s.M = M + i * (H + 1) * n_c * n_x;
        s.N = N + i * H * n_c * n_u;
        s.n = n + i * (H + 1) * n_c;
        s.lb = lb + i * (H + 1) * n_c;
        s.ub = ub + i * (H + 1) * n_c;

        // Solution, residuals, logs
        s.x = x + i * (H + 1) * n_x;
        s.u = u + i * H * n_u;
        s.mu = mu + i * (H + 1) * n_x;
        s.nu = nu + i * H * n_h;
        s.ksi = ksi + i * (H + 1) * n_c;
        s.lam_l = lam_l + i * (H + 1) * n_c;
        s.lam_u = lam_u + i * (H + 1) * n_c;
        s.t_l = t_l + i * (H + 1) * n_c;
        s.t_u = t_u + i * (H + 1) * n_c;
        s.r_stat = r_stat + i;
        s.r_eq = r_eq + i;
        s.r_ineq = r_ineq + i;
        s.r_comp = r_comp + i;
        s.gap = gap + i;
        s.iters = iters + i;
        s.status = status + i;

        // Augmented cost
        s.Qc = Qc + i * (H + 1) * n_x * n_x;
        s.qc = qc + i * (H + 1) * n_x;
        s.Rc = Rc + i * H * n_u * n_u;
        s.rc = rc + i * H * n_u;
        s.Sc = Sc + i * H * n_u * n_x;

        // Inner LQR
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

        // Newton residuals and step, scratch
        s.res_x = res_x + i * (H + 1) * n_x;
        s.res_u = res_u + i * H * n_u;
        s.res_dyn = res_dyn + i * H * n_x;
        s.res_eq = res_eq + i * H * n_h;
        s.res_lb = res_lb + i * (H + 1) * n_c;
        s.res_ub = res_ub + i * (H + 1) * n_c;
        s.comp_l = comp_l + i * (H + 1) * n_c;
        s.comp_u = comp_u + i * (H + 1) * n_c;
        s.dx = dx + i * (H + 1) * n_x;
        s.du = du + i * H * n_u;
        s.dmu = dmu + i * (H + 1) * n_x;
        s.dnu = dnu + i * H * n_h;
        s.dt_l = dt_l + i * (H + 1) * n_c;
        s.dt_u = dt_u + i * (H + 1) * n_c;
        s.dlam_l = dlam_l + i * (H + 1) * n_c;
        s.dlam_u = dlam_u + i * (H + 1) * n_c;
        s.sides = sides + i * (H + 1) * n_c;
        s.weight = weight + i * (H + 1) * n_c;
        s.tmp = tmp + i * (H + 1) * n_c;
        s.stat_hess_x = stat_hess_x + i * n_x;
        s.stat_mult_x = stat_mult_x + i * n_x;
        s.stat_hess_u = stat_hess_u + i * n_u;
        s.stat_mult_u = stat_mult_u + i * n_u;

        return s;
    }
};

template <class T>
using IpmProblemBatched = IpmProblem<T, true>;
template <class T>
using IpmProblemItem = IpmProblem<T, false>;

// Calls f(field, n) for every array of a batched IpmProblem, n being its number
// of elements (0 for the equality fields when n_h == 0 and for the inequality
// rows when n_c == 0). The factories use it to allocate and free all fields
// alike.
template <class T, class F>
void ForEachIpmArray(IpmProblemBatched<T>& p, F&& f) {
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
    // Solution, residuals, logs
    f(p.x, N * (H + 1) * nx);
    f(p.u, N * H * nu);
    f(p.mu, N * (H + 1) * nx);
    f(p.nu, N * H * nh);
    f(p.ksi, N * (H + 1) * nc);
    f(p.lam_l, N * (H + 1) * nc);
    f(p.lam_u, N * (H + 1) * nc);
    f(p.t_l, N * (H + 1) * nc);
    f(p.t_u, N * (H + 1) * nc);
    f(p.r_stat, N);
    f(p.r_eq, N);
    f(p.r_ineq, N);
    f(p.r_comp, N);
    f(p.gap, N);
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
    // Newton residuals and step, scratch
    f(p.res_x, N * (H + 1) * nx);
    f(p.res_u, N * H * nu);
    f(p.res_dyn, N * H * nx);
    f(p.res_eq, N * H * nh);
    f(p.res_lb, N * (H + 1) * nc);
    f(p.res_ub, N * (H + 1) * nc);
    f(p.comp_l, N * (H + 1) * nc);
    f(p.comp_u, N * (H + 1) * nc);
    f(p.dx, N * (H + 1) * nx);
    f(p.du, N * H * nu);
    f(p.dmu, N * (H + 1) * nx);
    f(p.dnu, N * H * nh);
    f(p.dt_l, N * (H + 1) * nc);
    f(p.dt_u, N * (H + 1) * nc);
    f(p.dlam_l, N * (H + 1) * nc);
    f(p.dlam_u, N * (H + 1) * nc);
    f(p.sides, N * (H + 1) * nc);
    f(p.weight, N * (H + 1) * nc);
    f(p.tmp, N * (H + 1) * nc);
    f(p.stat_hess_x, N * nx);
    f(p.stat_mult_x, N * nx);
    f(p.stat_hess_u, N * nu);
    f(p.stat_mult_u, N * nu);
}

// Riccati object of the Newton step: minimizes over (dx, du) the LQR with the
// augmented cost, whose "dynamics offset" and "equality offset" are the
// residuals of the current iterate. dx_0 = 0, as x_0 = 0 in every iterate.
template <class T, bool is_batched>
BOCQP_HD Riccati<T, is_batched> MakeRiccati(
    const IpmParameters<T>& params, const IpmProblem<T, is_batched>& prob) {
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
    r.b = prob.res_dyn;
    r.Q = prob.Qc;
    r.q = prob.qc;
    r.R = prob.Rc;
    r.r = prob.rc;
    r.S = prob.Sc;
    r.C = prob.C;
    r.D = prob.D;
    r.d = prob.res_eq;

    r.x = prob.dx;
    r.u = prob.du;
    r.mu = prob.dmu;
    r.nu = prob.dnu;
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
void Ipm(const IpmParameters<T>&, const IpmProblemBatched<T>&);

// Allocates (zero-initialized) every array of an IpmProblem in host memory; the
// user then fills the problem fields. n_h > 0 adds the stage equality fields.
// Throws std::invalid_argument if n_h > n_u. Release with FreeIpmCpu, once.
template <class T>
IpmProblemBatched<T> MakeIpmCpu(size_t n_batch, size_t horizon, size_t n_x,
                                size_t n_u, size_t n_c, size_t n_h = 0);
// Frees the arrays of an object from MakeIpmCpu and sets them to nullptr.
template <class T>
void FreeIpmCpu(IpmProblemBatched<T>& p);

#ifdef BOCQP_HAVE_CUDA
// Device pointers, asynchronous on `stream` (nullptr = default stream); no
// default argument, as for Riccati.
template <class T>
void Ipm(const IpmParameters<T>&, const IpmProblemBatched<T>&,
         cudaStream_t stream);

// As MakeIpmCpu / FreeIpmCpu, in device memory: the problem fields are filled
// with cudaMemcpy.
template <class T>
IpmProblemBatched<T> MakeIpmCuda(size_t n_batch, size_t horizon, size_t n_x,
                                 size_t n_u, size_t n_c, size_t n_h = 0);
template <class T>
void FreeIpmCuda(IpmProblemBatched<T>& p);
#endif

}  // namespace bocqp

#endif  // BOCQP_IPM_H_
