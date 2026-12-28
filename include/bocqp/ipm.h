#ifndef BOCQP_IPM_H_
#define BOCQP_IPM_H_
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "bocqp/riccati.h"
#include "bocqp/scaling.h"

namespace bocqp {

// Batched primal-dual interior-point method for the inequality-constrained LQR
// (the QP of AdmmProblem), with Mehrotra's predictor-corrector and a proximal
// term on the inequality multipliers. The derivation and the notation are in
// docs/ipm_riccati_math.tex. Each iteration solves two LQRs with the augmented
// matrices (Q_c, R_c, S_c) and one common factorization; with n_h > 0 or
// n_h_K > 0 it is the equality-constrained recursion.

// The values of AdmmStatus.
enum class IpmStatus : int32_t {
    kRunning = 0,
    kSolved = 1,
    kMaxIter = 2,
    // Non-finite residuals, a failed Riccati recursion, or an inequality at
    // k = 0 that involves only x_0 = 0 and does not hold.
    kFailed = 3
};

template <class T>
struct IpmParameters {
    static constexpr bool kIsFloat = std::is_same<T, float>::value;

    // Riccati Solver Parameters //
    // Tikhonov regularization on R'. The residuals are those of the original
    // problem, so it does not bias the solution.
    T riccati_gamma = T(0);
    // Rank tolerance of the equality constraints (see Riccati::rank_tol)
    T riccati_rank_tol = T(0);

    // Tolerances
    // An item is solved when every residual is at most abs_tol + rel_tol x its
    // scale, and the mean of multiplier * slack at most abs_tol. The scales are
    // the largest term of the stationarity rows for r_dual, the largest of |x|,
    // |u| for r_prim_eq and of |M x + N u| and its value at the slacks for
    // r_prim_ineq.
    T abs_tol = kIsFloat ? T(1e-3) : T(1e-6);
    T rel_tol = T(0);
    int max_iter = 50;

    // Proximal weight on the inequality multipliers, >= 0. It bounds the
    // weights of the constraint rows by 1 / delta and changes the iterates, not
    // the solution. The best value depends on the scaling of the problem.
    T delta = kIsFloat ? T(1e-4) : T(1e-8);
    T eta = T(0.995);  // fraction of the step to the boundary, in (0, 1)
    // One round of iterative refinement of the corrector step.
    bool refine = false;

    // Start from the solution fields (x, u, mu, nu, nu_K, ksi_l, ksi_u, s_l,
    // s_u) instead of x, u, mu, nu, nu_K = 0 and ksi_l, ksi_u, s_l, s_u = 1.
    bool warm_start = false;
    // Smallest multiplier and slack of a warm start, > 0.
    T warm_start_min = T(0.1);

    // Iterations of the Ruiz equilibration of the problem (see QpScaling), >=
    // 0; 0 turns it off. For problems whose states, controls, inequality rows
    // or costs have very different sizes; 3 is a good value. delta,
    // riccati_gamma, warm_start_min and the starting point then apply to the
    // scaled problem, the tolerances still to the original one.
    int ruiz_iters = 0;
    // Also scale the cost. Only used with ruiz_iters > 0. It helps when the
    // multipliers are large because the cost is, for instance with a large
    // terminal cost and a target that cannot be reached.
    bool scale_cost = true;
};

// Residuals of the KKT conditions, or of the Newton system (refinement).
template <class T>
struct IpmResidual {
    T* x;    // [n_batch, horizon+1, n_x] stationarity, state rows
    T* u;    // [n_batch, horizon, n_u] stationarity, control rows
    T* b;    // [n_batch, horizon, n_x] A x + B u + b - x_next
    T* d;    // [n_batch, horizon, n_h] C x + D u + d
    T* d_K;  // [n_batch, n_h_K] C_K x + d_K
    T* l;    // [n_batch, horizon+1, n_c] M x + N u + n - lb - s_l
    T* h;    // [n_batch, horizon+1, n_c] M x + N u + n - ub + s_u
    // Complementarity
    T* r_l;  // [n_batch, horizon+1, n_c]
    T* r_u;  // [n_batch, horizon+1, n_c]

    // View of batch item i.
    BOCQP_HD IpmResidual Item(size_t i, size_t H, size_t n_x, size_t n_u,
                              size_t n_c, size_t n_h, size_t n_h_K) const {
        IpmResidual s{};
        s.x = x + i * (H + 1) * n_x;
        s.u = u + i * H * n_u;
        s.b = b + i * H * n_x;
        s.d = OffsetPtr(d, i * H * n_h);
        s.d_K = OffsetPtr(d_K, i * n_h_K);
        s.l = OffsetPtr(l, i * (H + 1) * n_c);
        s.h = OffsetPtr(h, i * (H + 1) * n_c);
        s.r_l = OffsetPtr(r_l, i * (H + 1) * n_c);
        s.r_u = OffsetPtr(r_u, i * (H + 1) * n_c);
        return s;
    }
};

// Newton step of every variable, with the layouts of the solution fields.
template <class T>
struct IpmStep {
    T* x;      // [n_batch, horizon+1, n_x]
    T* u;      // [n_batch, horizon, n_u]
    T* mu;     // [n_batch, horizon+1, n_x]
    T* nu;     // [n_batch, horizon, n_h]
    T* nu_K;   // [n_batch, n_h_K]
    T* ksi_l;  // [n_batch, horizon+1, n_c]
    T* ksi_u;  // [n_batch, horizon+1, n_c]
    T* s_l;    // [n_batch, horizon+1, n_c]
    T* s_u;    // [n_batch, horizon+1, n_c]

    // View of batch item i.
    BOCQP_HD IpmStep Item(size_t i, size_t H, size_t n_x, size_t n_u,
                          size_t n_c, size_t n_h, size_t n_h_K) const {
        IpmStep s{};
        s.x = x + i * (H + 1) * n_x;
        s.u = u + i * H * n_u;
        s.mu = mu + i * (H + 1) * n_x;
        s.nu = OffsetPtr(nu, i * H * n_h);
        s.nu_K = OffsetPtr(nu_K, i * n_h_K);
        s.ksi_l = OffsetPtr(ksi_l, i * (H + 1) * n_c);
        s.ksi_u = OffsetPtr(ksi_u, i * (H + 1) * n_c);
        s.s_l = OffsetPtr(s_l, i * (H + 1) * n_c);
        s.s_u = OffsetPtr(s_u, i * (H + 1) * n_c);
        return s;
    }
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
    size_t n_h = 0;    // at most n_x + n_u, see Riccati
    size_t n_h_K = 0;  // terminal equalities, at most n_x
    size_t n_c;        // rows per stage (may be 0)

    // Problem Matrices //
    // Same fields as AdmmProblem: LQR with optional equalities and the stage
    // inequalities lb_k <= M_k x_k + N_k u_k + n_k <= ub_k. The terminal stage
    // (k = horizon) has no control, so only M is used there. Infinite bounds
    // are allowed. The method needs a point that satisfies all inequalities
    // strictly, so lb < ub: write a row with lb == ub as an equality (C, D, d
    // or C_K, d_K).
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
    // Primal-dual result of the QP. Only read on entry with
    // IpmParameters::warm_start.
    T* x;   // [n_batch, horizon+1, n_x]
    T* u;   // [n_batch, horizon, n_u]
    T* mu;  // [n_batch, horizon+1, n_x] dynamics multipliers
    // Equality multipliers, only with the equalities; nullptr otherwise.
    T* nu = nullptr;    // [n_batch, horizon, n_h]
    T* nu_K = nullptr;  // [n_batch, n_h_K]
    T* ksi;  // [n_batch, horizon+1, n_c] ksi_u - ksi_l, the signed multiplier
             // of AdmmProblem (output only)
    // Multipliers and slacks of the two bounds of each row, > 0; 0 and 1 where
    // the bound is infinite or the row is constant (see kFailed).
    T* ksi_l;  // [n_batch, horizon+1, n_c]
    T* ksi_u;  // [n_batch, horizon+1, n_c]
    T* s_l;    // [n_batch, horizon+1, n_c] M x + N u + n - lb
    T* s_u;    // [n_batch, horizon+1, n_c] ub - (M x + N u + n)

    // Residuals at the returned iterate (inf-norms)
    T* r_dual;       // [n_batch] stationarity
    T* r_prim_eq;    // [n_batch] dynamics and equalities
    T* r_prim_ineq;  // [n_batch] inequalities, with slacks
    T* gap;          // [n_batch] mean of multiplier * slack

    // Logging
    int32_t* iters;   // [n_batch] steps taken
    int32_t* status;  // [n_batch] IpmStatus

    // Pre-allocated buffers
    // LQR of the Newton step
    T* Qc;  // [n_batch, horizon+1, n_x, n_x]
    T* qc;  // [n_batch, horizon+1, n_x]
    T* Rc;  // [n_batch, horizon, n_u, n_u]
    T* rc;  // [n_batch, horizon, n_u]
    T* Sc;  // [n_batch, horizon, n_u, n_x]

    // Inner LQR (see Riccati), factorized once per iteration.
    RiccatiFactors<T> factors;

    // Scaling of the last solve. The buffers above and below belong to the
    // scaled problem.
    QpScaling<T> scaling;

    IpmResidual<T> res;
    IpmStep<T> step;
    // The same for the refinement: residual of the Newton system and the
    // refined step.
    IpmResidual<T> res_ref;
    IpmStep<T> step_ref;

    uint8_t* sides;  // [n_batch, horizon+1, n_c] bounds in use of each row: bit
                     // 0 lower, bit 1 upper
    // Scratch, one value per constraint row
    T* theta;  // [n_batch, horizon+1, n_c] weight of the row in Q_c, R_c, S_c
    T* tmp;    // [n_batch, horizon+1, n_c]
    // Stationarity terms of one stage (see AdmmProblem)
    T* stat_hess_x;  // [n_batch, n_x]
    T* stat_mult_x;  // [n_batch, n_x]
    T* stat_hess_u;  // [n_batch, n_u]
    T* stat_mult_u;  // [n_batch, n_u]

    // View of batch item i.
    BOCQP_HD IpmProblem<T, false> Item(size_t i) const {
        const size_t H = horizon;

        IpmProblem<T, false> s{};
        s.n_batch = 1;
        s.horizon = horizon;
        s.n_x = n_x;
        s.n_u = n_u;
        s.n_h = n_h;
        s.n_h_K = n_h_K;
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
        s.C = OffsetPtr(C, i * H * n_h * n_x);
        s.D = OffsetPtr(D, i * H * n_h * n_u);
        s.d = OffsetPtr(d, i * H * n_h);
        s.C_K = OffsetPtr(C_K, i * n_h_K * n_x);
        s.d_K = OffsetPtr(d_K, i * n_h_K);
        s.M = OffsetPtr(M, i * (H + 1) * n_c * n_x);
        s.N = OffsetPtr(N, i * H * n_c * n_u);
        s.n = OffsetPtr(n, i * (H + 1) * n_c);
        s.lb = OffsetPtr(lb, i * (H + 1) * n_c);
        s.ub = OffsetPtr(ub, i * (H + 1) * n_c);

        // Solution, residuals, logs
        s.x = x + i * (H + 1) * n_x;
        s.u = u + i * H * n_u;
        s.mu = mu + i * (H + 1) * n_x;
        s.nu = OffsetPtr(nu, i * H * n_h);
        s.nu_K = OffsetPtr(nu_K, i * n_h_K);
        s.ksi = OffsetPtr(ksi, i * (H + 1) * n_c);
        s.ksi_l = OffsetPtr(ksi_l, i * (H + 1) * n_c);
        s.ksi_u = OffsetPtr(ksi_u, i * (H + 1) * n_c);
        s.s_l = OffsetPtr(s_l, i * (H + 1) * n_c);
        s.s_u = OffsetPtr(s_u, i * (H + 1) * n_c);
        s.r_dual = r_dual + i;
        s.r_prim_eq = r_prim_eq + i;
        s.r_prim_ineq = r_prim_ineq + i;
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
        s.factors = factors.Item(i, H, n_x, n_u, n_h);
        s.scaling = scaling.Item(i, H, n_x, n_u, n_c, n_h, n_h_K);

        // Newton residuals and steps, scratch
        s.res = res.Item(i, H, n_x, n_u, n_c, n_h, n_h_K);
        s.step = step.Item(i, H, n_x, n_u, n_c, n_h, n_h_K);
        s.res_ref = res_ref.Item(i, H, n_x, n_u, n_c, n_h, n_h_K);
        s.step_ref = step_ref.Item(i, H, n_x, n_u, n_c, n_h, n_h_K);
        s.sides = OffsetPtr(sides, i * (H + 1) * n_c);
        s.theta = OffsetPtr(theta, i * (H + 1) * n_c);
        s.tmp = OffsetPtr(tmp, i * (H + 1) * n_c);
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
    // Solution, residuals, logs
    f(p.x, N * (H + 1) * nx);
    f(p.u, N * H * nu);
    f(p.mu, N * (H + 1) * nx);
    f(p.nu, N * H * nh);
    f(p.nu_K, N * nh_K);
    f(p.ksi, N * (H + 1) * nc);
    f(p.ksi_l, N * (H + 1) * nc);
    f(p.ksi_u, N * (H + 1) * nc);
    f(p.s_l, N * (H + 1) * nc);
    f(p.s_u, N * (H + 1) * nc);
    f(p.r_dual, N);
    f(p.r_prim_eq, N);
    f(p.r_prim_ineq, N);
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
    ForEachFactorsArray(p.factors, N, H, nx, nu, nh, nh > 0 || nh_K > 0, f);
    ForEachScalingArray(p.scaling, N, H, nx, nu, nc, nh, nh_K, f);
    // Newton residuals and steps
    for (IpmResidual<T>* e : {&p.res, &p.res_ref}) {
        f(e->x, N * (H + 1) * nx);
        f(e->u, N * H * nu);
        f(e->b, N * H * nx);
        f(e->d, N * H * nh);
        f(e->d_K, N * nh_K);
        f(e->l, N * (H + 1) * nc);
        f(e->h, N * (H + 1) * nc);
        f(e->r_l, N * (H + 1) * nc);
        f(e->r_u, N * (H + 1) * nc);
    }
    for (IpmStep<T>* s : {&p.step, &p.step_ref}) {
        f(s->x, N * (H + 1) * nx);
        f(s->u, N * H * nu);
        f(s->mu, N * (H + 1) * nx);
        f(s->nu, N * H * nh);
        f(s->nu_K, N * nh_K);
        f(s->ksi_l, N * (H + 1) * nc);
        f(s->ksi_u, N * (H + 1) * nc);
        f(s->s_l, N * (H + 1) * nc);
        f(s->s_u, N * (H + 1) * nc);
    }
    // Scratch
    f(p.sides, N * (H + 1) * nc);
    f(p.theta, N * (H + 1) * nc);
    f(p.tmp, N * (H + 1) * nc);
    f(p.stat_hess_x, N * nx);
    f(p.stat_mult_x, N * nx);
    f(p.stat_hess_u, N * nu);
    f(p.stat_mult_u, N * nu);
}

// Riccati object of the Newton step: the LQR in (dx, du) with the augmented
// cost, whose offsets b, d, d_K are the residuals `res`. Writes dx, du, dmu,
// dnu, dnu_K to `step`. dx_0 = 0, as x_0 = 0 in every iterate.
template <class T, bool is_batched>
BOCQP_HD Riccati<T, is_batched> MakeRiccati(
    const IpmParameters<T>& params, const IpmProblem<T, is_batched>& prob,
    const IpmResidual<T>& res, const IpmStep<T>& step) {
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
    r.b = res.b;
    r.Q = prob.Qc;
    r.q = prob.qc;
    r.R = prob.Rc;
    r.r = prob.rc;
    r.S = prob.Sc;
    r.C = prob.C;
    r.D = prob.D;
    r.C_K = prob.C_K;
    r.d = res.d;
    r.d_K = res.d_K;

    r.x = step.x;
    r.u = step.u;
    r.mu = step.mu;
    r.nu = step.nu;
    r.nu_K = step.nu_K;
    r.factors = prob.factors;

    return r;
}

// Host pointers.
template <class T>
void Ipm(const IpmParameters<T>&, const IpmProblemBatched<T>&);

// Allocates (zero-initialized) every array of an IpmProblem in host memory; the
// user then fills the problem fields. n_h > 0 adds the stage equality fields,
// n_h_K > 0 the terminal ones. Throws std::invalid_argument if n_h > n_x + n_u
// or n_h_K > n_x. Release with FreeIpmCpu, once.
template <class T>
IpmProblemBatched<T> MakeIpmCpu(size_t n_batch, size_t horizon, size_t n_x,
                                size_t n_u, size_t n_c, size_t n_h = 0,
                                size_t n_h_K = 0);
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
                                 size_t n_u, size_t n_c, size_t n_h = 0,
                                 size_t n_h_K = 0);
template <class T>
void FreeIpmCuda(IpmProblemBatched<T>& p);
#endif

}  // namespace bocqp

#endif  // BOCQP_IPM_H_
