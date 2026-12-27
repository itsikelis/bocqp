#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "bocqp/ipm.h"
#include "bocqp/riccati.h"
#include "common/ipm_util.h"
#include "common/math_util.h"
#include "common/residuals.h"
#include "common/scaling_util.h"
#include "cpu/linalg.h"
#include "cpu/parallel.h"
#include "cpu/qp_common.h"
#include "cpu/riccati_single.h"
#include "cpu/scaling.h"

// Equation and algorithm numbers refer to docs/ipm_riccati_math.tex. With
// ruiz_iters > 0 the solver runs on the scaled problem of docs/ruiz_math.tex.

namespace bocqp {
namespace cpu {
namespace {

template <class T>
int NumRows(const IpmProblemItem<T>& prob) {
    return static_cast<int>((prob.horizon + 1) * prob.n_c);
}

// Finds the bounds in use (prob.sides): the finite ones, except on the rows at
// k = 0 that do not involve u_0, which are constant as x_0 = 0. Returns the
// largest violation of these constant rows.
template <class T>
T FindSides(const IpmProblemItem<T>& prob) {
    const int n_rows = NumRows(prob), n_c = prob.n_c, n_u = prob.n_u;
    T violation = T(0);
    for (int idx = 0; idx < n_rows; ++idx) {
        const uint32_t lower = IsNegInf(prob.lb[idx]) ? 0 : kLowerSide,
                       upper = IsPosInf(prob.ub[idx]) ? 0 : kUpperSide;
        prob.sides[idx] = static_cast<uint8_t>(lower | upper);
        if (idx >= n_c) continue;
        const T* row = prob.N + static_cast<size_t>(idx) * n_u;
        if (prob.horizon > 0 &&
            std::any_of(row, row + n_u, [](T v) { return v != T(0); }))
            continue;
        prob.sides[idx] = 0;
        const T off =
            std::max(prob.lb[idx] - prob.n[idx], prob.n[idx] - prob.ub[idx]);
        violation = std::max(violation, NanToInf(off));
    }
    return violation;
}

// Starting point (see IpmParameters::warm_start). Returns the number of bounds
// in use.
template <class T>
int Initialize(const IpmParameters<T>& params, const IpmProblemItem<T>& prob) {
    const size_t H = prob.horizon;
    const int n_rows = NumRows(prob);
    if (!params.warm_start) {
        std::fill_n(prob.x, (H + 1) * prob.n_x, T(0));
        std::fill_n(prob.u, H * prob.n_u, T(0));
        std::fill_n(prob.mu, (H + 1) * prob.n_x, T(0));
        std::fill_n(prob.nu, H * prob.n_h, T(0));
        std::fill_n(prob.nu_K, prob.n_h_K, T(0));
    }
    std::fill_n(prob.x, prob.n_x, T(0));  // x_0 is fixed

    int n_active = 0;
    auto init_side = [&](bool active, T* ksi, T* s) {
        if (!active) {
            *ksi = T(0);
            *s = T(1);
            return;
        }
        ++n_active;
        *ksi = params.warm_start ? std::max(*ksi, params.warm_start_min) : T(1);
        *s = params.warm_start ? std::max(*s, params.warm_start_min) : T(1);
    };
    for (int idx = 0; idx < n_rows; ++idx) {
        init_side(prob.sides[idx] & kLowerSide, &prob.ksi_l[idx],
                  &prob.s_l[idx]);
        init_side(prob.sides[idx] & kUpperSide, &prob.ksi_u[idx],
                  &prob.s_u[idx]);
    }
    return n_active;
}

// ScaleProblem and the variables that only the IPM has.
template <class T>
void ScaleIpmProblem(const IpmProblemItem<T>& prob, ScalingDirection dir) {
    const int n_rows = NumRows(prob);
    const T* c = prob.scaling.c;
    const T cost = *prob.scaling.cost;
    ScaleProblem(prob, dir, 0, 1);
    ScaleVector(prob.s_l, n_rows, T(1), c, dir, 0, 1);
    ScaleVector(prob.s_u, n_rows, T(1), c, dir, 0, 1);
    ScaleVectorInv(prob.ksi_l, n_rows, cost, c, dir, 0, 1);
    ScaleVectorInv(prob.ksi_u, n_rows, cost, c, dir, 0, 1);
    if (dir == ScalingDirection::kScale) return;
    // Bounds that are not in use have s = 1 in both problems.
    for (int idx = 0; idx < n_rows; ++idx) {
        if (!(prob.sides[idx] & kLowerSide)) prob.s_l[idx] = T(1);
        if (!(prob.sides[idx] & kUpperSide)) prob.s_u[idx] = T(1);
    }
}

// Mean (5) of multiplier * slack after a step of length alpha.
template <class T>
T Gap(const IpmProblemItem<T>& prob, const IpmStep<T>& step, T alpha,
      int n_active) {
    const int n_rows = NumRows(prob);
    T sum = T(0);
    for (int idx = 0; idx < n_rows; ++idx)
        sum += (prob.ksi_l[idx] + alpha * step.ksi_l[idx]) *
                   (prob.s_l[idx] + alpha * step.s_l[idx]) +
               (prob.ksi_u[idx] + alpha * step.ksi_u[idx]) *
                   (prob.s_u[idx] + alpha * step.s_u[idx]);
    return n_active > 0 ? sum / T(n_active) : T(0);
}

// The rows of `res` written by the shared CalculateResiduals.
template <class T>
KktRows<T> MakeRows(const IpmResidual<T>& res) {
    return {res.x, res.u, res.b, res.d, res.d_K};
}

// Residuals (3) of the KKT conditions at the current iterate, in prob.res
// (without r_l, r_u), and their norms in the units of the original problem.
// Also updates ksi; overwrites the scratch buffer prob.tmp.
template <class T>
Residuals<T> IterateResiduals(const IpmProblemItem<T>& prob, int n_active) {
    const int n_rows = NumRows(prob);
    const IpmResidual<T>& res = prob.res;
    const T* w = prob.tmp;

    for (int idx = 0; idx < n_rows; ++idx)
        prob.ksi[idx] = prob.ksi_u[idx] - prob.ksi_l[idx];
    Residuals<T> r = CalculateResiduals(
        prob,
        KktPoint<T>{prob.x, prob.u, prob.mu, prob.nu, prob.nu_K, prob.ksi},
        KktOffsets<T>{prob.q, prob.r, prob.b, prob.d, prob.d_K}, prob.tmp,
        MakeRows(res));

    // e = w - z, with z the value of w at which the slack is exact. f takes the
    // row to the original problem.
    auto acc = [&r](T w_i, T e, T f) {
        r.prim_ineq = std::max(r.prim_ineq, NanToInf(std::abs(e) * f));
        r.scale_prim_ineq = std::max(
            r.scale_prim_ineq, f * std::max(std::abs(w_i), std::abs(w_i - e)));
    };
    T sum = T(0);
    for (int idx = 0; idx < n_rows; ++idx) {
        const T g = w[idx] + prob.n[idx];
        const bool lower = prob.sides[idx] & kLowerSide;
        const bool upper = prob.sides[idx] & kUpperSide;
        res.l[idx] = lower ? g - prob.lb[idx] - prob.s_l[idx] : T(0);
        res.h[idx] = upper ? g - prob.ub[idx] + prob.s_u[idx] : T(0);
        const T f = T(1) / prob.scaling.c[idx];
        if (lower) acc(w[idx], res.l[idx], f);
        if (upper) acc(w[idx], res.h[idx], f);
        sum +=
            prob.ksi_l[idx] * prob.s_l[idx] + prob.ksi_u[idx] * prob.s_u[idx];
    }
    r.gap =
        n_active > 0 ? NanToInf(sum / T(n_active)) / *prob.scaling.cost : T(0);
    return r;
}

// Augmented matrices (11) with the weights (7).
template <class T>
void BuildQuadratic(const IpmParameters<T>& params,
                    const IpmProblemItem<T>& prob) {
    const int n_rows = NumRows(prob);
    for (int idx = 0; idx < n_rows; ++idx)
        prob.theta[idx] =
            prob.ksi_l[idx] *
                InverseSlack(prob.s_l[idx], prob.ksi_l[idx], params.delta) +
            prob.ksi_u[idx] *
                InverseSlack(prob.s_u[idx], prob.ksi_u[idx], params.delta);
    AugmentQuadratic(prob, prob.theta, T(0));
}

// Linear terms (11) of the Newton step for the residuals res. Overwrites the
// scratch buffer prob.tmp with gamma (9).
template <class T>
void BuildLinear(const IpmParameters<T>& params, const IpmProblemItem<T>& prob,
                 const IpmResidual<T>& res) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c, n_rows = NumRows(prob);
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (int idx = 0; idx < n_rows; ++idx)
        prob.tmp[idx] =
            WeightedResidual(prob.s_l[idx], prob.ksi_l[idx], params.delta,
                             res.l[idx], res.r_l[idx]) +
            WeightedResidual(prob.s_u[idx], prob.ksi_u[idx], params.delta,
                             res.h[idx], -res.r_u[idx]);
    for (int k = 0; k <= horizon; ++k) {
        ConstVecMap<T> gk(prob.tmp + k * n_c, n_c);
        VecMap<T> qc(prob.qc + k * n_x, n_x);
        qc = ConstVecMap<T>(res.x + k * n_x, n_x);
        qc.noalias() +=
            ConstMatMap<T>(prob.M + k * sz_cx, n_c, n_x).transpose() * gk;
        if (k == horizon) break;
        VecMap<T> rc(prob.rc + k * n_u, n_u);
        rc = ConstVecMap<T>(res.u + k * n_u, n_u);
        rc.noalias() +=
            ConstMatMap<T>(prob.N + k * sz_cu, n_c, n_u).transpose() * gk;
    }
}

// Steps (8) of the slacks and inequality multipliers from step.x, step.u.
// Overwrites the scratch buffer prob.tmp.
template <class T>
void RecoverStep(const IpmParameters<T>& params, const IpmProblemItem<T>& prob,
                 const IpmResidual<T>& res, const IpmStep<T>& step) {
    const int n_rows = NumRows(prob);
    ConstraintEval(prob, step.x, step.u, prob.tmp);
    for (int idx = 0; idx < n_rows; ++idx) {
        const bool lower = prob.sides[idx] & kLowerSide;
        const bool upper = prob.sides[idx] & kUpperSide;
        const T e_l = prob.tmp[idx] + res.l[idx],
                e_h = prob.tmp[idx] + res.h[idx];
        const T dksi_l = -WeightedResidual(prob.s_l[idx], prob.ksi_l[idx],
                                           params.delta, e_l, res.r_l[idx]);
        const T dksi_u = WeightedResidual(prob.s_u[idx], prob.ksi_u[idx],
                                          params.delta, e_h, -res.r_u[idx]);
        step.ksi_l[idx] = lower ? dksi_l : T(0);
        step.ksi_u[idx] = upper ? dksi_u : T(0);
        step.s_l[idx] = lower ? e_l + params.delta * dksi_l : T(0);
        step.s_u[idx] = upper ? -e_h + params.delta * dksi_u : T(0);
    }
}

// Algorithm 2: solves the Newton system (6) for the residuals res with the
// current factorization.
template <class T>
RiccatiStatus NewtonStep(const IpmParameters<T>& params,
                         const IpmProblemItem<T>& prob,
                         const IpmResidual<T>& res, const IpmStep<T>& step) {
    BuildLinear(params, prob, res);
    const RiccatiStatus status =
        RiccatiSolve<T>(MakeRiccati(params, prob, res, step));
    if (status == RiccatiStatus::kSuccess) RecoverStep(params, prob, res, step);
    return status;
}

// Algorithm 3: min(1, eta x the step length to the boundary).
template <class T>
T StepSearch(const IpmProblemItem<T>& prob, const IpmStep<T>& step, T eta) {
    const int n_rows = NumRows(prob);
    T alpha = std::numeric_limits<T>::infinity();
    for (int idx = 0; idx < n_rows; ++idx) {
        alpha = StepToBoundary(alpha, prob.s_l[idx], step.s_l[idx]);
        alpha = StepToBoundary(alpha, prob.s_u[idx], step.s_u[idx]);
        alpha = StepToBoundary(alpha, prob.ksi_l[idx], step.ksi_l[idx]);
        alpha = StepToBoundary(alpha, prob.ksi_u[idx], step.ksi_u[idx]);
    }
    return std::min(T(1), eta * alpha);
}

// Residual (16) of the Newton system at `step`, written to prob.res_ref.
// Returns its inf-norm, without the stationarity in x_0. Overwrites the scratch
// buffer prob.tmp.
template <class T>
T NewtonResidual(const IpmParameters<T>& params, const IpmProblemItem<T>& prob,
                 const IpmStep<T>& step) {
    const int H = prob.horizon, n_x = prob.n_x, n_u = prob.n_u, n_h = prob.n_h,
              n_h_K = prob.n_h_K, n_rows = NumRows(prob);
    const IpmResidual<T>&res = prob.res, &e = prob.res_ref;
    for (int idx = 0; idx < n_rows; ++idx)
        prob.tmp[idx] = step.ksi_u[idx] - step.ksi_l[idx];
    CalculateResiduals(
        prob,
        KktPoint<T>{step.x, step.u, step.mu, step.nu, step.nu_K, prob.tmp},
        KktOffsets<T>{res.x, res.u, res.b, res.d, res.d_K}, prob.tmp,
        MakeRows(e));
    T norm = AbsMax(T(0), e.x + n_x, H * n_x);
    norm = AbsMax(norm, e.u, H * n_u);
    norm = AbsMax(norm, e.b, H * n_x);
    norm = AbsMax(norm, e.d, H * n_h);
    norm = AbsMax(norm, e.d_K, n_h_K);
    for (int idx = 0; idx < n_rows; ++idx) {
        const bool lower = prob.sides[idx] & kLowerSide;
        const bool upper = prob.sides[idx] & kUpperSide;
        const T dg = prob.tmp[idx];
        e.l[idx] = lower ? res.l[idx] + dg - step.s_l[idx] +
                               params.delta * step.ksi_l[idx]
                         : T(0);
        e.h[idx] = upper ? res.h[idx] + dg + step.s_u[idx] -
                               params.delta * step.ksi_u[idx]
                         : T(0);
        e.r_l[idx] = res.r_l[idx] + prob.ksi_l[idx] * step.s_l[idx] +
                     prob.s_l[idx] * step.ksi_l[idx];
        e.r_u[idx] = res.r_u[idx] + prob.ksi_u[idx] * step.s_u[idx] +
                     prob.s_u[idx] * step.ksi_u[idx];
    }
    for (const T* v : {e.l, e.h, e.r_l, e.r_u}) norm = AbsMax(norm, v, n_rows);
    return norm;
}

// Calls f(dv, v, len) for every variable, dv being its entry in `step`; v is
// taken from `to`, an IpmProblemItem or another IpmStep.
template <class T, class To, class F>
void ForEachVariable(const IpmProblemItem<T>& prob, const IpmStep<T>& step,
                     const To& to, F&& f) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_h = prob.n_h, n_h_K = prob.n_h_K, n_rows = NumRows(prob);
    f(step.x, to.x, (horizon + 1) * n_x);
    f(step.u, to.u, horizon * n_u);
    f(step.mu, to.mu, (horizon + 1) * n_x);
    f(step.nu, to.nu, horizon * n_h);
    f(step.nu_K, to.nu_K, n_h_K);
    f(step.ksi_l, to.ksi_l, n_rows);
    f(step.ksi_u, to.ksi_u, n_rows);
    f(step.s_l, to.s_l, n_rows);
    f(step.s_u, to.s_u, n_rows);
}

// v += alpha dv for every variable, v from `to` as in ForEachVariable.
template <class T, class To>
void TakeStep(const IpmProblemItem<T>& prob, const IpmStep<T>& step, T alpha,
              const To& to) {
    ForEachVariable(prob, step, to, [alpha](const T* dv, T* v, int len) {
        for (int idx = 0; idx < len; ++idx) v[idx] += alpha * dv[idx];
    });
}

// One round of iterative refinement (Sec. 4.4) of prob.step. Returns the step
// with the smaller residual: prob.step or the refined one, prob.step_ref.
template <class T>
const IpmStep<T>& Refine(const IpmParameters<T>& params,
                         const IpmProblemItem<T>& prob) {
    const T before = NewtonResidual(params, prob, prob.step);
    if (NewtonStep(params, prob, prob.res_ref, prob.step_ref) !=
        RiccatiStatus::kSuccess)
        return prob.step;
    TakeStep(prob, prob.step, T(1), prob.step_ref);
    const T after = NewtonResidual(params, prob, prob.step_ref);
    return after < before ? prob.step_ref : prob.step;
}

// One iteration of Algorithm 1 from the residuals in prob.res, with gap the
// mean of multiplier * slack. Returns kRunning, or kFailed without a step.
template <class T>
IpmStatus Iterate(const IpmParameters<T>& params, const IpmProblemItem<T>& prob,
                  T gap, int n_active) {
    const int n_rows = NumRows(prob);
    const IpmResidual<T>& res = prob.res;
    const IpmStep<T>& step = prob.step;

    BuildQuadratic(params, prob);
    if (RiccatiFactorize<T>(MakeRiccati(params, prob, res, step)) !=
        RiccatiStatus::kSuccess)
        return IpmStatus::kFailed;

    // Predictor (12)
    for (int idx = 0; idx < n_rows; ++idx) {
        res.r_l[idx] = prob.s_l[idx] * prob.ksi_l[idx];
        res.r_u[idx] = prob.s_u[idx] * prob.ksi_u[idx];
    }
    if (NewtonStep(params, prob, res, step) != RiccatiStatus::kSuccess)
        return IpmStatus::kFailed;

    // Corrector (14), with the same factorization. Without bounds the predictor
    // is already the exact Newton step.
    if (n_active > 0) {
        const T alpha_aff = StepSearch(prob, step, T(1));
        const T ratio = Gap(prob, step, alpha_aff, n_active) / gap;
        const T target = ratio * ratio * ratio * gap;
        for (int idx = 0; idx < n_rows; ++idx) {
            if (prob.sides[idx] & kLowerSide)
                res.r_l[idx] += step.s_l[idx] * step.ksi_l[idx] - target;
            if (prob.sides[idx] & kUpperSide)
                res.r_u[idx] += step.s_u[idx] * step.ksi_u[idx] - target;
        }
        if (NewtonStep(params, prob, res, step) != RiccatiStatus::kSuccess)
            return IpmStatus::kFailed;
    }

    const IpmStep<T>& best = params.refine ? Refine(params, prob) : step;
    TakeStep(prob, best, StepSearch(prob, best, params.eta), prob);
    return IpmStatus::kRunning;
}

template <class T>
void Run(const IpmParameters<T>& params, const IpmProblemBatched<T>& prob) {
    const size_t nb = prob.n_batch;

#pragma omp parallel for schedule(dynamic) if (nb > 1) \
    num_threads(BatchThreads(nb))
    for (size_t i = 0; i < nb; ++i) {
        const IpmProblemItem<T> prob_i = prob.Item(i);

        const T violation = FindSides(prob_i);
        // Ruiz equilibration. From here on, prob_i is the scaled problem.
        const IpmResidual<T>& res = prob_i.res;
        Equilibrate(prob_i, params.ruiz_iters, params.scale_cost,
                    KktRowNorms<T>{res.x, res.u, res.b, res.d, res.d_K, res.l});
        if (params.ruiz_iters > 0)
            ScaleIpmProblem(prob_i, ScalingDirection::kScale);
        const int n_active = Initialize(params, prob_i);

        IpmStatus status = IpmStatus::kRunning;
        Residuals<T> norms;
        int it = 0;  // steps taken
        while (true) {
            norms = IterateResiduals(prob_i, n_active);
            if (violation > params.abs_tol) {
                norms.prim_ineq = std::max(norms.prim_ineq, violation);
                status = IpmStatus::kFailed;
            } else if (!IsFinite(norms)) {
                status = IpmStatus::kFailed;
            } else if (IsConverged(params.abs_tol, params.rel_tol, norms)) {
                status = IpmStatus::kSolved;
            } else if (it >= params.max_iter) {
                status = IpmStatus::kMaxIter;
            } else {
                status = Iterate(params, prob_i,
                                 norms.gap * *prob_i.scaling.cost, n_active);
            }
            if (status != IpmStatus::kRunning) break;
            ++it;
        }

        if (params.ruiz_iters > 0)
            ScaleIpmProblem(prob_i, ScalingDirection::kUnscale);
        *prob_i.iters = it;
        *prob_i.status = static_cast<int32_t>(status);
        *prob_i.r_dual = norms.dual;
        *prob_i.r_prim_eq = norms.prim_eq;
        *prob_i.r_prim_ineq = norms.prim_ineq;
        *prob_i.gap = norms.gap;
    }
}

}  // namespace
}  // namespace cpu

template <class T>
void Ipm(const IpmParameters<T>& params, const IpmProblemBatched<T>& prob) {
    cpu::Run<T>(params, prob);
}

template <class T>
IpmProblemBatched<T> MakeIpmCpu(size_t n_batch, size_t horizon, size_t n_x,
                                size_t n_u, size_t n_c, size_t n_h,
                                size_t n_h_K) {
    if (n_h > n_x + n_u) throw std::invalid_argument("need n_h <= n_x + n_u");
    if (n_h_K > n_x) throw std::invalid_argument("need n_h_K <= n_x");
    // Value-initialized: every array starts as nullptr, so FreeIpmCpu can
    // clean up after a failed allocation.
    IpmProblemBatched<T> p{};
    p.n_batch = n_batch;
    p.horizon = horizon;
    p.n_x = n_x;
    p.n_u = n_u;
    p.n_h = n_h;
    p.n_h_K = n_h_K;
    p.n_c = n_c;
    try {
        ForEachIpmArray(p, [](auto& ptr, size_t n) {
            using U =
                std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            ptr = n > 0 ? new U[n]() : nullptr;
        });
    } catch (...) {
        FreeIpmCpu(p);
        throw;
    }
    return p;
}

template <class T>
void FreeIpmCpu(IpmProblemBatched<T>& p) {
    ForEachIpmArray(p, [](auto& ptr, size_t) {
        delete[] ptr;
        ptr = nullptr;
    });
}

#define BOCQP_INST(T)                                            \
    template void Ipm<T>(const IpmParameters<T>&,                \
                         const IpmProblemBatched<T>&);           \
    template IpmProblemBatched<T> MakeIpmCpu<T>(                 \
        size_t, size_t, size_t, size_t, size_t, size_t, size_t); \
    template void FreeIpmCpu<T>(IpmProblemBatched<T>&);
BOCQP_INST(float)
BOCQP_INST(double)
#undef BOCQP_INST

}  // namespace bocqp
