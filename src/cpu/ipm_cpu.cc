#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "bocqp/ipm.h"
#include "bocqp/riccati.h"
#include "common/ipm_util.h"
#include "common/math_util.h"
#include "common/stationarity.h"
#include "cpu/linalg.h"
#include "cpu/parallel.h"
#include "cpu/qp_common.h"
#include "cpu/riccati_single.h"

namespace bocqp {
namespace cpu {
namespace {

// Starting point from params.warm_start (see IpmWarmStart). Returns the number
// of active sides, i.e. finite bounds.
template <class T>
int Initialize(const IpmParameters<T>& params, const IpmProblemItem<T>& prob) {
    const size_t H = prob.horizon;
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    const bool primal_dual = params.warm_start == IpmWarmStart::kPrimalDual;

    if (params.warm_start == IpmWarmStart::kCold) {
        std::fill_n(prob.x, (H + 1) * prob.n_x, T(0));
        std::fill_n(prob.u, H * prob.n_u, T(0));
    }
    if (!primal_dual) {
        std::fill_n(prob.mu, (H + 1) * prob.n_x, T(0));
        std::fill_n(prob.nu, H * prob.n_h, T(0));
        std::fill_n(prob.nu_K, prob.n_h_K, T(0));
    }
    std::fill_n(prob.x, prob.n_x, T(0));  // x_0 is fixed

    if (!primal_dual) ConstraintEval(prob, prob.x, prob.u, prob.tmp);
    int n_active = 0;
    auto init_side = [&](bool active, T dist, T* lam, T* t) {
        if (!active) {
            *lam = T(0);
            *t = T(1);
            return;
        }
        ++n_active;
        if (primal_dual) {
            *lam = std::max(*lam, params.warm_start_min);
            *t = std::max(*t, params.warm_start_min);
        } else {
            *t = std::max(dist, T(kIpmInitSlack));
            *lam = params.mu0 / *t;
        }
    };
    for (int idx = 0; idx < n_rows; ++idx) {
        const T g = prob.tmp[idx] + prob.n[idx];
        const bool lower = !IsNegInf(prob.lb[idx]);
        const bool upper = !IsPosInf(prob.ub[idx]);
        prob.sides[idx] = (lower ? kLowerSide : 0) | (upper ? kUpperSide : 0);
        init_side(lower, g - prob.lb[idx], &prob.lam_l[idx], &prob.t_l[idx]);
        init_side(upper, prob.ub[idx] - g, &prob.lam_u[idx], &prob.t_u[idx]);
    }
    return n_active;
}

// Residuals of the KKT conditions at the current iterate (res_x .. res_ub) and
// their norms. Also updates ksi; overwrites the scratch buffer prob.tmp.
template <class T>
IpmResiduals<T> CalculateResiduals(const IpmProblemItem<T>& prob,
                                   int n_active) {
    const int horizon = prob.horizon;
    const int n_x = prob.n_x;
    const int n_u = prob.n_u;
    const int n_h = prob.n_h;
    const int n_rows = (horizon + 1) * prob.n_c;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x;
    const size_t sz_xu = static_cast<size_t>(n_x) * n_u;
    const size_t sz_hx = static_cast<size_t>(n_h) * n_x;
    const size_t sz_hu = static_cast<size_t>(n_h) * n_u;

    IpmResiduals<T> r{T(0), T(0), T(0), T(0), T(0), T(0), T(0)};

    for (int idx = 0; idx < n_rows; ++idx)
        prob.ksi[idx] = prob.lam_u[idx] - prob.lam_l[idx];
    const Stationarity<T> st =
        CalculateStationarity(prob, T(0), prob.res_x, prob.res_u);
    r.stat = st.res;
    r.norm_dual = st.norm;

    auto abs_max = [](T* acc, const T* v, int len) {
        for (int j = 0; j < len; ++j)
            *acc = std::max(*acc, NanToInf(std::abs(v[j])));
    };
    for (int k = 0; k < horizon; ++k) {
        ConstVecMap<T> xk(prob.x + k * n_x, n_x), uk(prob.u + k * n_u, n_u);
        VecMap<T> dyn(prob.res_dyn + k * n_x, n_x);
        dyn = ConstVecMap<T>(prob.b + k * n_x, n_x) -
              ConstVecMap<T>(prob.x + (k + 1) * n_x, n_x);
        dyn.noalias() += ConstMatMap<T>(prob.A + k * sz_xx, n_x, n_x) * xk;
        dyn.noalias() += ConstMatMap<T>(prob.B + k * sz_xu, n_x, n_u) * uk;
        if (n_h > 0) {
            VecMap<T> eq(prob.res_eq + k * n_h, n_h);
            eq = ConstVecMap<T>(prob.d + k * n_h, n_h);
            eq.noalias() += ConstMatMap<T>(prob.C + k * sz_hx, n_h, n_x) * xk;
            eq.noalias() += ConstMatMap<T>(prob.D + k * sz_hu, n_h, n_u) * uk;
        }
    }
    const int n_h_K = prob.n_h_K;
    if (n_h_K > 0) {
        VecMap<T> eq(prob.res_eq_K, n_h_K);
        eq = ConstVecMap<T>(prob.d_K, n_h_K);
        eq.noalias() += ConstMatMap<T>(prob.C_K, n_h_K, n_x) *
                        ConstVecMap<T>(prob.x + horizon * n_x, n_x);
    }
    abs_max(&r.eq, prob.res_dyn, horizon * n_x);
    abs_max(&r.eq, prob.res_eq, horizon * n_h);
    abs_max(&r.eq, prob.res_eq_K, n_h_K);
    abs_max(&r.norm_primal, prob.x, (horizon + 1) * n_x);
    abs_max(&r.norm_primal, prob.u, horizon * n_u);

    ConstraintEval(prob, prob.x, prob.u, prob.tmp);
    T sum = T(0);
    for (int idx = 0; idx < n_rows; ++idx) {
        const T g = prob.tmp[idx] + prob.n[idx];
        const bool lower = prob.sides[idx] & kLowerSide;
        const bool upper = prob.sides[idx] & kUpperSide;
        const T res_lb = lower ? g - prob.lb[idx] - prob.t_l[idx] : T(0);
        const T res_ub = upper ? g - prob.ub[idx] + prob.t_u[idx] : T(0);
        prob.res_lb[idx] = res_lb;
        prob.res_ub[idx] = res_ub;
        abs_max(&r.ineq, &res_lb, 1);
        abs_max(&r.ineq, &res_ub, 1);
        if (lower || upper) abs_max(&r.norm_primal, &g, 1);
        // A bound whose side is masked still has to hold.
        const T off = std::max(lower ? T(0) : prob.lb[idx] - g,
                               upper ? T(0) : g - prob.ub[idx]);
        if (off > T(0)) abs_max(&r.ineq, &off, 1);
        const T comp_l = prob.lam_l[idx] * prob.t_l[idx],
                comp_u = prob.lam_u[idx] * prob.t_u[idx];
        abs_max(&r.comp, &comp_l, 1);
        abs_max(&r.comp, &comp_u, 1);
        sum += comp_l + comp_u;
    }
    r.gap = n_active > 0 ? sum / n_active : T(0);
    return r;
}

// Right-hand sides of the linearized complementarity conditions:
// lam t + (second_order ? dlam dt : 0) - target, with the step in
// dlam_*, dt_* (0 on inactive sides).
template <class T>
void SetComplementarity(const IpmProblemItem<T>& prob, T target,
                        bool second_order) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    for (int idx = 0; idx < n_rows; ++idx) {
        const T c2_l = second_order ? prob.dlam_l[idx] * prob.dt_l[idx] : T(0);
        const T c2_u = second_order ? prob.dlam_u[idx] * prob.dt_u[idx] : T(0);
        prob.comp_l[idx] =
            !(prob.sides[idx] & kLowerSide)
                ? T(0)
                : prob.lam_l[idx] * prob.t_l[idx] + c2_l - target;
        prob.comp_u[idx] =
            !(prob.sides[idx] & kUpperSide)
                ? T(0)
                : prob.lam_u[idx] * prob.t_u[idx] + c2_u - target;
    }
}

// weight = lam_l / t_l + lam_u / t_u per row, then Q_c, R_c, S_c.
template <class T>
void BuildQuadratic(const IpmProblemItem<T>& prob) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    for (int idx = 0; idx < n_rows; ++idx)
        prob.weight[idx] =
            prob.lam_l[idx] / prob.t_l[idx] + prob.lam_u[idx] / prob.t_u[idx];
    AugmentQuadratic(prob, prob.weight, T(0));
}

// q_c = res_x + M^T e, r_c = res_u + N^T e, with e the part of the step of
// lam_u - lam_l that does not depend on (dx, du). Overwrites the scratch buffer
// prob.tmp.
template <class T>
void BuildLinear(const IpmProblemItem<T>& prob) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (int idx = 0; idx < (horizon + 1) * n_c; ++idx)
        prob.tmp[idx] =
            (prob.comp_l[idx] + prob.lam_l[idx] * prob.res_lb[idx]) /
                prob.t_l[idx] -
            (prob.comp_u[idx] - prob.lam_u[idx] * prob.res_ub[idx]) /
                prob.t_u[idx];
    for (int k = 0; k <= horizon; ++k) {
        ConstVecMap<T> ek(prob.tmp + k * n_c, n_c);
        VecMap<T> qc(prob.qc + k * n_x, n_x);
        qc = ConstVecMap<T>(prob.res_x + k * n_x, n_x);
        qc.noalias() +=
            ConstMatMap<T>(prob.M + k * sz_cx, n_c, n_x).transpose() * ek;
        if (k == horizon) break;
        VecMap<T> rc(prob.rc + k * n_u, n_u);
        rc = ConstVecMap<T>(prob.res_u + k * n_u, n_u);
        rc.noalias() +=
            ConstMatMap<T>(prob.N + k * sz_cu, n_c, n_u).transpose() * ek;
    }
}

// Steps of the slacks and multipliers from (dx, du). Returns the largest step
// length in [0, 1] that keeps them nonnegative. Overwrites the scratch buffer
// prob.tmp.
template <class T>
T RecoverStep(const IpmProblemItem<T>& prob) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    ConstraintEval(prob, prob.dx, prob.du, prob.tmp);
    T alpha = T(1);
    for (int idx = 0; idx < n_rows; ++idx) {
        const T dg = prob.tmp[idx];
        const T dt_l =
            !(prob.sides[idx] & kLowerSide) ? T(0) : dg + prob.res_lb[idx];
        const T dt_u =
            !(prob.sides[idx] & kUpperSide) ? T(0) : -dg - prob.res_ub[idx];
        const T dlam_l = MultiplierStep(prob.lam_l[idx], prob.t_l[idx], dt_l,
                                        prob.comp_l[idx]);
        const T dlam_u = MultiplierStep(prob.lam_u[idx], prob.t_u[idx], dt_u,
                                        prob.comp_u[idx]);
        prob.dt_l[idx] = dt_l;
        prob.dt_u[idx] = dt_u;
        prob.dlam_l[idx] = dlam_l;
        prob.dlam_u[idx] = dlam_u;
        alpha = std::min(alpha, StepToBoundary(prob.t_l[idx], dt_l));
        alpha = std::min(alpha, StepToBoundary(prob.t_u[idx], dt_u));
        alpha = std::min(alpha, StepToBoundary(prob.lam_l[idx], dlam_l));
        alpha = std::min(alpha, StepToBoundary(prob.lam_u[idx], dlam_u));
    }
    return alpha;
}

// Mean of multiplier * slack after a step of length alpha.
template <class T>
T GapAfterStep(const IpmProblemItem<T>& prob, T alpha, int n_active) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    T sum = T(0);
    for (int idx = 0; idx < n_rows; ++idx)
        sum += (prob.lam_l[idx] + alpha * prob.dlam_l[idx]) *
                   (prob.t_l[idx] + alpha * prob.dt_l[idx]) +
               (prob.lam_u[idx] + alpha * prob.dlam_u[idx]) *
                   (prob.t_u[idx] + alpha * prob.dt_u[idx]);
    return n_active > 0 ? sum / n_active : T(0);
}

// Takes the step, then raises the multipliers and slacks of the active sides to
// their lower bounds.
template <class T>
void TakeStep(const IpmParameters<T>& params, const IpmProblemItem<T>& prob,
              T alpha) {
    const int horizon = prob.horizon;
    const int n_rows = (horizon + 1) * prob.n_c;
    const T lam_min = IpmFloor(params.lam_min), t_min = IpmFloor(params.t_min);
    auto axpy = [alpha](int len, const T* dv, T* v) {
        for (int j = 0; j < len; ++j) v[j] += alpha * dv[j];
    };
    axpy((horizon + 1) * prob.n_x, prob.dx, prob.x);
    axpy(horizon * prob.n_u, prob.du, prob.u);
    axpy((horizon + 1) * prob.n_x, prob.dmu, prob.mu);
    axpy(horizon * prob.n_h, prob.dnu, prob.nu);
    axpy(prob.n_h_K, prob.dnu_K, prob.nu_K);
    axpy(n_rows, prob.dlam_l, prob.lam_l);
    axpy(n_rows, prob.dlam_u, prob.lam_u);
    axpy(n_rows, prob.dt_l, prob.t_l);
    axpy(n_rows, prob.dt_u, prob.t_u);
    for (int idx = 0; idx < n_rows; ++idx) {
        if ((prob.sides[idx] & kLowerSide)) {
            prob.lam_l[idx] = std::max(prob.lam_l[idx], lam_min);
            prob.t_l[idx] = std::max(prob.t_l[idx], t_min);
        }
        if ((prob.sides[idx] & kUpperSide)) {
            prob.lam_u[idx] = std::max(prob.lam_u[idx], lam_min);
            prob.t_u[idx] = std::max(prob.t_u[idx], t_min);
        }
    }
}

// mask_equal_bounds: drops or restores sides of the rows with lb == ub. Returns
// the number of active sides.
template <class T>
int UpdateMasks(const IpmParameters<T>& params, const IpmProblemItem<T>& prob,
                int n_active) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    for (int idx = 0; idx < n_rows; ++idx)
        if (prob.lb[idx] == prob.ub[idx])
            n_active += UpdateEqualRowMask(params, &prob.lam_l[idx],
                                           &prob.lam_u[idx], &prob.t_l[idx],
                                           &prob.t_u[idx], &prob.sides[idx]);
    return n_active;
}

// One predictor-corrector iteration from the residuals res of the current
// iterate. Returns kRunning, or the reason why no step was taken.
template <class T>
IpmStatus Iterate(const IpmParameters<T>& params, const IpmProblemItem<T>& prob,
                  const RiccatiItem<T>& riccati, const IpmResiduals<T>& res,
                  int n_active) {
    // Predictor: aim at (almost) zero complementarity. Factorizes.
    const T tau_min = IpmTauMin(params);
    SetComplementarity(prob, tau_min, false);
    BuildQuadratic(prob);
    BuildLinear(prob);
    if (RiccatiFactorize<T>(riccati) != RiccatiStatus::kSuccess ||
        RiccatiSolve<T>(riccati) != RiccatiStatus::kSuccess)
        return IpmStatus::kFailed;
    T alpha = RecoverStep(prob);

    if (n_active > 0) {
        // Centering from the predicted reduction of the gap, and second-order
        // correction. Only q_c, r_c change: the factorization is reused.
        const T gap_aff = GapAfterStep(prob, alpha, n_active);
        const T ratio = gap_aff / res.gap;
        const T target = std::max(ratio * ratio * ratio * res.gap, tau_min);
        auto solve = [&](bool second_order) {
            SetComplementarity(prob, target, second_order);
            BuildLinear(prob);
            // Feasible, as in the predictor: the constraints have not changed.
            RiccatiSolve<T>(riccati);
            return RecoverStep(prob);
        };
        alpha = solve(true);
        // The correction can do harm far from the central path: center only.
        if (GapAfterStep(prob, alpha, n_active) >
            T(kIpmMaxCorrectorGap) * gap_aff)
            alpha = solve(false);
    }

    alpha = DampStep(alpha);
    if (alpha <= params.alpha_min) return IpmStatus::kMinStep;
    TakeStep(params, prob, alpha);
    return IpmStatus::kRunning;
}

template <class T>
void Run(const IpmParameters<T>& params, const IpmProblemBatched<T>& prob) {
    const size_t nb = prob.n_batch;

#pragma omp parallel if (nb > 1) num_threads(BatchThreads(nb))
    {
#pragma omp for schedule(dynamic)
        for (size_t i = 0; i < nb; ++i) {
            const IpmProblemItem<T> prob_i = prob.Item(i);
            // A view of the prob_i buffers: reads the Newton residuals and the
            // augmented cost, writes the step.
            const RiccatiItem<T> riccati_i = MakeRiccati(params, prob_i);

            int n_active = Initialize(params, prob_i);
            IpmStatus status = IpmStatus::kRunning;
            IpmResiduals<T> res;
            int it = 0;  // iterations performed
            while (true) {
                res = CalculateResiduals(prob_i, n_active);
                if (!IsFinite(res))
                    status = IpmStatus::kFailed;
                else if (IsConverged(params, res))
                    status = IpmStatus::kSolved;
                else if (it >= params.max_iter)
                    status = IpmStatus::kMaxIter;
                else
                    status = Iterate(params, prob_i, riccati_i, res, n_active);
                if (status != IpmStatus::kRunning) break;
                ++it;
                if (params.mask_equal_bounds)
                    n_active = UpdateMasks(params, prob_i, n_active);
            }

            *prob_i.iters = it;
            *prob_i.status = static_cast<int32_t>(status);
            *prob_i.r_stat = res.stat;
            *prob_i.r_eq = res.eq;
            *prob_i.r_ineq = res.ineq;
            *prob_i.r_comp = res.comp;
            *prob_i.gap = res.gap;
        }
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
