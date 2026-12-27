#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "bocqp/admm.h"
#include "bocqp/riccati.h"
#include "common/math_util.h"
#include "common/residuals.h"
#include "common/scaling_util.h"
#include "cpu/linalg.h"
#include "cpu/parallel.h"
#include "cpu/qp_common.h"
#include "cpu/riccati_single.h"
#include "cpu/scaling.h"

namespace bocqp {
namespace cpu {
namespace {

// Per-row penalty rho from rho_bar.
template <class T>
void RowRho(const AdmmParameters<T>& params, const AdmmProblemItem<T>& prob) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    const T rho_bar = *prob.rho_bar;
    for (int idx = 0; idx < n_rows; ++idx) {
        T v = rho_bar;
        if (params.row_scaling) {
            if (IsNegInf(prob.lb[idx]) && IsPosInf(prob.ub[idx]))
                v = params.rho_min;
            else if (prob.lb[idx] == prob.ub[idx])
                v = rho_bar * params.rho_eq_scale;
        }
        prob.rho[idx] = v;
    }
}

// Step 7: new rho_bar from the residuals of the current iterate, clamped to
// [rho_min, rho_max].
template <class T>
T AdmmUpdateRho(T rho_bar, const Residuals<T>& r,
                const AdmmParameters<T>& params) {
    const T tiny = T(1e-30);
    T v = rho_bar;
    if (params.rho_strategy == RhoStrategy::kResidualBalancing) {
        if (r.prim_ineq > params.rb_mu * r.dual)
            v = rho_bar * params.rb_tau;
        else if (r.dual > params.rb_mu * r.prim_ineq)
            v = rho_bar / params.rb_tau;
    } else if (params.rho_strategy == RhoStrategy::kOsqp) {
        const T p = r.prim_ineq / std::fmax(r.scale_prim_ineq, tiny);
        const T d = r.dual / std::fmax(r.scale_dual, tiny);
        const T f = std::sqrt(p / std::fmax(d, tiny));
        if (f > params.osqp_thr || f * params.osqp_thr < T(1)) v = rho_bar * f;
    }
    return std::fmin(std::fmax(v, params.rho_min), params.rho_max);
}

// q_c = q + M^T g - sigma x_prev
// r_c = r + N^T g - (sigma + riccati_gamma) u_prev, where the Riccati recursion
// adds riccati_gamma to R_c, so that both weights are proximal
// g = ksi - rho z per row [horizon+1, n_c], read from the scratch buffer
// prob.tmp (the caller fills it).
template <class T>
void AugmentLinear(const AdmmParameters<T>& params,
                   const AdmmProblemItem<T>& prob) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c;
    const T sigma = params.sigma, sigma_u = sigma + params.riccati_gamma;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (int k = 0; k <= horizon; ++k) {
        ConstVecMap<T> gk(prob.tmp + k * n_c, n_c);
        VecMap<T> qc(prob.qc + k * n_x, n_x);
        qc = ConstVecMap<T>(prob.q + k * n_x, n_x) -
             sigma * ConstVecMap<T>(prob.x_prev + k * n_x, n_x);
        qc.noalias() +=
            ConstMatMap<T>(prob.M + k * sz_cx, n_c, n_x).transpose() * gk;
        if (k == horizon) break;
        VecMap<T> rc(prob.rc + k * n_u, n_u);
        rc = ConstVecMap<T>(prob.r + k * n_u, n_u) -
             sigma_u * ConstVecMap<T>(prob.u_prev + k * n_u, n_u);
        rc.noalias() +=
            ConstMatMap<T>(prob.N + k * sz_cu, n_c, n_u).transpose() * gk;
    }
}

// x <- alpha x + (1 - alpha) x_prev, x_prev <- x.
template <class T>
void Relax(T a, int len, T* x, T* x_prev) {
    for (int idx = 0; idx < len; ++idx)
        x_prev[idx] = x[idx] = a * x[idx] + (T(1) - a) * x_prev[idx];
}

// Steps 4-5: relaxation of x, u and of the multipliers mu, nu against their
// *_prev buffers (which then hold the relaxed values), z projection onto
// [lb - n, ub - n], ksi update. w = M x + N u at the unrelaxed iterate
// (ConstraintEval), so zhat = alpha w + (1 - alpha) z_prev is the relaxed one.
template <class T>
void AdmmProjectUpdate(const AdmmParameters<T>& params,
                       const AdmmProblemItem<T>& prob, const T* w) {
    const int horizon = prob.horizon;
    const int n_rows = (horizon + 1) * prob.n_c;
    const T a = params.alpha;

    Relax(a, (horizon + 1) * prob.n_x, prob.x, prob.x_prev);
    Relax(a, horizon * prob.n_u, prob.u, prob.u_prev);
    Relax(a, (horizon + 1) * prob.n_x, prob.mu, prob.mu_prev);
    Relax(a, horizon * prob.n_h, prob.nu, prob.nu_prev);
    Relax(a, prob.n_h_K, prob.nu_K, prob.nu_K_prev);

    for (int idx = 0; idx < n_rows; ++idx) {
        const T zhat = a * w[idx] + (T(1) - a) * prob.z_prev[idx];
        const T lo = prob.lb[idx] - prob.n[idx],
                hi = prob.ub[idx] - prob.n[idx];
        T zn = zhat + prob.ksi[idx] / prob.rho[idx];
        zn = zn < lo ? lo : (zn > hi ? hi : zn);
        prob.ksi[idx] += prob.rho[idx] * (zhat - zn);
        prob.z[idx] = zn;
    }
}

// Step 6 at the relaxed iterate, in the units of the original problem.
// Overwrites the scratch buffer prob.tmp with M x + N u.
template <class T>
Residuals<T> IterateResiduals(const AdmmProblemItem<T>& prob) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    const T* w = prob.tmp;
    const T* z = prob.z;
    Residuals<T> r = CalculateResiduals(
        prob,
        KktPoint<T>{prob.x, prob.u, prob.mu, prob.nu, prob.nu_K, prob.ksi},
        KktOffsets<T>{prob.q, prob.r, prob.b, prob.d, prob.d_K}, prob.tmp);
    for (int idx = 0; idx < n_rows; ++idx) {
        const T f = T(1) / prob.scaling.c[idx];
        r.prim_ineq =
            std::max(r.prim_ineq, NanToInf(std::abs(w[idx] - z[idx]) * f));
        r.scale_prim_ineq =
            std::max(r.scale_prim_ineq,
                     f * std::max(std::abs(w[idx]), std::abs(z[idx])));
    }
    return r;
}

// Step 8: active-set mask (rows with lb == ub are always active, signed by
// ksi).
template <class T>
void AdmmActiveSet(const AdmmParameters<T>& params,
                   const AdmmProblemItem<T>& prob) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    const T* z = prob.z;
    const T* ksi = prob.ksi;
    for (int idx = 0; idx < n_rows; ++idx) {
        const T lo = prob.lb[idx] - prob.n[idx];
        const T hi = prob.ub[idx] - prob.n[idx];
        int8_t a = 0;
        if (prob.lb[idx] == prob.ub[idx])
            a = ksi[idx] >= T(0) ? 1 : -1;
        else if (z[idx] == hi && ksi[idx] > params.active_tol)
            a = 1;
        else if (z[idx] == lo && ksi[idx] < -params.active_tol)
            a = -1;
        prob.active[idx] = a;
    }
}

template <class T>
void Run(const AdmmParameters<T>& params, const AdmmProblem<T>& prob) {
    const size_t nb = prob.n_batch;
    const size_t H = prob.horizon;
    const size_t n_x = prob.n_x;
    const size_t n_u = prob.n_u;
    const size_t n_h = prob.n_h;
    const size_t n_c = prob.n_c;

#pragma omp parallel if (nb > 1) num_threads(BatchThreads(nb))
    {
#pragma omp for schedule(dynamic)
        for (size_t i = 0; i < nb; ++i) {
            const T inf = std::numeric_limits<T>::infinity();
            const int n_rows = static_cast<int>((H + 1) * n_c);
            bool rho_changed = true;

            // -------------- //
            // INITIALIZATION //
            // -------------- //
            const AdmmProblemItem<T> prob_i = prob.Item(i);

            // Ruiz equilibration. The *_prev buffers and tmp are free until
            // the copies below. From here on, prob_i is the scaled problem.
            Equilibrate(
                prob_i, params.ruiz_iters, /*scale_cost=*/false,
                KktRowNorms<T>{prob_i.x_prev, prob_i.u_prev, prob_i.mu_prev,
                               prob_i.nu_prev, prob_i.nu_K_prev, prob_i.tmp});
            if (params.ruiz_iters > 0)
                ScaleAdmmProblem(prob_i, ScalingDirection::kScale, 0, 1);

            // Update x, u, mu, nu_prev buffers (the warm start is the first
            // proximal point)
            std::copy_n(prob_i.x, (H + 1) * n_x, prob_i.x_prev);
            std::copy_n(prob_i.u, H * n_u, prob_i.u_prev);
            std::copy_n(prob_i.mu, (H + 1) * n_x, prob_i.mu_prev);
            std::copy_n(prob_i.nu, H * n_h, prob_i.nu_prev);
            std::copy_n(prob_i.nu_K, prob_i.n_h_K, prob_i.nu_K_prev);

            // Initialize rho. rho_bar lives in prob_i; <= 0 on entry means
            // "use params.rho_init".
            const T rho_bar0 =
                *prob_i.rho_bar > T(0) ? *prob_i.rho_bar : params.rho_init;
            *prob_i.rho_bar =
                std::min(std::max(rho_bar0, params.rho_min), params.rho_max);
            RowRho(params, prob_i);

            // Initialize residuals
            Residuals<T> res{inf, inf, inf, T(0), T(0), T(0), T(0)};

            // Initialize Riccati object: a view of the prob_i buffers, so it
            // sees every in-place update of the augmented cost (Qc..Sc) and
            // writes x, u, mu, nu in place.
            const RiccatiItem<T> riccati_i = MakeRiccati(params, prob_i);

            AdmmStatus status = AdmmStatus::kRunning;

            // ------------------- //
            // ADMM ITERATION LOOP //
            // ------------------- //
            int it = 1;  // read after the loop (iterations performed)
            for (; it <= params.max_iter; ++it) {
                // Quadratic terms (Qc, Rc, Sc) only change with rho
                if (rho_changed)
                    AugmentQuadratic(prob_i, prob_i.rho, params.sigma);

                // Scratch: tmp = ksi - rho z, consumed by AugmentLinear
                for (int idx = 0; idx < n_rows; ++idx) {
                    prob_i.tmp[idx] =
                        prob_i.ksi[idx] - prob_i.rho[idx] * prob_i.z[idx];
                    prob_i.z_prev[idx] = prob_i.z[idx];
                }

                // Linear terms (qc, rc) from tmp, x_prev, u_prev
                AugmentLinear(params, prob_i);

                RiccatiStatus lqr = RiccatiStatus::kSuccess;
                if (rho_changed) lqr = RiccatiFactorize<T>(riccati_i);
                rho_changed = false;
                if (lqr == RiccatiStatus::kSuccess)
                    lqr = RiccatiSolve<T>(riccati_i);
                if (lqr != RiccatiStatus::kSuccess) {
                    status = AdmmStatus::kFailed;
                    break;
                }

                // Scratch: tmp = M x + N u at the new iterate, consumed by
                // the relaxation / z projection / ksi update
                ConstraintEval(prob_i, prob_i.x, prob_i.u, prob_i.tmp);
                AdmmProjectUpdate(params, prob_i, prob_i.tmp);

                const bool check_termination =
                    it % params.check_convergence_every == 0 ||
                    it == params.max_iter;
                const bool update_rho =
                    params.rho_strategy != RhoStrategy::kFixed &&
                    it % params.rho_update_every == 0;

                if (!check_termination && !update_rho) continue;

                res = IterateResiduals(prob_i);

                if (!IsFinite(res)) {
                    status = AdmmStatus::kFailed;
                    break;
                }
                if (check_termination &&
                    IsConverged(params.abs_tol, params.rel_tol, res)) {
                    status = AdmmStatus::kSolved;
                    break;
                }

                if (update_rho) {
                    const T new_rho_bar =
                        AdmmUpdateRho(*prob_i.rho_bar, res, params);
                    if (new_rho_bar != *prob_i.rho_bar) {
                        *prob_i.rho_bar = new_rho_bar;
                        RowRho(params, prob_i);
                        rho_changed = true;
                    }
                }
            }
            if (status == AdmmStatus::kRunning) status = AdmmStatus::kMaxIter;

            // -------- //
            // FINALIZE //
            // -------- //
            // rho, rho_bar, x, u, mu, nu, ksi and z are already in prob_i.
            if (params.ruiz_iters > 0)
                ScaleAdmmProblem(prob_i, ScalingDirection::kUnscale, 0, 1);
            AdmmActiveSet(params, prob_i);
            *prob_i.iters = it > params.max_iter ? params.max_iter : it;
            *prob_i.status = static_cast<int32_t>(status);
            *prob_i.r_dual = res.dual;
            *prob_i.r_prim_eq = res.prim_eq;
            *prob_i.r_prim_ineq = res.prim_ineq;
        }
    }
}

}  // namespace
}  // namespace cpu

template <class T>
void Admm(const AdmmParameters<T>& params, const AdmmProblemBatched<T>& prob) {
    cpu::Run<T>(params, prob);
}

template <class T>
AdmmProblemBatched<T> MakeAdmmCpu(size_t n_batch, size_t horizon, size_t n_x,
                                  size_t n_u, size_t n_c, size_t n_h,
                                  size_t n_h_K) {
    if (n_h > n_x + n_u) throw std::invalid_argument("need n_h <= n_x + n_u");
    if (n_h_K > n_x) throw std::invalid_argument("need n_h_K <= n_x");
    // Value-initialized: every array starts as nullptr, so FreeAdmmCpu can
    // clean up after a failed allocation.
    AdmmProblemBatched<T> p{};
    p.n_batch = n_batch;
    p.horizon = horizon;
    p.n_x = n_x;
    p.n_u = n_u;
    p.n_h = n_h;
    p.n_h_K = n_h_K;
    p.n_c = n_c;
    try {
        ForEachAdmmArray(p, [](auto& ptr, size_t n) {
            using U =
                std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            ptr = n > 0 ? new U[n]() : nullptr;
        });
    } catch (...) {
        FreeAdmmCpu(p);
        throw;
    }
    return p;
}

template <class T>
void FreeAdmmCpu(AdmmProblemBatched<T>& p) {
    ForEachAdmmArray(p, [](auto& ptr, size_t) {
        delete[] ptr;
        ptr = nullptr;
    });
}

#define BOCQP_INST(T)                                            \
    template void Admm<T>(const AdmmParameters<T>&,              \
                          const AdmmProblemBatched<T>&);         \
    template AdmmProblemBatched<T> MakeAdmmCpu<T>(               \
        size_t, size_t, size_t, size_t, size_t, size_t, size_t); \
    template void FreeAdmmCpu<T>(AdmmProblemBatched<T>&);
BOCQP_INST(float)
BOCQP_INST(double)
#undef BOCQP_INST

}  // namespace bocqp
