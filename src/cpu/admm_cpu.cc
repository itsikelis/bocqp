#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "bsqp/admm.h"
#include "common/admm_item.h"
#include "common/checks.h"
#include "common/math_util.h"
#include "common/qp_item.h"
#include "cpu/qp_item.h"
#include "cpu/riccati_single.h"

namespace bsqp {
namespace cpu {
namespace {

// Per-row penalty from rho_bar.
template <class T>
void RowRho(const QpProblemSingle<T>& prob, int n_rows, T rho_bar,
            const AdmmParameters<T>& params, T* rho) {
    for (int idx = 0; idx < n_rows; ++idx) {
        T v = rho_bar;
        if (params.row_scaling) {
            if (IsNegInf(prob.lb[idx]) && IsPosInf(prob.ub[idx]))
                v = params.rho_min;
            else if (prob.lb[idx] == prob.ub[idx])
                v = rho_bar * params.rho_eq_scale;
        }
        rho[idx] = v;
    }
}

// x <- alpha x + (1 - alpha) x_prev, x_prev <- x.
template <class T>
void Relax(T a, int len, T* x, T* x_prev) {
    for (int idx = 0; idx < len; ++idx)
        x_prev[idx] = x[idx] = a * x[idx] + (T(1) - a) * x_prev[idx];
}

// Steps 4-5: relaxation (of dx, du and of the multipliers mu, nu), z
// projection, ksi update. w = M dx_hat + N du_hat.
template <class T>
void AdmmProjectUpdate(const QpProblemSingle<T>& prob,
                       const AdmmSolutionSingle<T>& sol,
                       const AdmmParameters<T>& params, const T* z_prev,
                       const T* w, T* dx_prev, T* du_prev, T* mu_prev,
                       T* nu_prev) {
    const int horizon = prob.horizon, n_rows = (horizon + 1) * prob.n_c,
              n_h = prob.n_h;
    const T a = params.alpha;
    const T* rho = sol.rho;
    T *z = sol.z, *ksi = sol.ineq_mult;
    Relax(a, (horizon + 1) * prob.n_x, sol.dx, dx_prev);
    Relax(a, horizon * prob.n_u, sol.du, du_prev);
    Relax(a, (horizon + 1) * prob.n_x, sol.mu, mu_prev);
    Relax(a, horizon * n_h, sol.nu, nu_prev);
    for (int idx = 0; idx < n_rows; ++idx) {
        const T zhat = a * w[idx] + (T(1) - a) * z_prev[idx];
        const T lo = prob.lb[idx] - prob.n[idx],
                hi = prob.ub[idx] - prob.n[idx];
        T zn = zhat + ksi[idx] / rho[idx];
        zn = zn < lo ? lo : (zn > hi ? hi : zn);
        ksi[idx] += rho[idx] * (zhat - zn);
        z[idx] = zn;
    }
}

// Step 6 at the relaxed iterate (Residuals has the definitions).
template <class T>
Residuals<T> AdmmResiduals(const AdmmParameters<T>& params,
                           const QpProblemSingle<T>& prob,
                           const AdmmSolutionSingle<T>& sol, T* tmp) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    const T* z = sol.z;
    ConstraintEval(prob, sol.dx, sol.du, tmp);
    Residuals<T> r{T(0), T(0), T(0), T(0)};
    for (int idx = 0; idx < n_rows; ++idx) {
        r.r_prim = std::max(r.r_prim, NanToInf(std::abs(tmp[idx] - z[idx])));
        r.norm_p =
            std::max(r.norm_p, std::max(std::abs(tmp[idx]), std::abs(z[idx])));
    }
    const Stationarity<T> st = QpStationarity<T>(params, prob, sol);
    r.r_dual = st.res;
    r.norm_d = st.norm;
    return r;
}

// Step 8: active-set mask (rows with lb == ub are always active, signed by
// ksi).
template <class T>
void AdmmFinalize(const QpProblemSingle<T>& prob, int n_rows,
                  const AdmmParameters<T>& params,
                  const AdmmSolutionSingle<T>& sol) {
    const T *z = sol.z, *ksi = sol.ineq_mult;
    for (int idx = 0; idx < n_rows; ++idx) {
        const T lo = prob.lb[idx] - prob.n[idx],
                hi = prob.ub[idx] - prob.n[idx];
        int8_t a = 0;
        if (prob.lb[idx] == prob.ub[idx])
            a = ksi[idx] >= T(0) ? 1 : -1;
        else if (z[idx] == hi && ksi[idx] > params.active_tol)
            a = 1;
        else if (z[idx] == lo && ksi[idx] < -params.active_tol)
            a = -1;
        sol.active[idx] = a;
    }
}

template <class T>
void Run(const AdmmParameters<T>& params, const AdmmProblem<T>& prob) {
    const int n_h = prob.n_h;
    const size_t nb = prob.n_batch;
    const size_t H = prob.horizon;
    const size_t n_x = prob.n_x;
    const size_t n_u = prob.n_u;
    const size_t n_c = prob.n_c;
    const size_t n_ext = n_u + n_h;

#pragma omp parallel
    {
#pragma omp for schedule(dynamic)
        for (size_t i = 0; i < nb; ++i) {
            const int n_rows = static_cast<int>((H + 1) * n_c);

            const AdmmProblemSingle<T> prob_i = prob.AtBatchIdx(i);

            T* z = prob_i.z;
            T* rho = prob_i.rho;
            T* ksi = prob_i.ksi;

            // Update dx, du, mu, nu_prev buffers
            std::copy(prob_i.dx, prob_i.dx + dx_prev.size(), dx_prev.begin());
            std::copy(prob_i.du, prob_i.du + du_prev.size(), du_prev.begin());
            std::copy(prob_i.mu, prob_i.mu + mu_prev.size(), mu_prev.begin());
            if (n_h > 0)
                std::copy(sol_i.nu, sol_i.nu + nu_prev.size(), nu_prev.begin());

            T rho_bar = *sol_i.rho_bar > T(0) ? *sol_i.rho_bar : params.rho0;
            rho_bar =
                std::min(std::max(rho_bar, params.rho_min), params.rho_max);
            RowRho(prob_i, n_rows, rho_bar, params, rho);

            QpStatus status = QpStatus::kRunning;
            const T inf = std::numeric_limits<T>::infinity();
            Residuals<T> res{inf, inf, T(0), T(0)};
            bool rho_changed = true;
            int it = 1;
            for (; it <= params.max_iter; ++it) {
                if (rho_changed)
                    AugmentQuadratic(prob_i, rho, params.sigma, aug);
                for (int idx = 0; idx < n_rows; ++idx) {
                    tmp[idx] = ksi[idx] - rho[idx] * z[idx];
                    z_prev[idx] = z[idx];
                }
                AugmentLinear(prob_i, tmp.data(), params.sigma, dx_prev.data(),
                              du_prev.data(), aug);

                if (rho_changed || params.lqr_mode == LqrMode::kFull)
                    RiccatiBackwardItem<T>(lqr_i);
                else
                    RiccatiBackwardLinearItem<T>(lqr_i);
                rho_changed = false;
                RiccatiForwardItem<T>(lqr_i);

                ConstraintEval(prob_i, sol_i.dx, sol_i.du, tmp.data());
                AdmmProjectUpdate<T>(prob_i, sol_i, params, z_prev.data(),
                                     tmp.data(), dx_prev.data(), du_prev.data(),
                                     mu_prev.data(), nu_prev.data());

                const bool check =
                    it % params.check_every == 0 || it == params.max_iter;
                const bool update =
                    params.rho_strategy != RhoStrategy::kFixed &&
                    it % params.rho_update_every == 0;
                if (!check && !update) continue;
                res = AdmmResiduals<T>(params, prob_i, sol_i, tmp.data());
                if (std::isinf(res.r_prim) || std::isinf(res.r_dual)) {
                    status = QpStatus::kFailed;
                    break;
                }
                if (check &&
                    res.r_prim <=
                        params.eps_abs + params.eps_rel * res.norm_p &&
                    res.r_dual <=
                        params.eps_abs + params.eps_rel * res.norm_d) {
                    status = QpStatus::kSolved;
                    break;
                }
                if (update) {
                    const T new_rho = AdmmUpdateRho(rho_bar, res, params);
                    if (new_rho != rho_bar) {
                        rho_bar = new_rho;
                        RowRho(prob_i, n_rows, rho_bar, params, rho);
                        rho_changed = true;
                    }
                }
            }
            if (status == QpStatus::kRunning) status = QpStatus::kMaxIter;

            AdmmFinalize(prob_i, n_rows, params, sol_i);
            *sol_i.iters = it > params.max_iter ? params.max_iter : it;
            *sol_i.status = static_cast<int32_t>(status);
            *sol_i.r_prim = res.r_prim;
            *sol_i.r_dual = res.r_dual;
            *sol_i.rho_bar = rho_bar;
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
                                  size_t n_u, size_t n_c, size_t n_h) {
    if (n_h > n_u) throw std::invalid_argument("need n_h <= n_u");
    // Value-initialized: every array starts as nullptr, so FreeAdmmCpu can
    // clean up after a failed allocation.
    AdmmProblemBatched<T> p{};
    p.n_batch = n_batch;
    p.horizon = horizon;
    p.n_x = n_x;
    p.n_u = n_u;
    p.n_h = n_h;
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

#define BSQP_INST(T)                                                       \
    template void Admm<T>(const AdmmParameters<T>&,                        \
                          const AdmmProblemBatched<T>&);                   \
    template AdmmProblemBatched<T> MakeAdmmCpu<T>(size_t, size_t, size_t,  \
                                                  size_t, size_t, size_t); \
    template void FreeAdmmCpu<T>(AdmmProblemBatched<T>&);
BSQP_INST(float)
BSQP_INST(double)
#undef BSQP_INST

}  // namespace bsqp
