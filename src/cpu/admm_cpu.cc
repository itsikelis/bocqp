#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "bsqp/admm.h"
#include "cpu/qp_item.h"
#include "eq_check.h"

namespace bsqp {
namespace cpu {
namespace {

template <class T>
struct Residuals {
    T r_prim, r_dual, norm_p, norm_d;
};

template <class T>
T NanToInf(T v) {
    return std::isnan(v) ? std::numeric_limits<T>::infinity() : v;
}

// Per-row penalty from rho_bar.
template <class T>
void RowRho(const QpProblemSingle<T>& prob, int n_rows, T rho_bar,
            const AdmmParameters<T>& params, T* rho) {
    for (int idx = 0; idx < n_rows; ++idx) {
        T v = rho_bar;
        if (params.row_scaling) {
            if (std::isinf(prob.lb[idx]) && prob.lb[idx] < 0 &&
                std::isinf(prob.ub[idx]) && prob.ub[idx] > 0)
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
// projection, xi update. w = M dx_hat + N du_hat.
template <class T, bool has_eq>
void AdmmProjectUpdate(const QpProblemSingle<T>& prob,
                       const AdmmSolutionSingle<T>& sol,
                       const AdmmParameters<T>& params, const T* z_prev,
                       const T* w, T* dx_prev, T* du_prev, T* mu_prev,
                       T* nu_prev) {
    const int horizon = prob.horizon, n_rows = (horizon + 1) * prob.n_c,
              n_h = has_eq ? prob.n_h : 0;
    const T a = params.alpha;
    const T* rho = sol.rho;
    T *z = sol.z, *xi = sol.ineq_mult;
    Relax(a, (horizon + 1) * prob.n_x, sol.dx, dx_prev);
    Relax(a, horizon * prob.n_u, sol.du, du_prev);
    Relax(a, (horizon + 1) * prob.n_x, sol.mu, mu_prev);
    Relax(a, horizon * n_h, sol.nu, nu_prev);
    for (int idx = 0; idx < n_rows; ++idx) {
        const T zhat = a * w[idx] + (T(1) - a) * z_prev[idx];
        const T lo = prob.lb[idx] - prob.n[idx],
                hi = prob.ub[idx] - prob.n[idx];
        T zn = zhat + xi[idx] / rho[idx];
        zn = zn < lo ? lo : (zn > hi ? hi : zn);
        xi[idx] += rho[idx] * (zhat - zn);
        z[idx] = zn;
    }
}

// Step 6 at the relaxed iterate (see the CUDA version for definitions).
template <class T, bool has_eq>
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
    const Stationarity<T> st = QpStationarity<T, has_eq>(params, prob, sol);
    r.r_dual = st.res;
    r.norm_d = st.norm;
    return r;
}

// Step 7: new rho_bar.
template <class T>
T AdmmUpdateRho(T rho_bar, const Residuals<T>& r,
                const AdmmParameters<T>& params) {
    const T tiny = T(1e-30);
    T v = rho_bar;
    if (params.rho_strategy == RhoStrategy::kResidualBalancing) {
        if (r.r_prim > params.rb_mu * r.r_dual)
            v = rho_bar * params.rb_tau;
        else if (r.r_dual > params.rb_mu * r.r_prim)
            v = rho_bar / params.rb_tau;
    } else if (params.rho_strategy == RhoStrategy::kOsqp) {
        const T p = r.r_prim / std::max(r.norm_p, tiny);
        const T d = r.r_dual / std::max(r.norm_d, tiny);
        const T f = std::sqrt(p / std::max(d, tiny));
        if (f > params.osqp_thr || f * params.osqp_thr < T(1)) v = rho_bar * f;
    }
    return std::min(std::max(v, params.rho_min), params.rho_max);
}

// Step 8: active-set mask (rows with lb == ub are always active, signed by xi).
template <class T>
void AdmmFinalize(const QpProblemSingle<T>& prob, int n_rows,
                  const AdmmParameters<T>& params,
                  const AdmmSolutionSingle<T>& sol) {
    const T *z = sol.z, *xi = sol.ineq_mult;
    for (int idx = 0; idx < n_rows; ++idx) {
        const T lo = prob.lb[idx] - prob.n[idx],
                hi = prob.ub[idx] - prob.n[idx];
        int8_t a = 0;
        if (prob.lb[idx] == prob.ub[idx])
            a = xi[idx] >= T(0) ? 1 : -1;
        else if (z[idx] == hi && xi[idx] > params.active_tol)
            a = 1;
        else if (z[idx] == lo && xi[idx] < -params.active_tol)
            a = -1;
        sol.active[idx] = a;
    }
}

template <class T, bool has_eq>
void Run(const AdmmParameters<T>& params, const AdmmProblem<T>& prob,
         const AdmmSolution<T>& sol) {
    const int n_h = has_eq ? prob.n_h : 0;
    const size_t nb = prob.n_batch, H = prob.horizon, n_x = prob.n_x,
                 n_u = prob.n_u, n_c = prob.n_c;
    // Batch-level augmented cost, indexed by AtBatchIdx on MakeAugProblem().
    std::vector<T> Qc(nb * (H + 1) * n_x * n_x), qc(nb * (H + 1) * n_x),
        Rc(nb * H * n_u * n_u), rc(nb * H * n_u), Sc(nb * H * n_u * n_x);
    const AugBuffers<T> aug_all{Qc.data(), qc.data(), Rc.data(), rc.data(),
                                Sc.data()};
    const LqrProblem<T> aug_prob = MakeAugProblem(prob, aug_all);

    // Inner LQR outputs that are not part of the QP solution; Ku, P are read
    // back by RiccatiLinearBackwardSingle.

    std::vector<T> Ku(nb * H * n_u * n_x);
    std::vector<T> ku(nb * H * n_u);
    std::vector<T> P(nb * (H + 1) * n_x * n_x);
    std::vector<T> p(nb * (H + 1) * n_x);
    std::vector<T> Knu(nb * H * n_h * n_x);
    std::vector<T> knu(nb * H * n_h);

    // Temporary buffer to generate const lqr_sol
    LqrSolution<T> lqr_buf{};

    lqr_buf.Ku = Ku.data();
    lqr_buf.ku = ku.data();
    lqr_buf.P = P.data();
    lqr_buf.p = p.data();
    lqr_buf.Knu = Knu.data();
    lqr_buf.knu = knu.data();

    const LqrSolution<T> lqr_sol = MakeLqrSolution(sol, lqr_buf);

#pragma omp parallel
    {
        const int n_ext = static_cast<int>(n_u) + n_h;
        std::vector<unsigned char> riccati_slice(
            RiccatiState<T>::Bytes(n_x, n_u, n_ext, false));
        std::vector<T> riccati_fac(H * n_ext * n_ext);
        std::vector<int> riccati_piv(H * n_ext);
        const RiccatiState<T> state(riccati_slice.data(), n_x, n_u, n_ext,
                                    riccati_fac.data(), riccati_piv.data());
        std::vector<T> dx_prev((H + 1) * n_x), du_prev(H * n_u),
            mu_prev((H + 1) * n_x), nu_prev(H * n_h), z_prev((H + 1) * n_c),
            tmp((H + 1) * n_c);

#pragma omp for schedule(dynamic)
        for (size_t i = 0; i < nb; ++i) {
            const int n_rows = static_cast<int>((H + 1) * n_c);

            const QpProblemSingle<T> prob_i = prob.AtBatchIdx(i);
            const AdmmSolutionSingle<T> sol_i = sol.AtBatchIdx(prob, i);
            const LqrProblemSingle<T> aug_i = aug_prob.AtBatchIdx(i);
            const LqrSolutionSingle<T> lqr_i = lqr_sol.AtBatchIdx(aug_prob, i);
            const AugBuffers<T> aug = aug_all.AtBatchIdx(prob, i);

            T* z = sol_i.z;
            T* rho = sol_i.rho;
            T* xi = sol_i.ineq_mult;

            std::copy(sol_i.dx, sol_i.dx + dx_prev.size(), dx_prev.begin());
            std::copy(sol_i.du, sol_i.du + du_prev.size(), du_prev.begin());
            std::copy(sol_i.mu, sol_i.mu + mu_prev.size(), mu_prev.begin());
            if constexpr (has_eq)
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
                    tmp[idx] = xi[idx] - rho[idx] * z[idx];
                    z_prev[idx] = z[idx];
                }
                AugmentLinear(prob_i, tmp.data(), params.sigma, dx_prev.data(),
                              du_prev.data(), aug);

                if (rho_changed || params.lqr_mode == LqrMode::kFull)
                    RiccatiBackwardSingle<T, has_eq>(params.lqr, aug_i, lqr_i,
                                                     state);
                else
                    RiccatiLinearBackwardSingle<T, has_eq>(aug_i, lqr_i, state);
                rho_changed = false;
                RiccatiForwardSingle<T, has_eq>(aug_i, lqr_i);

                ConstraintEval(prob_i, sol_i.dx, sol_i.du, tmp.data());
                AdmmProjectUpdate<T, has_eq>(prob_i, sol_i, params,
                                             z_prev.data(), tmp.data(),
                                             dx_prev.data(), du_prev.data(),
                                             mu_prev.data(), nu_prev.data());

                const bool check =
                    it % params.check_every == 0 || it == params.max_iter;
                const bool update =
                    params.rho_strategy != RhoStrategy::kFixed &&
                    it % params.rho_update_every == 0;
                if (!check && !update) continue;
                res =
                    AdmmResiduals<T, has_eq>(params, prob_i, sol_i, tmp.data());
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
void AdmmCpu(const AdmmParameters<T>& params, const AdmmProblem<T>& prob,
             const AdmmSolution<T>& sol) {
    cpu::Run<T, false>(params, prob, sol);
}

template <class T>
void AdmmEqCpu(const AdmmParameters<T>& params, const AdmmProblem<T>& prob,
               const AdmmSolution<T>& sol) {
    CheckEq(prob, sol);
    cpu::Run<T, true>(params, prob, sol);
}

#define BSQP_INST(T)                                                          \
    template void AdmmCpu<T>(const AdmmParameters<T>&, const AdmmProblem<T>&, \
                             const AdmmSolution<T>&);                         \
    template void AdmmEqCpu<T>(const AdmmParameters<T>&,                      \
                               const AdmmProblem<T>&, const AdmmSolution<T>&);
BSQP_INST(float)
BSQP_INST(double)
#undef BSQP_INST

}  // namespace bsqp
