#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "cpu/qp_item.h"
#include "diffsqp/admm.h"
#include "eq_check.h"

namespace diffsqp {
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
void RowRho(const IneqItem<T>& c, int n_rows, T rho_bar,
            const AdmmSettings<T>& s, T* rho) {
    for (int idx = 0; idx < n_rows; ++idx) {
        T v = rho_bar;
        if (s.row_scaling) {
            if (std::isinf(c.lb[idx]) && c.lb[idx] < 0 &&
                std::isinf(c.ub[idx]) && c.ub[idx] > 0)
                v = s.rho_min;
            else if (c.lb[idx] == c.ub[idx])
                v = rho_bar * s.rho_eq_scale;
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
template <class T>
void AdmmProjectUpdate(const LqrProblem<T>& prob, const Item<T>& item,
                       const EqItem<T>& eq, const IneqItem<T>& c,
                       const AdmmSettings<T>& s, const T* rho, const T* z_prev,
                       const T* w, T* z, T* xi, T* dx_prev, T* du_prev,
                       T* mu_prev, T* nu_prev) {
    const int horizon = prob.horizon, n_rows = horizon * c.n_c;
    const T a = s.alpha;
    Relax(a, horizon * prob.n_x, item.dx, dx_prev);
    Relax(a, (horizon - 1) * prob.n_u, item.du, du_prev);
    Relax(a, horizon * prob.n_x, item.mu, mu_prev);
    Relax(a, (horizon - 1) * eq.n_h, eq.nu, nu_prev);
    for (int idx = 0; idx < n_rows; ++idx) {
        const T zhat = a * w[idx] + (T(1) - a) * z_prev[idx];
        const T lo = c.lb[idx] - c.n[idx], hi = c.ub[idx] - c.n[idx];
        T zn = zhat + xi[idx] / rho[idx];
        zn = zn < lo ? lo : (zn > hi ? hi : zn);
        xi[idx] += rho[idx] * (zhat - zn);
        z[idx] = zn;
    }
}

// Step 6 at the relaxed iterate (see the CUDA version for definitions).
template <class T, bool has_eq>
Residuals<T> AdmmResiduals(const LqrParameters<T>& params,
                           const LqrProblem<T>& prob, const Item<T>& nom,
                           const Item<T>& item, const EqItem<T>& eq,
                           const IneqItem<T>& c, const T* z, const T* xi,
                           T* tmp) {
    const int n_rows = prob.horizon * c.n_c;
    ConstraintEval(prob, c, item.dx, item.du, tmp);
    Residuals<T> r{T(0), T(0), T(0), T(0)};
    for (int idx = 0; idx < n_rows; ++idx) {
        r.r_prim = std::max(r.r_prim, NanToInf(std::abs(tmp[idx] - z[idx])));
        r.norm_p =
            std::max(r.norm_p, std::max(std::abs(tmp[idx]), std::abs(z[idx])));
    }
    const Stationarity<T> st = QpStationarity<T, has_eq>(
        params, prob, nom, eq, c, item.dx, item.du, item.mu, eq.nu, xi);
    r.r_dual = st.res;
    r.norm_d = st.norm;
    return r;
}

// Step 7: new rho_bar.
template <class T>
T AdmmUpdateRho(T rho_bar, const Residuals<T>& r, const AdmmSettings<T>& s) {
    const T tiny = T(1e-30);
    T v = rho_bar;
    if (s.rho_strategy == RhoStrategy::kResidualBalancing) {
        if (r.r_prim > s.rb_mu * r.r_dual)
            v = rho_bar * s.rb_tau;
        else if (r.r_dual > s.rb_mu * r.r_prim)
            v = rho_bar / s.rb_tau;
    } else if (s.rho_strategy == RhoStrategy::kOsqp) {
        const T p = r.r_prim / std::max(r.norm_p, tiny);
        const T d = r.r_dual / std::max(r.norm_d, tiny);
        const T f = std::sqrt(p / std::max(d, tiny));
        if (f > s.osqp_thr || f * s.osqp_thr < T(1)) v = rho_bar * f;
    }
    return std::min(std::max(v, s.rho_min), s.rho_max);
}

// Step 8: active-set mask (rows with lb == ub are always active, signed by xi).
template <class T>
void AdmmFinalize(const IneqItem<T>& c, int n_rows, const AdmmSettings<T>& s,
                  const T* z, const T* xi, int8_t* active) {
    for (int idx = 0; idx < n_rows; ++idx) {
        const T lo = c.lb[idx] - c.n[idx], hi = c.ub[idx] - c.n[idx];
        int8_t a = 0;
        if (c.lb[idx] == c.ub[idx])
            a = xi[idx] >= T(0) ? 1 : -1;
        else if (z[idx] == hi && xi[idx] > s.active_tol)
            a = 1;
        else if (z[idx] == lo && xi[idx] < -s.active_tol)
            a = -1;
        active[idx] = a;
    }
}

template <class T, bool has_eq>
void Run(const LqrParameters<T>& params, const LqrProblem<T>& prob,
         const InequalityConstraints<T>& cons, const AdmmSettings<T>& s,
         const LqrSolution<T>& sol, const QpSolution<T>& qp,
         const AdmmState<T>& st) {
    const int n_h = has_eq ? prob.n_h : 0;
    const size_t nb = prob.n_batch, H = prob.horizon, n_x = prob.n_x,
                 n_u = prob.n_u, n_c = cons.n_c;
    // Batch-level augmented cost so that Item<T> on MakeAugProblem() indexes it
    // unchanged.
    std::vector<T> Qc(nb * H * n_x * n_x), qc(nb * H * n_x),
        Rc(nb * (H - 1) * n_u * n_u), rc(nb * (H - 1) * n_u),
        Sc(nb * (H - 1) * n_u * n_x);
    const AugBuffers<T> aug_all{Qc.data(), qc.data(), Rc.data(), rc.data(),
                                Sc.data()};
    const LqrProblem<T> aug_prob = MakeAugProblem(prob, aug_all);

#pragma omp parallel
    {
        const int n_ext = static_cast<int>(n_u) + n_h;
        std::vector<unsigned char> riccati_slice(
            RiccatiState<T>::Bytes(n_x, n_u, n_ext, false));
        std::vector<T> riccati_fac((H - 1) * n_ext * n_ext);
        std::vector<int> riccati_piv((H - 1) * n_ext);
        const RiccatiState<T> state(riccati_slice.data(), n_x, n_u, n_ext,
                                    riccati_fac.data(), riccati_piv.data());
        std::vector<T> dx_prev(H * n_x), du_prev((H - 1) * n_u),
            mu_prev(H * n_x), nu_prev((H - 1) * n_h), z_prev(H * n_c),
            tmp(H * n_c);

#pragma omp for schedule(dynamic)
        for (size_t i = 0; i < prob.n_batch; ++i) {
            const int n_rows = static_cast<int>(H * n_c);
            const Item<T> nom(prob, sol, i), item(aug_prob, sol, i);
            EqItem<T> eq;
            if constexpr (has_eq) eq = EqItem<T>(prob, sol, i);
            const LqrProblemSingle<T> aug_i = aug_prob.AtBatchIdx(i);
            const LqrSolutionSingle<T> sol_i = sol.AtBatchIdx(prob, i);
            const IneqItem<T> c(cons, prob, i);
            const AugBuffers<T> aug = aug_all.ForItem(prob, i);
            T *z = st.z + i * n_rows, *rho = st.rho + i * n_rows,
              *xi = qp.ineq_mult + i * n_rows;

            std::copy(item.dx, item.dx + dx_prev.size(), dx_prev.begin());
            std::copy(item.du, item.du + du_prev.size(), du_prev.begin());
            std::copy(item.mu, item.mu + mu_prev.size(), mu_prev.begin());
            if constexpr (has_eq)
                std::copy(eq.nu, eq.nu + nu_prev.size(), nu_prev.begin());
            T rho_bar = st.rho_bar[i] > T(0) ? st.rho_bar[i] : s.rho0;
            rho_bar = std::min(std::max(rho_bar, s.rho_min), s.rho_max);
            RowRho(c, n_rows, rho_bar, s, rho);

            QpStatus status = QpStatus::kRunning;
            const T inf = std::numeric_limits<T>::infinity();
            Residuals<T> res{inf, inf, T(0), T(0)};
            bool rho_changed = true;
            int it = 1;
            for (; it <= s.max_iter; ++it) {
                if (rho_changed)
                    AugmentQuadratic(prob, nom, c, rho, s.sigma, aug);
                for (int idx = 0; idx < n_rows; ++idx) {
                    tmp[idx] = xi[idx] - rho[idx] * z[idx];
                    z_prev[idx] = z[idx];
                }
                AugmentLinear(prob, nom, c, tmp.data(), s.sigma, dx_prev.data(),
                              du_prev.data(), aug);

                if (rho_changed || s.lqr_mode == LqrMode::kFull)
                    RiccatiBackwardSingle<T, has_eq>(params, aug_i, sol_i,
                                                     state);
                else
                    RiccatiLinearBackwardSingle<T, has_eq>(aug_i, sol_i, state);
                rho_changed = false;
                RiccatiForwardSingle<T, has_eq>(aug_i, sol_i);

                ConstraintEval(prob, c, item.dx, item.du, tmp.data());
                AdmmProjectUpdate(prob, item, eq, c, s, rho, z_prev.data(),
                                  tmp.data(), z, xi, dx_prev.data(),
                                  du_prev.data(), mu_prev.data(),
                                  nu_prev.data());

                const bool check = it % s.check_every == 0 || it == s.max_iter;
                const bool update = s.rho_strategy != RhoStrategy::kFixed &&
                                    it % s.rho_update_every == 0;
                if (!check && !update) continue;
                res = AdmmResiduals<T, has_eq>(params, prob, nom, item, eq, c,
                                               z, xi, tmp.data());
                if (std::isinf(res.r_prim) || std::isinf(res.r_dual)) {
                    status = QpStatus::kFailed;
                    break;
                }
                if (check && res.r_prim <= s.eps_abs + s.eps_rel * res.norm_p &&
                    res.r_dual <= s.eps_abs + s.eps_rel * res.norm_d) {
                    status = QpStatus::kSolved;
                    break;
                }
                if (update) {
                    const T new_rho = AdmmUpdateRho(rho_bar, res, s);
                    if (new_rho != rho_bar) {
                        rho_bar = new_rho;
                        RowRho(c, n_rows, rho_bar, s, rho);
                        rho_changed = true;
                    }
                }
            }
            if (status == QpStatus::kRunning) status = QpStatus::kMaxIter;

            AdmmFinalize(c, n_rows, s, z, xi, qp.active + i * n_rows);
            qp.iters[i] = it > s.max_iter ? s.max_iter : it;
            qp.status[i] = static_cast<int32_t>(status);
            qp.r_prim[i] = res.r_prim;
            qp.r_dual[i] = res.r_dual;
            st.rho_bar[i] = rho_bar;
        }
    }
}

}  // namespace
}  // namespace cpu

template <class T>
void AdmmCpu(const LqrParameters<T>& params, const LqrProblem<T>& prob,
             const InequalityConstraints<T>& cons, const AdmmSettings<T>& s,
             const LqrSolution<T>& sol, const QpSolution<T>& qp,
             const AdmmState<T>& st) {
    cpu::Run<T, false>(params, prob, cons, s, sol, qp, st);
}

template <class T>
void AdmmEqCpu(const LqrParameters<T>& params, const LqrProblem<T>& prob,
               const InequalityConstraints<T>& cons, const AdmmSettings<T>& s,
               const LqrSolution<T>& sol, const QpSolution<T>& qp,
               const AdmmState<T>& st) {
    CheckEq(prob, sol);
    cpu::Run<T, true>(params, prob, cons, s, sol, qp, st);
}

#define DIFFSQP_INST(T)                                                       \
    template void AdmmCpu<T>(const LqrParameters<T>&, const LqrProblem<T>&,   \
                             const InequalityConstraints<T>&,                 \
                             const AdmmSettings<T>&, const LqrSolution<T>&,   \
                             const QpSolution<T>&, const AdmmState<T>&);      \
    template void AdmmEqCpu<T>(const LqrParameters<T>&, const LqrProblem<T>&, \
                               const InequalityConstraints<T>&,               \
                               const AdmmSettings<T>&, const LqrSolution<T>&, \
                               const QpSolution<T>&, const AdmmState<T>&);
DIFFSQP_INST(float)
DIFFSQP_INST(double)
#undef DIFFSQP_INST

}  // namespace diffsqp
