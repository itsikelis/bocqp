#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "bsqp/admm.h"
#include "bsqp/riccati.h"
#include "common/math_util.h"
#include "cpu/linalg.h"
#include "cpu/riccati_single.h"

namespace bsqp {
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
        if (r.r_prim > params.rb_mu * r.r_dual)
            v = rho_bar * params.rb_tau;
        else if (r.r_dual > params.rb_mu * r.r_prim)
            v = rho_bar / params.rb_tau;
    } else if (params.rho_strategy == RhoStrategy::kOsqp) {
        const T p = r.r_prim / std::fmax(r.norm_p, tiny);
        const T d = r.r_dual / std::fmax(r.norm_d, tiny);
        const T f = std::sqrt(p / std::fmax(d, tiny));
        if (f > params.osqp_thr || f * params.osqp_thr < T(1)) v = rho_bar * f;
    }
    return std::fmin(std::fmax(v, params.rho_min), params.rho_max);
}

// out += L^T diag(w) Rt, with L [n_c, n_l], Rt [n_c, n_r] and out [n_l, n_r]
// row-major. Each entry is summed over the n_c rows on its own, so there is no
// intermediate diag(w) Rt (Eigen would put it in a heap temporary).
template <class T>
void AddWeightedGram(const T* L, const T* w, const T* Rt, int n_c, int n_l,
                     int n_r, T* out) {
    for (int i = 0; i < n_l; ++i) {
        for (int j = 0; j < n_r; ++j) {
            T s = T(0);
            for (int c = 0; c < n_c; ++c)
                s += L[c * n_l + i] * (w[c] * Rt[c * n_r + j]);
            out[i * n_r + j] += s;
        }
    }
}

// Q_c = Q + M^T diag(rho) M + sigma I
// R_c = R + N^T diag(rho) N + sigma I,
// S_c = S + N^T diag(rho) M.
template <class T>
void AugmentQuadratic(const AdmmParameters<T>& params,
                      const AdmmProblemItem<T>& prob) {
    const int horizon = prob.horizon;
    const int n_x = prob.n_x;
    const int n_u = prob.n_u;
    const int n_c = prob.n_c;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x;
    const size_t sz_uu = static_cast<size_t>(n_u) * n_u;
    const size_t sz_ux = static_cast<size_t>(n_u) * n_x;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x;
    const size_t sz_cu = static_cast<size_t>(n_c) * n_u;
    const T sigma = params.sigma;

    for (int k = 0; k <= horizon; ++k) {
        const T* Mk = prob.M + k * sz_cx;
        const T* wk = prob.rho + k * n_c;
        MatMap<T> Qc(prob.Qc + k * sz_xx, n_x, n_x);
        Qc = ConstMatMap<T>(prob.Q + k * sz_xx, n_x, n_x);
        Qc.diagonal().array() += sigma;
        AddWeightedGram(Mk, wk, Mk, n_c, n_x, n_x, Qc.data());
        if (k == horizon) break;
        const T* Nk = prob.N + k * sz_cu;
        MatMap<T> Rc(prob.Rc + k * sz_uu, n_u, n_u),
            Sc(prob.Sc + k * sz_ux, n_u, n_x);
        Rc = ConstMatMap<T>(prob.R + k * sz_uu, n_u, n_u);
        Rc.diagonal().array() += sigma;
        AddWeightedGram(Nk, wk, Nk, n_c, n_u, n_u, Rc.data());
        Sc = ConstMatMap<T>(prob.S + k * sz_ux, n_u, n_x);
        AddWeightedGram(Nk, wk, Mk, n_c, n_u, n_x, Sc.data());
    }
}

// q_c = q + M^T g - sigma dx_prev
// r_c = r + N^T g - sigma du_prev
// g = ksi - rho z per row [horizon+1, n_c], read from the scratch buffer
// prob.tmp (the caller fills it).
template <class T>
void AugmentLinear(const AdmmParameters<T>& params,
                   const AdmmProblemItem<T>& prob) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c;
    const T sigma = params.sigma;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (int k = 0; k <= horizon; ++k) {
        ConstVecMap<T> gk(prob.tmp + k * n_c, n_c);
        VecMap<T> qc(prob.qc + k * n_x, n_x);
        qc = ConstVecMap<T>(prob.q + k * n_x, n_x) -
             sigma * ConstVecMap<T>(prob.dx_prev + k * n_x, n_x);
        qc.noalias() +=
            ConstMatMap<T>(prob.M + k * sz_cx, n_c, n_x).transpose() * gk;
        if (k == horizon) break;
        VecMap<T> rc(prob.rc + k * n_u, n_u);
        rc = ConstVecMap<T>(prob.r + k * n_u, n_u) -
             sigma * ConstVecMap<T>(prob.du_prev + k * n_u, n_u);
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

// out_k = M_k dx_k + N_k du_k at the current (prob.dx, prob.du), without the
// offset n (terminal stage: M only). out [horizon+1, n_c], usually the scratch
// buffer prob.tmp.
template <class T>
void ConstraintEval(const AdmmProblemItem<T>& prob, T* out) {
    const int horizon = prob.horizon;
    const int n_x = prob.n_x;
    const int n_u = prob.n_u;
    const int n_c = prob.n_c;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x;
    const size_t sz_cu = static_cast<size_t>(n_c) * n_u;

    for (int k = 0; k <= horizon; ++k) {
        VecMap<T> o(out + k * n_c, n_c);
        o.noalias() = ConstMatMap<T>(prob.M + k * sz_cx, n_c, n_x) *
                      ConstVecMap<T>(prob.dx + k * n_x, n_x);
        if (k < horizon)
            o.noalias() += ConstMatMap<T>(prob.N + k * sz_cu, n_c, n_u) *
                           ConstVecMap<T>(prob.du + k * n_u, n_u);
    }
}

// Steps 4-5: relaxation of dx, du and of the multipliers mu, nu against their
// *_prev buffers (which then hold the relaxed values), z projection onto
// [lb - n, ub - n], ksi update. w = M dx + N du at the unrelaxed iterate
// (ConstraintEval), so zhat = alpha w + (1 - alpha) z_prev is the relaxed one.
template <class T>
void AdmmProjectUpdate(const AdmmParameters<T>& params,
                       const AdmmProblemItem<T>& prob, const T* w) {
    const int horizon = prob.horizon;
    const int n_rows = (horizon + 1) * prob.n_c;
    const T a = params.alpha;

    Relax(a, (horizon + 1) * prob.n_x, prob.dx, prob.dx_prev);
    Relax(a, horizon * prob.n_u, prob.du, prob.du_prev);
    Relax(a, (horizon + 1) * prob.n_x, prob.mu, prob.mu_prev);
    Relax(a, horizon * prob.n_h, prob.nu, prob.nu_prev);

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

// Row i of the row-major [rows, n_cols] matrix X times v (length n_cols).
template <class T>
T RowDot(const T* X, int n_cols, int i, const T* v) {
    T s = T(0);
    for (int c = 0; c < n_cols; ++c) s += X[i * n_cols + c] * v[c];
    return s;
}

// Column j of the row-major [n_rows, n_cols] matrix X (row j of X^T) times v
// (length n_rows).
template <class T>
T ColDot(const T* X, int n_rows, int n_cols, int j, const T* v) {
    T s = T(0);
    for (int r = 0; r < n_rows; ++r) s += X[r * n_cols + j] * v[r];
    return s;
}

// Stationarity of the original QP at the (dx, du, mu, nu, xi = ksi) of `prob`;
// see src/cuda/admm_cuda.cu.
template <class T>
Stationarity<T> CalculateStationarity(const AdmmParameters<T>& params,
                                      const AdmmProblemItem<T>& prob) {
    const int horizon = prob.horizon;
    const int n_x = prob.n_x;
    const int n_u = prob.n_u;
    const int n_c = prob.n_c;
    const int n_h = prob.n_h;

    const size_t sz_xx = static_cast<size_t>(n_x) * n_x;
    const size_t sz_xu = static_cast<size_t>(n_x) * n_u;
    const size_t sz_uu = static_cast<size_t>(n_u) * n_u;
    const size_t sz_ux = static_cast<size_t>(n_u) * n_x;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x;
    const size_t sz_cu = static_cast<size_t>(n_c) * n_u;
    const size_t sz_hx = static_cast<size_t>(n_h) * n_x;
    const size_t sz_hu = static_cast<size_t>(n_h) * n_u;

    const T* dx = prob.dx;
    const T* du = prob.du;
    const T* mu = prob.mu;
    const T* nu = prob.nu;
    const T* xi = prob.ksi;

    // Each entry j of the Hessian term h = H x and of the multiplier term
    // a = A^T y is a dot product, computed on its own and folded into the
    // max-norms at once, so no vector of h or a is stored (Eigen vectors would
    // be heap temporaries).
    Stationarity<T> out{T(0), T(0)};
    auto acc = [&](T h, T lin, T a) {
        out.res = std::max(out.res, NanToInf(std::abs(h + lin + a)));
        out.norm = std::max(
            out.norm,
            std::max(std::abs(h), std::max(std::abs(lin), std::abs(a))));
    };
    for (int k = 1; k <= horizon; ++k) {
        const bool last = k == horizon;
        const T* dxk = dx + k * n_x;
        const T* xik = xi + k * n_c;
        const T* muk = mu + k * n_x;
        for (int j = 0; j < n_x; ++j) {
            // h = (Q dx + S^T du)_j, a = (-mu + M^T xi + A^T mu+ + C^T nu)_j
            T h = RowDot(prob.Q + k * sz_xx, n_x, j, dxk);
            T a = -muk[j] + ColDot(prob.M + k * sz_cx, n_c, n_x, j, xik);
            if (!last) {
                h += ColDot(prob.S + k * sz_ux, n_u, n_x, j, du + k * n_u);
                a += ColDot(prob.A + k * sz_xx, n_x, n_x, j, muk + n_x);
                if (n_h > 0)
                    a += ColDot(prob.C + k * sz_hx, n_h, n_x, j, nu + k * n_h);
            }
            acc(h, prob.q[k * n_x + j], a);
        }
    }
    for (int k = 0; k < horizon; ++k) {
        const T* duk = du + k * n_u;
        const T* mu_next = mu + (k + 1) * n_x;
        for (int j = 0; j < n_u; ++j) {
            // h = (R du + gamma du + S dx)_j,
            // a = (B^T mu+ + N^T xi + D^T nu)_j
            T h = RowDot(prob.R + k * sz_uu, n_u, j, duk);
            h += params.riccati_gamma * duk[j];
            h += RowDot(prob.S + k * sz_ux, n_x, j, dx + k * n_x);
            T a = ColDot(prob.B + k * sz_xu, n_x, n_u, j, mu_next);
            a += ColDot(prob.N + k * sz_cu, n_c, n_u, j, xi + k * n_c);
            if (n_h > 0)
                a += ColDot(prob.D + k * sz_hu, n_h, n_u, j, nu + k * n_h);
            acc(h, prob.r[k * n_u + j], a);
        }
    }
    return out;
}

// Step 6 at the relaxed iterate (Residuals has the definitions). Overwrites the
// scratch buffer prob.tmp with M dx + N du.
template <class T>
Residuals<T> CalculateResiduals(const AdmmParameters<T>& params,
                                const AdmmProblemItem<T>& prob) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    const T* w = prob.tmp;
    const T* z = prob.z;
    ConstraintEval(prob, prob.tmp);
    Residuals<T> r{T(0), T(0), T(0), T(0)};
    for (int idx = 0; idx < n_rows; ++idx) {
        r.r_prim = std::max(r.r_prim, NanToInf(std::abs(w[idx] - z[idx])));
        r.norm_p =
            std::max(r.norm_p, std::max(std::abs(w[idx]), std::abs(z[idx])));
    }
    const Stationarity<T> st = CalculateStationarity<T>(params, prob);
    r.r_dual = st.res;
    r.norm_d = st.norm;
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

#pragma omp parallel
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

            // Update dx, du, mu, nu_prev buffers (the warm start is the first
            // proximal point)
            std::copy_n(prob_i.dx, (H + 1) * n_x, prob_i.dx_prev);
            std::copy_n(prob_i.du, H * n_u, prob_i.du_prev);
            std::copy_n(prob_i.mu, (H + 1) * n_x, prob_i.mu_prev);
            if (n_h > 0) std::copy_n(prob_i.nu, H * n_h, prob_i.nu_prev);

            // Initialize rho. rho_bar lives in prob_i; <= 0 on entry means
            // "use params.rho_init".
            const T rho_bar0 =
                *prob_i.rho_bar > T(0) ? *prob_i.rho_bar : params.rho_init;
            *prob_i.rho_bar =
                std::min(std::max(rho_bar0, params.rho_min), params.rho_max);
            RowRho(params, prob_i);

            // Initialize residuals
            Residuals<T> res{inf, inf, T(0), T(0)};

            // Initialize Riccati object: a view of the prob_i buffers, so it
            // sees every in-place update of the augmented cost (Qc..Sc) and
            // writes dx, du, mu, nu in place.
            const RiccatiItem<T> riccati_i = MakeRiccati(params, prob_i);

            AdmmStatus status = AdmmStatus::kRunning;

            // ------------------- //
            // ADMM ITERATION LOOP //
            // ------------------- //
            int it = 1;  // read after the loop (iterations performed)
            for (; it <= params.max_iter; ++it) {
                // Quadratic terms (Qc, Rc, Sc) only change with rho
                if (rho_changed) AugmentQuadratic(params, prob_i);

                // Scratch: tmp = ksi - rho z, consumed by AugmentLinear
                for (int idx = 0; idx < n_rows; ++idx) {
                    prob_i.tmp[idx] =
                        prob_i.ksi[idx] - prob_i.rho[idx] * prob_i.z[idx];
                    prob_i.z_prev[idx] = prob_i.z[idx];
                }

                // Linear terms (qc, rc) from tmp, dx_prev, du_prev
                AugmentLinear(params, prob_i);

                if (rho_changed || params.lqr_mode == LqrMode::kFull)
                    RiccatiBackwardItem<T>(riccati_i);
                else
                    RiccatiBackwardLinearItem<T>(riccati_i);

                rho_changed = false;
                RiccatiForwardItem<T>(riccati_i);

                // Scratch: tmp = M dx + N du at the new iterate, consumed by
                // the relaxation / z projection / ksi update
                ConstraintEval(prob_i, prob_i.tmp);
                AdmmProjectUpdate(params, prob_i, prob_i.tmp);

                const bool check_termination =
                    it % params.check_convergence_every == 0 ||
                    it == params.max_iter;
                const bool update_rho =
                    params.rho_strategy != RhoStrategy::kFixed &&
                    it % params.rho_update_every == 0;

                if (!check_termination && !update_rho) continue;

                res = CalculateResiduals<T>(params, prob_i);

                if (std::isinf(res.r_prim) || std::isinf(res.r_dual)) {
                    status = AdmmStatus::kFailed;
                    break;
                }
                if (check_termination &&
                    res.r_prim <=
                        params.abs_tol + params.rel_tol * res.norm_p &&
                    res.r_dual <=
                        params.abs_tol + params.rel_tol * res.norm_d) {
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
            // rho, rho_bar, dx, du, mu, nu, ksi and z are already in prob_i.
            AdmmActiveSet(params, prob_i);
            *prob_i.iters = it > params.max_iter ? params.max_iter : it;
            *prob_i.status = static_cast<int32_t>(status);
            *prob_i.r_prim = res.r_prim;
            *prob_i.r_dual = res.r_dual;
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
