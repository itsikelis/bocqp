#include <algorithm>

#include "cuda/launch.cuh"
#include "cuda/qp_item.cuh"
#include "diffsqp/admm.h"
#include "eq_check.h"

namespace diffsqp {
namespace cuda {
namespace {

// Batch-level global workspace (all arrays batch-major).
template <class T>
struct AdmmWorkspace {
    AugBuffers<T> aug;  // Q_c, q_c, R_c, r_c, S_c
    T* fac;    // [n_batch, horizon-1, n_ext, n_ext] stage factors of R' / R_ext
    int* piv;  // [n_batch, horizon-1, n_ext]
    T *dx_prev, *du_prev, *mu_prev,
        *nu_prev;     // relaxed iterates of the previous iteration
    T *z_prev, *tmp;  // [n_batch, horizon, n_c]
};

// Byte layout of AdmmWorkspace; `base == nullptr` only computes the size.
template <class T>
size_t AdmmWorkspaceLayout(const LqrProblem<T>& prob, int n_c, int n_h,
                           unsigned char* base, AdmmWorkspace<T>* ws) {
    const size_t nb = prob.n_batch, H = prob.horizon, n_x = prob.n_x,
                 n_u = prob.n_u, n_ext = n_u + n_h;
    size_t off = 0;
    auto take = [&](size_t count, size_t elem) {
        unsigned char* p = base ? base + off : nullptr;
        off += Align16(count * elem);
        return p;
    };
    auto alloc_t = [&](size_t count) {
        return reinterpret_cast<T*>(take(count, sizeof(T)));
    };
    AdmmWorkspace<T> w;
    w.aug.Qc = alloc_t(nb * H * n_x * n_x);
    w.aug.qc = alloc_t(nb * H * n_x);
    w.aug.Rc = alloc_t(nb * (H - 1) * n_u * n_u);
    w.aug.rc = alloc_t(nb * (H - 1) * n_u);
    w.aug.Sc = alloc_t(nb * (H - 1) * n_u * n_x);
    w.fac = alloc_t(nb * (H - 1) * n_ext * n_ext);
    w.piv = reinterpret_cast<int*>(take(nb * (H - 1) * n_ext, sizeof(int)));
    w.dx_prev = alloc_t(nb * H * n_x);
    w.du_prev = alloc_t(nb * (H - 1) * n_u);
    w.mu_prev = alloc_t(nb * H * n_x);
    w.nu_prev = alloc_t(nb * (H - 1) * n_h);
    w.z_prev = alloc_t(nb * H * n_c);
    w.tmp = alloc_t(nb * H * n_c);
    if (ws) *ws = w;
    return off;
}

template <class T>
__device__ inline bool IsNegInf(T v) {
    return isinf(v) && v < 0;
}
template <class T>
__device__ inline bool IsPosInf(T v) {
    return isinf(v) && v > 0;
}
template <class T>
__device__ inline T NanToInf(T v) {
    return v != v ? T(INFINITY) : v;
}

// Per-row penalty from rho_bar (solver_math.tex, Sec. 2.3).
template <class T>
__device__ void RowRho(const IneqItem<T>& c, int n_rows, T rho_bar,
                       const AdmmSettings<T>& s, T* rho) {
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        T v = rho_bar;
        if (s.row_scaling) {
            if (IsNegInf(c.lb[idx]) && IsPosInf(c.ub[idx]))
                v = s.rho_min;
            else if (c.lb[idx] == c.ub[idx])
                v = rho_bar * s.rho_eq_scale;
        }
        rho[idx] = v;
    }
    __syncthreads();
}

// x <- alpha x + (1 - alpha) x_prev, x_prev <- x.
template <class T>
__device__ void Relax(T a, int len, T* x, T* x_prev) {
    for (int idx = threadIdx.x; idx < len; idx += blockDim.x) {
        const T v = a * x[idx] + (T(1) - a) * x_prev[idx];
        x[idx] = v;
        x_prev[idx] = v;
    }
}

// Steps 4-5: relaxation (of dx, du and of the multipliers mu, nu, so that the
// returned primal-dual pair is consistent), z projection, xi update. w = M
// dx_hat + N du_hat.
template <class T>
__device__ void AdmmProjectUpdate(const LqrProblem<T>& prob,
                                  const Item<T>& item, const EqItem<T>& eq,
                                  const IneqItem<T>& c,
                                  const AdmmSettings<T>& s, const T* rho,
                                  const T* z_prev, const T* w, T* z, T* xi,
                                  T* dx_prev, T* du_prev, T* mu_prev,
                                  T* nu_prev) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_rows = horizon * c.n_c;
    const T a = s.alpha;
    Relax(a, horizon * n_x, item.dx, dx_prev);
    Relax(a, (horizon - 1) * n_u, item.du, du_prev);
    Relax(a, horizon * n_x, item.mu, mu_prev);
    Relax(a, (horizon - 1) * eq.n_h, eq.nu, nu_prev);
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        const T zhat = a * w[idx] + (T(1) - a) * z_prev[idx];
        const T lo = c.lb[idx] - c.n[idx], hi = c.ub[idx] - c.n[idx];
        T zn = zhat + xi[idx] / rho[idx];
        zn = zn < lo ? lo : (zn > hi ? hi : zn);
        xi[idx] += rho[idx] * (zhat - zn);
        z[idx] = zn;
    }
    __syncthreads();
}

template <class T>
struct Residuals {
    T r_prim, r_dual, norm_p, norm_d;
};

// Step 6 at the relaxed iterate (all inf-norms, NaN -> inf):
//   r_prim = |M dx + N du - z|,  norm_p = max(|M dx + N du|, |z|),
//   r_dual = |H x + q + A^T y| (QpStationarity),  norm_d = max(|H x|, |q|, |A^T
//   y|).
template <class T, bool has_eq>
__device__ Residuals<T> AdmmResiduals(const LqrParameters<T>& params,
                                      const LqrProblem<T>& prob,
                                      const Item<T>& nom, const Item<T>& item,
                                      const EqItem<T>& eq, const IneqItem<T>& c,
                                      const T* z, const T* xi, T* tmp) {
    const int n_rows = prob.horizon * c.n_c;
    ConstraintEval(prob, c, item.dx, item.du, tmp);
    T rp = T(0), np = T(0);
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        rp = fmax(rp, NanToInf(fabs(tmp[idx] - z[idx])));
        np = fmax(np, fmax(fabs(tmp[idx]), fabs(z[idx])));
    }
    const Stationarity<T> st = QpStationarity<T, has_eq>(
        params, prob, nom, eq, c, item.dx, item.du, item.mu, eq.nu, xi);
    Residuals<T> r;
    r.r_prim = cuda_la::BlockMax(rp);
    r.norm_p = cuda_la::BlockMax(np);
    r.r_dual = st.res;
    r.norm_d = st.norm;
    return r;
}

// Step 7: new rho_bar (block-uniform scalar math).
template <class T>
__device__ T AdmmUpdateRho(T rho_bar, const Residuals<T>& r,
                           const AdmmSettings<T>& s) {
    const T tiny = T(1e-30);
    T v = rho_bar;
    if (s.rho_strategy == RhoStrategy::kResidualBalancing) {
        if (r.r_prim > s.rb_mu * r.r_dual)
            v = rho_bar * s.rb_tau;
        else if (r.r_dual > s.rb_mu * r.r_prim)
            v = rho_bar / s.rb_tau;
    } else if (s.rho_strategy == RhoStrategy::kOsqp) {
        const T p = r.r_prim / fmax(r.norm_p, tiny);
        const T d = r.r_dual / fmax(r.norm_d, tiny);
        const T f = sqrt(p / fmax(d, tiny));
        if (f > s.osqp_thr || f * s.osqp_thr < T(1)) v = rho_bar * f;
    }
    return fmin(fmax(v, s.rho_min), s.rho_max);
}

// Step 8: active-set mask (rows with lb == ub are always active, signed by xi).
template <class T>
__device__ void AdmmFinalize(const IneqItem<T>& c, int n_rows,
                             const AdmmSettings<T>& s, const T* z, const T* xi,
                             int8_t* active) {
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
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
    __syncthreads();
}

// One block per batch item runs the whole ADMM loop. All control flow is
// block-uniform (scalars come from BlockMax), so there is no host
// synchronisation.
template <class T, bool has_eq>
__global__ void AdmmKernel(LqrParameters<T> params, LqrProblem<T> prob,
                           LqrSolution<T> sol, InequalityConstraints<T> cons,
                           AdmmSettings<T> s, QpSolution<T> qp, AdmmState<T> st,
                           AdmmWorkspace<T> ws, unsigned char* gscratch,
                           size_t item_bytes) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const size_t i = blockIdx.x;
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = cons.n_c, n_rows = horizon * n_c;

    const LqrProblem<T> aug_prob = MakeAugProblem(prob, ws.aug);
    const Item<T> nom(prob, sol, i), item(aug_prob, sol, i);
    EqItem<T> eq;
    if constexpr (has_eq) eq = EqItem<T>(prob, sol, i);
    const LqrProblemSingle<T> aug_i = aug_prob.AtBatchIdx(i);
    const LqrSolutionSingle<T> sol_i = sol.AtBatchIdx(prob, i);
    const int n_ext = n_u + eq.n_h;
    const IneqItem<T> c(cons, prob, i);
    const AugBuffers<T> aug = ws.aug.ForItem(prob, i);

    T* z = st.z + i * n_rows;
    T* rho = st.rho + i * n_rows;
    T* xi = qp.ineq_mult + i * n_rows;
    T* z_prev = ws.z_prev + i * n_rows;
    T* tmp = ws.tmp + i * n_rows;
    T* dx_prev = ws.dx_prev + i * horizon * n_x;
    T* du_prev = ws.du_prev + i * (horizon - 1) * n_u;
    T* mu_prev = ws.mu_prev + i * horizon * n_x;
    T* nu_prev = ws.nu_prev + i * (horizon - 1) * eq.n_h;
    T* fac = ws.fac + i * (horizon - 1) * n_ext * n_ext;
    int* piv = ws.piv + i * (horizon - 1) * n_ext;
    T* scr =
        reinterpret_cast<T*>(gscratch ? gscratch + i * item_bytes : smem_raw);

    for (int idx = threadIdx.x; idx < horizon * n_x; idx += blockDim.x)
        dx_prev[idx] = item.dx[idx];
    for (int idx = threadIdx.x; idx < (horizon - 1) * n_u; idx += blockDim.x)
        du_prev[idx] = item.du[idx];
    for (int idx = threadIdx.x; idx < horizon * n_x; idx += blockDim.x)
        mu_prev[idx] = item.mu[idx];
    for (int idx = threadIdx.x; idx < (horizon - 1) * eq.n_h; idx += blockDim.x)
        nu_prev[idx] = eq.nu[idx];
    T rho_bar = st.rho_bar[i] > T(0) ? st.rho_bar[i] : s.rho0;
    rho_bar = fmin(fmax(rho_bar, s.rho_min), s.rho_max);
    RowRho(c, n_rows, rho_bar, s, rho);

    QpStatus status = QpStatus::kRunning;
    Residuals<T> res{T(INFINITY), T(INFINITY), T(0), T(0)};
    bool rho_changed = true;
    int it = 1;
    for (; it <= s.max_iter; ++it) {
        // 1-2: augmented cost
        if (rho_changed) AugmentQuadratic(prob, nom, c, rho, s.sigma, aug);
        for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
            tmp[idx] = xi[idx] - rho[idx] * z[idx];
            z_prev[idx] = z[idx];
        }
        __syncthreads();
        AugmentLinear(prob, nom, c, tmp, s.sigma, dx_prev, du_prev, aug);

        // 3: inner LQR
        if (rho_changed || s.lqr_mode == LqrMode::kFull)
            RiccatiBackwardSingle<T, has_eq>(params, aug_i, sol_i, scr, fac,
                                             piv);
        else
            RiccatiLinearBackwardSingle<T, has_eq>(aug_i, sol_i, scr, fac, piv);
        rho_changed = false;
        RiccatiForwardSingle<T, has_eq>(aug_i, sol_i);

        // 4-5
        ConstraintEval(prob, c, item.dx, item.du, tmp);
        AdmmProjectUpdate(prob, item, eq, c, s, rho, z_prev, tmp, z, xi,
                          dx_prev, du_prev, mu_prev, nu_prev);

        // 6-7
        const bool check = it % s.check_every == 0 || it == s.max_iter;
        const bool update = s.rho_strategy != RhoStrategy::kFixed &&
                            it % s.rho_update_every == 0;
        if (!check && !update) continue;
        res = AdmmResiduals<T, has_eq>(params, prob, nom, item, eq, c, z, xi,
                                       tmp);
        if (isinf(res.r_prim) || isinf(res.r_dual)) {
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
    if (threadIdx.x == 0) {
        qp.iters[i] = it > s.max_iter ? s.max_iter : it;
        qp.status[i] = (int32_t)status;
        qp.r_prim[i] = res.r_prim;
        qp.r_dual[i] = res.r_dual;
        st.rho_bar[i] = rho_bar;
    }
}

template <class T, bool has_eq>
void Run(const LqrParameters<T>& params, const LqrProblem<T>& prob,
         const InequalityConstraints<T>& cons, const AdmmSettings<T>& s,
         const LqrSolution<T>& sol, const QpSolution<T>& qp,
         const AdmmState<T>& st, void* stream_ptr) {
    const int n_h = has_eq ? prob.n_h : 0;
    if (prob.n_batch == 0) return;
    const cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    const int n_ext = prob.n_u + n_h;
    const size_t ws_bytes =
        AdmmWorkspaceLayout<T>(prob, cons.n_c, n_h, nullptr, nullptr);
    unsigned char* base = nullptr;
    CudaCheck(
        cudaMallocAsync(reinterpret_cast<void**>(&base), ws_bytes, stream),
        "cudaMallocAsync admm workspace");
    AdmmWorkspace<T> ws;
    AdmmWorkspaceLayout<T>(prob, cons.n_c, n_h, base, &ws);

    const size_t scratch_bytes =
        RiccatiScratchSize(prob.n_x, prob.n_u, n_ext) * sizeof(T);
    const int n_dim = std::max({static_cast<int>(prob.n_x), n_ext, cons.n_c});
    try {
        LaunchPerItem(AdmmKernel<T, has_eq>, prob.n_batch, scratch_bytes, n_dim,
                      stream, "admm kernel launch", params, prob, sol, cons, s,
                      qp, st, ws);
    } catch (...) {
        cudaFreeAsync(base, stream);
        throw;
    }
    CudaCheck(cudaFreeAsync(base, stream), "cudaFreeAsync admm workspace");
}

}  // namespace
}  // namespace cuda

template <class T>
void AdmmCuda(const LqrParameters<T>& params, const LqrProblem<T>& prob,
              const InequalityConstraints<T>& cons, const AdmmSettings<T>& s,
              const LqrSolution<T>& sol, const QpSolution<T>& qp,
              const AdmmState<T>& st, void* stream) {
    cuda::Run<T, false>(params, prob, cons, s, sol, qp, st, stream);
}

template <class T>
void AdmmEqCuda(const LqrParameters<T>& params, const LqrProblem<T>& prob,
                const InequalityConstraints<T>& cons, const AdmmSettings<T>& s,
                const LqrSolution<T>& sol, const QpSolution<T>& qp,
                const AdmmState<T>& st, void* stream) {
    CheckEq(prob, sol);
    cuda::Run<T, true>(params, prob, cons, s, sol, qp, st, stream);
}

#define DIFFSQP_INST(T)                                                        \
    template void AdmmCuda<T>(const LqrParameters<T>&, const LqrProblem<T>&,   \
                              const InequalityConstraints<T>&,                 \
                              const AdmmSettings<T>&, const LqrSolution<T>&,   \
                              const QpSolution<T>&, const AdmmState<T>&,       \
                              void*);                                          \
    template void AdmmEqCuda<T>(const LqrParameters<T>&, const LqrProblem<T>&, \
                                const InequalityConstraints<T>&,               \
                                const AdmmSettings<T>&, const LqrSolution<T>&, \
                                const QpSolution<T>&, const AdmmState<T>&,     \
                                void*);
DIFFSQP_INST(float)
DIFFSQP_INST(double)
#undef DIFFSQP_INST

}  // namespace diffsqp
