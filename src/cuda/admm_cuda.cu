#include <algorithm>
#include <stdexcept>
#include <type_traits>

#include "bsqp/admm.h"
#include "common/admm_item.h"
#include "common/checks.h"
#include "common/math_util.h"
#include "common/qp_item.h"
#include "cuda/launch.cuh"
#include "cuda/qp_item.cuh"
#include "cuda/riccati_single.cuh"

namespace bsqp {
namespace cuda {
namespace {

// Batch-level global workspace (all arrays batch-major).
template <class T>
struct AdmmWorkspace {
    AugBuffers<T> aug;    // Q_c, q_c, R_c, r_c, S_c
    RiccatiBatch<T> lqr;  // Ku, ku, P, p, Knu, knu and the batch-sized state
                          // of the inner LQR (its problem and dx, du, mu, nu
                          // are set by MakeAugProblem / MakeLqrSolution)
    T *dx_prev, *du_prev, *mu_prev,
        *nu_prev;     // relaxed iterates of the previous iteration
    T *z_prev, *tmp;  // [n_batch, horizon+1, n_c]
};

// Byte layout of AdmmWorkspace; `base == nullptr` only computes the size.
template <class T>
size_t AdmmWorkspaceLayout(const QpProblem<T>& prob, int n_h,
                           unsigned char* base, AdmmWorkspace<T>* ws) {
    const size_t nb = prob.n_batch, H = prob.horizon, n_x = prob.n_x,
                 n_u = prob.n_u, n_c = prob.n_c, n_ext = n_u + n_h;
    size_t off = 0;
    auto take = [&](size_t count, size_t elem) {
        unsigned char* p = base ? base + off : nullptr;
        off += Align16(count * elem);
        return p;
    };
    auto alloc_t = [&](size_t count) {
        return reinterpret_cast<T*>(take(count, sizeof(T)));
    };
    AdmmWorkspace<T> w{};
    w.aug.Qc = alloc_t(nb * (H + 1) * n_x * n_x);
    w.aug.qc = alloc_t(nb * (H + 1) * n_x);
    w.aug.Rc = alloc_t(nb * H * n_u * n_u);
    w.aug.rc = alloc_t(nb * H * n_u);
    w.aug.Sc = alloc_t(nb * H * n_u * n_x);
    w.lqr.Ku = alloc_t(nb * H * n_u * n_x);
    w.lqr.ku = alloc_t(nb * H * n_u);
    w.lqr.P = alloc_t(nb * (H + 1) * n_x * n_x);
    w.lqr.p = alloc_t(nb * (H + 1) * n_x);
    w.lqr.Knu = alloc_t(nb * H * n_h * n_x);
    w.lqr.knu = alloc_t(nb * H * n_h);
    w.lqr.PA = alloc_t(nb * n_x * n_x);
    w.lqr.PB = alloc_t(nb * n_x * n_u);
    w.lqr.lin = alloc_t(nb * n_x);
    w.lqr.W = alloc_t(nb * n_ext * (n_x + 1));
    w.lqr.Ws = alloc_t(nb * n_ext * (n_x + 1));
    w.lqr.fac = alloc_t(nb * H * n_ext * n_ext);
    w.lqr.piv = reinterpret_cast<int*>(take(nb * H * n_ext, sizeof(int)));
    w.dx_prev = alloc_t(nb * (H + 1) * n_x);
    w.du_prev = alloc_t(nb * H * n_u);
    w.mu_prev = alloc_t(nb * (H + 1) * n_x);
    w.nu_prev = alloc_t(nb * H * n_h);
    w.z_prev = alloc_t(nb * (H + 1) * n_c);
    w.tmp = alloc_t(nb * (H + 1) * n_c);
    if (ws) *ws = w;
    return off;
}

// Per-row penalty from rho_bar (solver_math.tex, Sec. 2.3).
template <class T>
__device__ void RowRho(const QpProblemSingle<T>& prob, int n_rows, T rho_bar,
                       const AdmmParameters<T>& params, T* rho) {
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        T v = rho_bar;
        if (params.row_scaling) {
            if (IsNegInf(prob.lb[idx]) && IsPosInf(prob.ub[idx]))
                v = params.rho_min;
            else if (prob.lb[idx] == prob.ub[idx])
                v = rho_bar * params.rho_eq_scale;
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
template <class T, bool has_eq>
__device__ void AdmmProjectUpdate(const QpProblemSingle<T>& prob,
                                  const AdmmSolutionSingle<T>& sol,
                                  const AdmmParameters<T>& params,
                                  const T* z_prev, const T* w, T* dx_prev,
                                  T* du_prev, T* mu_prev, T* nu_prev) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_rows = (horizon + 1) * prob.n_c, n_h = has_eq ? prob.n_h : 0;
    const T a = params.alpha;
    const T* rho = sol.rho;
    T *z = sol.z, *xi = sol.ineq_mult;
    Relax(a, (horizon + 1) * n_x, sol.dx, dx_prev);
    Relax(a, horizon * n_u, sol.du, du_prev);
    Relax(a, (horizon + 1) * n_x, sol.mu, mu_prev);
    Relax(a, horizon * n_h, sol.nu, nu_prev);
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        const T zhat = a * w[idx] + (T(1) - a) * z_prev[idx];
        const T lo = prob.lb[idx] - prob.n[idx],
                hi = prob.ub[idx] - prob.n[idx];
        T zn = zhat + xi[idx] / rho[idx];
        zn = zn < lo ? lo : (zn > hi ? hi : zn);
        xi[idx] += rho[idx] * (zhat - zn);
        z[idx] = zn;
    }
    __syncthreads();
}

// Step 6 at the relaxed iterate (Residuals has the definitions).
template <class T, bool has_eq>
__device__ Residuals<T> AdmmResiduals(const AdmmParameters<T>& params,
                                      const QpProblemSingle<T>& prob,
                                      const AdmmSolutionSingle<T>& sol,
                                      T* tmp) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    const T* z = sol.z;
    ConstraintEval(prob, sol.dx, sol.du, tmp);
    T rp = T(0), np = T(0);
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        rp = fmax(rp, NanToInf(fabs(tmp[idx] - z[idx])));
        np = fmax(np, fmax(fabs(tmp[idx]), fabs(z[idx])));
    }
    const Stationarity<T> st = QpStationarity<T, has_eq>(params, prob, sol);
    Residuals<T> r;
    r.r_prim = la::BlockMax(rp);
    r.norm_p = la::BlockMax(np);
    r.r_dual = st.res;
    r.norm_d = st.norm;
    return r;
}

// Step 8: active-set mask (rows with lb == ub are always active, signed by xi).
template <class T>
__device__ void AdmmFinalize(const QpProblemSingle<T>& prob, int n_rows,
                             const AdmmParameters<T>& params,
                             const AdmmSolutionSingle<T>& sol) {
    const T *z = sol.z, *xi = sol.ineq_mult;
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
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
    __syncthreads();
}

// One block per batch item runs the whole ADMM loop. All control flow is
// block-uniform (scalars come from BlockMax), so there is no host
// synchronisation.
template <class T, bool has_eq>
__global__ void AdmmKernel(AdmmParameters<T> params, AdmmProblem<T> prob,
                           AdmmSolution<T> sol, AdmmWorkspace<T> ws) {
    const size_t i = blockIdx.x;
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_rows = (horizon + 1) * prob.n_c, n_h = has_eq ? prob.n_h : 0;

    const QpProblemSingle<T> prob_i = prob.AtBatchIdx(i);
    const AdmmSolutionSingle<T> sol_i = sol.AtBatchIdx(prob, i);
    const RiccatiItem<T> lqr_i =
        MakeLqrSolution(sol, MakeAugProblem(prob, ws.aug, ws.lqr)).Item(i);
    const AugBuffers<T> aug = ws.aug.AtBatchIdx(prob, i);

    T* z = sol_i.z;
    T* rho = sol_i.rho;
    T* xi = sol_i.ineq_mult;
    T* z_prev = ws.z_prev + i * n_rows;
    T* tmp = ws.tmp + i * n_rows;
    T* dx_prev = ws.dx_prev + i * (horizon + 1) * n_x;
    T* du_prev = ws.du_prev + i * horizon * n_u;
    T* mu_prev = ws.mu_prev + i * (horizon + 1) * n_x;
    T* nu_prev = ws.nu_prev + i * horizon * n_h;

    for (int idx = threadIdx.x; idx < (horizon + 1) * n_x; idx += blockDim.x)
        dx_prev[idx] = sol_i.dx[idx];
    for (int idx = threadIdx.x; idx < horizon * n_u; idx += blockDim.x)
        du_prev[idx] = sol_i.du[idx];
    for (int idx = threadIdx.x; idx < (horizon + 1) * n_x; idx += blockDim.x)
        mu_prev[idx] = sol_i.mu[idx];
    for (int idx = threadIdx.x; idx < horizon * n_h; idx += blockDim.x)
        nu_prev[idx] = sol_i.nu[idx];
    T rho_bar = *sol_i.rho_bar > T(0) ? *sol_i.rho_bar : params.rho0;
    rho_bar = fmin(fmax(rho_bar, params.rho_min), params.rho_max);
    RowRho(prob_i, n_rows, rho_bar, params, rho);

    QpStatus status = QpStatus::kRunning;
    Residuals<T> res{T(INFINITY), T(INFINITY), T(0), T(0)};
    bool rho_changed = true;
    int it = 1;
    for (; it <= params.max_iter; ++it) {
        // 1-2: augmented cost
        if (rho_changed) AugmentQuadratic(prob_i, rho, params.sigma, aug);
        for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
            tmp[idx] = xi[idx] - rho[idx] * z[idx];
            z_prev[idx] = z[idx];
        }
        __syncthreads();
        AugmentLinear(prob_i, tmp, params.sigma, dx_prev, du_prev, aug);

        // 3: inner LQR
        if (rho_changed || params.lqr_mode == LqrMode::kFull)
            RiccatiBackwardItem<T>(lqr_i);
        else
            RiccatiBackwardLinearItem<T>(lqr_i);
        rho_changed = false;
        RiccatiForwardItem<T>(lqr_i);

        // 4-5
        ConstraintEval(prob_i, sol_i.dx, sol_i.du, tmp);
        AdmmProjectUpdate<T, has_eq>(prob_i, sol_i, params, z_prev, tmp,
                                     dx_prev, du_prev, mu_prev, nu_prev);

        // 6-7
        const bool check =
            it % params.check_every == 0 || it == params.max_iter;
        const bool update = params.rho_strategy != RhoStrategy::kFixed &&
                            it % params.rho_update_every == 0;
        if (!check && !update) continue;
        res = AdmmResiduals<T, has_eq>(params, prob_i, sol_i, tmp);
        if (isinf(res.r_prim) || isinf(res.r_dual)) {
            status = QpStatus::kFailed;
            break;
        }
        if (check &&
            res.r_prim <= params.eps_abs + params.eps_rel * res.norm_p &&
            res.r_dual <= params.eps_abs + params.eps_rel * res.norm_d) {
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
    if (threadIdx.x == 0) {
        *sol_i.iters = it > params.max_iter ? params.max_iter : it;
        *sol_i.status = (int32_t)status;
        *sol_i.r_prim = res.r_prim;
        *sol_i.r_dual = res.r_dual;
        *sol_i.rho_bar = rho_bar;
    }
}

template <class T, bool has_eq>
void Run(const AdmmParameters<T>& params, const AdmmProblem<T>& prob,
         const AdmmSolution<T>& sol, cudaStream_t stream) {
    const int n_h = has_eq ? prob.n_h : 0;
    if (prob.n_batch == 0) return;
    const int n_ext = prob.n_u + n_h;
    const size_t ws_bytes = AdmmWorkspaceLayout<T>(prob, n_h, nullptr, nullptr);
    unsigned char* base = nullptr;
    CudaCheck(
        cudaMallocAsync(reinterpret_cast<void**>(&base), ws_bytes, stream),
        "cudaMallocAsync admm workspace");
    AdmmWorkspace<T> ws;
    AdmmWorkspaceLayout<T>(prob, n_h, base, &ws);
    ws.lqr.gamma = params.lqr.gamma;
    ws.lqr.eps = params.lqr.eps;

    // One block per batch item; the Riccati state lives in the workspace, so
    // there is no per-block scratch.
    const int n_dim = std::max(
        {static_cast<int>(prob.n_x), n_ext, static_cast<int>(prob.n_c)});
    try {
        int dev = 0;
        CudaCheck(cudaGetDevice(&dev), "cudaGetDevice");
        const int n_threads =
            ThreadsPerItem(AdmmKernel<T, has_eq>,
                           static_cast<int>(prob.n_batch), n_dim, 0, dev);
        AdmmKernel<T, has_eq>
            <<<prob.n_batch, n_threads, 0, stream>>>(params, prob, sol, ws);
        CudaCheck(cudaGetLastError(), "admm kernel launch");
    } catch (...) {
        cudaFreeAsync(base, stream);
        throw;
    }
    CudaCheck(cudaFreeAsync(base, stream), "cudaFreeAsync admm workspace");
}

}  // namespace
}  // namespace cuda

template <class T>
void Admm(const AdmmParameters<T>& params, const AdmmProblem<T>& prob,
          const AdmmSolution<T>& sol, cudaStream_t stream) {
    if (prob.n_h == 0) return cuda::Run<T, false>(params, prob, sol, stream);
    CheckEq(prob, sol);
    cuda::Run<T, true>(params, prob, sol, stream);
}

template <class T>
AdmmProblemBatched<T> MakeAdmmCuda(size_t n_batch, size_t horizon, size_t n_x,
                                   size_t n_u, size_t n_c, size_t n_h) {
    if (n_h > n_u) throw std::invalid_argument("need n_h <= n_u");
    // Value-initialized: every array starts as nullptr, so FreeAdmmCuda can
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
            using Ptr = std::remove_reference_t<decltype(ptr)>;
            using U = std::remove_pointer_t<Ptr>;
            if (n == 0) return;
            void* d = nullptr;
            cuda::CudaCheck(cudaMalloc(&d, n * sizeof(U)), "cudaMalloc");
            ptr = static_cast<Ptr>(d);
            cuda::CudaCheck(cudaMemset(d, 0, n * sizeof(U)), "cudaMemset");
        });
    } catch (...) {
        FreeAdmmCuda(p);
        throw;
    }
    return p;
}

template <class T>
void FreeAdmmCuda(AdmmProblemBatched<T>& p) {
    ForEachAdmmArray(p, [](auto& ptr, size_t) {
        cudaFree(ptr);
        ptr = nullptr;
    });
}

#define BSQP_INST(T)                                                        \
    template void Admm<T>(const AdmmParameters<T>&, const AdmmProblem<T>&,  \
                          const AdmmSolution<T>&, cudaStream_t);            \
    template AdmmProblemBatched<T> MakeAdmmCuda<T>(size_t, size_t, size_t,  \
                                                   size_t, size_t, size_t); \
    template void FreeAdmmCuda<T>(AdmmProblemBatched<T>&);
BSQP_INST(float)
BSQP_INST(double)
#undef BSQP_INST

}  // namespace bsqp
