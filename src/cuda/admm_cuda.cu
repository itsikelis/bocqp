#include <algorithm>
#include <stdexcept>
#include <type_traits>

#include "bocqp/admm.h"
#include "common/math_util.h"
#include "common/residuals.h"
#include "common/scaling_util.h"
#include "cuda/launch.cuh"
#include "cuda/linalg.cuh"
#include "cuda/qp_common.cuh"
#include "cuda/riccati_single.cuh"
#include "cuda/scaling.cuh"

namespace bocqp {
namespace cuda {
namespace {

// Per-row penalty rho from rho_bar (solver_math.tex, Sec. 2.3). Reads
// *prob.rho_bar, so a write to it must be followed by __syncthreads() first.
template <class T>
__device__ void RowRho(const AdmmParameters<T>& params,
                       const AdmmProblemItem<T>& prob) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    const T rho_bar = *prob.rho_bar;
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        T v = rho_bar;
        if (params.row_scaling) {
            if (IsNegInf(prob.lb[idx]) && IsPosInf(prob.ub[idx]))
                v = params.rho_min;
            else if (prob.lb[idx] == prob.ub[idx])
                v = rho_bar * params.rho_eq_scale;
        }
        prob.rho[idx] = v;
    }
    __syncthreads();
}

// Step 7: new rho_bar from the residuals of the current iterate, clamped to
// [rho_min, rho_max]. Scalar math: with block-uniform residuals every thread
// gets the same value.
template <class T>
__device__ T AdmmUpdateRho(T rho_bar, const Residuals<T>& r,
                           const AdmmParameters<T>& params) {
    const T tiny = T(1e-30);
    T v = rho_bar;
    if (params.rho_strategy == RhoStrategy::kResidualBalancing) {
        if (r.prim_ineq > params.rb_mu * r.dual)
            v = rho_bar * params.rb_tau;
        else if (r.dual > params.rb_mu * r.prim_ineq)
            v = rho_bar / params.rb_tau;
    } else if (params.rho_strategy == RhoStrategy::kOsqp) {
        const T p = r.prim_ineq / fmax(r.scale_prim_ineq, tiny);
        const T d = r.dual / fmax(r.scale_dual, tiny);
        const T f = sqrt(p / fmax(d, tiny));
        if (f > params.osqp_thr || f * params.osqp_thr < T(1)) v = rho_bar * f;
    }
    return fmin(fmax(v, params.rho_min), params.rho_max);
}

// q_c = q + M^T g - sigma x_prev
// r_c = r + N^T g - (sigma + riccati_gamma) u_prev, where the Riccati recursion
// adds riccati_gamma to R_c, so that both weights are proximal
// g = ksi - rho z per row [horizon+1, n_c], read from the scratch buffer
// prob.tmp (the caller fills it and syncs).
template <class T>
__device__ void AugmentLinear(const AdmmParameters<T>& params,
                              const AdmmProblemItem<T>& prob) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c;
    const T sigma = params.sigma, sigma_u = sigma + params.riccati_gamma;
    const T* g = prob.tmp;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (int idx = threadIdx.x; idx < (horizon + 1) * n_x; idx += blockDim.x) {
        const int k = idx / n_x, a = idx % n_x;
        const T* Mk = prob.M + k * sz_cx;
        T s = prob.q[idx] - sigma * prob.x_prev[idx];
        for (int j = 0; j < n_c; ++j) s += Mk[j * n_x + a] * g[k * n_c + j];
        prob.qc[idx] = s;
    }
    for (int idx = threadIdx.x; idx < horizon * n_u; idx += blockDim.x) {
        const int k = idx / n_u, a = idx % n_u;
        const T* Nk = prob.N + k * sz_cu;
        T s = prob.r[idx] - sigma_u * prob.u_prev[idx];
        for (int j = 0; j < n_c; ++j) s += Nk[j * n_u + a] * g[k * n_c + j];
        prob.rc[idx] = s;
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

// Steps 4-5: relaxation of x, u and of the multipliers mu, nu against their
// *_prev buffers (which then hold the relaxed values), z projection onto
// [lb - n, ub - n], ksi update. w = M x + N u at the unrelaxed iterate
// (ConstraintEval), so zhat = alpha w + (1 - alpha) z_prev is the relaxed one.
template <class T>
__device__ void AdmmProjectUpdate(const AdmmParameters<T>& params,
                                  const AdmmProblemItem<T>& prob, const T* w) {
    const int horizon = prob.horizon;
    const int n_x = prob.n_x;
    const int n_u = prob.n_u;
    const int n_rows = (horizon + 1) * prob.n_c, n_h = prob.n_h;
    const T a = params.alpha;

    Relax(a, (horizon + 1) * n_x, prob.x, prob.x_prev);
    Relax(a, horizon * n_u, prob.u, prob.u_prev);
    Relax(a, (horizon + 1) * n_x, prob.mu, prob.mu_prev);
    Relax(a, horizon * n_h, prob.nu, prob.nu_prev);
    Relax(a, static_cast<int>(prob.n_h_K), prob.nu_K, prob.nu_K_prev);

    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        const T zhat = a * w[idx] + (T(1) - a) * prob.z_prev[idx];
        const T lo = prob.lb[idx] - prob.n[idx],
                hi = prob.ub[idx] - prob.n[idx];
        T zn = zhat + prob.ksi[idx] / prob.rho[idx];
        zn = zn < lo ? lo : (zn > hi ? hi : zn);
        prob.ksi[idx] += prob.rho[idx] * (zhat - zn);
        prob.z[idx] = zn;
    }
    __syncthreads();
}

// Step 6 at the relaxed iterate, in the units of the original problem.
// Overwrites the scratch buffer prob.tmp with M x + N u. `scaled` as in
// CalculateResiduals. Block-uniform result.
template <class T>
__device__ Residuals<T> IterateResiduals(const AdmmProblemItem<T>& prob,
                                         bool scaled) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    const T* w = prob.tmp;
    const T* z = prob.z;
    Residuals<T> r = CalculateResiduals(
        prob,
        KktPoint<T>{prob.x, prob.u, prob.mu, prob.nu, prob.nu_K, prob.ksi},
        KktOffsets<T>{prob.q, prob.r, prob.b, prob.d, prob.d_K}, prob.tmp,
        scaled);
    T e = T(0), scale = T(0);
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        const T f = scaled ? T(1) / prob.scaling.c[idx] : T(1);
        e = fmax(e, NanToInf(fabs(w[idx] - z[idx]) * f));
        scale = fmax(scale, f * fmax(fabs(w[idx]), fabs(z[idx])));
    }
    r.prim_ineq = la::BlockMax(e);
    r.scale_prim_ineq = la::BlockMax(scale);
    return r;
}

// Step 8: active-set mask (rows with lb == ub are always active, signed by
// ksi).
template <class T>
__device__ void AdmmActiveSet(const AdmmParameters<T>& params,
                              const AdmmProblemItem<T>& prob) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    const T* z = prob.z;
    const T* ksi = prob.ksi;
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        const T lo = prob.lb[idx] - prob.n[idx],
                hi = prob.ub[idx] - prob.n[idx];
        int8_t a = 0;
        if (prob.lb[idx] == prob.ub[idx])
            a = ksi[idx] >= T(0) ? 1 : -1;
        else if (z[idx] == hi && ksi[idx] > params.active_tol)
            a = 1;
        else if (z[idx] == lo && ksi[idx] < -params.active_tol)
            a = -1;
        prob.active[idx] = a;
    }
    __syncthreads();
}

// Before AdmmKernel with ruiz_iters > 0: computes the scales and replaces every
// item by its scaled problem (docs/ruiz_math.tex). This and UnscaleKernel are
// kernels of their own because their code in AdmmKernel slows its loop down,
// even when it does not run.
template <class T>
__global__ void EquilibrateKernel(AdmmParameters<T> params,
                                  AdmmProblemBatched<T> prob) {
    const AdmmProblemItem<T> prob_i = prob.Item(blockIdx.x);
    // AdmmKernel only fills the *_prev buffers and tmp later.
    Equilibrate(prob_i, params.ruiz_iters, /*scale_cost=*/false,
                KktRowNorms<T>{prob_i.x_prev, prob_i.u_prev, prob_i.mu_prev,
                               prob_i.nu_prev, prob_i.nu_K_prev, prob_i.tmp});
    ScaleAdmmProblem(prob_i, ScalingDirection::kScale, threadIdx.x, blockDim.x);
}

// After AdmmKernel with ruiz_iters > 0: takes the data and the solution back to
// the original problem.
template <class T>
__global__ void UnscaleKernel(AdmmParameters<T> params,
                              AdmmProblemBatched<T> prob) {
    const AdmmProblemItem<T> prob_i = prob.Item(blockIdx.x);
    ScaleAdmmProblem(prob_i, ScalingDirection::kUnscale, threadIdx.x,
                     blockDim.x);
    __syncthreads();
    AdmmActiveSet(params, prob_i);
}

// One block per batch item runs the whole ADMM loop. All control flow is
// block-uniform (scalars come from BlockMax), so there is no host
// synchronisation.
template <class T>
__global__ void AdmmKernel(AdmmParameters<T> params,
                           AdmmProblemBatched<T> prob) {
    const size_t i = blockIdx.x;
    const int horizon = prob.horizon;
    const int n_x = prob.n_x;
    const int n_u = prob.n_u;
    const int n_h = prob.n_h;
    const int n_rows = (horizon + 1) * prob.n_c;

    // -------------- //
    // INITIALIZATION //
    // -------------- //
    const AdmmProblemItem<T> prob_i = prob.Item(i);

    // With the equilibration, EquilibrateKernel has set the scales.
    if (params.ruiz_iters <= 0) InitScales(prob_i, threadIdx.x, blockDim.x);

    // Update x, u, mu, nu_prev buffers (the warm start is the first proximal
    // point); RowRho's barrier publishes them.
    for (int idx = threadIdx.x; idx < (horizon + 1) * n_x; idx += blockDim.x)
        prob_i.x_prev[idx] = prob_i.x[idx];
    for (int idx = threadIdx.x; idx < horizon * n_u; idx += blockDim.x)
        prob_i.u_prev[idx] = prob_i.u[idx];
    for (int idx = threadIdx.x; idx < (horizon + 1) * n_x; idx += blockDim.x)
        prob_i.mu_prev[idx] = prob_i.mu[idx];
    for (int idx = threadIdx.x; idx < horizon * n_h; idx += blockDim.x)
        prob_i.nu_prev[idx] = prob_i.nu[idx];
    for (int idx = threadIdx.x; idx < static_cast<int>(prob_i.n_h_K);
         idx += blockDim.x)
        prob_i.nu_K_prev[idx] = prob_i.nu_K[idx];

    // Initialize rho. rho_bar lives in prob_i; <= 0 on entry means "use
    // params.rho_init". One thread writes it, all read it after the barrier.
    if (threadIdx.x == 0) {
        const T rho_bar0 =
            *prob_i.rho_bar > T(0) ? *prob_i.rho_bar : params.rho_init;
        *prob_i.rho_bar = fmin(fmax(rho_bar0, params.rho_min), params.rho_max);
    }
    __syncthreads();
    RowRho(params, prob_i);

    // Initialize residuals
    const T inf = T(INFINITY);
    Residuals<T> res{inf, inf, inf, T(0), T(0), T(0), T(0)};

    // Initialize Riccati object: a view of the prob_i buffers, so it sees every
    // in-place update of the augmented cost (Qc..Sc) and writes x, u, mu, nu
    // in place.
    const RiccatiItem<T> riccati_i = MakeRiccati(params, prob_i);

    AdmmStatus status = AdmmStatus::kRunning;
    bool rho_changed = true;

    // ------------------- //
    // ADMM ITERATION LOOP //
    // ------------------- //
    int it = 1;  // read after the loop (iterations performed)
    for (; it <= params.max_iter; ++it) {
        // Quadratic terms (Qc, Rc, Sc) only change with rho
        if (rho_changed) AugmentQuadratic(prob_i, prob_i.rho, params.sigma);

        // Scratch: tmp = ksi - rho z, consumed by AugmentLinear
        for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
            prob_i.tmp[idx] = prob_i.ksi[idx] - prob_i.rho[idx] * prob_i.z[idx];
            prob_i.z_prev[idx] = prob_i.z[idx];
        }
        __syncthreads();

        // Linear terms (qc, rc) from tmp, x_prev, u_prev
        AugmentLinear(params, prob_i);

        // 3: inner LQR
        RiccatiStatus lqr = RiccatiStatus::kSuccess;
        if (rho_changed) lqr = RiccatiFactorize<T>(riccati_i);
        rho_changed = false;
        if (lqr == RiccatiStatus::kSuccess) lqr = RiccatiSolve<T>(riccati_i);
        if (lqr != RiccatiStatus::kSuccess) {
            status = AdmmStatus::kFailed;
            break;
        }

        // 4-5. Scratch: tmp = M x + N u at the new iterate, consumed by the
        // relaxation / z projection / ksi update
        ConstraintEval(prob_i, prob_i.x, prob_i.u, prob_i.tmp);
        AdmmProjectUpdate(params, prob_i, prob_i.tmp);

        // 6-7
        const bool check_termination =
            it % params.check_convergence_every == 0 || it == params.max_iter;
        const bool update_rho = params.rho_strategy != RhoStrategy::kFixed &&
                                it % params.rho_update_every == 0;

        if (!check_termination && !update_rho) continue;
        res = IterateResiduals(prob_i, params.ruiz_iters > 0);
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
            // res is block-uniform, so every thread takes the same branch.
            const T rho_bar = *prob_i.rho_bar;
            const T new_rho_bar = AdmmUpdateRho(rho_bar, res, params);
            if (new_rho_bar != rho_bar) {
                __syncthreads();  // every thread has read the old rho_bar
                if (threadIdx.x == 0) *prob_i.rho_bar = new_rho_bar;
                __syncthreads();  // RowRho reads the new one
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
    // With the equilibration, UnscaleKernel follows.
    if (params.ruiz_iters <= 0) AdmmActiveSet(params, prob_i);
    if (threadIdx.x == 0) {
        *prob_i.iters = it > params.max_iter ? params.max_iter : it;
        *prob_i.status = static_cast<int32_t>(status);
        *prob_i.r_dual = res.dual;
        *prob_i.r_prim_eq = res.prim_eq;
        *prob_i.r_prim_ineq = res.prim_ineq;
    }
}

template <class T>
void Run(const AdmmParameters<T>& params, const AdmmProblemBatched<T>& prob,
         cudaStream_t stream) {
    if (prob.n_batch == 0) return;

    // One block per batch item; every buffer is pre-allocated in `prob`, so
    // there is no workspace and no per-block scratch.
    const int n_dim = std::max(static_cast<int>(prob.n_x + prob.n_u),
                               static_cast<int>(prob.n_c));
    int dev = 0;
    CudaCheck(cudaGetDevice(&dev), "cudaGetDevice");
    const int n_threads = ThreadsPerItem(
        AdmmKernel<T>, static_cast<int>(prob.n_batch), n_dim, 0, dev);
    const bool scaled = params.ruiz_iters > 0;
    if (scaled) {
        EquilibrateKernel<T>
            <<<prob.n_batch, n_threads, 0, stream>>>(params, prob);
        CudaCheck(cudaGetLastError(), "equilibrate kernel launch");
    }
    AdmmKernel<T><<<prob.n_batch, n_threads, 0, stream>>>(params, prob);
    CudaCheck(cudaGetLastError(), "admm kernel launch");
    if (scaled) {
        UnscaleKernel<T><<<prob.n_batch, n_threads, 0, stream>>>(params, prob);
        CudaCheck(cudaGetLastError(), "unscale kernel launch");
    }
}

}  // namespace
}  // namespace cuda

template <class T>
void Admm(const AdmmParameters<T>& params, const AdmmProblemBatched<T>& prob,
          cudaStream_t stream) {
    cuda::Run<T>(params, prob, stream);
}

template <class T>
AdmmProblemBatched<T> MakeAdmmCuda(size_t n_batch, size_t horizon, size_t n_x,
                                   size_t n_u, size_t n_c, size_t n_h,
                                   size_t n_h_K) {
    if (n_h > n_x + n_u) throw std::invalid_argument("need n_h <= n_x + n_u");
    if (n_h_K > n_x) throw std::invalid_argument("need n_h_K <= n_x");
    // Value-initialized: every array starts as nullptr, so FreeAdmmCuda can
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
        auto allocate = [](auto& ptr, size_t n) {
            using Ptr = std::remove_reference_t<decltype(ptr)>;
            using U = std::remove_pointer_t<Ptr>;
            if (n == 0) return;
            void* d = nullptr;
            cuda::CudaCheck(cudaMalloc(&d, n * sizeof(U)), "cudaMalloc");
            ptr = static_cast<Ptr>(d);
            cuda::CudaCheck(cudaMemset(d, 0, n * sizeof(U)), "cudaMemset");
        };
        ForEachAdmmArray(p, allocate);
        ForEachCudaFactorsArray(p, allocate);
    } catch (...) {
        FreeAdmmCuda(p);
        throw;
    }
    return p;
}

template <class T>
void FreeAdmmCuda(AdmmProblemBatched<T>& p) {
    auto release = [](auto& ptr, size_t) {
        cudaFree(ptr);
        ptr = nullptr;
    };
    ForEachAdmmArray(p, release);
    ForEachCudaFactorsArray(p, release);
}

#define BOCQP_INST(T)                                                  \
    template void Admm<T>(const AdmmParameters<T>&,                    \
                          const AdmmProblemBatched<T>&, cudaStream_t); \
    template AdmmProblemBatched<T> MakeAdmmCuda<T>(                    \
        size_t, size_t, size_t, size_t, size_t, size_t, size_t);       \
    template void FreeAdmmCuda<T>(AdmmProblemBatched<T>&);
BOCQP_INST(float)
BOCQP_INST(double)
#undef BOCQP_INST

}  // namespace bocqp
