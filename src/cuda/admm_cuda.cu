#include <algorithm>
#include <stdexcept>
#include <type_traits>

#include "bsqp/admm.h"
#include "common/math_util.h"
#include "cuda/launch.cuh"
#include "cuda/linalg.cuh"
#include "cuda/riccati_single.cuh"

namespace bsqp {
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
        if (r.r_prim > params.rb_mu * r.r_dual)
            v = rho_bar * params.rb_tau;
        else if (r.r_dual > params.rb_mu * r.r_prim)
            v = rho_bar / params.rb_tau;
    } else if (params.rho_strategy == RhoStrategy::kOsqp) {
        const T p = r.r_prim / fmax(r.norm_p, tiny);
        const T d = r.r_dual / fmax(r.norm_d, tiny);
        const T f = sqrt(p / fmax(d, tiny));
        if (f > params.osqp_thr || f * params.osqp_thr < T(1)) v = rho_bar * f;
    }
    return fmin(fmax(v, params.rho_min), params.rho_max);
}

// Q_c = Q + M^T diag(rho) M + sigma I
// R_c = R + N^T diag(rho) N + sigma I,
// S_c = S + N^T diag(rho) M. All stages in parallel.
template <class T>
__device__ void AugmentQuadratic(const AdmmParameters<T>& params,
                                 const AdmmProblemItem<T>& prob) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c;
    const T sigma = params.sigma;
    const T* w = prob.rho;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_uu = static_cast<size_t>(n_u) * n_u,
                 sz_ux = static_cast<size_t>(n_u) * n_x,
                 sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (size_t idx = threadIdx.x; idx < (horizon + 1) * sz_xx;
         idx += blockDim.x) {
        const size_t k = idx / sz_xx;
        const int a = (idx % sz_xx) / n_x, b = idx % n_x;
        const T* Mk = prob.M + k * sz_cx;
        const T* wk = w + k * n_c;
        T s = prob.Q[idx] + (a == b ? sigma : T(0));
        for (int j = 0; j < n_c; ++j)
            s += Mk[j * n_x + a] * wk[j] * Mk[j * n_x + b];
        prob.Qc[idx] = s;
    }
    for (size_t idx = threadIdx.x; idx < horizon * sz_uu; idx += blockDim.x) {
        const size_t k = idx / sz_uu;
        const int a = (idx % sz_uu) / n_u, b = idx % n_u;
        const T* Nk = prob.N + k * sz_cu;
        const T* wk = w + k * n_c;
        T s = prob.R[idx] + (a == b ? sigma : T(0));
        for (int j = 0; j < n_c; ++j)
            s += Nk[j * n_u + a] * wk[j] * Nk[j * n_u + b];
        prob.Rc[idx] = s;
    }
    for (size_t idx = threadIdx.x; idx < horizon * sz_ux; idx += blockDim.x) {
        const size_t k = idx / sz_ux;
        const int a = (idx % sz_ux) / n_x, b = idx % n_x;
        const T* Mk = prob.M + k * sz_cx;
        const T* Nk = prob.N + k * sz_cu;
        const T* wk = w + k * n_c;
        T s = prob.S[idx];
        for (int j = 0; j < n_c; ++j)
            s += Nk[j * n_u + a] * wk[j] * Mk[j * n_x + b];
        prob.Sc[idx] = s;
    }
    __syncthreads();
}

// q_c = q + M^T g - sigma dx_prev
// r_c = r + N^T g - sigma du_prev
// g = ksi - rho z per row [horizon+1, n_c], read from the scratch buffer
// prob.tmp (the caller fills it and syncs).
template <class T>
__device__ void AugmentLinear(const AdmmParameters<T>& params,
                              const AdmmProblemItem<T>& prob) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c;
    const T sigma = params.sigma;
    const T* g = prob.tmp;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (int idx = threadIdx.x; idx < (horizon + 1) * n_x; idx += blockDim.x) {
        const int k = idx / n_x, a = idx % n_x;
        const T* Mk = prob.M + k * sz_cx;
        T s = prob.q[idx] - sigma * prob.dx_prev[idx];
        for (int j = 0; j < n_c; ++j) s += Mk[j * n_x + a] * g[k * n_c + j];
        prob.qc[idx] = s;
    }
    for (int idx = threadIdx.x; idx < horizon * n_u; idx += blockDim.x) {
        const int k = idx / n_u, a = idx % n_u;
        const T* Nk = prob.N + k * sz_cu;
        T s = prob.r[idx] - sigma * prob.du_prev[idx];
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

// out_k = M_k dx_k + N_k du_k at the current (prob.dx, prob.du), without the
// offset n (terminal stage: M only). out [horizon+1, n_c], usually the scratch
// buffer prob.tmp.
template <class T>
__device__ void ConstraintEval(const AdmmProblemItem<T>& prob, T* out) {
    const int horizon = prob.horizon;
    const int n_x = prob.n_x;
    const int n_u = prob.n_u;
    const int n_c = prob.n_c;

    for (int idx = threadIdx.x; idx < (horizon + 1) * n_c; idx += blockDim.x) {
        const int k = idx / n_c;
        const T* Mrow = prob.M + static_cast<size_t>(idx) * n_x;
        T s = T(0);
        for (int a = 0; a < n_x; ++a) s += Mrow[a] * prob.dx[k * n_x + a];
        if (k < horizon) {
            const T* Nrow = prob.N + static_cast<size_t>(idx) * n_u;
            for (int a = 0; a < n_u; ++a) s += Nrow[a] * prob.du[k * n_u + a];
        }
        out[idx] = s;
    }
    __syncthreads();
}

// Steps 4-5: relaxation of dx, du and of the multipliers mu, nu against their
// *_prev buffers (which then hold the relaxed values), z projection onto
// [lb - n, ub - n], ksi update. w = M dx + N du at the unrelaxed iterate
// (ConstraintEval), so zhat = alpha w + (1 - alpha) z_prev is the relaxed one.
template <class T>
__device__ void AdmmProjectUpdate(const AdmmParameters<T>& params,
                                  const AdmmProblemItem<T>& prob, const T* w) {
    const int horizon = prob.horizon;
    const int n_x = prob.n_x;
    const int n_u = prob.n_u;
    const int n_rows = (horizon + 1) * prob.n_c, n_h = prob.n_h;
    const T a = params.alpha;

    Relax(a, (horizon + 1) * n_x, prob.dx, prob.dx_prev);
    Relax(a, horizon * n_u, prob.du, prob.du_prev);
    Relax(a, (horizon + 1) * n_x, prob.mu, prob.mu_prev);
    Relax(a, horizon * n_h, prob.nu, prob.nu_prev);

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

// Stationarity of the original QP at the (dx, du) of `prob`, with dynamics
// multipliers mu, equality multipliers nu and inequality multipliers xi = ksi
// (block-reduced, NaN -> inf):
//   x rows (k >= 1): Q dx + S^T du + q - mu_k + A^T mu_{k+1} + M^T xi (+ C^T
//   nu) u rows:          (R + gamma I) du + S dx + r + B^T mu_{k+1} + N^T xi (+
//   D^T nu)
// (no S, A, C terms at the terminal stage; dx_0 is fixed so its rows are
// skipped).
template <class T>
__device__ Stationarity<T> CalculateStationarity(
    const AdmmParameters<T>& params, const AdmmProblemItem<T>& prob) {
    const int horizon = prob.horizon;
    const int n_x = prob.n_x;
    const int n_u = prob.n_u;
    const int n_c = prob.n_c;
    const int n_h = prob.n_h;
    const int n_xu = n_x + n_u;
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

    T rmax = T(0), nmax = T(0);
    for (int idx = threadIdx.x; idx < (horizon + 1) * n_xu; idx += blockDim.x) {
        const int k = idx / n_xu, col = idx % n_xu;
        const bool last = k == horizon;
        T hx = T(0), lin, ay = T(0);
        if (col < n_x) {
            if (k == 0) continue;
            const int a = col;
            for (int j = 0; j < n_x; ++j)
                hx += prob.Q[k * sz_xx + a * n_x + j] * dx[k * n_x + j];
            lin = prob.q[k * n_x + a];
            ay = -mu[k * n_x + a];
            for (int j = 0; j < n_c; ++j)
                ay += prob.M[k * sz_cx + j * n_x + a] * xi[k * n_c + j];
            if (!last) {
                for (int j = 0; j < n_u; ++j)
                    hx += prob.S[k * sz_ux + j * n_x + a] * du[k * n_u + j];
                for (int j = 0; j < n_x; ++j)
                    ay +=
                        prob.A[k * sz_xx + j * n_x + a] * mu[(k + 1) * n_x + j];
                if (n_h > 0) {
                    for (int j = 0; j < n_h; ++j)
                        ay += prob.C[k * sz_hx + j * n_x + a] * nu[k * n_h + j];
                }
            }
        } else {
            if (last) continue;
            const int a = col - n_x;
            for (int j = 0; j < n_u; ++j)
                hx += prob.R[k * sz_uu + a * n_u + j] * du[k * n_u + j];
            hx += params.riccati_gamma * du[k * n_u + a];
            for (int j = 0; j < n_x; ++j)
                hx += prob.S[k * sz_ux + a * n_x + j] * dx[k * n_x + j];
            lin = prob.r[k * n_u + a];
            for (int j = 0; j < n_x; ++j)
                ay += prob.B[k * sz_xu + j * n_u + a] * mu[(k + 1) * n_x + j];
            for (int j = 0; j < n_c; ++j)
                ay += prob.N[k * sz_cu + j * n_u + a] * xi[k * n_c + j];
            if (n_h > 0) {
                for (int j = 0; j < n_h; ++j)
                    ay += prob.D[k * sz_hu + j * n_u + a] * nu[k * n_h + j];
            }
        }
        const T res = fabs(hx + lin + ay);
        rmax = fmax(rmax, NanToInf(res));
        nmax = fmax(nmax, fmax(fabs(hx), fmax(fabs(lin), fabs(ay))));
    }
    return {la::BlockMax(rmax), la::BlockMax(nmax)};
}

// Step 6 at the relaxed iterate (Residuals has the definitions). Overwrites the
// scratch buffer prob.tmp with M dx + N du. Block-uniform result.
template <class T>
__device__ Residuals<T> CalculateResiduals(const AdmmParameters<T>& params,
                                           const AdmmProblemItem<T>& prob) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    const T* w = prob.tmp;
    const T* z = prob.z;
    ConstraintEval(prob, prob.tmp);
    T rp = T(0), np = T(0);
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        rp = fmax(rp, NanToInf(fabs(w[idx] - z[idx])));
        np = fmax(np, fmax(fabs(w[idx]), fabs(z[idx])));
    }
    const Stationarity<T> st = CalculateStationarity<T>(params, prob);
    Residuals<T> r;
    r.r_prim = la::BlockMax(rp);
    r.norm_p = la::BlockMax(np);
    r.r_dual = st.res;
    r.norm_d = st.norm;
    return r;
}

// Step 8: active-set mask (rows with lb == ub are always active, signed by
// ksi).
template <class T>
__device__ void AdmmActiveSet(const AdmmParameters<T>& params,
                              const AdmmProblemItem<T>& prob) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    const T* z = prob.z;
    const T* xi = prob.ksi;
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
        prob.active[idx] = a;
    }
    __syncthreads();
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

    // Update dx, du, mu, nu_prev buffers (the warm start is the first proximal
    // point); RowRho's barrier publishes them.
    for (int idx = threadIdx.x; idx < (horizon + 1) * n_x; idx += blockDim.x)
        prob_i.dx_prev[idx] = prob_i.dx[idx];
    for (int idx = threadIdx.x; idx < horizon * n_u; idx += blockDim.x)
        prob_i.du_prev[idx] = prob_i.du[idx];
    for (int idx = threadIdx.x; idx < (horizon + 1) * n_x; idx += blockDim.x)
        prob_i.mu_prev[idx] = prob_i.mu[idx];
    for (int idx = threadIdx.x; idx < horizon * n_h; idx += blockDim.x)
        prob_i.nu_prev[idx] = prob_i.nu[idx];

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
    Residuals<T> res{T(INFINITY), T(INFINITY), T(0), T(0)};

    // Initialize Riccati object: a view of the prob_i buffers, so it sees every
    // in-place update of the augmented cost (Qc..Sc) and writes dx, du, mu, nu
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
        if (rho_changed) AugmentQuadratic(params, prob_i);

        // Scratch: tmp = ksi - rho z, consumed by AugmentLinear
        for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
            prob_i.tmp[idx] = prob_i.ksi[idx] - prob_i.rho[idx] * prob_i.z[idx];
            prob_i.z_prev[idx] = prob_i.z[idx];
        }
        __syncthreads();

        // Linear terms (qc, rc) from tmp, dx_prev, du_prev
        AugmentLinear(params, prob_i);

        // 3: inner LQR
        if (rho_changed || params.lqr_mode == LqrMode::kFull)
            RiccatiBackwardItem<T>(riccati_i);
        else
            RiccatiBackwardLinearItem<T>(riccati_i);

        rho_changed = false;
        RiccatiForwardItem<T>(riccati_i);

        // 4-5. Scratch: tmp = M dx + N du at the new iterate, consumed by the
        // relaxation / z projection / ksi update
        ConstraintEval(prob_i, prob_i.tmp);
        AdmmProjectUpdate(params, prob_i, prob_i.tmp);

        // 6-7
        const bool check_termination =
            it % params.check_convergence_every == 0 || it == params.max_iter;
        const bool update_rho = params.rho_strategy != RhoStrategy::kFixed &&
                                it % params.rho_update_every == 0;

        if (!check_termination && !update_rho) continue;
        res = CalculateResiduals<T>(params, prob_i);
        if (isinf(res.r_prim) || isinf(res.r_dual)) {
            status = AdmmStatus::kFailed;
            break;
        }
        if (check_termination &&
            res.r_prim <= params.abs_tol + params.rel_tol * res.norm_p &&
            res.r_dual <= params.abs_tol + params.rel_tol * res.norm_d) {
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
    // rho, rho_bar, dx, du, mu, nu, ksi and z are already in prob_i.
    AdmmActiveSet(params, prob_i);
    if (threadIdx.x == 0) {
        *prob_i.iters = it > params.max_iter ? params.max_iter : it;
        *prob_i.status = static_cast<int32_t>(status);
        *prob_i.r_prim = res.r_prim;
        *prob_i.r_dual = res.r_dual;
    }
}

template <class T>
void Run(const AdmmParameters<T>& params, const AdmmProblemBatched<T>& prob,
         cudaStream_t stream) {
    if (prob.n_batch == 0) return;
    const int n_ext = prob.n_u + prob.n_h;

    // One block per batch item; every buffer is pre-allocated in `prob`, so
    // there is no workspace and no per-block scratch.
    const int n_dim = std::max(
        {static_cast<int>(prob.n_x), n_ext, static_cast<int>(prob.n_c)});
    int dev = 0;
    CudaCheck(cudaGetDevice(&dev), "cudaGetDevice");
    const int n_threads = ThreadsPerItem(
        AdmmKernel<T>, static_cast<int>(prob.n_batch), n_dim, 0, dev);
    AdmmKernel<T><<<prob.n_batch, n_threads, 0, stream>>>(params, prob);
    CudaCheck(cudaGetLastError(), "admm kernel launch");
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
    template void Admm<T>(const AdmmParameters<T>&,                         \
                          const AdmmProblemBatched<T>&, cudaStream_t);      \
    template AdmmProblemBatched<T> MakeAdmmCuda<T>(size_t, size_t, size_t,  \
                                                   size_t, size_t, size_t); \
    template void FreeAdmmCuda<T>(AdmmProblemBatched<T>&);
BSQP_INST(float)
BSQP_INST(double)
#undef BSQP_INST

}  // namespace bsqp
