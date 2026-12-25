#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "bocqp/ipm.h"
#include "common/ipm_util.h"
#include "common/math_util.h"
#include "common/stationarity.h"
#include "cuda/launch.cuh"
#include "cuda/linalg.cuh"
#include "cuda/qp_common.cuh"
#include "cuda/riccati_single.cuh"

namespace bocqp {
namespace cuda {
namespace {

// The functions below are block-cooperative: every thread of the block calls
// them with identical arguments, what they write is visible to the whole block
// on return, and the scalars they return are block-uniform.

// v[0..len) <- value, without a barrier.
template <class T>
__device__ void Fill(T* v, int len, T value) {
    for (int idx = threadIdx.x; idx < len; idx += blockDim.x) v[idx] = value;
}

// v += alpha dv, without a barrier.
template <class T>
__device__ void Axpy(T alpha, const T* dv, T* v, int len) {
    for (int idx = threadIdx.x; idx < len; idx += blockDim.x)
        v[idx] += alpha * dv[idx];
}

// Largest |v[idx]| of this thread's share and acc (NaN -> inf).
template <class T>
__device__ T ThreadAbsMax(T acc, const T* v, int len) {
    for (int idx = threadIdx.x; idx < len; idx += blockDim.x)
        acc = Max(acc, NanToInf(T(fabs(v[idx]))));
    return acc;
}

// Starting slack and multiplier of one side (see IpmWarmStart).
template <class T>
__device__ void InitializeSide(const IpmParameters<T>& params, bool active,
                               T dist, T* lam, T* t) {
    if (!active) {
        *lam = T(0);
        *t = T(1);
    } else if (params.warm_start == IpmWarmStart::kPrimalDual) {
        *lam = Max(*lam, params.warm_start_min);
        *t = Max(*t, params.warm_start_min);
    } else {
        const T t0 = Max(dist, T(kIpmInitSlack));
        *t = t0;
        *lam = params.mu0 / t0;
    }
}

// Starting point from params.warm_start. Returns the number of active sides,
// i.e. finite bounds.
template <class T>
__device__ int Initialize(const IpmParameters<T>& params,
                          const IpmProblemItem<T>& prob) {
    const int horizon = prob.horizon;
    const int n_x = prob.n_x;
    const int n_rows = (horizon + 1) * prob.n_c;

    if (params.warm_start == IpmWarmStart::kCold) {
        Fill(prob.x, (horizon + 1) * n_x, T(0));
        Fill(prob.u, horizon * static_cast<int>(prob.n_u), T(0));
    } else {
        Fill(prob.x, n_x, T(0));  // x_0 is fixed
    }
    if (params.warm_start != IpmWarmStart::kPrimalDual) {
        Fill(prob.mu, (horizon + 1) * n_x, T(0));
        Fill(prob.nu, horizon * static_cast<int>(prob.n_h), T(0));
        Fill(prob.nu_K, static_cast<int>(prob.n_h_K), T(0));
    }
    __syncthreads();

    ConstraintEval(prob, prob.x, prob.u, prob.tmp);
    int n_active = 0;
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        const T g = prob.tmp[idx] + prob.n[idx];
        const bool lower = !IsNegInf(prob.lb[idx]);
        const bool upper = !IsPosInf(prob.ub[idx]);
        prob.sides[idx] = (lower ? kLowerSide : 0) | (upper ? kUpperSide : 0);
        InitializeSide(params, lower, g - prob.lb[idx], &prob.lam_l[idx],
                       &prob.t_l[idx]);
        InitializeSide(params, upper, prob.ub[idx] - g, &prob.lam_u[idx],
                       &prob.t_u[idx]);
        n_active += (lower ? 1 : 0) + (upper ? 1 : 0);
    }
    return la::BlockSum(n_active);  // barrier
}

// Residuals of the KKT conditions at the current iterate (res_x .. res_ub) and
// their norms. Also updates ksi; overwrites the scratch buffer prob.tmp.
template <class T>
__device__ IpmResiduals<T> CalculateResiduals(const IpmProblemItem<T>& prob,
                                              int n_active) {
    const int horizon = prob.horizon;
    const int n_x = prob.n_x;
    const int n_u = prob.n_u;
    const int n_h = prob.n_h;
    const int n_rows = (horizon + 1) * prob.n_c;

    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x)
        prob.ksi[idx] = prob.lam_u[idx] - prob.lam_l[idx];
    __syncthreads();
    const Stationarity<T> st =
        CalculateStationarity(prob, T(0), prob.res_x, prob.res_u);

    T eq = T(0);
    for (int idx = threadIdx.x; idx < horizon * n_x; idx += blockDim.x) {
        const int k = idx / n_x;
        const T* a = prob.A + static_cast<size_t>(idx) * n_x;
        const T* b = prob.B + static_cast<size_t>(idx) * n_u;
        T s = prob.b[idx] - prob.x[idx + n_x];
        for (int j = 0; j < n_x; ++j) s += a[j] * prob.x[k * n_x + j];
        for (int j = 0; j < n_u; ++j) s += b[j] * prob.u[k * n_u + j];
        prob.res_dyn[idx] = s;
        eq = Max(eq, NanToInf(T(fabs(s))));
    }
    for (int idx = threadIdx.x; idx < horizon * n_h; idx += blockDim.x) {
        const int k = idx / n_h;
        const T* c = prob.C + static_cast<size_t>(idx) * n_x;
        const T* d = prob.D + static_cast<size_t>(idx) * n_u;
        T s = prob.d[idx];
        for (int j = 0; j < n_x; ++j) s += c[j] * prob.x[k * n_x + j];
        for (int j = 0; j < n_u; ++j) s += d[j] * prob.u[k * n_u + j];
        prob.res_eq[idx] = s;
        eq = Max(eq, NanToInf(T(fabs(s))));
    }
    for (int idx = threadIdx.x; idx < static_cast<int>(prob.n_h_K);
         idx += blockDim.x) {
        const T s = prob.d_K[idx] + la::Dot(n_x, prob.C_K + idx * n_x, 1,
                                            prob.x + horizon * n_x, 1);
        prob.res_eq_K[idx] = s;
        eq = Max(eq, NanToInf(T(fabs(s))));
    }
    T norm_primal = ThreadAbsMax(T(0), prob.x, (horizon + 1) * n_x);
    norm_primal = ThreadAbsMax(norm_primal, prob.u, horizon * n_u);

    ConstraintEval(prob, prob.x, prob.u, prob.tmp);
    T ineq = T(0), comp = T(0), sum = T(0);
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        const T g = prob.tmp[idx] + prob.n[idx];
        const bool lower = prob.sides[idx] & kLowerSide;
        const bool upper = prob.sides[idx] & kUpperSide;
        const T res_lb = lower ? g - prob.lb[idx] - prob.t_l[idx] : T(0);
        const T res_ub = upper ? g - prob.ub[idx] + prob.t_u[idx] : T(0);
        prob.res_lb[idx] = res_lb;
        prob.res_ub[idx] = res_ub;
        ineq = Max(ineq,
                   Max(NanToInf(T(fabs(res_lb))), NanToInf(T(fabs(res_ub)))));
        if (lower || upper)
            norm_primal = Max(norm_primal, NanToInf(T(fabs(g))));
        // A bound whose side is masked still has to hold.
        ineq = Max(ineq, Max(lower ? T(0) : prob.lb[idx] - g,
                             upper ? T(0) : g - prob.ub[idx]));
        const T comp_l = prob.lam_l[idx] * prob.t_l[idx],
                comp_u = prob.lam_u[idx] * prob.t_u[idx];
        comp = Max(comp, Max(NanToInf(comp_l), NanToInf(comp_u)));
        sum += comp_l + comp_u;
    }

    IpmResiduals<T> r;
    r.stat = st.res;
    r.norm_dual = st.norm;
    r.eq = la::BlockMax(eq);
    r.ineq = la::BlockMax(ineq);
    r.comp = la::BlockMax(comp);
    r.norm_primal = la::BlockMax(norm_primal);
    sum = la::BlockSum(sum);
    r.gap = n_active > 0 ? sum / n_active : T(0);
    return r;
}

// Right-hand sides of the linearized complementarity conditions:
// lam t + (second_order ? dlam dt : 0) - target, with the step in
// dlam_*, dt_* (0 on inactive sides).
template <class T>
__device__ void SetComplementarity(const IpmProblemItem<T>& prob, T target,
                                   bool second_order) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        const bool lower = prob.sides[idx] & kLowerSide;
        const bool upper = prob.sides[idx] & kUpperSide;
        const T c2_l = second_order ? prob.dlam_l[idx] * prob.dt_l[idx] : T(0);
        const T c2_u = second_order ? prob.dlam_u[idx] * prob.dt_u[idx] : T(0);
        prob.comp_l[idx] =
            lower ? prob.lam_l[idx] * prob.t_l[idx] + c2_l - target : T(0);
        prob.comp_u[idx] =
            upper ? prob.lam_u[idx] * prob.t_u[idx] + c2_u - target : T(0);
    }
    __syncthreads();
}

// weight = lam_l / t_l + lam_u / t_u per row, then Q_c, R_c, S_c.
template <class T>
__device__ void BuildQuadratic(const IpmProblemItem<T>& prob) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x)
        prob.weight[idx] =
            prob.lam_l[idx] / prob.t_l[idx] + prob.lam_u[idx] / prob.t_u[idx];
    __syncthreads();
    AugmentQuadratic(prob, prob.weight, T(0));
}

// q_c = res_x + M^T e, r_c = res_u + N^T e, with e the part of the step of
// lam_u - lam_l that does not depend on (dx, du). Overwrites the scratch buffer
// prob.tmp.
template <class T>
__device__ void BuildLinear(const IpmProblemItem<T>& prob) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    const T* e = prob.tmp;
    for (int idx = threadIdx.x; idx < (horizon + 1) * n_c; idx += blockDim.x)
        prob.tmp[idx] =
            (prob.comp_l[idx] + prob.lam_l[idx] * prob.res_lb[idx]) /
                prob.t_l[idx] -
            (prob.comp_u[idx] - prob.lam_u[idx] * prob.res_ub[idx]) /
                prob.t_u[idx];
    __syncthreads();
    for (int idx = threadIdx.x; idx < (horizon + 1) * n_x; idx += blockDim.x) {
        const int k = idx / n_x, a = idx % n_x;
        const T* Mk = prob.M + k * sz_cx;
        T s = prob.res_x[idx];
        for (int j = 0; j < n_c; ++j) s += Mk[j * n_x + a] * e[k * n_c + j];
        prob.qc[idx] = s;
    }
    for (int idx = threadIdx.x; idx < horizon * n_u; idx += blockDim.x) {
        const int k = idx / n_u, a = idx % n_u;
        const T* Nk = prob.N + k * sz_cu;
        T s = prob.res_u[idx];
        for (int j = 0; j < n_c; ++j) s += Nk[j * n_u + a] * e[k * n_c + j];
        prob.rc[idx] = s;
    }
    __syncthreads();
}

// Steps of the slacks and multipliers from (dx, du). Returns the largest step
// length in [0, 1] that keeps them nonnegative. Overwrites the scratch buffer
// prob.tmp.
template <class T>
__device__ T RecoverStep(const IpmProblemItem<T>& prob) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    ConstraintEval(prob, prob.dx, prob.du, prob.tmp);
    T alpha = T(1);
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        const bool lower = prob.sides[idx] & kLowerSide;
        const bool upper = prob.sides[idx] & kUpperSide;
        const T dg = prob.tmp[idx];
        const T dt_l = lower ? dg + prob.res_lb[idx] : T(0);
        const T dt_u = upper ? -dg - prob.res_ub[idx] : T(0);
        const T dlam_l = MultiplierStep(prob.lam_l[idx], prob.t_l[idx], dt_l,
                                        prob.comp_l[idx]);
        const T dlam_u = MultiplierStep(prob.lam_u[idx], prob.t_u[idx], dt_u,
                                        prob.comp_u[idx]);
        prob.dt_l[idx] = dt_l;
        prob.dt_u[idx] = dt_u;
        prob.dlam_l[idx] = dlam_l;
        prob.dlam_u[idx] = dlam_u;
        alpha = Min(alpha, StepToBoundary(prob.t_l[idx], dt_l));
        alpha = Min(alpha, StepToBoundary(prob.t_u[idx], dt_u));
        alpha = Min(alpha, StepToBoundary(prob.lam_l[idx], dlam_l));
        alpha = Min(alpha, StepToBoundary(prob.lam_u[idx], dlam_u));
    }
    return -la::BlockMax(-alpha);  // barrier
}

// Mean of multiplier * slack after a step of length alpha.
template <class T>
__device__ T GapAfterStep(const IpmProblemItem<T>& prob, T alpha,
                          int n_active) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    T sum = T(0);
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x)
        sum += (prob.lam_l[idx] + alpha * prob.dlam_l[idx]) *
                   (prob.t_l[idx] + alpha * prob.dt_l[idx]) +
               (prob.lam_u[idx] + alpha * prob.dlam_u[idx]) *
                   (prob.t_u[idx] + alpha * prob.dt_u[idx]);
    sum = la::BlockSum(sum);
    return n_active > 0 ? sum / n_active : T(0);
}

// Takes the step, then raises the multipliers and slacks of the active sides to
// their lower bounds.
template <class T>
__device__ void TakeStep(const IpmParameters<T>& params,
                         const IpmProblemItem<T>& prob, T alpha) {
    const int horizon = prob.horizon;
    const int n_x = prob.n_x, n_u = prob.n_u, n_h = prob.n_h;
    const int n_rows = (horizon + 1) * prob.n_c;
    const T lam_min = IpmFloor(params.lam_min), t_min = IpmFloor(params.t_min);
    Axpy(alpha, prob.dx, prob.x, (horizon + 1) * n_x);
    Axpy(alpha, prob.du, prob.u, horizon * n_u);
    Axpy(alpha, prob.dmu, prob.mu, (horizon + 1) * n_x);
    Axpy(alpha, prob.dnu, prob.nu, horizon * n_h);
    Axpy(alpha, prob.dnu_K, prob.nu_K, static_cast<int>(prob.n_h_K));
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        if (prob.sides[idx] & kLowerSide) {
            prob.lam_l[idx] =
                Max(prob.lam_l[idx] + alpha * prob.dlam_l[idx], lam_min);
            prob.t_l[idx] = Max(prob.t_l[idx] + alpha * prob.dt_l[idx], t_min);
        }
        if (prob.sides[idx] & kUpperSide) {
            prob.lam_u[idx] =
                Max(prob.lam_u[idx] + alpha * prob.dlam_u[idx], lam_min);
            prob.t_u[idx] = Max(prob.t_u[idx] + alpha * prob.dt_u[idx], t_min);
        }
    }
    __syncthreads();
}

// mask_equal_bounds: drops or restores sides of the rows with lb == ub. Returns
// the number of active sides.
template <class T>
__device__ int UpdateMasks(const IpmParameters<T>& params,
                           const IpmProblemItem<T>& prob, int n_active) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    int change = 0;
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x)
        if (prob.lb[idx] == prob.ub[idx])
            change += UpdateEqualRowMask(params, &prob.lam_l[idx],
                                         &prob.lam_u[idx], &prob.t_l[idx],
                                         &prob.t_u[idx], &prob.sides[idx]);
    return n_active + la::BlockSum(change);  // barrier
}

// One linear solve of the corrector with the factorization of the predictor:
// only q_c, r_c change. Returns the step length to the boundary.
template <class T>
__device__ T SolveCorrector(const IpmProblemItem<T>& prob,
                            const RiccatiItem<T>& riccati, T target,
                            bool second_order) {
    SetComplementarity(prob, target, second_order);
    BuildLinear(prob);
    // Feasible, as in the predictor: the constraints have not changed.
    RiccatiSolve<T>(riccati);
    return RecoverStep(prob);
}

// One predictor-corrector iteration from the residuals res of the current
// iterate. Returns kRunning, or the reason why no step was taken.
template <class T>
__device__ IpmStatus Iterate(const IpmParameters<T>& params,
                             const IpmProblemItem<T>& prob,
                             const RiccatiItem<T>& riccati,
                             const IpmResiduals<T>& res, int n_active) {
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
        // correction.
        const T gap_aff = GapAfterStep(prob, alpha, n_active);
        const T ratio = gap_aff / res.gap;
        const T target = Max(ratio * ratio * ratio * res.gap, tau_min);
        alpha = SolveCorrector(prob, riccati, target, true);
        // The correction can do harm far from the central path: center only.
        if (GapAfterStep(prob, alpha, n_active) >
            T(kIpmMaxCorrectorGap) * gap_aff)
            alpha = SolveCorrector(prob, riccati, target, false);
    }

    alpha = DampStep(alpha);
    if (alpha <= params.alpha_min) return IpmStatus::kMinStep;
    TakeStep(params, prob, alpha);
    return IpmStatus::kRunning;
}

// One block per batch item runs the whole loop. All control flow is
// block-uniform (scalars come from BlockMax / BlockSum), so there is no host
// synchronisation.
template <class T>
__global__ void IpmKernel(IpmParameters<T> params, IpmProblemBatched<T> prob) {
    const size_t i = blockIdx.x;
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

    if (threadIdx.x == 0) {
        *prob_i.iters = it;
        *prob_i.status = static_cast<int32_t>(status);
        *prob_i.r_stat = res.stat;
        *prob_i.r_eq = res.eq;
        *prob_i.r_ineq = res.ineq;
        *prob_i.r_comp = res.comp;
        *prob_i.gap = res.gap;
    }
}

template <class T>
void Run(const IpmParameters<T>& params, const IpmProblemBatched<T>& prob,
         cudaStream_t stream) {
    if (prob.n_batch == 0) return;

    // One block per batch item; every buffer is pre-allocated in `prob`, so
    // there is no workspace and no per-block scratch.
    const int n_dim = std::max(static_cast<int>(prob.n_x + prob.n_u),
                               static_cast<int>(prob.n_c));
    int dev = 0;
    CudaCheck(cudaGetDevice(&dev), "cudaGetDevice");
    const int n_threads = ThreadsPerItem(
        IpmKernel<T>, static_cast<int>(prob.n_batch), n_dim, 0, dev);
    IpmKernel<T><<<prob.n_batch, n_threads, 0, stream>>>(params, prob);
    CudaCheck(cudaGetLastError(), "ipm kernel launch");
}

}  // namespace
}  // namespace cuda

template <class T>
void Ipm(const IpmParameters<T>& params, const IpmProblemBatched<T>& prob,
         cudaStream_t stream) {
    cuda::Run<T>(params, prob, stream);
}

template <class T>
IpmProblemBatched<T> MakeIpmCuda(size_t n_batch, size_t horizon, size_t n_x,
                                 size_t n_u, size_t n_c, size_t n_h,
                                 size_t n_h_K) {
    if (n_h > n_x + n_u) throw std::invalid_argument("need n_h <= n_x + n_u");
    if (n_h_K > n_x) throw std::invalid_argument("need n_h_K <= n_x");
    // Value-initialized: every array starts as nullptr, so FreeIpmCuda can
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
        auto allocate = [](auto& ptr, size_t n) {
            using Ptr = std::remove_reference_t<decltype(ptr)>;
            using U = std::remove_pointer_t<Ptr>;
            if (n == 0) return;
            void* d = nullptr;
            cuda::CudaCheck(cudaMalloc(&d, n * sizeof(U)), "cudaMalloc");
            ptr = static_cast<Ptr>(d);
            cuda::CudaCheck(cudaMemset(d, 0, n * sizeof(U)), "cudaMemset");
        };
        ForEachIpmArray(p, allocate);
        ForEachCudaFactorsArray(p, allocate);
    } catch (...) {
        FreeIpmCuda(p);
        throw;
    }
    return p;
}

template <class T>
void FreeIpmCuda(IpmProblemBatched<T>& p) {
    auto release = [](auto& ptr, size_t) {
        cudaFree(ptr);
        ptr = nullptr;
    };
    ForEachIpmArray(p, release);
    ForEachCudaFactorsArray(p, release);
}

#define BOCQP_INST(T)                                                          \
    template void Ipm<T>(const IpmParameters<T>&, const IpmProblemBatched<T>&, \
                         cudaStream_t);                                        \
    template IpmProblemBatched<T> MakeIpmCuda<T>(                              \
        size_t, size_t, size_t, size_t, size_t, size_t, size_t);               \
    template void FreeIpmCuda<T>(IpmProblemBatched<T>&);
BOCQP_INST(float)
BOCQP_INST(double)
#undef BOCQP_INST

}  // namespace bocqp
