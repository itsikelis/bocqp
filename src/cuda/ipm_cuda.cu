#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "bocqp/ipm.h"
#include "common/ipm_util.h"
#include "common/math_util.h"
#include "common/residuals.h"
#include "common/scaling_util.h"
#include "cuda/launch.cuh"
#include "cuda/linalg.cuh"
#include "cuda/qp_common.cuh"
#include "cuda/riccati_single.cuh"
#include "cuda/scaling.cuh"

// GPU version of src/cpu/ipm_cpu.cc, with the same functions. Equation and
// algorithm numbers refer to docs/ipm_riccati_math.tex. With ruiz_iters > 0 the
// solver runs on the scaled problem of docs/ruiz_math.tex.
// The functions are block-cooperative, like those of cuda/qp_common.cuh, and
// the scalars they return are block-uniform.

namespace bocqp {
namespace cuda {
namespace {

template <class T>
__device__ int NumRows(const IpmProblemItem<T>& prob) {
    return static_cast<int>((prob.horizon + 1) * prob.n_c);
}

// Finds the bounds in use (prob.sides): the finite ones, except on the rows at
// k = 0 that do not involve u_0, which are constant as x_0 = 0. Returns the
// largest violation of these constant rows, in the units of the original
// problem. `scaled` as in CalculateResiduals.
template <class T>
__device__ T FindSides(const IpmProblemItem<T>& prob, bool scaled) {
    const int n_rows = NumRows(prob), n_c = prob.n_c, n_u = prob.n_u;
    T violation = T(0);
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        const T lb = prob.lb[idx], ub = prob.ub[idx];
        uint32_t sides =
            (IsNegInf(lb) ? 0 : kLowerSide) | (IsPosInf(ub) ? 0 : kUpperSide);
        bool constant = idx < n_c;
        if (constant && prob.horizon > 0) {
            const T* row = prob.N + static_cast<size_t>(idx) * n_u;
            for (int j = 0; j < n_u; ++j) constant &= row[j] == T(0);
        }
        if (constant) {
            sides = 0;
            const T n = prob.n[idx];
            const T off = fmax(NanToInf(lb - n), NanToInf(n - ub));
            const T f = scaled ? T(1) / prob.scaling.c[idx] : T(1);
            violation = fmax(violation, off * f);
        }
        prob.sides[idx] = static_cast<uint8_t>(sides);
    }
    return la::BlockMax(violation);
}

// v = 0. The caller syncs.
template <class T>
__device__ void SetZero(T* v, int len) {
    for (int idx = threadIdx.x; idx < len; idx += blockDim.x) v[idx] = T(0);
}

// Starting point (see IpmParameters::warm_start). Returns the number of bounds
// in use.
template <class T>
__device__ int Initialize(const IpmParameters<T>& params,
                          const IpmProblemItem<T>& prob) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_rows = NumRows(prob);
    if (!params.warm_start) {
        SetZero(prob.x, (horizon + 1) * n_x);
        SetZero(prob.u, horizon * static_cast<int>(prob.n_u));
        SetZero(prob.mu, (horizon + 1) * n_x);
        SetZero(prob.nu, horizon * static_cast<int>(prob.n_h));
        SetZero(prob.nu_K, static_cast<int>(prob.n_h_K));
    }
    SetZero(prob.x, n_x);  // x_0 is fixed

    int n_active = 0;
    auto init_side = [&](bool active, T* ksi, T* s) {
        if (!active) {
            *ksi = T(0);
            *s = T(1);
            return;
        }
        ++n_active;
        *ksi = params.warm_start ? fmax(*ksi, params.warm_start_min) : T(1);
        *s = params.warm_start ? fmax(*s, params.warm_start_min) : T(1);
    };
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        const uint32_t sides = prob.sides[idx];
        init_side(sides & kLowerSide, &prob.ksi_l[idx], &prob.s_l[idx]);
        init_side(sides & kUpperSide, &prob.ksi_u[idx], &prob.s_u[idx]);
    }
    return la::BlockSum(n_active);
}

// Mean (5) of multiplier * slack after a step of length alpha.
template <class T>
__device__ T Gap(const IpmProblemItem<T>& prob, const IpmStep<T>& step, T alpha,
                 int n_active) {
    const int n_rows = NumRows(prob);
    T sum = T(0);
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x)
        sum += (prob.ksi_l[idx] + alpha * step.ksi_l[idx]) *
                   (prob.s_l[idx] + alpha * step.s_l[idx]) +
               (prob.ksi_u[idx] + alpha * step.ksi_u[idx]) *
                   (prob.s_u[idx] + alpha * step.s_u[idx]);
    return la::BlockSum(sum) / T(n_active);
}

// The rows of `res` written by the shared CalculateResiduals.
template <class T>
__device__ KktRows<T> MakeRows(const IpmResidual<T>& res) {
    return {res.x, res.u, res.b, res.d, res.d_K};
}

// Residuals (3) of the KKT conditions at the current iterate, in prob.res
// (without r_l, r_u), and their norms in the units of the original problem.
// Also updates ksi; overwrites the scratch buffer prob.tmp. `scaled` as in
// CalculateResiduals.
template <class T>
__device__ Residuals<T> IterateResiduals(const IpmProblemItem<T>& prob,
                                         int n_active, bool scaled) {
    const int n_rows = NumRows(prob);
    const IpmResidual<T>& res = prob.res;

    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x)
        prob.ksi[idx] = prob.ksi_u[idx] - prob.ksi_l[idx];
    __syncthreads();
    Residuals<T> r = CalculateResiduals</*write=*/true>(
        prob,
        KktPoint<T>{prob.x, prob.u, prob.mu, prob.nu, prob.nu_K, prob.ksi},
        KktOffsets<T>{prob.q, prob.r, prob.b, prob.d, prob.d_K}, prob.tmp,
        scaled, MakeRows(res));

    // e = w - z, with z the value of w at which the slack is exact. f takes the
    // row to the original problem.
    T norm = T(0), scale = T(0), sum = T(0);
    auto acc = [&](T w, T e, T f) {
        norm = fmax(norm, NanToInf(fabs(e) * f));
        scale = fmax(scale, f * fmax(fabs(w), fabs(w - e)));
    };
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        const T w = prob.tmp[idx], g = w + prob.n[idx];
        const T s_l = prob.s_l[idx], s_u = prob.s_u[idx];
        const uint32_t sides = prob.sides[idx];
        const T e_l = sides & kLowerSide ? g - prob.lb[idx] - s_l : T(0);
        const T e_h = sides & kUpperSide ? g - prob.ub[idx] + s_u : T(0);
        const T f = scaled ? T(1) / prob.scaling.c[idx] : T(1);
        if (sides & kLowerSide) acc(w, e_l, f);
        if (sides & kUpperSide) acc(w, e_h, f);
        res.l[idx] = e_l;
        res.h[idx] = e_h;
        sum += prob.ksi_l[idx] * s_l + prob.ksi_u[idx] * s_u;
    }
    // The barriers of the reductions publish res.l and res.h.
    r.prim_ineq = la::BlockMax(norm);
    r.scale_prim_ineq = la::BlockMax(scale);
    sum = la::BlockSum(sum);
    if (n_active > 0) r.gap = NanToInf(sum / T(n_active));
    if (scaled) r.gap /= *prob.scaling.cost;
    return r;
}

// Augmented matrices (11) with the weights (7).
template <class T>
__device__ void BuildQuadratic(const IpmParameters<T>& params,
                               const IpmProblemItem<T>& prob) {
    const int n_rows = NumRows(prob);
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        const T ksi_l = prob.ksi_l[idx], ksi_u = prob.ksi_u[idx];
        prob.theta[idx] =
            ksi_l * InverseSlack(prob.s_l[idx], ksi_l, params.delta) +
            ksi_u * InverseSlack(prob.s_u[idx], ksi_u, params.delta);
    }
    __syncthreads();
    AugmentQuadratic(prob, prob.theta, T(0));
}

// Linear terms (11) of the Newton step for the residuals res. Overwrites the
// scratch buffer prob.tmp with gamma (9).
template <class T>
__device__ void BuildLinear(const IpmParameters<T>& params,
                            const IpmProblemItem<T>& prob,
                            const IpmResidual<T>& res) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c, n_rows = NumRows(prob);
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x)
        prob.tmp[idx] =
            WeightedResidual(prob.s_l[idx], prob.ksi_l[idx], params.delta,
                             res.l[idx], res.r_l[idx]) +
            WeightedResidual(prob.s_u[idx], prob.ksi_u[idx], params.delta,
                             res.h[idx], -res.r_u[idx]);
    __syncthreads();
    for (int idx = threadIdx.x; idx < (horizon + 1) * n_x; idx += blockDim.x) {
        const int k = idx / n_x, a = idx % n_x;
        prob.qc[idx] = res.x[idx] + la::Dot(n_c, prob.M + k * sz_cx + a, n_x,
                                            prob.tmp + k * n_c, 1);
    }
    for (int idx = threadIdx.x; idx < horizon * n_u; idx += blockDim.x) {
        const int k = idx / n_u, a = idx % n_u;
        prob.rc[idx] = res.u[idx] + la::Dot(n_c, prob.N + k * sz_cu + a, n_u,
                                            prob.tmp + k * n_c, 1);
    }
    __syncthreads();
}

// Steps (8) of the slacks and inequality multipliers from step.x, step.u.
// Overwrites the scratch buffer prob.tmp.
template <class T>
__device__ void RecoverStep(const IpmParameters<T>& params,
                            const IpmProblemItem<T>& prob,
                            const IpmResidual<T>& res, const IpmStep<T>& step) {
    const int n_rows = NumRows(prob);
    ConstraintEval(prob, step.x, step.u, prob.tmp);
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        const uint32_t sides = prob.sides[idx];
        const T dg = prob.tmp[idx];
        const T e_l = dg + res.l[idx], e_h = dg + res.h[idx];
        const T dksi_l = -WeightedResidual(prob.s_l[idx], prob.ksi_l[idx],
                                           params.delta, e_l, res.r_l[idx]);
        const T dksi_u = WeightedResidual(prob.s_u[idx], prob.ksi_u[idx],
                                          params.delta, e_h, -res.r_u[idx]);
        const bool lower = sides & kLowerSide, upper = sides & kUpperSide;
        step.ksi_l[idx] = lower ? dksi_l : T(0);
        step.ksi_u[idx] = upper ? dksi_u : T(0);
        step.s_l[idx] = lower ? e_l + params.delta * dksi_l : T(0);
        step.s_u[idx] = upper ? -e_h + params.delta * dksi_u : T(0);
    }
    __syncthreads();
}

// Algorithm 2: solves the Newton system (6) for the residuals res with the
// current factorization.
template <class T>
__device__ RiccatiStatus NewtonStep(const IpmParameters<T>& params,
                                    const IpmProblemItem<T>& prob,
                                    const IpmResidual<T>& res,
                                    const IpmStep<T>& step) {
    BuildLinear(params, prob, res);
    const RiccatiStatus status =
        RiccatiSolve<T>(MakeRiccati(params, prob, res, step));
    if (status == RiccatiStatus::kSuccess) RecoverStep(params, prob, res, step);
    return status;
}

// Algorithm 3: min(1, eta x the step length to the boundary).
template <class T>
__device__ T StepSearch(const IpmProblemItem<T>& prob, const IpmStep<T>& step,
                        T eta) {
    const int n_rows = NumRows(prob);
    T alpha = T(INFINITY);
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        alpha = StepToBoundary(alpha, prob.s_l[idx], step.s_l[idx]);
        alpha = StepToBoundary(alpha, prob.s_u[idx], step.s_u[idx]);
        alpha = StepToBoundary(alpha, prob.ksi_l[idx], step.ksi_l[idx]);
        alpha = StepToBoundary(alpha, prob.ksi_u[idx], step.ksi_u[idx]);
    }
    return fmin(T(1), eta * la::BlockMin(alpha));
}

// Largest |v[idx]| over the entries of the calling thread, and acc (NaN ->
// inf).
template <class T>
__device__ T AbsMax(T acc, const T* v, int len) {
    for (int idx = threadIdx.x; idx < len; idx += blockDim.x)
        acc = fmax(acc, NanToInf(fabs(v[idx])));
    return acc;
}

// Residual (16) of the Newton system at `step`, written to prob.res_ref.
// Returns its inf-norm, without the stationarity in x_0. Overwrites the scratch
// buffer prob.tmp.
template <class T>
__device__ T NewtonResidual(const IpmParameters<T>& params,
                            const IpmProblemItem<T>& prob,
                            const IpmStep<T>& step) {
    const int H = prob.horizon, n_x = prob.n_x, n_u = prob.n_u, n_h = prob.n_h,
              n_h_K = prob.n_h_K, n_rows = NumRows(prob);
    const IpmResidual<T>&res = prob.res, &e = prob.res_ref;
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x)
        prob.tmp[idx] = step.ksi_u[idx] - step.ksi_l[idx];
    __syncthreads();
    CalculateResiduals</*write=*/true>(
        prob,
        KktPoint<T>{step.x, step.u, step.mu, step.nu, step.nu_K, prob.tmp},
        KktOffsets<T>{res.x, res.u, res.b, res.d, res.d_K}, prob.tmp,
        /*scaled=*/false, MakeRows(e));
    T norm = AbsMax(T(0), e.x + n_x, H * n_x);
    norm = AbsMax(norm, e.u, H * n_u);
    norm = AbsMax(norm, e.b, H * n_x);
    norm = AbsMax(norm, e.d, H * n_h);
    norm = AbsMax(norm, e.d_K, n_h_K);
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        const uint32_t sides = prob.sides[idx];
        const T dg = prob.tmp[idx];
        const T ds_l = step.s_l[idx], ds_u = step.s_u[idx],
                dksi_l = step.ksi_l[idx], dksi_u = step.ksi_u[idx];
        const T row[4] = {
            sides & kLowerSide ? res.l[idx] + dg - ds_l + params.delta * dksi_l
                               : T(0),
            sides & kUpperSide ? res.h[idx] + dg + ds_u - params.delta * dksi_u
                               : T(0),
            res.r_l[idx] + prob.ksi_l[idx] * ds_l + prob.s_l[idx] * dksi_l,
            res.r_u[idx] + prob.ksi_u[idx] * ds_u + prob.s_u[idx] * dksi_u};
        e.l[idx] = row[0];
        e.h[idx] = row[1];
        e.r_l[idx] = row[2];
        e.r_u[idx] = row[3];
#pragma unroll
        for (int j = 0; j < 4; ++j) norm = fmax(norm, NanToInf(fabs(row[j])));
    }
    return la::BlockMax(norm);  // its barriers publish e
}

// v += alpha dv for every variable, dv being its entry in `step`; v is taken
// from `to`, an IpmProblemItem or another IpmStep.
template <class T, class To>
__device__ void TakeStep(const IpmProblemItem<T>& prob, const IpmStep<T>& step,
                         T alpha, const To& to) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_h = prob.n_h, n_h_K = prob.n_h_K, n_rows = NumRows(prob);
    auto add = [alpha](const T* dv, T* v, int len) {
        for (int idx = threadIdx.x; idx < len; idx += blockDim.x)
            v[idx] += alpha * dv[idx];
    };
    add(step.x, to.x, (horizon + 1) * n_x);
    add(step.u, to.u, horizon * n_u);
    add(step.mu, to.mu, (horizon + 1) * n_x);
    add(step.nu, to.nu, horizon * n_h);
    add(step.nu_K, to.nu_K, n_h_K);
    add(step.ksi_l, to.ksi_l, n_rows);
    add(step.ksi_u, to.ksi_u, n_rows);
    add(step.s_l, to.s_l, n_rows);
    add(step.s_u, to.s_u, n_rows);
    __syncthreads();
}

// One round of iterative refinement (Sec. 4.4) of prob.step. Returns whether
// the refined step, prob.step_ref, has the smaller residual.
template <class T>
__device__ bool Refine(const IpmParameters<T>& params,
                       const IpmProblemItem<T>& prob) {
    const T before = NewtonResidual(params, prob, prob.step);
    if (NewtonStep(params, prob, prob.res_ref, prob.step_ref) !=
        RiccatiStatus::kSuccess)
        return false;
    TakeStep(prob, prob.step, T(1), prob.step_ref);
    return NewtonResidual(params, prob, prob.step_ref) < before;
}

// One iteration of Algorithm 1 from the residuals in prob.res, with gap the
// mean of multiplier * slack. Returns kRunning, or kFailed without a step.
template <bool refine, class T>
__device__ IpmStatus Iterate(const IpmParameters<T>& params,
                             const IpmProblemItem<T>& prob, T gap,
                             int n_active) {
    const int n_rows = NumRows(prob);
    const IpmResidual<T>& res = prob.res;
    const IpmStep<T>& step = prob.step;

    BuildQuadratic(params, prob);
    if (RiccatiFactorize<T>(MakeRiccati(params, prob, res, step)) !=
        RiccatiStatus::kSuccess)
        return IpmStatus::kFailed;

    // Predictor (12)
    for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
        res.r_l[idx] = prob.s_l[idx] * prob.ksi_l[idx];
        res.r_u[idx] = prob.s_u[idx] * prob.ksi_u[idx];
    }
    __syncthreads();
    if (NewtonStep(params, prob, res, step) != RiccatiStatus::kSuccess)
        return IpmStatus::kFailed;

    // Corrector (14), with the same factorization. Without bounds the predictor
    // is already the exact Newton step.
    if (n_active > 0) {
        const T alpha_aff = StepSearch(prob, step, T(1));
        const T ratio = Gap(prob, step, alpha_aff, n_active) / gap;
        const T target = ratio * ratio * ratio * gap;
        for (int idx = threadIdx.x; idx < n_rows; idx += blockDim.x) {
            const uint32_t sides = prob.sides[idx];
            if (sides & kLowerSide)
                res.r_l[idx] += step.s_l[idx] * step.ksi_l[idx] - target;
            if (sides & kUpperSide)
                res.r_u[idx] += step.s_u[idx] * step.ksi_u[idx] - target;
        }
        __syncthreads();
        if (NewtonStep(params, prob, res, step) != RiccatiStatus::kSuccess)
            return IpmStatus::kFailed;
    }

    // A copy of the pointers: a reference to one of the two steps would keep
    // prob in memory.
    const IpmStep<T> best =
        refine && Refine(params, prob) ? prob.step_ref : prob.step;
    TakeStep(prob, best, StepSearch(prob, best, params.eta), prob);
    return IpmStatus::kRunning;
}

// Before IpmKernel with ruiz_iters > 0: computes the scales and replaces every
// item by its scaled problem (docs/ruiz_math.tex). This and IpmUnscaleKernel
// are kernels of their own for the reason given in admm_cuda.cu.
template <class T>
__global__ void IpmEquilibrateKernel(IpmParameters<T> params,
                                     IpmProblemBatched<T> prob) {
    const IpmProblemItem<T> prob_i = prob.Item(blockIdx.x);
    const IpmResidual<T>& res = prob_i.res;
    Equilibrate(prob_i, params.ruiz_iters, params.scale_cost,
                KktRowNorms<T>{res.x, res.u, res.b, res.d, res.d_K, res.l});
    ScaleIpmProblem(prob_i, ScalingDirection::kScale, threadIdx.x, blockDim.x);
}

// After IpmKernel with ruiz_iters > 0: takes the data and the solution back to
// the original problem.
template <class T>
__global__ void IpmUnscaleKernel(IpmProblemBatched<T> prob) {
    ScaleIpmProblem(prob.Item(blockIdx.x), ScalingDirection::kUnscale,
                    threadIdx.x, blockDim.x);
}

// One block per batch item runs the whole IPM loop. All control flow is
// block-uniform, so there is no host synchronisation. params.refine is a
// template parameter, so that the default does not pay for the refinement.
template <class T, bool refine>
__global__ void IpmKernel(IpmParameters<T> params, IpmProblemBatched<T> prob) {
    const IpmProblemItem<T> prob_i = prob.Item(blockIdx.x);
    // With the equilibration, IpmEquilibrateKernel has set the scales.
    const bool scaled = params.ruiz_iters > 0;
    if (!scaled) InitScales(prob_i, threadIdx.x, blockDim.x);

    const T violation = FindSides(prob_i, scaled);
    const int n_active = Initialize(params, prob_i);
    const T cost = scaled ? *prob_i.scaling.cost : T(1);

    IpmStatus status = IpmStatus::kRunning;
    Residuals<T> norms;
    int it = 0;  // steps taken
    while (true) {
        norms = IterateResiduals(prob_i, n_active, scaled);
        if (violation > params.abs_tol) {
            norms.prim_ineq = fmax(norms.prim_ineq, violation);
            status = IpmStatus::kFailed;
        } else if (!IsFinite(norms)) {
            status = IpmStatus::kFailed;
        } else if (IsConverged(params.abs_tol, params.rel_tol, norms)) {
            status = IpmStatus::kSolved;
        } else if (it >= params.max_iter) {
            status = IpmStatus::kMaxIter;
        } else {
            status =
                Iterate<refine>(params, prob_i, norms.gap * cost, n_active);
        }
        if (status != IpmStatus::kRunning) break;
        ++it;
    }

    // With the equilibration, IpmUnscaleKernel follows.
    if (threadIdx.x == 0) {
        *prob_i.iters = it;
        *prob_i.status = static_cast<int32_t>(status);
        *prob_i.r_dual = norms.dual;
        *prob_i.r_prim_eq = norms.prim_eq;
        *prob_i.r_prim_ineq = norms.prim_ineq;
        *prob_i.gap = norms.gap;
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
    const auto kernel =
        params.refine ? IpmKernel<T, true> : IpmKernel<T, false>;
    const int n_threads =
        ThreadsPerItem(kernel, static_cast<int>(prob.n_batch), n_dim, 0, dev);
    const bool scaled = params.ruiz_iters > 0;
    if (scaled) {
        IpmEquilibrateKernel<T>
            <<<prob.n_batch, n_threads, 0, stream>>>(params, prob);
        CudaCheck(cudaGetLastError(), "ipm equilibrate kernel launch");
    }
    kernel<<<prob.n_batch, n_threads, 0, stream>>>(params, prob);
    CudaCheck(cudaGetLastError(), "ipm kernel launch");
    if (scaled) {
        IpmUnscaleKernel<T><<<prob.n_batch, n_threads, 0, stream>>>(prob);
        CudaCheck(cudaGetLastError(), "ipm unscale kernel launch");
    }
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
