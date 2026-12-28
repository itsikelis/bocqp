#ifndef SRC_CUDA_SCALING_CUH_
#define SRC_CUDA_SCALING_CUH_
// Ruiz equilibration of one batch item (docs/ruiz_math.tex). Block-cooperative
// like cuda/qp_common.cuh.
#include "common/scaling_util.h"
#include "cuda/linalg.cuh"

namespace bocqp {
namespace cuda {

// Algorithm 1: writes prob.scaling. Leaves all scales at 1 if n_iter is 0.
// Overwrites the buffers of `norms`.
template <class T, template <class, bool> class Problem>
__device__ void Equilibrate(const Problem<T, false>& prob, int n_iter,
                            bool scale_cost, const KktRowNorms<T>& norms) {
    InitScales(prob, threadIdx.x, blockDim.x);
    __syncthreads();
    if (n_iter <= 0) return;
    for (int it = 0; it < n_iter; ++it) {
        ComputeRowNorms(prob, norms, threadIdx.x, blockDim.x);
        __syncthreads();
        UpdateScales(prob, norms, threadIdx.x, blockDim.x);
        __syncthreads();
        if (!scale_cost) continue;
        CostNorms<T> cost = ComputeCostNorms(prob, threadIdx.x, blockDim.x);
        cost.sum = la::BlockSum(cost.sum);
        cost.linear = la::BlockMax(cost.linear);
        if (threadIdx.x == 0) *prob.scaling.cost = CostScale(prob, cost);
        __syncthreads();
    }
    RoundScales(prob, threadIdx.x, blockDim.x);
    __syncthreads();
}

}  // namespace cuda
}  // namespace bocqp

#endif  // SRC_CUDA_SCALING_CUH_
