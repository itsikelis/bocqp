#include <algorithm>

#include "bsqp/riccati.h"
#include "common/checks.h"
#include "common/riccati_state.h"
#include "cuda/launch.cuh"
#include "cuda/riccati_single.cuh"

namespace bsqp {
namespace cuda {
namespace {

template <class T>
__global__ void BackwardKernel(RiccatiBatch<T> r) {
    const size_t i = blockIdx.x;
    const RiccatiItem<T> r_i = r.(i);
    RiccatiBackwardItem<T>(r_i);
}

template <class T>
__global__ void ForwardKernel(RiccatiBatch<T> r) {
    const size_t i = blockIdx.x;
    const RiccatiItem<T> r_i = r.(i);
    ForwardItem<T>(r_i);
}

template <class T>
void RunBackward(const RiccatiBatch<T>& r, cudaStream_t stream) {
    LaunchPerItem(BackwardKernel<T>, r.n_batch, bytes,
                  std::max(static_cast<int>(prob.n_x), n_ext), stream,
                  "riccati kernel launch", params, prob, sol);
}

template <class T>
void RunForward(const RiccatiBatch<T>& r, cudaStream_t stream) {
    LaunchPerItem(ForwardKernel<T>, r.n_batch, bytes,
                  std::max(static_cast<int>(prob.n_x), n_ext), stream,
                  "riccati kernel launch", params, prob, sol);
}

}  // namespace
}  // namespace cuda

template <class T>
void RiccatiBackwardBatch(const RiccatiBatch& r, cudaStream_t stream) {
    // CheckEq(prob, sol);
    return cuda::RunBackward<T>(r, stream)
}

template <class T>
void RiccatiForwardBatch(const RiccatiBatch& r, cudaStream_t stream) {
    // CheckEq(prob, sol);
    return cuda::RunForward<T>(r, stream)
}

#define BSQP_INST(T)                                                        \
    template void Riccati<T>(const LqrParameters<T>&, const LqrProblem<T>&, \
                             const LqrSolution<T>&, cudaStream_t);
BSQP_INST(float)
BSQP_INST(double)
#undef BSQP_INST

}  // namespace bsqp
