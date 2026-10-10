#include "diffsqp/riccati.hpp"
#include "launch.cuh"
#include "riccati_item.cuh"

namespace diffsqp {
namespace cuda_detail {
namespace {

// One block per batch item. Scratch: riccati_scratch_n T's, then n_ext pivots (EQ only).
template <class T, bool EQ, class Prob, class Sol>
__global__ void riccati_kernel(Prob prob, Sol sol, unsigned char* gscratch, size_t item_bytes) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const size_t i = blockIdx.x;
  const Item<T> item(prob, sol, i);
  EqItem<T> eq;
  if constexpr (EQ) eq = EqItem<T>(prob, sol, i);
  const int n_ext = prob.n_u + eq.n_h;

  T* scr = reinterpret_cast<T*>(gscratch ? gscratch + i * item_bytes : smem_raw);
  int* piv = reinterpret_cast<int*>(scr + riccati_scratch_n(prob.n_x, prob.n_u, n_ext));
  riccati_backward_item<T, EQ>(prob, item, eq, scr, nullptr, piv);
  riccati_forward_item<T, EQ>(prob, item, eq);
}

template <class T, bool EQ, class Prob, class Sol>
void run(const Prob& prob, const Sol& sol, int n_h, void* stream) {
  const int n_ext = prob.n_u + n_h;
  const size_t bytes = riccati_scratch_n(prob.n_x, prob.n_u, n_ext) * sizeof(T) + (EQ ? n_ext * sizeof(int) : 0);
  launch_per_item(riccati_kernel<T, EQ, Prob, Sol>, prob.n_batch, bytes, std::max(prob.n_x, n_ext),
                  static_cast<cudaStream_t>(stream), "riccati kernel launch", prob, sol);
}

}  // namespace
}  // namespace cuda_detail

template <class T>
void riccati_cuda(const LqrProblem<T>& prob, const LqrSolution<T>& sol, void* stream) {
  cuda_detail::run<T, false>(prob, sol, 0, stream);
}

template <class T>
void riccati_eq_cuda(const EqLqrProblem<T>& prob, const EqLqrSolution<T>& sol, void* stream) {
  cuda_detail::run<T, true>(prob, sol, prob.n_h, stream);
}

#define DIFFSQP_INST(T)                                                                          \
  template void riccati_cuda<T>(const LqrProblem<T>&, const LqrSolution<T>&, void*);             \
  template void riccati_eq_cuda<T>(const EqLqrProblem<T>&, const EqLqrSolution<T>&, void*);
DIFFSQP_INST(float)
DIFFSQP_INST(double)
#undef DIFFSQP_INST

}  // namespace diffsqp
