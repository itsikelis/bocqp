#include "diffsqp/riccati.hpp"
#include "riccati_item.hpp"

namespace diffsqp {
namespace cpu_detail {
namespace {

template <class T, bool EQ, class Prob, class Sol>
void run(const Prob &prob, const Sol &sol, int n_h) {
#pragma omp parallel
  {
    RiccatiWork<T, EQ> w(prob.horizon, prob.n_x, prob.n_u, n_h);

#pragma omp for schedule(static)
    for (int bi = 0; bi < prob.n_batch; ++bi) {
      const Item<T> item(prob, sol, (size_t)bi);
      EqItem<T> eq;
      if constexpr (EQ) eq = EqItem<T>(prob, sol, (size_t)bi);
      riccati_backward_item<T, EQ>(prob, item, eq, w);
      riccati_forward_item<T, EQ>(prob, item, eq);
    }
  }
}

} // namespace
} // namespace cpu_detail

// Typical Riccati recursion (no constraints), Cholesky on R'.
template <class T>
void riccati_cpu(const LqrProblem<T> &prob, const LqrSolution<T> &sol) {
  cpu_detail::run<T, false>(prob, sol, 0);
}

// Equality-constrained recursion: LU on [R' D^T; D -eps I].
template <class T>
void riccati_eq_cpu(const EqLqrProblem<T> &prob, const EqLqrSolution<T> &sol) {
  cpu_detail::run<T, true>(prob, sol, prob.n_h);
}

#define DIFFSQP_INST(T)                                                        \
  template void riccati_cpu<T>(const LqrProblem<T> &, const LqrSolution<T> &); \
  template void riccati_eq_cpu<T>(const EqLqrProblem<T> &,                     \
                                  const EqLqrSolution<T> &);
DIFFSQP_INST(float)
DIFFSQP_INST(double)
#undef DIFFSQP_INST

} // namespace diffsqp
