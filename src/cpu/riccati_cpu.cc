#include "cpu/riccati_item.h"
#include "diffsqp/riccati.h"

namespace diffsqp {
namespace cpu_detail {
namespace {

template <class T, bool has_eq, class Prob, class Sol>
void Run(const Prob& prob, const Sol& sol, int n_h) {
#pragma omp parallel
    {
        RiccatiWork<T, has_eq> w(prob.horizon, prob.n_x, prob.n_u, n_h);

#pragma omp for schedule(static)
        for (int bi = 0; bi < prob.n_batch; ++bi) {
            const Item<T> item(prob, sol, static_cast<size_t>(bi));
            EqItem<T> eq;
            if constexpr (has_eq)
                eq = EqItem<T>(prob, sol, static_cast<size_t>(bi));
            RiccatiBackwardItem<T, has_eq>(prob, item, eq, w);
            RiccatiForwardItem<T, has_eq>(prob, item, eq);
        }
    }
}

}  // namespace
}  // namespace cpu_detail

// Typical Riccati recursion (no constraints), Cholesky on R'.
template <class T>
void RiccatiCpu(const LqrProblem<T>& prob, const LqrSolution<T>& sol) {
    cpu_detail::Run<T, false>(prob, sol, 0);
}

// Equality-constrained recursion: LU on [R' D^T; D -eps I].
template <class T>
void RiccatiEqCpu(const EqLqrProblem<T>& prob, const EqLqrSolution<T>& sol) {
    cpu_detail::Run<T, true>(prob, sol, prob.n_h);
}

#define DIFFSQP_INST(T)                                                       \
    template void RiccatiCpu<T>(const LqrProblem<T>&, const LqrSolution<T>&); \
    template void RiccatiEqCpu<T>(const EqLqrProblem<T>&,                     \
                                  const EqLqrSolution<T>&);
DIFFSQP_INST(float)
DIFFSQP_INST(double)
#undef DIFFSQP_INST

}  // namespace diffsqp
