#ifndef SRC_COMMON_CHECKS_H_
#define SRC_COMMON_CHECKS_H_
#include <stdexcept>

#include "bsqp/qp.h"

namespace bsqp {

// Host-side checks of the equality-constraint fields, run by the QP entry
// points when n_h > 0, before launching the equality-constrained recursion.
template <class T>
void CheckEq(const QpProblem<T>& prob, const QpSolution<T>& sol) {
    if (prob.n_h < 1 || prob.n_h > prob.n_u)
        throw std::invalid_argument("need 1 <= n_h <= n_u");
    if (!prob.C || !prob.D || !prob.d)
        throw std::invalid_argument("equality-constrained solve needs C, D, d");
    if (!sol.nu)
        throw std::invalid_argument("equality-constrained solve needs nu");
}

}  // namespace bsqp

#endif  // SRC_COMMON_CHECKS_H_
