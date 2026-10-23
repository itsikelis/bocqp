#ifndef SRC_COMMON_CHECKS_H_
#define SRC_COMMON_CHECKS_H_
#include <stdexcept>

#include "bsqp/qp.h"
#include "bsqp/riccati.h"

namespace bsqp {

// Host-side checks of the equality-constraint fields, run by the entry points
// when n_h > 0, before launching the equality-constrained recursion. `Problem`
// is LqrProblem or QpProblem.
template <class Problem>
void CheckEqProblem(const Problem& prob) {
    if (prob.n_h < 1 || prob.n_h > prob.n_u)
        throw std::invalid_argument("need 1 <= n_h <= n_u");
    if (!prob.C || !prob.D || !prob.d)
        throw std::invalid_argument("equality-constrained solve needs C, D, d");
}

template <class T>
void CheckEq(const LqrProblem<T>& prob, const LqrSolution<T>& sol) {
    CheckEqProblem(prob);
    if (!sol.Knu || !sol.knu || !sol.nu)
        throw std::invalid_argument(
            "equality-constrained solve needs Knu, knu, nu");
}

template <class T>
void CheckEq(const QpProblem<T>& prob, const QpSolution<T>& sol) {
    CheckEqProblem(prob);
    if (!sol.nu)
        throw std::invalid_argument("equality-constrained solve needs nu");
}

}  // namespace bsqp

#endif  // SRC_COMMON_CHECKS_H_
