// Problem sizes, solver tolerances and the pass/fail rule shared by the CPU
// and CUDA tests.
#ifndef TESTS_CASES_H_
#define TESTS_CASES_H_

#include <vector>

#include "bocqp/admm.h"
#include "tests/random_problem.h"

namespace bocqp {
namespace test {

// {n_batch, horizon, n_x, n_u, n_h, n_c}
static const std::vector<ProblemDims> kCases = {
    {16, 30, 2, 1, 0, 2},  {8, 10, 1, 1, 0, 1}, {8, 1, 3, 2, 1, 2},
    {16, 20, 4, 2, 1, 3},  {8, 20, 6, 3, 0, 0}, {8, 20, 6, 3, 3, 4},
    {32, 50, 12, 4, 2, 8},
};

// Admm stopping tolerance (abs_tol = rel_tol) and the largest difference
// allowed between the Admm and OSQP x, u (MaxRelDiff).
template <class T>
struct Tolerance;

template <>
struct Tolerance<double> {
    static constexpr double kSolver = 1e-6;
    static constexpr double kOsqp = 1e-3;
};

template <>
struct Tolerance<float> {
    static constexpr double kSolver = 1e-4;
    static constexpr double kOsqp = 5e-2;
};

template <class T>
AdmmParameters<T> TestParameters() {
    AdmmParameters<T> params{};
    params.abs_tol = T(Tolerance<T>::kSolver);
    params.rel_tol = T(Tolerance<T>::kSolver);
    // A few random items need ~6000 iterations at the double tolerance.
    params.max_iter = 20000;
    return params;
}

}  // namespace test
}  // namespace bocqp

#endif  // TESTS_CASES_H_
