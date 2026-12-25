// Problem sizes, solver tolerances and the pass/fail rule shared by the CPU
// and CUDA tests.
#ifndef TESTS_CASES_H_
#define TESTS_CASES_H_

#include <vector>

#include "bocqp/admm.h"
#include "bocqp/ipm.h"
#include "tests/random_problem.h"

namespace bocqp {
namespace test {

// {n_batch, horizon, n_x, n_u, n_h, n_c, n_h_K, n_h_state}
static const std::vector<ProblemDims> kCases = {
    {16, 30, 2, 1, 0, 2},  {8, 10, 1, 1, 0, 1},    {8, 1, 3, 2, 1, 2},
    {16, 20, 4, 2, 1, 3},  {8, 20, 6, 3, 0, 0},    {8, 20, 6, 3, 3, 4},
    {32, 50, 12, 4, 2, 8}, {8, 20, 6, 3, 0, 3, 2}, {8, 20, 6, 3, 2, 3, 1, 1},
};

// Sizes for the default IpmParameters, up to that of a humanoid.
static const std::vector<ProblemDims> kDefaultParameterCases = {
    {16, 20, 4, 2, 1, 4},
    {16, 20, 12, 6, 2, 24},
    {4, 20, 71, 59, 2, 142},
};

// Stopping tolerance of Admm and Ipm (absolute = relative) and the largest
// difference allowed between their x, u and those of OSQP (MaxRelDiff).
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

template <class T>
IpmParameters<T> TestIpmParameters() {
    IpmParameters<T> params{};
    params.tol_stat = T(Tolerance<T>::kSolver);
    params.tol_eq = T(Tolerance<T>::kSolver);
    params.tol_ineq = T(Tolerance<T>::kSolver);
    params.tol_comp = T(Tolerance<T>::kSolver);
    params.rel_tol = T(Tolerance<T>::kSolver);
    return params;
}

}  // namespace test
}  // namespace bocqp

#endif  // TESTS_CASES_H_
