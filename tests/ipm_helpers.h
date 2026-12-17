// Shared by the CPU and CUDA tests of the IPM.
#ifndef TESTS_IPM_HELPERS_H_
#define TESTS_IPM_HELPERS_H_

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "bocqp/ipm.h"
#include "tests/cases.h"
#include "tests/kkt.h"
#include "tests/random_problem.h"

namespace bocqp {
namespace test {

constexpr int32_t kIpmSolved = static_cast<int32_t>(IpmStatus::kSolved);

template <class T>
IpmProblemBatched<T> MakeCase(size_t c) {
    const ProblemDims& d = kCases[c];
    return MakeRandomIpmCpu<T>(d.n_batch, d.horizon, d.n_x, d.n_u, d.n_h, d.n_c,
                               /*seed=*/c);
}

// Every item must be solved, except up to max_unsolved, and the solved ones
// must meet the KKT conditions.
template <class T>
void CheckSolved(const IpmProblemBatched<T>& prob, int max_unsolved = 0) {
    int n_unsolved = 0;
    for (size_t i = 0; i < prob.n_batch; ++i) {
        INFO("item " << i << " iters " << prob.iters[i] << " r_stat "
                     << prob.r_stat[i] << " r_eq " << prob.r_eq[i] << " r_ineq "
                     << prob.r_ineq[i] << " r_comp " << prob.r_comp[i]);
        if (prob.status[i] != kIpmSolved) {
            ++n_unsolved;
            if (max_unsolved == 0) CHECK(prob.status[i] == kIpmSolved);
            continue;
        }
        const std::string err =
            KktViolations(prob.Item(i), Tolerance<T>::kSolver);
        CHECK_MESSAGE(err.empty(), err);
    }
    CHECK_LE(n_unsolved, max_unsolved);
}

// Pins the first row of every second stage (lb = ub) to its value on another
// feasible trajectory, the solution for a zero linear cost.
template <class T>
void PinRows(const IpmProblemBatched<T>& prob) {
    const size_t N = prob.n_batch, H = prob.horizon, n_x = prob.n_x,
                 n_u = prob.n_u, n_c = prob.n_c;
    const std::vector<T> q(prob.q, prob.q + N * (H + 1) * n_x);
    const std::vector<T> r(prob.r, prob.r + N * H * n_u);
    std::fill_n(prob.q, q.size(), T(0));
    std::fill_n(prob.r, r.size(), T(0));
    Ipm(TestIpmParameters<T>(), prob);
    std::copy(q.begin(), q.end(), prob.q);
    std::copy(r.begin(), r.end(), prob.r);
    for (size_t i = 0; i < N; ++i) {
        const IpmProblemItem<T> p = prob.Item(i);
        for (size_t k = 0; k < H; k += 2) {
            T g = p.n[k * n_c];
            for (size_t j = 0; j < n_x; ++j)
                g += p.M[k * n_c * n_x + j] * p.x[k * n_x + j];
            for (size_t j = 0; j < n_u; ++j)
                g += p.N[k * n_c * n_u + j] * p.u[k * n_u + j];
            p.lb[k * n_c] = p.ub[k * n_c] = g;
        }
    }
}

}  // namespace test
}  // namespace bocqp

#endif  // TESTS_IPM_HELPERS_H_
