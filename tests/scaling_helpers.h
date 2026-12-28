// Checks for the tests of the Ruiz equilibration, on host memory.
#ifndef TESTS_SCALING_HELPERS_H_
#define TESTS_SCALING_HELPERS_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include <doctest/doctest.h>

#include "tests/random_problem.h"

namespace bocqp {
namespace test {

// Host copy of the problem arrays, in the order of ForEachProblemArray.
template <class T>
using ProblemData = std::vector<std::vector<T>>;

template <class T, template <class, bool> class Problem>
ProblemData<T> CopyData(const Problem<T, true>& prob) {
    const size_t N = prob.n_batch, H = prob.horizon, nx = prob.n_x,
                 nu = prob.n_u, nc = prob.n_c, nh = prob.n_h, nh_K = prob.n_h_K;
    ProblemData<T> data;
    auto copy = [&](const T* v, size_t n) { data.emplace_back(v, v + n); };
    copy(prob.A, N * H * nx * nx);
    copy(prob.B, N * H * nx * nu);
    copy(prob.b, N * H * nx);
    copy(prob.Q, N * (H + 1) * nx * nx);
    copy(prob.q, N * (H + 1) * nx);
    copy(prob.R, N * H * nu * nu);
    copy(prob.r, N * H * nu);
    copy(prob.S, N * H * nu * nx);
    copy(prob.C, N * H * nh * nx);
    copy(prob.D, N * H * nh * nu);
    copy(prob.d, N * H * nh);
    copy(prob.C_K, N * nh_K * nx);
    copy(prob.d_K, N * nh_K);
    copy(prob.M, N * (H + 1) * nc * nx);
    copy(prob.N, N * H * nc * nu);
    copy(prob.n, N * (H + 1) * nc);
    copy(prob.lb, N * (H + 1) * nc);
    copy(prob.ub, N * (H + 1) * nc);
    return data;
}

// The problem arrays must be those of `before`, bit for bit, except for the
// bits of a NaN, which the GPU does not keep.
template <class T, template <class, bool> class Problem>
void CheckDataUnchanged(const Problem<T, true>& prob,
                        const ProblemData<T>& before) {
    const ProblemData<T> after = CopyData(prob);
    REQUIRE(after.size() == before.size());
    for (size_t a = 0; a < before.size(); ++a) {
        INFO("array " << a);
        REQUIRE(after[a].size() == before[a].size());
        CHECK(std::equal(
            before[a].begin(), before[a].end(), after[a].begin(), [](T v, T w) {
                if (std::isnan(v)) return std::isnan(w);
                return v == w && std::signbit(v) == std::signbit(w);
            }));
    }
}

// Breaks the first items of a batch: an indefinite R in item 0, an infinite
// entry of A in item 1 and an undefined one of M in item 2.
constexpr size_t kBrokenItems = 3;

template <class T, template <class, bool> class Problem>
void BreakItems(const Problem<T, true>& prob) {
    const Problem<T, false> p = prob.Item(0);
    for (size_t j = 0; j < prob.n_u; ++j) p.R[j * prob.n_u + j] = T(-1e12);
    prob.Item(1).A[prob.n_x * prob.n_x] = std::numeric_limits<T>::infinity();
    prob.Item(2).M[prob.n_c * prob.n_x] = std::numeric_limits<T>::quiet_NaN();
}

// The scales of two solves of the same batch, on the CPU and on the GPU, must
// agree up to one rounding step.
template <class T, template <class, bool> class Problem>
void CheckSameScales(const Problem<T, true>& a, const Problem<T, true>& b) {
    std::vector<T> v[2];
    auto collect = [](const Problem<T, true>& p, std::vector<T>* out) {
        QpScaling<T> scaling = p.scaling;
        ForEachScalingArray(scaling, p.n_batch, p.horizon, p.n_x, p.n_u, p.n_c,
                            p.n_h, p.n_h_K, [out](const T* ptr, size_t n) {
                                out->insert(out->end(), ptr, ptr + n);
                            });
    };
    collect(a, &v[0]);
    collect(b, &v[1]);
    T ratio = T(1);
    for (size_t j = 0; j < v[0].size(); ++j)
        ratio = std::max({ratio, v[0][j] / v[1][j], v[1][j] / v[0][j]});
    CHECK_LE(ratio, T(2));
}

// The norms of the scaled equality and inequality rows must be close to 1. The
// scales are powers of two, which moves the norms by up to a factor of 2.
template <class T, template <class, bool> class Problem>
void CheckEquilibrated(const Problem<T, false>& p) {
    const size_t H = p.horizon, nx = p.n_x, nu = p.n_u;
    const QpScaling<T>& s = p.scaling;
    // Largest scaled entry of row `row` of [L, R] at stage k, L on x and R on u
    auto norm = [&](const T* L, const T* R, size_t row, size_t k) {
        double v = 0.0;
        for (size_t j = 0; j < nx && k > 0; ++j)
            v = std::max(v,
                         std::abs(double{L[row * nx + j]}) * s.x[k * nx + j]);
        for (size_t j = 0; j < nu && k < H; ++j)
            v = std::max(v,
                         std::abs(double{R[row * nu + j]}) * s.u[k * nu + j]);
        return v;
    };
    double lowest = std::numeric_limits<double>::infinity(), highest = 0.0;
    auto check = [&](double v, double scale) {
        if (v == 0.0) return;
        lowest = std::min(lowest, v * scale);
        highest = std::max(highest, v * scale);
    };
    for (size_t row = 0; row < H * p.n_h; ++row)
        check(norm(p.C, p.D, row, row / p.n_h), s.h[row]);
    for (size_t row = 0; row < p.n_h_K; ++row)
        check(norm(p.C_K, nullptr, row, H), s.h_K[row]);
    for (size_t row = 0; row < (H + 1) * p.n_c; ++row)
        check(norm(p.M, p.N, row, row / p.n_c), s.c[row]);
    CHECK_GE(lowest, 0.4);
    CHECK_LE(highest, 2.5);
}

}  // namespace test
}  // namespace bocqp

#endif  // TESTS_SCALING_HELPERS_H_
