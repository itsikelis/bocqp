// Checks for the tests of the IPM.
#ifndef TESTS_IPM_HELPERS_H_
#define TESTS_IPM_HELPERS_H_

#include <algorithm>
#include <cmath>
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

// Every item must be solved, except up to max_unsolved, and the solved ones
// must meet the KKT conditions at the solver tolerance tol.
template <class T>
void CheckSolved(const IpmProblemBatched<T>& prob, double tol,
                 int max_unsolved = 0) {
    int n_unsolved = 0;
    for (size_t i = 0; i < prob.n_batch; ++i) {
        INFO("item " << i << " iters " << prob.iters[i] << " r_dual "
                     << prob.r_dual[i] << " r_prim_eq " << prob.r_prim_eq[i]
                     << " r_prim_ineq " << prob.r_prim_ineq[i] << " gap "
                     << prob.gap[i]);
        if (prob.status[i] != kIpmSolved) {
            ++n_unsolved;
            if (max_unsolved == 0) CHECK(prob.status[i] == kIpmSolved);
            continue;
        }
        const std::string err = KktViolations(prob.Item(i), tol);
        CHECK_MESSAGE(err.empty(), err);
    }
    CHECK_LE(n_unsolved, max_unsolved);
}

// With the equilibration.
template <class T>
IpmParameters<T> RuizIpmParameters() {
    IpmParameters<T> params = TestIpmParameters<T>();
    params.ruiz_iters = 3;
    return params;
}

// Bounds that are infinite, or on a row at k = 0 without u_0, are not in use:
// their slack is 1 and their multiplier 0.
template <class T>
void CheckUnusedBounds(const IpmProblemBatched<T>& prob) {
    for (size_t i = 0; i < prob.n_batch; ++i) {
        INFO("item " << i);
        const IpmProblemItem<T> p = prob.Item(i);
        for (size_t row = 0; row < (p.horizon + 1) * p.n_c; ++row) {
            const T* N = p.N + row * p.n_u;
            const bool constant =
                row < p.n_c && p.horizon > 0 &&
                std::all_of(N, N + p.n_u, [](T v) { return v == T(0); });
            if (constant || std::isinf(p.lb[row]))
                CHECK((p.s_l[row] == T(1) && p.ksi_l[row] == T(0)));
            if (constant || std::isinf(p.ub[row]))
                CHECK((p.s_u[row] == T(1) && p.ksi_u[row] == T(0)));
        }
    }
}

// Double integrators in 3D with bounds on the acceleration and the velocity,
// each with a random start (in b_0, as x_0 = 0) and a random target position at
// least 10 away, out of reach within the horizon. The terminal cost is `weight`
// times the stage cost.
inline IpmProblemBatched<double> MakeUnreachableTarget(double weight) {
    const size_t N = 32, H = 50, n_x = 6, n_u = 3, n_c = 6;
    const double dt = 0.1, max_acc = 1.5, max_vel = 1.2;
    const IpmProblemBatched<double> prob =
        MakeIpmCpu<double>(N, H, n_x, n_u, n_c);
    internal::Rng rng(/*seed=*/0);
    for (size_t i = 0; i < N; ++i) {
        const IpmProblemItem<double> p = prob.Item(i);
        for (size_t a = 0; a < n_u; ++a) {  // axis: position a, velocity a + 3
            const size_t v = a + n_u;
            const double start = rng.Uniform(-3.0, 3.0),
                         offset = rng.Uniform(-3.0, 3.0),
                         target = offset + std::copysign(10.0, offset);
            for (size_t k = 0; k <= H; ++k) {
                const double w = k == H ? weight : 1.0;
                double* Q = p.Q + k * n_x * n_x;
                Q[a * n_x + a] = w;
                Q[v * n_x + v] = 0.1 * w;
                double* M = p.M + k * n_c * n_x;
                M[v * n_x + v] = 1.0;
                p.lb[k * n_c + a] = -max_acc;
                p.ub[k * n_c + a] = max_acc;
                p.lb[k * n_c + v] = -max_vel;
                p.ub[k * n_c + v] = max_vel;
                if (k == H) break;
                double* A = p.A + k * n_x * n_x;
                double* B = p.B + k * n_x * n_u;
                A[a * n_x + a] = A[v * n_x + v] = 1.0;
                A[a * n_x + v] = dt;
                B[a * n_u + a] = 0.5 * dt * dt;
                B[v * n_u + a] = dt;
                p.R[k * n_u * n_u + a * n_u + a] = 0.1;
                p.N[k * n_c * n_u + a * n_u + a] = 1.0;
            }
            p.b[a] = start;
            p.q[H * n_x + a] = -weight * target;
        }
    }
    return prob;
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
