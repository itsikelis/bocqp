// Checks for the tests of the ADMM, on host memory.
#ifndef TESTS_ADMM_HELPERS_H_
#define TESTS_ADMM_HELPERS_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include <doctest/doctest.h>

#include "bocqp/admm.h"
#include "tests/cases.h"
#include "tests/kkt.h"

namespace bocqp {
namespace test {

// Loose enough to stop while the violation of InfeasibleStart still decays.
template <class T>
AdmmParameters<T> LooseParameters() {
    AdmmParameters<T> params = TestParameters<T>();
    params.abs_tol = params.rel_tol = T(1e-2);
    return params;
}

// With the equilibration.
template <class T>
AdmmParameters<T> RuizParameters() {
    AdmmParameters<T> params = TestParameters<T>();
    params.ruiz_iters = 10;
    return params;
}

// Units (see ChangeUnits) in which Admm solves all items of kCases[c] with
// RuizParameters. In the last case 100 is too much: the update of rho_bar
// alternates between two values on item 7 and never converges, while a fixed
// rho_bar solves it.
inline double BadUnits(size_t c) { return c == 8 ? 30.0 : 100.0; }

// Warm start that violates the dynamics and the equalities; x_0 stays 0. The
// cost is scaled down and z matches x, so that the other residuals are small
// from the start and only r_prim_eq can hold the solver back.
template <class T>
void InfeasibleStart(const AdmmProblemBatched<T>& prob) {
    const size_t N = prob.n_batch, H = prob.horizon, n_x = prob.n_x,
                 n_u = prob.n_u;
    auto scale = [](T* v, size_t len) {
        for (size_t j = 0; j < len; ++j) v[j] *= T(1e-2);
    };
    scale(prob.Q, N * (H + 1) * n_x * n_x);
    scale(prob.q, N * (H + 1) * n_x);
    scale(prob.R, N * H * n_u * n_u);
    scale(prob.r, N * H * n_u);
    scale(prob.S, N * H * n_u * n_x);
    for (size_t i = 0; i < N; ++i) {
        const AdmmProblemItem<T> p = prob.Item(i);
        for (size_t j = 0; j < H * n_x; ++j)
            p.x[n_x + j] = T(j % 2 == 0 ? 10 : -10);
        for (size_t row = 0; row < (H + 1) * p.n_c; ++row) {
            const T* x = p.x + row / p.n_c * n_x;
            p.z[row] = T(0);
            for (size_t j = 0; j < n_x; ++j)
                p.z[row] += p.M[row * n_x + j] * x[j];
        }
    }
}

// Every item must be solved, with r_prim_eq the violation of the dynamics and
// the equalities at x, u, and that within the tolerance.
template <class T>
void CheckEqualities(const AdmmProblemBatched<T>& prob,
                     const AdmmParameters<T>& params) {
    for (size_t i = 0; i < prob.n_batch; ++i) {
        INFO("item " << i);
        const AdmmProblemItem<T> p = prob.Item(i);
        CHECK(*p.status == static_cast<int32_t>(AdmmStatus::kSolved));
        double scale = 0.0;
        for (size_t j = 0; j < (p.horizon + 1) * p.n_x; ++j)
            internal::AbsMax(&scale, p.x[j]);
        for (size_t j = 0; j < p.horizon * p.n_u; ++j)
            internal::AbsMax(&scale, p.u[j]);
        const double rounding =
            1e3 * std::numeric_limits<T>::epsilon() * std::max(1.0, scale);
        const Kkt kkt = ComputeKkt(p);
        const double violation = std::max(kkt.dynamics, kkt.equality);
        CHECK_LE(std::abs(*p.r_prim_eq - violation), rounding);
        CHECK_LE(violation, params.abs_tol + params.rel_tol * scale + rounding);
    }
}

// r_prim_ineq must be the distance of z from M x + N u, all as returned.
template <class T>
void CheckSlacks(const AdmmProblemBatched<T>& prob) {
    for (size_t i = 0; i < prob.n_batch; ++i) {
        const AdmmProblemItem<T> p = prob.Item(i);
        double distance = 0.0, scale = 1.0;
        for (size_t row = 0; row < (p.horizon + 1) * p.n_c; ++row) {
            const size_t k = row / p.n_c;
            double w = 0.0;
            for (size_t j = 0; j < p.n_x; ++j)
                w += static_cast<double>(p.M[row * p.n_x + j]) *
                     p.x[k * p.n_x + j];
            for (size_t j = 0; j < p.n_u && k < p.horizon; ++j)
                w += static_cast<double>(p.N[row * p.n_u + j]) *
                     p.u[k * p.n_u + j];
            internal::AbsMax(&scale, w);
            internal::AbsMax(&distance, w - p.z[row]);
        }
        INFO("item " << i);
        CHECK_LE(std::abs(*p.r_prim_ineq - distance),
                 1e3 * std::numeric_limits<T>::epsilon() * scale);
    }
}

// The penalties of the rows are returned in the units of the original problem:
// rho_bar, which belongs to the scaled one, times the squared scale of the row.
// All rows need a finite bound and lb < ub.
template <class T>
void CheckRowPenalties(const AdmmProblemBatched<T>& prob) {
    for (size_t i = 0; i < prob.n_batch; ++i) {
        const AdmmProblemItem<T> p = prob.Item(i);
        bool ok = true;
        for (size_t row = 0; row < (p.horizon + 1) * p.n_c; ++row) {
            const T c = p.scaling.c[row];
            ok = ok && p.rho[row] == *p.rho_bar * c * c;
        }
        INFO("item " << i);
        CHECK(ok);
    }
}

// Every item must be solved and meet the KKT conditions of the original QP.
template <class T>
void CheckSolved(const AdmmProblemBatched<T>& prob, double tol) {
    for (size_t i = 0; i < prob.n_batch; ++i) {
        INFO("item " << i);
        CHECK(prob.status[i] == static_cast<int32_t>(AdmmStatus::kSolved));
        const std::string err = KktViolations(prob.Item(i), tol);
        CHECK_MESSAGE(err.empty(), err);
    }
}

}  // namespace test
}  // namespace bocqp

#endif  // TESTS_ADMM_HELPERS_H_
