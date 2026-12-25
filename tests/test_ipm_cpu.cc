// Ipm on the CPU over the random batches of kCases, as test_admm_cpu.cc, plus
// the cases where an interior point method needs care: no active bound, rows
// with lb == ub, warm starts and failed factorizations.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include <doctest/doctest.h>

#include "tests/cases.h"
#include "tests/ipm_helpers.h"
#include "tests/kkt.h"
#include "tests/random_problem.h"
#include "tests/solve_osqp.h"

namespace bocqp {
namespace test {
namespace {

TEST_CASE_TEMPLATE("Ipm CPU vs OSQP", T, float, double) {
    for (size_t c = 0; c < kCases.size(); ++c) {
        const ProblemDims& dims = kCases[c];
        INFO(dims.ToString());
        const size_t H = dims.horizon, n_x = dims.n_x, n_u = dims.n_u;

        IpmProblemBatched<T> prob = MakeCase<T>(c);
        Ipm(TestIpmParameters<T>(), prob);
        const OsqpSolution ref =
            SolveOsqp(prob, Tolerance<T>::kSolver, /*polishing=*/false);

        for (size_t i = 0; i < dims.n_batch; ++i) {
            INFO("item " << i);
            REQUIRE(ref.status[i] == OSQP_SOLVED);
            CHECK(prob.status[i] == kIpmSolved);
            CHECK(MaxRelDiff(prob.x + i * (H + 1) * n_x,
                             &ref.x[i * (H + 1) * n_x],
                             (H + 1) * n_x) <= Tolerance<T>::kOsqp);
            CHECK(MaxRelDiff(prob.u + i * H * n_u, &ref.u[i * H * n_u],
                             H * n_u) <= Tolerance<T>::kOsqp);
        }
        FreeIpmCpu(prob);
    }
}

TEST_CASE_TEMPLATE("Ipm CPU KKT", T, float, double) {
    for (size_t c = 0; c < kCases.size(); ++c) {
        INFO(kCases[c].ToString());
        IpmProblemBatched<T> prob = MakeCase<T>(c);
        Ipm(TestIpmParameters<T>(), prob);
        CheckSolved(prob);
        FreeIpmCpu(prob);
    }
}

// The defaults have to be within reach of the precision.
TEST_CASE_TEMPLATE("Ipm CPU default parameters", T, float, double) {
    for (const ProblemDims& dims : kDefaultParameterCases) {
        INFO(dims.ToString());
        IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(dims);
        Ipm(IpmParameters<T>{}, prob);
        IpmProblemBatched<double> ref = MakeRandomIpmCpu<double>(dims);
        Ipm(IpmParameters<double>{}, ref);
        const size_t n = (dims.horizon + 1) * dims.n_x;
        for (size_t i = 0; i < dims.n_batch; ++i) {
            INFO("item " << i);
            CHECK(ref.status[i] == kIpmSolved);
            CHECK(prob.status[i] == kIpmSolved);
            CHECK(MaxRelDiff(prob.x + i * n, ref.x + i * n, n) <=
                  Tolerance<T>::kOsqp);
        }
        FreeIpmCpu(prob);
        FreeIpmCpu(ref);
    }
}

// With every bound infinite the problem is an LQR, which one Newton step
// solves.
TEST_CASE_TEMPLATE("Ipm CPU without finite bounds", T, float, double) {
    const T inf = std::numeric_limits<T>::infinity();
    for (size_t c = 0; c < kCases.size(); ++c) {
        const ProblemDims& d = kCases[c];
        INFO(d.ToString());
        const size_t N = d.n_batch, H = d.horizon;
        IpmProblemBatched<T> prob = MakeCase<T>(c);
        std::fill_n(prob.lb, N * (H + 1) * d.n_c, -inf);
        std::fill_n(prob.ub, N * (H + 1) * d.n_c, inf);
        Ipm(TestIpmParameters<T>(), prob);

        // The Riccati recursion directly on the problem.
        RiccatiBatch<T> lqr =
            MakeRiccatiCpu<T>(N, H, d.n_x, d.n_u, d.n_h, d.n_h_K);
        std::copy_n(prob.A, N * H * d.n_x * d.n_x, lqr.A);
        std::copy_n(prob.B, N * H * d.n_x * d.n_u, lqr.B);
        std::copy_n(prob.b, N * H * d.n_x, lqr.b);
        std::copy_n(prob.Q, N * (H + 1) * d.n_x * d.n_x, lqr.Q);
        std::copy_n(prob.q, N * (H + 1) * d.n_x, lqr.q);
        std::copy_n(prob.R, N * H * d.n_u * d.n_u, lqr.R);
        std::copy_n(prob.r, N * H * d.n_u, lqr.r);
        std::copy_n(prob.S, N * H * d.n_u * d.n_x, lqr.S);
        std::copy_n(prob.C, N * H * d.n_h * d.n_x, lqr.C);
        std::copy_n(prob.D, N * H * d.n_h * d.n_u, lqr.D);
        std::copy_n(prob.d, N * H * d.n_h, lqr.d);
        std::copy_n(prob.C_K, N * d.n_h_K * d.n_x, lqr.C_K);
        std::copy_n(prob.d_K, N * d.n_h_K, lqr.d_K);
        RiccatiFactorizeBatch(lqr);
        RiccatiSolveBatch(lqr);

        CheckSolved(prob);
        const std::vector<double> x(lqr.x, lqr.x + N * (H + 1) * d.n_x);
        const std::vector<double> u(lqr.u, lqr.u + N * H * d.n_u);
        CHECK(MaxRelDiff(prob.x, x.data(), x.size()) <= Tolerance<T>::kSolver);
        CHECK(MaxRelDiff(prob.u, u.data(), u.size()) <= Tolerance<T>::kSolver);
        for (size_t i = 0; i < N; ++i) CHECK_LE(prob.iters[i], 2);
        FreeRiccatiCpu(lqr);
        FreeIpmCpu(prob);
    }
}

// Rows with lb == ub have no interior: only double with mask_equal_bounds has
// to solve them all. Otherwise items may fail, but must not be reported as
// solved when they are not.
TEST_CASE_TEMPLATE("Ipm CPU with lb == ub rows", T, float, double) {
    for (size_t c = 0; c < kCases.size(); ++c) {
        const ProblemDims& d = kCases[c];
        // With n_h == n_u the controls have no freedom left to meet the rows.
        if (d.n_c == 0 || d.n_h == d.n_u) continue;
        INFO(d.ToString());
        IpmProblemBatched<T> prob = MakeCase<T>(c);
        PinRows(prob);
        for (const bool mask : {false, true}) {
            INFO("mask_equal_bounds " << mask);
            IpmParameters<T> params = TestIpmParameters<T>();
            params.mask_equal_bounds = mask;
            Ipm(params, prob);
            const bool reliable = mask && std::is_same<T, double>::value;
            CheckSolved(prob, reliable ? 0 : static_cast<int>(d.n_batch));
        }
        FreeIpmCpu(prob);
    }
}

// In float about 1 item in 500 stalls when the weights lam / t of nearly active
// rows exceed what the precision resolves (warm or cold start alike), so one
// per batch is allowed.
TEST_CASE_TEMPLATE("Ipm CPU warm start", T, float, double) {
    const int max_unsolved = std::is_same<T, float>::value ? 1 : 0;
    for (const IpmWarmStart mode :
         {IpmWarmStart::kPrimal, IpmWarmStart::kPrimalDual}) {
        for (size_t c = 0; c < kCases.size(); ++c) {
            INFO(kCases[c].ToString() << " mode " << static_cast<int>(mode));
            IpmProblemBatched<T> prob = MakeCase<T>(c);
            IpmParameters<T> params = TestIpmParameters<T>();
            params.warm_start = mode;
            // From the zeros of the factory, then from the solution, then from
            // the solution of a slightly different problem.
            Ipm(params, prob);
            CheckSolved(prob, max_unsolved);
            Ipm(params, prob);
            CheckSolved(prob, max_unsolved);
            const size_t n = prob.n_batch * prob.horizon * prob.n_u;
            for (size_t j = 0; j < n; ++j) prob.r[j] *= T(1.1);
            Ipm(params, prob);
            CheckSolved(prob, max_unsolved);
            FreeIpmCpu(prob);
        }
    }
}

// An indefinite R in one item must fail that item only.
TEST_CASE_TEMPLATE("Ipm CPU failed factorization", T, float, double) {
    IpmProblemBatched<T> prob = MakeCase<T>(0);
    const IpmProblemItem<T> bad = prob.Item(1);
    for (size_t j = 0; j < prob.n_u; ++j) bad.R[j * prob.n_u + j] = T(-1e6);
    Ipm(TestIpmParameters<T>(), prob);
    for (size_t i = 0; i < prob.n_batch; ++i) {
        INFO("item " << i);
        const IpmStatus expected =
            i == 1 ? IpmStatus::kFailed : IpmStatus::kSolved;
        CHECK(prob.status[i] == static_cast<int32_t>(expected));
    }
    FreeIpmCpu(prob);
}

}  // namespace
}  // namespace test
}  // namespace bocqp
