// Ipm on the CPU over the random batches of kCases, as test_admm_cpu.cc, plus
// the cases where an interior-point method needs care: no finite bound,
// constant rows at k = 0, rows with lb == ub, warm starts and failed
// factorizations. The "ruiz" cases are those of test_admm_cpu.cc, plus a large
// terminal cost.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include <doctest/doctest.h>

#include "tests/cases.h"
#include "tests/ipm_helpers.h"
#include "tests/random_problem.h"
#include "tests/scaling_helpers.h"
#include "tests/solve_osqp.h"

namespace bocqp {
namespace test {
namespace {

TEST_CASE_TEMPLATE("Ipm CPU vs OSQP", T, float, double) {
    for (size_t c = 0; c < kCases.size(); ++c) {
        const ProblemDims& dims = kCases[c];
        INFO(dims.ToString());
        const size_t H = dims.horizon, n_x = dims.n_x, n_u = dims.n_u;

        IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(dims, /*seed=*/c);
        // On rows that are barely active, x and u are off by about the square
        // root of multiplier * slack, so matching to kOsqp in double needs a
        // smaller gap than kSolver.
        IpmParameters<T> params = TestIpmParameters<T>();
        if (std::is_same<T, double>::value) params.abs_tol = T(1e-8);
        Ipm(params, prob);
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
    for (const bool refine : {false, true}) {
        for (size_t c = 0; c < kCases.size(); ++c) {
            INFO(kCases[c].ToString() << " refine " << refine);
            IpmProblemBatched<T> prob =
                MakeRandomIpmCpu<T>(kCases[c], /*seed=*/c);
            IpmParameters<T> params = TestIpmParameters<T>();
            params.refine = refine;
            Ipm(params, prob);
            CheckSolved(prob, Tolerance<T>::kSolver);
            FreeIpmCpu(prob);
        }
    }
}

// The defaults have to be within reach of the precision, with and without
// refinement. The reference is the solution in double.
TEST_CASE_TEMPLATE("Ipm CPU default parameters", T, float, double) {
    for (const ProblemDims& dims : kIpmDefaultCases) {
        IpmProblemBatched<double> ref = MakeRandomIpmCpu<double>(dims);
        Ipm(IpmParameters<double>{}, ref);
        const size_t n = (dims.horizon + 1) * dims.n_x;
        for (const bool refine : {false, true}) {
            INFO(dims.ToString() << " refine " << refine);
            IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(dims);
            IpmParameters<T> params{};
            params.refine = refine;
            Ipm(params, prob);
            CheckSolved(prob, params.abs_tol);
            int iters = 0, n_solved = 0;
            for (size_t i = 0; i < dims.n_batch; ++i) {
                INFO("item " << i);
                CHECK(ref.status[i] == kIpmSolved);
                CHECK(MaxRelDiff(prob.x + i * n, ref.x + i * n, n) <=
                      Tolerance<T>::kOsqp);
                iters = std::max(iters, prob.iters[i]);
                n_solved += prob.status[i] == kIpmSolved ? 1 : 0;
            }
            MESSAGE(dims.ToString()
                    << " refine " << refine << ": solved " << n_solved << "/"
                    << dims.n_batch << ", at most " << iters << " iterations");
            FreeIpmCpu(prob);
        }
        FreeIpmCpu(ref);
    }
}

// With every bound infinite the problem is an LQR, which one Newton step
// solves; rounding may ask for a second one.
TEST_CASE_TEMPLATE("Ipm CPU without finite bounds", T, float, double) {
    const T inf = std::numeric_limits<T>::infinity();
    for (size_t c = 0; c < kCases.size(); ++c) {
        const ProblemDims& d = kCases[c];
        INFO(d.ToString());
        const size_t N = d.n_batch, H = d.horizon;
        IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(d, /*seed=*/c);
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

        CheckSolved(prob, Tolerance<T>::kSolver);
        const std::vector<double> x(lqr.x, lqr.x + N * (H + 1) * d.n_x);
        const std::vector<double> u(lqr.u, lqr.u + N * H * d.n_u);
        CHECK(MaxRelDiff(prob.x, x.data(), x.size()) <= Tolerance<T>::kSolver);
        CHECK(MaxRelDiff(prob.u, u.data(), u.size()) <= Tolerance<T>::kSolver);
        for (size_t i = 0; i < N; ++i) CHECK_LE(prob.iters[i], 2);
        FreeRiccatiCpu(lqr);
        FreeIpmCpu(prob);
    }
}

// Row 0 at k = 0 without u_0 is the constant n. It must not disturb the solver
// when it holds, even with no interior, and fails the item when it does not.
TEST_CASE_TEMPLATE("Ipm CPU constant rows at k = 0", T, float, double) {
    IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(kCases[3]);
    for (size_t i = 0; i < prob.n_batch; ++i) {
        const IpmProblemItem<T> p = prob.Item(i);
        std::fill_n(p.N, p.n_u, T(0));
        p.n[0] = T(0.5);
        p.lb[0] = i == 1 ? T(0.6) : T(0.5);
        p.ub[0] = i == 2 ? T(0.4) : (i == 3 ? T(0.5) : T(2));
        if (i == 2) p.lb[0] = T(0);
    }
    Ipm(TestIpmParameters<T>(), prob);
    for (size_t i = 0; i < prob.n_batch; ++i) {
        INFO("item " << i);
        const bool holds = i != 1 && i != 2;
        CHECK(prob.status[i] == static_cast<int32_t>(holds
                                                         ? IpmStatus::kSolved
                                                         : IpmStatus::kFailed));
        if (!holds) CHECK(prob.r_prim_ineq[i] >= T(0.099));
    }
    FreeIpmCpu(prob);
}

// Rows with lb == ub have no interior, so items may stay unsolved, but must not
// be reported as solved when they are not.
TEST_CASE_TEMPLATE("Ipm CPU with lb == ub rows", T, float, double) {
    for (size_t c = 0; c < kCases.size(); ++c) {
        const ProblemDims& d = kCases[c];
        // With n_h == n_u the controls have no freedom left to meet the rows.
        if (d.n_c == 0 || d.n_h == d.n_u) continue;
        INFO(d.ToString());
        IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(d, /*seed=*/c);
        PinRows(prob);
        Ipm(TestIpmParameters<T>(), prob);
        CheckSolved(prob, Tolerance<T>::kSolver, static_cast<int>(d.n_batch));
        FreeIpmCpu(prob);
    }
}

TEST_CASE_TEMPLATE("Ipm CPU warm start", T, float, double) {
    for (size_t c = 0; c < kCases.size(); ++c) {
        INFO(kCases[c].ToString());
        IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(kCases[c], /*seed=*/c);
        IpmParameters<T> params = TestIpmParameters<T>();
        params.warm_start = true;
        // From the zeros of the factory, then from the solution, then from the
        // solution of a slightly different problem.
        Ipm(params, prob);
        CheckSolved(prob, Tolerance<T>::kSolver);
        Ipm(params, prob);
        CheckSolved(prob, Tolerance<T>::kSolver);
        const size_t n = prob.n_batch * prob.horizon * prob.n_u;
        for (size_t j = 0; j < n; ++j) prob.r[j] *= T(1.1);
        Ipm(params, prob);
        CheckSolved(prob, Tolerance<T>::kSolver);
        FreeIpmCpu(prob);
    }
}

// An indefinite R in one item must fail that item only.
TEST_CASE_TEMPLATE("Ipm CPU failed factorization", T, float, double) {
    IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(kCases[0]);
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

template <class T>
void TestRuiz(bool refine, bool scale_cost) {
    IpmParameters<T> params = RuizIpmParameters<T>();
    params.refine = refine;
    params.scale_cost = scale_cost;
    // In float, 100 is too much without the cost scale: 1 to 3 items of the
    // largest case stop short of the tolerance.
    const double bad_units = scale_cost ? 100.0 : 30.0;
    for (size_t c = 0; c < kCases.size(); ++c) {
        for (const double units : {1.0, bad_units}) {
            INFO(kCases[c].ToString()
                 << " units " << units << " refine " << refine << " scale_cost "
                 << scale_cost);
            IpmProblemBatched<T> prob =
                MakeRandomIpmCpu<T>(kCases[c], /*seed=*/c, units);
            const ProblemData<T> data = CopyData(prob);
            Ipm(params, prob);
            CheckSolved(prob, Tolerance<T>::kSolver);
            CheckDataUnchanged(prob, data);
            CheckUnusedBounds(prob);
            FreeIpmCpu(prob);
        }
    }
}

TEST_CASE_TEMPLATE("Ipm CPU ruiz", T, float, double) {
    for (const bool refine : {false, true})
        for (const bool scale_cost : {false, true})
            TestRuiz<T>(refine, scale_cost);
}

// The solution is a warm start for the same problem, so all variables have to
// be returned in the units they are read in.
TEST_CASE_TEMPLATE("Ipm CPU ruiz warm start", T, float, double) {
    for (size_t c = 0; c < kCases.size(); ++c) {
        INFO(kCases[c].ToString());
        IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(kCases[c], /*seed=*/c);
        IpmParameters<T> params = RuizIpmParameters<T>();
        params.warm_start = true;
        Ipm(params, prob);
        CheckSolved(prob, Tolerance<T>::kSolver);
        Ipm(params, prob);
        CheckSolved(prob, Tolerance<T>::kSolver);
        // A tiny floor on slacks and multipliers leaves the solution as it is.
        params.warm_start_min = T(1e-30);
        Ipm(params, prob);
        for (size_t i = 0; i < prob.n_batch; ++i) {
            INFO("item " << i);
            CHECK(prob.status[i] == kIpmSolved);
            CHECK_LE(prob.iters[i], 1);
        }
        FreeIpmCpu(prob);
    }
}

// The data come back however the solver stops.
TEST_CASE_TEMPLATE("Ipm CPU ruiz restores the data", T, float, double) {
    IpmProblemBatched<T> prob =
        MakeRandomIpmCpu<T>(kCases[7], /*seed=*/7, /*units=*/100.0);
    BreakItems(prob);
    // Item 3: a constant row at k = 0 that is violated by 1000, more than the
    // other rows at the start.
    const IpmProblemItem<T> p = prob.Item(3);
    std::fill_n(p.N, p.n_u, T(0));
    p.n[0] = T(0);
    p.lb[0] = T(1000);
    p.ub[0] = T(2000);
    const ProblemData<T> data = CopyData(prob);
    IpmParameters<T> params = RuizIpmParameters<T>();
    params.max_iter = 3;
    Ipm(params, prob);
    CheckDataUnchanged(prob, data);
    CheckUnusedBounds(prob);
    for (size_t i = 0; i < prob.n_batch; ++i) {
        INFO("item " << i);
        const IpmStatus expected =
            i < kBrokenItems + 1 ? IpmStatus::kFailed : IpmStatus::kMaxIter;
        CHECK(prob.status[i] == static_cast<int32_t>(expected));
    }
    CHECK(p.r_prim_ineq[0] == T(1000));
    FreeIpmCpu(prob);
}

// Double integrators that are pulled with a large terminal cost to a position
// out of reach. The multipliers are of the size of that cost, far from the
// starting point without the cost scale.
TEST_CASE("Ipm CPU ruiz large terminal cost") {
    IpmProblemBatched<double> prob = MakeUnreachableTarget(/*weight=*/1e6);
    IpmParameters<double> params{};
    params.ruiz_iters = 3;
    Ipm(params, prob);
    CheckSolved(prob, params.abs_tol);
    FreeIpmCpu(prob);
}

}  // namespace
}  // namespace test
}  // namespace bocqp
