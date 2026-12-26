// Admm on the CPU over the random batches of kCases: every item must reach
// kSolved with x, u matching the OSQP solution of the same problem, and the
// solution in the AdmmProblem (x, u, mu, nu, ksi) must meet the KKT
// conditions.
#include <cstdint>
#include <string>

#include <doctest/doctest.h>

#include "tests/admm_helpers.h"
#include "tests/cases.h"
#include "tests/kkt.h"
#include "tests/random_problem.h"
#include "tests/solve_osqp.h"

namespace bocqp {
namespace test {
namespace {

TEST_CASE_TEMPLATE("Admm CPU vs OSQP", T, float, double) {
    for (size_t c = 0; c < kCases.size(); ++c) {
        const ProblemDims& dims = kCases[c];
        INFO(dims.ToString());
        const size_t H = dims.horizon, n_x = dims.n_x, n_u = dims.n_u;

        // Random problem with box bounds (some rows one-sided), solved by Admm
        // and by OSQP.
        AdmmProblemBatched<T> prob = MakeRandomAdmmCpu<T>(dims, /*seed=*/c);
        Admm(TestParameters<T>(), prob);
        // OSQP stops at the same tolerance as Admm, without polishing.
        const OsqpSolution ref =
            SolveOsqp(prob, Tolerance<T>::kSolver, /*polishing=*/false);

        for (size_t i = 0; i < dims.n_batch; ++i) {
            INFO("item " << i);
            REQUIRE(ref.status[i] == OSQP_SOLVED);
            CHECK(prob.status[i] == static_cast<int32_t>(AdmmStatus::kSolved));
            CHECK(MaxRelDiff(prob.x + i * (H + 1) * n_x,
                             &ref.x[i * (H + 1) * n_x],
                             (H + 1) * n_x) <= Tolerance<T>::kOsqp);
            CHECK(MaxRelDiff(prob.u + i * H * n_u, &ref.u[i * H * n_u],
                             H * n_u) <= Tolerance<T>::kOsqp);
        }
        FreeAdmmCpu(prob);
    }
}

TEST_CASE_TEMPLATE("Admm CPU KKT", T, float, double) {
    for (size_t c = 0; c < kCases.size(); ++c) {
        const ProblemDims& dims = kCases[c];
        INFO(dims.ToString());

        // Random problem with box bounds (some rows one-sided), solved by Admm.
        AdmmProblemBatched<T> prob = MakeRandomAdmmCpu<T>(dims, /*seed=*/c);
        Admm(TestParameters<T>(), prob);

        // The KKT conditions only hold at a converged iterate: items that
        // stopped otherwise (max_iter, failure) are reported, not checked.
        for (size_t i = 0; i < dims.n_batch; ++i) {
            INFO("item " << i);
            if (prob.status[i] != static_cast<int32_t>(AdmmStatus::kSolved)) {
                MESSAGE("status " << prob.status[i] << ", KKT not checked");
                continue;
            }
            const std::string err =
                KktViolations(prob.Item(i), Tolerance<T>::kSolver);
            CHECK_MESSAGE(err.empty(), err);
        }

        FreeAdmmCpu(prob);
    }
}

// A solved item must meet the dynamics and the equalities whatever the start.
TEST_CASE_TEMPLATE("Admm CPU infeasible start", T, float, double) {
    for (size_t c = 0; c < kCases.size(); ++c) {
        INFO(kCases[c].ToString());
        const AdmmParameters<T> params = LooseParameters<T>();
        AdmmProblemBatched<T> prob = MakeRandomAdmmCpu<T>(kCases[c], c);
        InfeasibleStart(prob);
        Admm(params, prob);
        CheckEqualities(prob, params);
        FreeAdmmCpu(prob);
    }
}

// riccati_gamma is a proximal weight: it must not change the solution.
TEST_CASE_TEMPLATE("Admm CPU riccati_gamma", T, float, double) {
    for (size_t c = 0; c < kCases.size(); ++c) {
        INFO(kCases[c].ToString());
        AdmmParameters<T> params = TestParameters<T>();
        params.riccati_gamma = T(0.1);
        AdmmProblemBatched<T> prob = MakeRandomAdmmCpu<T>(kCases[c], c);
        Admm(params, prob);
        CheckSolved(prob, Tolerance<T>::kSolver);
        FreeAdmmCpu(prob);
    }
}

}  // namespace
}  // namespace test
}  // namespace bocqp
