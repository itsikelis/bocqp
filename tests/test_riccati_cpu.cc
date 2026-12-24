// RiccatiFactorizeBatch and RiccatiSolveBatch on the CPU: the KKT conditions
// over the sizes and constraint kinds of kRiccatiCases, reuse of the factors,
// semidefinite costs and the failure statuses.
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <doctest/doctest.h>

#include "tests/random_problem.h"
#include "tests/riccati_helpers.h"

namespace bocqp {
namespace test {
namespace {

TEST_CASE_TEMPLATE("Riccati CPU KKT", T, float, double) {
    for (size_t c = 0; c < kRiccatiCases.size(); ++c) {
        INFO(kRiccatiCases[c].ToString());
        for (const T gamma : {T(0), T(0.5)}) {
            RiccatiBatch<T> r = MakeRandomRiccati<T>(kRiccatiCases[c], c);
            r.gamma = gamma;
            RiccatiFactorizeBatch(r);
            RiccatiSolveBatch(r);
            CheckRiccati(r);
            FreeRiccatiCpu(r);
        }
    }
}

// Solving again with other vectors gives exactly what a fresh factorization
// gives.
TEST_CASE_TEMPLATE("Riccati CPU reuses the factors", T, float, double) {
    for (size_t c = 0; c < kRiccatiCases.size(); ++c) {
        const ProblemDims& d = kRiccatiCases[c];
        INFO(d.ToString());
        RiccatiBatch<T> r = MakeRandomRiccati<T>(d, c),
                        fresh = MakeRandomRiccati<T>(d, c);
        RiccatiFactorizeBatch(r);
        RiccatiSolveBatch(r);
        const size_t n_q = d.n_batch * (d.horizon + 1) * d.n_x,
                     n_r = d.n_batch * d.horizon * d.n_u;
        for (RiccatiBatch<T>* p : {&r, &fresh}) {
            for (size_t j = 0; j < n_q; ++j) p->q[j] *= T(-2);
            for (size_t j = 0; j < n_r; ++j) p->r[j] += T(1);
        }
        RiccatiSolveBatch(r);
        RiccatiFactorizeBatch(fresh);
        RiccatiSolveBatch(fresh);
        CheckRiccati(r);
        CHECK(std::equal(r.x, r.x + n_q, fresh.x));
        CHECK(std::equal(r.u, r.u + n_r, fresh.u));
        CHECK(std::equal(r.mu, r.mu + n_q, fresh.mu));
        FreeRiccatiCpu(r);
        FreeRiccatiCpu(fresh);
    }
}

// Zero state cost, also at the terminal stage: P is only semidefinite.
TEST_CASE_TEMPLATE("Riccati CPU semidefinite cost", T, float, double) {
    for (size_t c = 0; c < kRiccatiCases.size(); ++c) {
        const ProblemDims& d = kRiccatiCases[c];
        INFO(d.ToString());
        RiccatiBatch<T> r = MakeRandomRiccati<T>(d, c);
        std::fill_n(r.Q, d.n_batch * (d.horizon + 1) * d.n_x * d.n_x, T(0));
        std::fill_n(r.S, d.n_batch * d.horizon * d.n_u * d.n_x, T(0));
        for (size_t i = 0; i < d.n_batch; ++i)  // a rank-one terminal cost
            for (size_t j = 0; j < d.n_x * d.n_x; ++j)
                r.Item(i).Q[d.horizon * d.n_x * d.n_x + j] = T(1);
        RiccatiFactorizeBatch(r);
        RiccatiSolveBatch(r);
        CheckRiccati(r);
        FreeRiccatiCpu(r);
    }
}

TEST_CASE_TEMPLATE("Riccati CPU failures", T, float, double) {
    for (const FailureCase<T>& f : FailureCases<T>()) {
        INFO(f.name);
        RiccatiBatch<T> r = MakeRandomRiccati<T>(f.dims, 3);
        f.spoil(r.Item(1));
        RiccatiFactorizeBatch(r);
        RiccatiSolveBatch(r);
        CheckOnlyItemOneFails(r, f.expected);
        if (f.expected == RiccatiStatus::kInfeasible) {
            // Not a property of the factors: feasible vectors are solved.
            r.Item(1).d_K[0] -= T(1);
            RiccatiSolveBatch(r);
            CheckRiccati(r);
        }
        FreeRiccatiCpu(r);
    }
}

TEST_CASE("Riccati CPU dimensions") {
    CHECK_THROWS_AS(MakeRiccatiCpu<double>(1, 1, 2, 1, 4),
                    std::invalid_argument);
    CHECK_THROWS_AS(MakeRiccatiCpu<double>(1, 1, 2, 1, 0, 3),
                    std::invalid_argument);
}

}  // namespace
}  // namespace test
}  // namespace bocqp
