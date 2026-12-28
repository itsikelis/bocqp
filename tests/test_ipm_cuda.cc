// Ipm on the GPU, with the test cases of test_ipm_cpu.cc. Plain host C++: every
// test solves a device copy of a host problem and checks what comes back.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include <doctest/doctest.h>

#include "tests/cases.h"
#include "tests/cuda_helpers.h"
#include "tests/ipm_helpers.h"
#include "tests/random_problem.h"
#include "tests/scaling_helpers.h"
#include "tests/solve_osqp.h"

namespace bocqp {
namespace test {
namespace {

// Ipm on a device copy of the host problem `host`. All its arrays are copied to
// the device before the solve and back after it.
template <class T>
void IpmOnDevice(const IpmParameters<T>& params, IpmProblemBatched<T> host) {
    IpmProblemBatched<T> prob =
        MakeIpmCuda<T>(host.n_batch, host.horizon, host.n_x, host.n_u, host.n_c,
                       host.n_h, host.n_h_K);
    std::vector<void*> arrays;
    ForEachIpmArray(host, [&](auto& ptr, size_t) { arrays.push_back(ptr); });
    size_t a = 0;
    ForEachIpmArray(prob, [&](auto& ptr, size_t n) {
        using Ptr = std::remove_reference_t<decltype(ptr)>;
        CopyToDevice(ptr, static_cast<Ptr>(arrays[a++]), n);
    });
    Ipm(params, prob, /*stream=*/nullptr);
    CudaCheck(cudaDeviceSynchronize(), "Ipm");
    a = 0;
    ForEachIpmArray(prob, [&](auto& ptr, size_t n) {
        using Ptr = std::remove_reference_t<decltype(ptr)>;
        CopyToHost(static_cast<Ptr>(arrays[a++]), ptr, n);
    });
    FreeIpmCuda(prob);
}

TEST_CASE_TEMPLATE("Ipm CUDA vs OSQP", T, float, double) {
    if (!HaveCudaDevice()) return;
    for (size_t c = 0; c < kCases.size(); ++c) {
        const ProblemDims& dims = kCases[c];
        INFO(dims.ToString());
        const size_t H = dims.horizon, n_x = dims.n_x, n_u = dims.n_u;

        IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(dims, /*seed=*/c);
        // The smaller gap is explained in the CPU test.
        IpmParameters<T> params = TestIpmParameters<T>();
        if (std::is_same<T, double>::value) params.abs_tol = T(1e-8);
        IpmOnDevice(params, prob);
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

TEST_CASE_TEMPLATE("Ipm CUDA KKT", T, float, double) {
    if (!HaveCudaDevice()) return;
    for (const bool refine : {false, true}) {
        for (size_t c = 0; c < kCases.size(); ++c) {
            INFO(kCases[c].ToString() << " refine " << refine);
            IpmProblemBatched<T> prob =
                MakeRandomIpmCpu<T>(kCases[c], /*seed=*/c);
            IpmParameters<T> params = TestIpmParameters<T>();
            params.refine = refine;
            IpmOnDevice(params, prob);
            CheckSolved(prob, Tolerance<T>::kSolver);
            CheckUnusedBounds(prob);
            FreeIpmCpu(prob);
        }
    }
}

// Both backends run the same method, so they must agree on the solution and
// need about the same number of iterations.
TEST_CASE_TEMPLATE("Ipm CUDA default parameters", T, float, double) {
    if (!HaveCudaDevice()) return;
    for (const ProblemDims& dims : kIpmDefaultCases) {
        IpmProblemBatched<double> ref = MakeRandomIpmCpu<double>(dims);
        Ipm(IpmParameters<double>{}, ref);
        const size_t n = (dims.horizon + 1) * dims.n_x;
        for (const bool refine : {false, true}) {
            INFO(dims.ToString() << " refine " << refine);
            IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(dims),
                                 cpu = MakeRandomIpmCpu<T>(dims);
            IpmParameters<T> params{};
            params.refine = refine;
            IpmOnDevice(params, prob);
            Ipm(params, cpu);
            CheckSolved(prob, params.abs_tol);
            int iters = 0, n_solved = 0;
            for (size_t i = 0; i < dims.n_batch; ++i) {
                INFO("item " << i);
                CHECK(ref.status[i] == kIpmSolved);
                CHECK(MaxRelDiff(prob.x + i * n, ref.x + i * n, n) <=
                      Tolerance<T>::kOsqp);
                CHECK_LE(prob.iters[i], cpu.iters[i] + 2);
                iters = std::max(iters, prob.iters[i]);
                n_solved += prob.status[i] == kIpmSolved ? 1 : 0;
            }
            MESSAGE(dims.ToString()
                    << " refine " << refine << ": solved " << n_solved << "/"
                    << dims.n_batch << ", at most " << iters << " iterations");
            FreeIpmCpu(cpu);
            FreeIpmCpu(prob);
        }
        FreeIpmCpu(ref);
    }
}

// With every bound infinite the problem is an LQR, which one Newton step
// solves; rounding may ask for a second one.
TEST_CASE_TEMPLATE("Ipm CUDA without finite bounds", T, float, double) {
    if (!HaveCudaDevice()) return;
    const T inf = std::numeric_limits<T>::infinity();
    for (size_t c = 0; c < kCases.size(); ++c) {
        const ProblemDims& d = kCases[c];
        INFO(d.ToString());
        IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(d, /*seed=*/c);
        std::fill_n(prob.lb, d.n_batch * (d.horizon + 1) * d.n_c, -inf);
        std::fill_n(prob.ub, d.n_batch * (d.horizon + 1) * d.n_c, inf);
        IpmOnDevice(TestIpmParameters<T>(), prob);
        CheckSolved(prob, Tolerance<T>::kSolver);
        CheckUnusedBounds(prob);
        for (size_t i = 0; i < d.n_batch; ++i) {
            CHECK_LE(prob.iters[i], 2);
            CHECK(prob.gap[i] == T(0));
        }
        FreeIpmCpu(prob);
    }
}

// As the CPU test of the same name.
TEST_CASE_TEMPLATE("Ipm CUDA constant rows at k = 0", T, float, double) {
    if (!HaveCudaDevice()) return;
    IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(kCases[3]);
    for (size_t i = 0; i < prob.n_batch; ++i) {
        const IpmProblemItem<T> p = prob.Item(i);
        std::fill_n(p.N, p.n_u, T(0));
        p.n[0] = T(0.5);
        p.lb[0] = i == 1 ? T(0.6) : T(0.5);
        p.ub[0] = i == 2 ? T(0.4) : (i == 3 ? T(0.5) : T(2));
        if (i == 2) p.lb[0] = T(0);
    }
    IpmOnDevice(TestIpmParameters<T>(), prob);
    CheckUnusedBounds(prob);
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

// As the CPU test of the same name.
TEST_CASE_TEMPLATE("Ipm CUDA with lb == ub rows", T, float, double) {
    if (!HaveCudaDevice()) return;
    for (size_t c = 0; c < kCases.size(); ++c) {
        const ProblemDims& d = kCases[c];
        if (d.n_c == 0 || d.n_h == d.n_u) continue;
        INFO(d.ToString());
        IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(d, /*seed=*/c);
        PinRows(prob);
        IpmOnDevice(TestIpmParameters<T>(), prob);
        CheckSolved(prob, Tolerance<T>::kSolver, static_cast<int>(d.n_batch));
        FreeIpmCpu(prob);
    }
}

// As the CPU test of the same name.
TEST_CASE_TEMPLATE("Ipm CUDA warm start", T, float, double) {
    if (!HaveCudaDevice()) return;
    for (size_t c = 0; c < kCases.size(); ++c) {
        INFO(kCases[c].ToString());
        IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(kCases[c], /*seed=*/c);
        IpmParameters<T> params = TestIpmParameters<T>();
        params.warm_start = true;
        IpmOnDevice(params, prob);
        CheckSolved(prob, Tolerance<T>::kSolver);
        IpmOnDevice(params, prob);
        CheckSolved(prob, Tolerance<T>::kSolver);
        const size_t n = prob.n_batch * prob.horizon * prob.n_u;
        for (size_t j = 0; j < n; ++j) prob.r[j] *= T(1.1);
        IpmOnDevice(params, prob);
        CheckSolved(prob, Tolerance<T>::kSolver);
        FreeIpmCpu(prob);
    }
}

// As the CPU test of the same name.
TEST_CASE_TEMPLATE("Ipm CUDA failed factorization", T, float, double) {
    if (!HaveCudaDevice()) return;
    IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(kCases[0]);
    const IpmProblemItem<T> bad = prob.Item(1);
    for (size_t j = 0; j < prob.n_u; ++j) bad.R[j * prob.n_u + j] = T(-1e6);
    IpmOnDevice(TestIpmParameters<T>(), prob);
    for (size_t i = 0; i < prob.n_batch; ++i) {
        INFO("item " << i);
        const IpmStatus expected =
            i == 1 ? IpmStatus::kFailed : IpmStatus::kSolved;
        CHECK(prob.status[i] == static_cast<int32_t>(expected));
    }
    FreeIpmCpu(prob);
}

// As the CPU test of the same name, plus the agreement of the scales.
TEST_CASE_TEMPLATE("Ipm CUDA ruiz", T, float, double) {
    if (!HaveCudaDevice()) return;
    for (const bool refine : {false, true}) {
        for (const bool scale_cost : {false, true}) {
            IpmParameters<T> params = RuizIpmParameters<T>();
            params.refine = refine;
            params.scale_cost = scale_cost;
            const double bad_units = scale_cost ? 100.0 : 30.0;
            for (size_t c = 0; c < kCases.size(); ++c) {
                for (const double units : {1.0, bad_units}) {
                    INFO(kCases[c].ToString()
                         << " units " << units << " refine " << refine
                         << " scale_cost " << scale_cost);
                    IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(
                                             kCases[c], /*seed=*/c, units),
                                         cpu = MakeRandomIpmCpu<T>(
                                             kCases[c], /*seed=*/c, units);
                    const ProblemData<T> data = CopyData(prob);
                    IpmOnDevice(params, prob);
                    CheckSolved(prob, Tolerance<T>::kSolver);
                    CheckDataUnchanged(prob, data);
                    CheckUnusedBounds(prob);
                    Ipm(params, cpu);
                    CheckSameScales(prob, cpu);
                    FreeIpmCpu(cpu);
                    FreeIpmCpu(prob);
                }
            }
        }
    }
}

// As the CPU test of the same name.
TEST_CASE_TEMPLATE("Ipm CUDA ruiz warm start", T, float, double) {
    if (!HaveCudaDevice()) return;
    for (size_t c = 0; c < kCases.size(); ++c) {
        INFO(kCases[c].ToString());
        IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(kCases[c], /*seed=*/c);
        IpmParameters<T> params = RuizIpmParameters<T>();
        params.warm_start = true;
        IpmOnDevice(params, prob);
        CheckSolved(prob, Tolerance<T>::kSolver);
        IpmOnDevice(params, prob);
        CheckSolved(prob, Tolerance<T>::kSolver);
        params.warm_start_min = T(1e-30);
        IpmOnDevice(params, prob);
        for (size_t i = 0; i < prob.n_batch; ++i) {
            INFO("item " << i);
            CHECK(prob.status[i] == kIpmSolved);
            CHECK_LE(prob.iters[i], 1);
        }
        FreeIpmCpu(prob);
    }
}

// As the CPU test of the same name.
TEST_CASE_TEMPLATE("Ipm CUDA ruiz restores the data", T, float, double) {
    if (!HaveCudaDevice()) return;
    IpmProblemBatched<T> prob =
        MakeRandomIpmCpu<T>(kCases[7], /*seed=*/7, /*units=*/100.0);
    BreakItems(prob);
    const IpmProblemItem<T> p = prob.Item(3);
    std::fill_n(p.N, p.n_u, T(0));
    p.n[0] = T(0);
    p.lb[0] = T(1000);
    p.ub[0] = T(2000);
    const ProblemData<T> data = CopyData(prob);
    IpmParameters<T> params = RuizIpmParameters<T>();
    params.max_iter = 3;
    IpmOnDevice(params, prob);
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

// As the CPU test of the same name.
TEST_CASE("Ipm CUDA ruiz large terminal cost") {
    if (!HaveCudaDevice()) return;
    IpmProblemBatched<double> prob = MakeUnreachableTarget(/*weight=*/1e6);
    IpmParameters<double> params{};
    params.ruiz_iters = 3;
    IpmOnDevice(params, prob);
    CheckSolved(prob, params.abs_tol);
    FreeIpmCpu(prob);
}

}  // namespace
}  // namespace test
}  // namespace bocqp
