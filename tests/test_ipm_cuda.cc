// Ipm on the GPU, as test_ipm_cpu.cc, plus the agreement with the CPU. Plain
// host C++: every test solves a host problem on the device with SolveOnCuda and
// checks the copy that comes back. The tests pass with a message when no CUDA
// device is available.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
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

bool HaveCudaDevice() {
    int count = 0;
    if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) return true;
    MESSAGE("no CUDA device, skipped");
    return false;
}

void CudaCheck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " +
                                 cudaGetErrorString(e));
}

// Start and size in bytes of every array of the problem.
template <class T>
std::vector<std::pair<void*, size_t>> Arrays(IpmProblemBatched<T>& prob) {
    std::vector<std::pair<void*, size_t>> arrays;
    ForEachIpmArray(prob, [&](auto& ptr, size_t n) {
        arrays.emplace_back(ptr, n * sizeof(*ptr));
    });
    return arrays;
}

// Solves the host problem on the GPU: copies every array there (so warm starts
// work), and back.
template <class T>
void SolveOnCuda(const IpmParameters<T>& params, IpmProblemBatched<T>& host) {
    IpmProblemBatched<T> device =
        MakeIpmCuda<T>(host.n_batch, host.horizon, host.n_x, host.n_u, host.n_c,
                       host.n_h, host.n_h_K);
    const auto from = Arrays(host), to = Arrays(device);
    for (size_t a = 0; a < from.size(); ++a)
        if (from[a].second > 0)
            CudaCheck(cudaMemcpy(to[a].first, from[a].first, from[a].second,
                                 cudaMemcpyHostToDevice),
                      "cudaMemcpy");
    Ipm(params, device, /*stream=*/nullptr);
    CudaCheck(cudaDeviceSynchronize(), "Ipm");
    for (size_t a = 0; a < from.size(); ++a)
        if (from[a].second > 0)
            CudaCheck(cudaMemcpy(from[a].first, to[a].first, from[a].second,
                                 cudaMemcpyDeviceToHost),
                      "cudaMemcpy");
    FreeIpmCuda(device);
}

TEST_CASE_TEMPLATE("Ipm CUDA vs OSQP", T, float, double) {
    if (!HaveCudaDevice()) return;
    for (size_t c = 0; c < kCases.size(); ++c) {
        const ProblemDims& dims = kCases[c];
        INFO(dims.ToString());
        const size_t H = dims.horizon, n_x = dims.n_x, n_u = dims.n_u;

        IpmProblemBatched<T> prob = MakeCase<T>(c);
        SolveOnCuda(TestIpmParameters<T>(), prob);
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

// As "Ipm CPU default parameters".
TEST_CASE_TEMPLATE("Ipm CUDA default parameters", T, float, double) {
    if (!HaveCudaDevice()) return;
    for (const ProblemDims& dims : kDefaultParameterCases) {
        INFO(dims.ToString());
        IpmProblemBatched<T> prob = MakeRandomIpmCpu<T>(dims);
        SolveOnCuda(IpmParameters<T>{}, prob);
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

// Both backends run the same algorithm: same solution, and in double the same
// number of iterations.
TEST_CASE_TEMPLATE("Ipm CUDA KKT and agreement with the CPU", T, float,
                   double) {
    if (!HaveCudaDevice()) return;
    for (size_t c = 0; c < kCases.size(); ++c) {
        INFO(kCases[c].ToString());
        IpmProblemBatched<T> gpu = MakeCase<T>(c), cpu = MakeCase<T>(c);
        SolveOnCuda(TestIpmParameters<T>(), gpu);
        Ipm(TestIpmParameters<T>(), cpu);
        CheckSolved(gpu);
        const size_t N = cpu.n_batch, H = cpu.horizon;
        const std::vector<double> x(cpu.x, cpu.x + N * (H + 1) * cpu.n_x);
        const std::vector<double> u(cpu.u, cpu.u + N * H * cpu.n_u);
        CHECK(MaxRelDiff(gpu.x, x.data(), x.size()) <= Tolerance<T>::kOsqp);
        CHECK(MaxRelDiff(gpu.u, u.data(), u.size()) <= Tolerance<T>::kOsqp);
        if (std::is_same<T, double>::value) {
            for (size_t i = 0; i < N; ++i) CHECK(gpu.iters[i] == cpu.iters[i]);
        }
        FreeIpmCpu(gpu);
        FreeIpmCpu(cpu);
    }
}

TEST_CASE_TEMPLATE("Ipm CUDA without finite bounds", T, float, double) {
    if (!HaveCudaDevice()) return;
    const T inf = std::numeric_limits<T>::infinity();
    for (size_t c = 0; c < kCases.size(); ++c) {
        INFO(kCases[c].ToString());
        IpmProblemBatched<T> prob = MakeCase<T>(c);
        const size_t n_rows = prob.n_batch * (prob.horizon + 1) * prob.n_c;
        std::fill_n(prob.lb, n_rows, -inf);
        std::fill_n(prob.ub, n_rows, inf);
        SolveOnCuda(TestIpmParameters<T>(), prob);
        CheckSolved(prob);
        for (size_t i = 0; i < prob.n_batch; ++i) CHECK_LE(prob.iters[i], 2);
        FreeIpmCpu(prob);
    }
}

// As "Ipm CPU with lb == ub rows".
TEST_CASE_TEMPLATE("Ipm CUDA with lb == ub rows", T, float, double) {
    if (!HaveCudaDevice()) return;
    for (size_t c = 0; c < kCases.size(); ++c) {
        const ProblemDims& d = kCases[c];
        if (d.n_c == 0 || d.n_h == d.n_u) continue;
        INFO(d.ToString());
        IpmProblemBatched<T> prob = MakeCase<T>(c);
        PinRows(prob);
        for (const bool mask : {false, true}) {
            INFO("mask_equal_bounds " << mask);
            IpmParameters<T> params = TestIpmParameters<T>();
            params.mask_equal_bounds = mask;
            SolveOnCuda(params, prob);
            const bool reliable = mask && std::is_same<T, double>::value;
            CheckSolved(prob, reliable ? 0 : static_cast<int>(d.n_batch));
        }
        FreeIpmCpu(prob);
    }
}

// As "Ipm CPU warm start", with the same allowance in float.
TEST_CASE_TEMPLATE("Ipm CUDA warm start", T, float, double) {
    if (!HaveCudaDevice()) return;
    const int max_unsolved = std::is_same<T, float>::value ? 1 : 0;
    for (const IpmWarmStart mode :
         {IpmWarmStart::kPrimal, IpmWarmStart::kPrimalDual}) {
        for (size_t c = 0; c < kCases.size(); ++c) {
            INFO(kCases[c].ToString() << " mode " << static_cast<int>(mode));
            IpmProblemBatched<T> prob = MakeCase<T>(c);
            IpmParameters<T> params = TestIpmParameters<T>();
            params.warm_start = mode;
            SolveOnCuda(params, prob);
            CheckSolved(prob, max_unsolved);
            SolveOnCuda(params, prob);
            CheckSolved(prob, max_unsolved);
            const size_t n = prob.n_batch * prob.horizon * prob.n_u;
            for (size_t j = 0; j < n; ++j) prob.r[j] *= T(1.1);
            SolveOnCuda(params, prob);
            CheckSolved(prob, max_unsolved);
            FreeIpmCpu(prob);
        }
    }
}

// An indefinite R in one item must fail that item only.
TEST_CASE_TEMPLATE("Ipm CUDA failed factorization", T, float, double) {
    if (!HaveCudaDevice()) return;
    IpmProblemBatched<T> prob = MakeCase<T>(0);
    const IpmProblemItem<T> bad = prob.Item(1);
    for (size_t j = 0; j < prob.n_u; ++j) bad.R[j * prob.n_u + j] = T(-1e6);
    SolveOnCuda(TestIpmParameters<T>(), prob);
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
