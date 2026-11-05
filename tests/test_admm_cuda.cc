// Admm on the GPU against OSQP, as test_admm_cpu.cc. Plain host C++: the CUDA
// backend is driven through its host API (MakeAdmmCuda, Admm with a stream,
// cudaMemcpy). OSQP solves the host copy of the same seed's batch. The test
// passes with a message when no CUDA device is available.
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "tests/cases.h"
#include "tests/kkt.h"
#include "tests/random_problem.h"
#include "tests/solve_osqp.h"

namespace bsqp {
namespace test {
namespace {

bool HaveCudaDevice() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

void CudaCheck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " +
                                 cudaGetErrorString(e));
}

// Host copy of `size` elements of device memory.
template <class U>
std::vector<U> Download(const U* device, size_t size) {
    std::vector<U> host(size);
    CudaCheck(cudaMemcpy(host.data(), device, size * sizeof(U),
                         cudaMemcpyDeviceToHost),
              "cudaMemcpy");
    return host;
}

// Copies `size` elements of device memory into host memory.
template <class U>
void CopyToHost(U* host, const U* device, size_t size) {
    if (size == 0) return;
    CudaCheck(
        cudaMemcpy(host, device, size * sizeof(U), cudaMemcpyDeviceToHost),
        "cudaMemcpy");
}

TEST_CASE_TEMPLATE("Admm CUDA vs OSQP", T, float, double) {
    if (!HaveCudaDevice()) {
        MESSAGE("no CUDA device, skipped");
        return;
    }
    for (size_t c = 0; c < kCases.size(); ++c) {
        const ProblemDims& dims = kCases[c];
        INFO(dims.ToString());
        const size_t N = dims.n_batch, H = dims.horizon, n_x = dims.n_x,
                     n_u = dims.n_u;

        AdmmProblemBatched<T> prob = MakeRandomAdmmCuda<T>(
            N, H, n_x, n_u, dims.n_h, dims.n_c, /*seed=*/c);
        Admm(TestParameters<T>(), prob, /*stream=*/nullptr);
        CudaCheck(cudaDeviceSynchronize(), "Admm");
        const std::vector<T> dx = Download(prob.dx, N * (H + 1) * n_x),
                             du = Download(prob.du, N * H * n_u);
        const std::vector<int32_t> status = Download(prob.status, N);
        FreeAdmmCuda(prob);

        // Same seed: the host copy of the batch the GPU solved.
        AdmmProblemBatched<T> host = MakeRandomAdmmCpu<T>(
            N, H, n_x, n_u, dims.n_h, dims.n_c, /*seed=*/c);
        // OSQP stops at the same tolerance as Admm, without polishing.
        const OsqpSolution ref =
            SolveOsqp(host, Tolerance<T>::kSolver, /*polishing=*/false);
        FreeAdmmCpu(host);

        for (size_t i = 0; i < N; ++i) {
            INFO("item " << i);
            REQUIRE(ref.status[i] == OSQP_SOLVED);
            CHECK(status[i] == static_cast<int32_t>(AdmmStatus::kSolved));
            CHECK(MaxRelDiff(&dx[i * (H + 1) * n_x], &ref.dx[i * (H + 1) * n_x],
                             (H + 1) * n_x) <= Tolerance<T>::kOsqp);
            CHECK(MaxRelDiff(&du[i * H * n_u], &ref.du[i * H * n_u], H * n_u) <=
                  Tolerance<T>::kOsqp);
        }
    }
}

// As "Admm CPU KKT": the GPU solution (dx, du, mu, nu, ksi, status) is copied
// into a host problem built from the same seed and checked there.
TEST_CASE_TEMPLATE("Admm CUDA KKT", T, float, double) {
    if (!HaveCudaDevice()) {
        MESSAGE("no CUDA device, skipped");
        return;
    }
    for (size_t c = 0; c < kCases.size(); ++c) {
        const ProblemDims& dims = kCases[c];
        INFO(dims.ToString());
        const size_t N = dims.n_batch, H = dims.horizon, n_x = dims.n_x,
                     n_u = dims.n_u, n_h = dims.n_h, n_c = dims.n_c;

        AdmmProblemBatched<T> prob =
            MakeRandomAdmmCuda<T>(N, H, n_x, n_u, n_h, n_c, /*seed=*/c);
        Admm(TestParameters<T>(), prob, /*stream=*/nullptr);
        CudaCheck(cudaDeviceSynchronize(), "Admm");

        AdmmProblemBatched<T> host =
            MakeRandomAdmmCpu<T>(N, H, n_x, n_u, n_h, n_c, /*seed=*/c);
        CopyToHost(host.dx, prob.dx, N * (H + 1) * n_x);
        CopyToHost(host.du, prob.du, N * H * n_u);
        CopyToHost(host.mu, prob.mu, N * (H + 1) * n_x);
        CopyToHost(host.nu, prob.nu, N * H * n_h);
        CopyToHost(host.ksi, prob.ksi, N * (H + 1) * n_c);
        CopyToHost(host.status, prob.status, N);
        FreeAdmmCuda(prob);

        // The KKT conditions only hold at a converged iterate: items that
        // stopped otherwise (max_iter, failure) are reported, not checked.
        for (size_t i = 0; i < N; ++i) {
            INFO("item " << i);
            if (host.status[i] != static_cast<int32_t>(AdmmStatus::kSolved)) {
                MESSAGE("status " << host.status[i] << ", KKT not checked");
                continue;
            }
            const std::string err =
                KktViolations(host.Item(i), Tolerance<T>::kSolver);
            CHECK_MESSAGE(err.empty(), err);
        }
        FreeAdmmCpu(host);
    }
}

}  // namespace
}  // namespace test
}  // namespace bsqp
