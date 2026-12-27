// Admm on the GPU against OSQP, as test_admm_cpu.cc. Plain host C++: the CUDA
// backend is driven through its host API (MakeAdmmCuda, Admm with a stream,
// cudaMemcpy). OSQP solves the host copy of the same seed's batch. The test
// passes with a message when no CUDA device is available.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <doctest/doctest.h>

#include "tests/admm_helpers.h"
#include "tests/cases.h"
#include "tests/kkt.h"
#include "tests/random_problem.h"
#include "tests/scaling_helpers.h"
#include "tests/solve_osqp.h"

namespace bocqp {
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

// Copies `size` elements of host memory into device memory.
template <class U>
void CopyToDevice(U* device, const U* host, size_t size) {
    if (size == 0) return;
    CudaCheck(
        cudaMemcpy(device, host, size * sizeof(U), cudaMemcpyHostToDevice),
        "cudaMemcpy");
}

// Copies the solution, r_prim_eq and the status of a device problem into a host
// problem of the same dimensions.
template <class T>
void DownloadSolution(const AdmmProblemBatched<T>& host,
                      const AdmmProblemBatched<T>& prob) {
    const size_t N = prob.n_batch, H = prob.horizon;
    CopyToHost(host.x, prob.x, N * (H + 1) * prob.n_x);
    CopyToHost(host.u, prob.u, N * H * prob.n_u);
    CopyToHost(host.mu, prob.mu, N * (H + 1) * prob.n_x);
    CopyToHost(host.nu, prob.nu, N * H * prob.n_h);
    CopyToHost(host.nu_K, prob.nu_K, N * prob.n_h_K);
    CopyToHost(host.ksi, prob.ksi, N * (H + 1) * prob.n_c);
    CopyToHost(host.r_prim_eq, prob.r_prim_eq, N);
    CopyToHost(host.status, prob.status, N);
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

        AdmmProblemBatched<T> prob = MakeRandomAdmmCuda<T>(dims, /*seed=*/c);
        Admm(TestParameters<T>(), prob, /*stream=*/nullptr);
        CudaCheck(cudaDeviceSynchronize(), "Admm");
        const std::vector<T> x = Download(prob.x, N * (H + 1) * n_x),
                             u = Download(prob.u, N * H * n_u);
        const std::vector<int32_t> status = Download(prob.status, N);
        FreeAdmmCuda(prob);

        // Same seed: the host copy of the batch the GPU solved.
        AdmmProblemBatched<T> host = MakeRandomAdmmCpu<T>(dims, /*seed=*/c);
        // OSQP stops at the same tolerance as Admm, without polishing.
        const OsqpSolution ref =
            SolveOsqp(host, Tolerance<T>::kSolver, /*polishing=*/false);
        FreeAdmmCpu(host);

        for (size_t i = 0; i < N; ++i) {
            INFO("item " << i);
            REQUIRE(ref.status[i] == OSQP_SOLVED);
            CHECK(status[i] == static_cast<int32_t>(AdmmStatus::kSolved));
            CHECK(MaxRelDiff(&x[i * (H + 1) * n_x], &ref.x[i * (H + 1) * n_x],
                             (H + 1) * n_x) <= Tolerance<T>::kOsqp);
            CHECK(MaxRelDiff(&u[i * H * n_u], &ref.u[i * H * n_u], H * n_u) <=
                  Tolerance<T>::kOsqp);
        }
    }
}

// As "Admm CPU KKT": the GPU solution (x, u, mu, nu, ksi, status) is copied
// into a host problem built from the same seed and checked there.
TEST_CASE_TEMPLATE("Admm CUDA KKT", T, float, double) {
    if (!HaveCudaDevice()) {
        MESSAGE("no CUDA device, skipped");
        return;
    }
    for (size_t c = 0; c < kCases.size(); ++c) {
        const ProblemDims& dims = kCases[c];
        INFO(dims.ToString());
        const size_t N = dims.n_batch;

        AdmmProblemBatched<T> prob = MakeRandomAdmmCuda<T>(dims, /*seed=*/c);
        Admm(TestParameters<T>(), prob, /*stream=*/nullptr);
        CudaCheck(cudaDeviceSynchronize(), "Admm");

        AdmmProblemBatched<T> host = MakeRandomAdmmCpu<T>(dims, /*seed=*/c);
        DownloadSolution(host, prob);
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

// As the CPU test of the same name.
TEST_CASE_TEMPLATE("Admm CUDA infeasible start", T, float, double) {
    if (!HaveCudaDevice()) {
        MESSAGE("no CUDA device, skipped");
        return;
    }
    for (size_t c = 0; c < kCases.size(); ++c) {
        INFO(kCases[c].ToString());
        const AdmmParameters<T> params = LooseParameters<T>();
        AdmmProblemBatched<T> host = MakeRandomAdmmCpu<T>(kCases[c], c);
        InfeasibleStart(host);
        AdmmProblemBatched<T> prob = MakeRandomAdmmCuda<T>(kCases[c], c);
        const size_t N = host.n_batch, H = host.horizon, n_x = host.n_x,
                     n_u = host.n_u;
        CopyToDevice(prob.Q, host.Q, N * (H + 1) * n_x * n_x);
        CopyToDevice(prob.q, host.q, N * (H + 1) * n_x);
        CopyToDevice(prob.R, host.R, N * H * n_u * n_u);
        CopyToDevice(prob.r, host.r, N * H * n_u);
        CopyToDevice(prob.S, host.S, N * H * n_u * n_x);
        CopyToDevice(prob.x, host.x, N * (H + 1) * n_x);
        CopyToDevice(prob.z, host.z, N * (H + 1) * host.n_c);
        Admm(params, prob, /*stream=*/nullptr);
        CudaCheck(cudaDeviceSynchronize(), "Admm");
        DownloadSolution(host, prob);
        FreeAdmmCuda(prob);
        CheckEqualities(host, params);
        FreeAdmmCpu(host);
    }
}

// As the CPU test of the same name.
TEST_CASE_TEMPLATE("Admm CUDA riccati_gamma", T, float, double) {
    if (!HaveCudaDevice()) {
        MESSAGE("no CUDA device, skipped");
        return;
    }
    for (size_t c = 0; c < kCases.size(); ++c) {
        INFO(kCases[c].ToString());
        AdmmParameters<T> params = TestParameters<T>();
        params.riccati_gamma = T(0.1);
        AdmmProblemBatched<T> prob = MakeRandomAdmmCuda<T>(kCases[c], c);
        Admm(params, prob, /*stream=*/nullptr);
        CudaCheck(cudaDeviceSynchronize(), "Admm");
        AdmmProblemBatched<T> host = MakeRandomAdmmCpu<T>(kCases[c], c);
        DownloadSolution(host, prob);
        FreeAdmmCuda(prob);
        CheckSolved(host, Tolerance<T>::kSolver);
        FreeAdmmCpu(host);
    }
}

// Copies every array of a device problem into a host problem of the same
// dimensions.
template <class T>
void DownloadProblem(AdmmProblemBatched<T> host, AdmmProblemBatched<T> prob) {
    std::vector<void*> dst;
    ForEachAdmmArray(host, [&](auto& ptr, size_t) { dst.push_back(ptr); });
    size_t a = 0;
    ForEachAdmmArray(prob, [&](auto& ptr, size_t n) {
        using Ptr = std::remove_reference_t<decltype(ptr)>;
        CopyToHost(static_cast<Ptr>(dst[a++]), ptr, n);
    });
}

// The scales of both backends must agree up to one rounding step.
template <class T>
void CheckSameScales(AdmmProblemBatched<T> a, AdmmProblemBatched<T> b) {
    std::vector<T> v[2];
    auto collect = [](AdmmProblemBatched<T>* p, std::vector<T>* out) {
        ForEachScalingArray(p->scaling, p->n_batch, p->horizon, p->n_x, p->n_u,
                            p->n_c, p->n_h, p->n_h_K,
                            [out](const T* ptr, size_t n) {
                                out->insert(out->end(), ptr, ptr + n);
                            });
    };
    collect(&a, &v[0]);
    collect(&b, &v[1]);
    T ratio = T(1);
    for (size_t j = 0; j < v[0].size(); ++j)
        ratio = std::max({ratio, v[0][j] / v[1][j], v[1][j] / v[0][j]});
    CHECK_LE(ratio, T(2));
}

// As the CPU test of the same name.
TEST_CASE_TEMPLATE("Admm CUDA ruiz", T, float, double) {
    if (!HaveCudaDevice()) {
        MESSAGE("no CUDA device, skipped");
        return;
    }
    for (size_t c = 0; c < kCases.size(); ++c) {
        for (const double units : {1.0, BadUnits(c)}) {
            INFO(kCases[c].ToString() << " units " << units);
            const AdmmParameters<T> params = RuizParameters<T>();
            AdmmProblemBatched<T> host =
                MakeRandomAdmmCpu<T>(kCases[c], /*seed=*/c, units);
            AdmmProblemBatched<T> cpu =
                MakeRandomAdmmCpu<T>(kCases[c], /*seed=*/c, units);
            AdmmProblemBatched<T> prob =
                MakeRandomAdmmCuda<T>(kCases[c], /*seed=*/c, units);
            const ProblemData<T> data = CopyData(host);
            Admm(params, prob, /*stream=*/nullptr);
            CudaCheck(cudaDeviceSynchronize(), "Admm");
            DownloadProblem(host, prob);
            FreeAdmmCuda(prob);
            CheckSolved(host, Tolerance<T>::kSolver);
            CheckEqualities(host, params);
            CheckDataUnchanged(host, data);
            CheckRowPenalties(host);
            CheckSlacks(host);
            Admm(params, cpu);
            CheckSameScales(host, cpu);
            FreeAdmmCpu(cpu);
            FreeAdmmCpu(host);
        }
    }
}

// As the CPU test of the same name.
TEST_CASE_TEMPLATE("Admm CUDA ruiz restores the data", T, float, double) {
    if (!HaveCudaDevice()) {
        MESSAGE("no CUDA device, skipped");
        return;
    }
    AdmmProblemBatched<T> host =
        MakeRandomAdmmCpu<T>(kCases[7], /*seed=*/7, /*units=*/100.0);
    BreakItems(host);
    const ProblemData<T> data = CopyData(host);
    AdmmProblemBatched<T> prob =
        MakeRandomAdmmCuda<T>(kCases[7], /*seed=*/7, /*units=*/100.0);
    const size_t N = host.n_batch, H = host.horizon, n_x = host.n_x,
                 n_u = host.n_u;
    CopyToDevice(prob.R, host.R, N * H * n_u * n_u);
    CopyToDevice(prob.A, host.A, N * H * n_x * n_x);
    CopyToDevice(prob.M, host.M, N * (H + 1) * host.n_c * n_x);
    AdmmParameters<T> params = RuizParameters<T>();
    params.max_iter = 3;
    Admm(params, prob, /*stream=*/nullptr);
    CudaCheck(cudaDeviceSynchronize(), "Admm");
    DownloadProblem(host, prob);
    FreeAdmmCuda(prob);
    CheckDataUnchanged(host, data);
    for (size_t i = 0; i < N; ++i) {
        INFO("item " << i);
        const AdmmStatus expected =
            i < kBrokenItems ? AdmmStatus::kFailed : AdmmStatus::kMaxIter;
        CHECK(host.status[i] == static_cast<int32_t>(expected));
    }
    FreeAdmmCpu(host);
}

}  // namespace
}  // namespace test
}  // namespace bocqp
