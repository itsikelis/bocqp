// RiccatiFactorizeBatch and RiccatiSolveBatch on the GPU, as
// test_riccati_cpu.cc, plus the agreement with the CPU. Plain host C++: every
// test runs a host problem on the device and checks the copy that comes back.
// The tests pass with a message when no CUDA device is available.
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "tests/random_problem.h"
#include "tests/riccati_helpers.h"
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

// Device copy of a host problem.
template <class T>
struct DeviceRiccati {
    explicit DeviceRiccati(RiccatiBatch<T>& host)
        : host(host),
          device(MakeRiccatiCuda<T>(host.n_batch, host.horizon, host.n_x,
                                    host.n_u, host.n_h, host.n_h_K)) {}
    ~DeviceRiccati() { FreeRiccatiCuda(device); }
    DeviceRiccati(const DeviceRiccati&) = delete;
    DeviceRiccati& operator=(const DeviceRiccati&) = delete;

    void Copy(cudaMemcpyKind kind) {
        std::vector<std::pair<void*, size_t>> h, d;
        ForEachRiccatiArray(host, [&](auto& ptr, size_t n) {
            h.emplace_back(ptr, n * sizeof(*ptr));
        });
        ForEachRiccatiArray(device, [&](auto& ptr, size_t n) {
            d.emplace_back(ptr, n * sizeof(*ptr));
        });
        const bool up = kind == cudaMemcpyHostToDevice;
        for (size_t a = 0; a < h.size(); ++a)
            if (h[a].second > 0)
                CudaCheck(
                    cudaMemcpy(up ? d[a].first : h[a].first,
                               up ? h[a].first : d[a].first, h[a].second, kind),
                    "cudaMemcpy");
    }
    void Factorize() {
        Copy(cudaMemcpyHostToDevice);
        device.gamma = host.gamma;
        RiccatiFactorizeBatch(device, /*stream=*/nullptr);
        CudaCheck(cudaDeviceSynchronize(), "RiccatiFactorizeBatch");
        Copy(cudaMemcpyDeviceToHost);
    }
    void Solve() {
        Copy(cudaMemcpyHostToDevice);
        RiccatiSolveBatch(device, /*stream=*/nullptr);
        CudaCheck(cudaDeviceSynchronize(), "RiccatiSolveBatch");
        Copy(cudaMemcpyDeviceToHost);
    }

    RiccatiBatch<T>& host;
    RiccatiBatch<T> device;
};

TEST_CASE_TEMPLATE("Riccati CUDA KKT and agreement with the CPU", T, float,
                   double) {
    if (!HaveCudaDevice()) return;
    for (size_t c = 0; c < kRiccatiCases.size(); ++c) {
        const ProblemDims& d = kRiccatiCases[c];
        INFO(d.ToString());
        for (const T gamma : {T(0), T(0.5)}) {
            RiccatiBatch<T> r = MakeRandomRiccati<T>(d, c),
                            cpu = MakeRandomRiccati<T>(d, c);
            r.gamma = cpu.gamma = gamma;
            DeviceRiccati<T> device(r);
            device.Factorize();
            device.Solve();
            CheckRiccati(r);

            RiccatiFactorizeBatch(cpu);
            RiccatiSolveBatch(cpu);
            const size_t n_x = d.n_batch * (d.horizon + 1) * d.n_x,
                         n_u = d.n_batch * d.horizon * d.n_u;
            const std::vector<double> x(cpu.x, cpu.x + n_x),
                u(cpu.u, cpu.u + n_u), mu(cpu.mu, cpu.mu + n_x);
            CHECK_LE(MaxRelDiff(r.x, x.data(), n_x), RiccatiTol<T>());
            CHECK_LE(MaxRelDiff(r.u, u.data(), n_u), RiccatiTol<T>());
            CHECK_LE(MaxRelDiff(r.mu, mu.data(), n_x), RiccatiTol<T>());
            FreeRiccatiCpu(r);
            FreeRiccatiCpu(cpu);
        }
    }
}

TEST_CASE_TEMPLATE("Riccati CUDA reuses the factors", T, float, double) {
    if (!HaveCudaDevice()) return;
    for (size_t c = 0; c < kRiccatiCases.size(); ++c) {
        const ProblemDims& d = kRiccatiCases[c];
        INFO(d.ToString());
        RiccatiBatch<T> r = MakeRandomRiccati<T>(d, c);
        DeviceRiccati<T> device(r);
        device.Factorize();
        device.Solve();
        const size_t n_q = d.n_batch * (d.horizon + 1) * d.n_x,
                     n_r = d.n_batch * d.horizon * d.n_u;
        for (size_t j = 0; j < n_q; ++j) r.q[j] *= T(-2);
        for (size_t j = 0; j < n_r; ++j) r.r[j] += T(1);
        device.Solve();
        CheckRiccati(r);
        FreeRiccatiCpu(r);
    }
}

// As "Riccati CPU semidefinite cost".
TEST_CASE_TEMPLATE("Riccati CUDA semidefinite cost", T, float, double) {
    if (!HaveCudaDevice()) return;
    for (size_t c = 0; c < kRiccatiCases.size(); ++c) {
        INFO(kRiccatiCases[c].ToString());
        RiccatiBatch<T> r = MakeRandomRiccati<T>(kRiccatiCases[c], c);
        MakeCostSemidefinite(r);
        DeviceRiccati<T> device(r);
        device.Factorize();
        device.Solve();
        CheckRiccati(r);
        FreeRiccatiCpu(r);
    }
}

TEST_CASE_TEMPLATE("Riccati CUDA failures", T, float, double) {
    if (!HaveCudaDevice()) return;
    for (const FailureCase<T>& f : FailureCases<T>()) {
        INFO(f.name);
        RiccatiBatch<T> r = MakeRandomRiccati<T>(f.dims, 3);
        f.spoil(r.Item(1));
        DeviceRiccati<T> device(r);
        device.Factorize();
        device.Solve();
        CheckOnlyItemOneFails(r, f.expected);
        if (f.expected == RiccatiStatus::kInfeasible) {
            r.Item(1).d_K[0] -= T(1);
            device.Solve();
            CheckRiccati(r);
        }
        FreeRiccatiCpu(r);
    }
}

}  // namespace
}  // namespace test
}  // namespace bocqp
