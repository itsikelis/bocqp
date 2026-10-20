// GPU version of examples/di_lqr_cpu.cc: the same batch, copied to the
// device and solved with RiccatiCuda.
//
// Build (one command) and run from the repository root:
//   nvcc -std=c++17 -O2 -arch=native -DDIFFSQP_HAVE_CUDA -Iinclude -Isrc
//       examples/di_lqr_cuda.cu src/cuda/riccati_cuda.cu
//       -o build/di_lqr_cuda
//   ./build/di_lqr_cuda
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#include "diffsqp/riccati.h"

#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        const cudaError_t e = (call);                                       \
        if (e != cudaSuccess) {                                             \
            std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

// Device copy of a host array, freed when it goes out of scope.
template <class T>
struct DeviceArray {
    T* ptr = nullptr;
    size_t size;

    explicit DeviceArray(const std::vector<T>& host) : size(host.size()) {
        CUDA_CHECK(cudaMalloc(&ptr, size * sizeof(T)));
        CUDA_CHECK(cudaMemcpy(ptr, host.data(), size * sizeof(T),
                              cudaMemcpyHostToDevice));
    }
    ~DeviceArray() { cudaFree(ptr); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    std::vector<T> ToHost() const {
        std::vector<T> host(size);
        CUDA_CHECK(cudaMemcpy(host.data(), ptr, size * sizeof(T),
                              cudaMemcpyDeviceToHost));
        return host;
    }
};

int main() {
    // n_batch double integrators that differ only in their initial position,
    // spread over [-2, 2]. Every array is row-major [n_batch, stage, ...].
    constexpr size_t n_batch = 64, horizon = 59, n_x = 2, n_u = 1;
    constexpr double dt = 0.1;
    std::vector<double> x0(n_batch * n_x, 0.0);
    for (size_t i = 0; i < n_batch; ++i)
        x0[i * n_x + 0] = -2.0 + 4.0 * i / (n_batch - 1);

    // Dynamics and cost.
    std::vector<double> A(n_batch * horizon * n_x * n_x),
        B(n_batch * horizon * n_x * n_u), b(n_batch * horizon * n_x, 0.0);
    std::vector<double> Q(n_batch * (horizon + 1) * n_x * n_x, 0.0),
        q(n_batch * (horizon + 1) * n_x, 0.0);
    std::vector<double> R(n_batch * horizon * n_u * n_u),
        r(n_batch * horizon * n_u, 0.0);
    std::vector<double> S(n_batch * horizon * n_u * n_x, 0.0);
    for (size_t i = 0; i < n_batch; ++i) {
        for (size_t k = 0; k < horizon; ++k) {
            const size_t ik = i * horizon + k;
            A[ik * 4 + 0] = 1.0;
            A[ik * 4 + 1] = dt;
            A[ik * 4 + 2] = 0.0;
            A[ik * 4 + 3] = 1.0;
            B[ik * 2 + 0] = 0.5 * dt * dt;
            B[ik * 2 + 1] = dt;
            R[ik] = 0.1;
        }
        for (size_t k = 0; k <= horizon; ++k) {
            const size_t ik = i * (horizon + 1) + k;
            const double w =
                k == horizon ? 10.0 : 1.0;  // heavier terminal cost
            Q[ik * 4 + 0] = 10.0 * w;
            Q[ik * 4 + 3] = 1.0 * w;
        }
        // dx_0 is fixed to 0, so the initial state enters through b_0:
        // dx_1 = A x0 + B du_0.
        const double* A0 = &A[i * horizon * n_x * n_x];
        const double* x0i = &x0[i * n_x];
        b[i * horizon * n_x + 0] = A0[0] * x0i[0] + A0[1] * x0i[1];
        b[i * horizon * n_x + 1] = A0[2] * x0i[0] + A0[3] * x0i[1];
    }

    // Problem data on the device.
    const DeviceArray<double> d_A(A), d_B(B), d_b(b), d_Q(Q), d_q(q), d_R(R),
        d_r(r), d_S(S);

    diffsqp::LqrProblem<double> prob{};
    prob.n_batch = n_batch;
    prob.horizon = horizon;
    prob.n_x = n_x;
    prob.n_u = n_u;
    prob.A = d_A.ptr;
    prob.B = d_B.ptr;
    prob.b = d_b.ptr;
    prob.Q = d_Q.ptr;
    prob.q = d_q.ptr;
    prob.R = d_R.ptr;
    prob.r = d_r.ptr;
    prob.S = d_S.ptr;

    // Default parameters: no regularization (R is positive definite). The
    // parameters are passed by value to the kernel, so they stay on the host.
    const diffsqp::LqrParameters<double> params{};

    // Solution buffers on the device; the recursion writes every output.
    const DeviceArray<double> d_dx(
        std::vector<double>(n_batch * (horizon + 1) * n_x, 0.0)),
        d_du(std::vector<double>(n_batch * horizon * n_u, 0.0)),
        d_Ku(std::vector<double>(n_batch * horizon * n_u * n_x, 0.0)),
        d_ku(std::vector<double>(n_batch * horizon * n_u, 0.0)),
        d_P(std::vector<double>(n_batch * (horizon + 1) * n_x * n_x, 0.0)),
        d_p(std::vector<double>(n_batch * (horizon + 1) * n_x, 0.0)),
        d_mu(std::vector<double>(n_batch * (horizon + 1) * n_x, 0.0));

    diffsqp::LqrSolution<double> sol{};
    sol.dx = d_dx.ptr;
    sol.du = d_du.ptr;
    sol.Ku = d_Ku.ptr;
    sol.ku = d_ku.ptr;
    sol.P = d_P.ptr;
    sol.p = d_p.ptr;
    sol.mu = d_mu.ptr;

    // One GPU thread block per batch item, on the default stream.
    const auto t0 = std::chrono::steady_clock::now();
    diffsqp::RiccatiCuda(params, prob, sol, /*stream=*/nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();

    const std::vector<double> dx = d_dx.ToHost(), du = d_du.ToHost();

    // Largest violation of dx_{k+1} = A dx_k + B du_k + b_k over the batch.
    double max_u = 0.0, max_v = 0.0, max_dyn = 0.0;
    std::printf("%6s %9s %9s %9s\n", "item", "x0", "pos_end", "vel_end");
    for (size_t i = 0; i < n_batch; ++i) {
        for (size_t k = 0; k < horizon; ++k) {
            const size_t ik = i * horizon + k;
            const double* x = &dx[(i * (horizon + 1) + k) * n_x];
            const double* x_next = x + n_x;
            const double* Ak = &A[ik * n_x * n_x];
            const double* Bk = &B[ik * n_x * n_u];
            for (size_t j = 0; j < n_x; ++j) {
                const double pred = Ak[j * n_x + 0] * x[0] +
                                    Ak[j * n_x + 1] * x[1] + Bk[j] * du[ik] +
                                    b[ik * n_x + j];
                max_dyn = std::fmax(max_dyn, std::fabs(x_next[j] - pred));
            }
            max_u = std::fmax(max_u, std::fabs(du[ik]));
        }
        for (size_t k = 1; k <= horizon; ++k)
            max_v = std::fmax(max_v,
                              std::fabs(dx[(i * (horizon + 1) + k) * n_x + 1]));
        const double* end = &dx[(i * (horizon + 1) + horizon) * n_x];
        if (i % 16 == 0 || i == n_batch - 1)
            std::printf("%6zu %9.4f %9.4f %9.4f\n", i, x0[i * n_x], end[0],
                        end[1]);
    }
    std::printf("solved %zu items in %.3f ms\n", n_batch, ms);
    std::printf(
        "max |u| = %.4f, max |v| = %.4f, max dynamics residual = %.2e\n", max_u,
        max_v, max_dyn);
    return std::isfinite(max_dyn) && max_dyn < 1e-9 ? 0 : 1;
}
