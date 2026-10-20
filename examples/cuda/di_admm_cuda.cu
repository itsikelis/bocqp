// GPU version of examples/di_admm_cpu.cc: the same batch, copied to the
// device and solved with AdmmCuda.
//
// Build (one command) and run from the repository root:
//   nvcc -std=c++17 -O2 -arch=native -DDIFFSQP_HAVE_CUDA -Iinclude -Isrc
//       examples/di_admm_cuda.cu src/cuda/admm_cuda.cu
//       -o build/di_admm_cuda
//   ./build/di_admm_cuda
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include <cuda_runtime.h>

#include "diffsqp/admm.h"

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
    constexpr size_t n_batch = 64, horizon = 59, n_x = 2, n_u = 1, n_c = 2;
    constexpr double dt = 0.1, u_max = 1.0, v_max = 0.5;
    const double inf = std::numeric_limits<double>::infinity();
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
    // Inequalities lb <= M dx + N du + n <= ub, n_c = 2 rows per stage:
    //   row 0: |u_k| <= u_max (N picks u; unbounded at the terminal stage,
    //          which has no control)
    //   row 1: |v_k| <= v_max (M picks the velocity)
    std::vector<double> M(n_batch * (horizon + 1) * n_c * n_x, 0.0),
        N(n_batch * horizon * n_c * n_u, 0.0);
    std::vector<double> n(n_batch * (horizon + 1) * n_c, 0.0),
        lb(n_batch * (horizon + 1) * n_c), ub(n_batch * (horizon + 1) * n_c);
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
            N[(ik * n_c + 0) * n_u + 0] = 1.0;
        }
        for (size_t k = 0; k <= horizon; ++k) {
            const size_t ik = i * (horizon + 1) + k;
            const double w =
                k == horizon ? 10.0 : 1.0;  // heavier terminal cost
            Q[ik * 4 + 0] = 10.0 * w;
            Q[ik * 4 + 3] = 1.0 * w;
            M[(ik * n_c + 1) * n_x + 1] = 1.0;
            const double u_bound = k < horizon ? u_max : inf;
            lb[ik * n_c + 0] = -u_bound;
            ub[ik * n_c + 0] = u_bound;
            lb[ik * n_c + 1] = -v_max;
            ub[ik * n_c + 1] = v_max;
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
        d_r(r), d_S(S), d_M(M), d_N(N), d_n(n), d_lb(lb), d_ub(ub);

    diffsqp::AdmmProblem<double> prob{};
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
    prob.n_c = n_c;
    prob.M = d_M.ptr;
    prob.N = d_N.ptr;
    prob.n = d_n.ptr;
    prob.lb = d_lb.ptr;
    prob.ub = d_ub.ptr;

    // Default parameters with tighter tolerances. The parameters are passed
    // by value to the kernel, so they stay on the host.
    diffsqp::AdmmParameters<double> params{};
    params.eps_abs = 1e-6;
    params.eps_rel = 1e-6;

    // Solution buffers on the device. dx, du, mu, ineq_mult and z are read on
    // entry as the warm start (zeros = cold start); rho_bar <= 0 means "start
    // from params.rho0".
    const DeviceArray<double> d_dx(
        std::vector<double>(n_batch * (horizon + 1) * n_x, 0.0)),
        d_du(std::vector<double>(n_batch * horizon * n_u, 0.0)),
        d_mu(std::vector<double>(n_batch * (horizon + 1) * n_x, 0.0)),
        d_ineq_mult(std::vector<double>(n_batch * (horizon + 1) * n_c, 0.0)),
        d_z(std::vector<double>(n_batch * (horizon + 1) * n_c, 0.0)),
        d_rho(std::vector<double>(n_batch * (horizon + 1) * n_c, 0.0)),
        d_r_prim(std::vector<double>(n_batch, 0.0)),
        d_r_dual(std::vector<double>(n_batch, 0.0)),
        d_rho_bar(std::vector<double>(n_batch, 0.0));
    const DeviceArray<int8_t> d_active(
        std::vector<int8_t>(n_batch * (horizon + 1) * n_c, 0));
    const DeviceArray<int32_t> d_iters(std::vector<int32_t>(n_batch, 0)),
        d_status(std::vector<int32_t>(n_batch, 0));

    diffsqp::AdmmSolution<double> sol{};
    sol.dx = d_dx.ptr;
    sol.du = d_du.ptr;
    sol.mu = d_mu.ptr;
    sol.ineq_mult = d_ineq_mult.ptr;
    sol.active = d_active.ptr;
    sol.iters = d_iters.ptr;
    sol.status = d_status.ptr;
    sol.r_prim = d_r_prim.ptr;
    sol.r_dual = d_r_dual.ptr;
    sol.z = d_z.ptr;
    sol.rho = d_rho.ptr;
    sol.rho_bar = d_rho_bar.ptr;

    // One GPU thread block per batch item, on the default stream.
    const auto t0 = std::chrono::steady_clock::now();
    diffsqp::AdmmCuda(params, prob, sol, /*stream=*/nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();

    const std::vector<double> dx = d_dx.ToHost(), du = d_du.ToHost();
    const std::vector<int32_t> iters = d_iters.ToHost(),
                               status = d_status.ToHost();

    int n_solved = 0, max_iters = 0;
    double max_u = 0.0, max_v = 0.0;
    std::printf("%6s %9s %9s %9s %6s\n", "item", "x0", "pos_end", "vel_end",
                "iters");
    for (size_t i = 0; i < n_batch; ++i) {
        n_solved +=
            status[i] == static_cast<int32_t>(diffsqp::QpStatus::kSolved);
        max_iters = std::max(max_iters, iters[i]);
        for (size_t k = 0; k < horizon; ++k)
            max_u = std::fmax(max_u, std::fabs(du[i * horizon + k]));
        for (size_t k = 1; k <= horizon; ++k)
            max_v = std::fmax(max_v,
                              std::fabs(dx[(i * (horizon + 1) + k) * n_x + 1]));
        const double* end = &dx[(i * (horizon + 1) + horizon) * n_x];
        if (i % 16 == 0 || i == n_batch - 1)
            std::printf("%6zu %9.4f %9.4f %9.4f %6d\n", i, x0[i * n_x], end[0],
                        end[1], iters[i]);
    }
    std::printf("solved %d/%zu in %.1f ms, max iterations %d\n", n_solved,
                n_batch, ms, max_iters);
    std::printf("max |u| = %.4f (limit %.1f), max |v| = %.4f (limit %.1f)\n",
                max_u, u_max, max_v, v_max);
    return n_solved == static_cast<int>(n_batch) ? 0 : 1;
}
