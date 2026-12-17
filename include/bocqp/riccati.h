#ifndef BOCQP_RICCATI_H_
#define BOCQP_RICCATI_H_

#include <cstddef>

#ifdef BOCQP_HAVE_CUDA
#include <cuda_runtime_api.h>
#endif

// Marks functions callable from both host and device code; empty when the
// header is compiled without nvcc.
#ifdef __CUDACC__
#define BOCQP_HD __host__ __device__
#else
#define BOCQP_HD
#endif

namespace bocqp {

// All arrays are contiguous, batch-major, row-major.
// horizon is the number of control stages k = 0..horizon-1; the states live on
// k = 0..horizon, and stage k = horizon is the terminal stage (only Q, q are
// used there).

// ---- LQR, optionally with stage state-control equality constraints

template <class T, bool batched = true>
struct Riccati {
    size_t n_batch;
    size_t horizon;
    size_t n_x;
    size_t n_u;
    size_t n_h = 0;

    // Parameters //
    // Tikhonov regularization on R'
    T gamma = T(0);
    // dual regularization of the extended KKT system (in the equality
    // constrained version)
    T eps = T(0);

    // Problem //
    // Dynamics
    T* A;  // [n_batch, horizon, n_x, n_x]
    T* B;  // [n_batch, horizon, n_x, n_u]
    T* b;  // [n_batch, horizon, n_x]
    // Cost
    T* Q;  // [n_batch, horizon+1, n_x, n_x]
    T* q;  // [n_batch, horizon+1, n_x]
    T* R;  // [n_batch, horizon, n_u, n_u]
    T* r;  // [n_batch, horizon, n_u]
    T* S;  // [n_batch, horizon, n_u, n_x]
    // Optional stage equalities C x + D u + d = 0, only read when n_h > 0
    // (equality-constrained recursion); n_h = 0 and nullptrs when absent.
    T* C = nullptr;  // [n_batch, horizon, n_h, n_x]
    T* D = nullptr;  // [n_batch, horizon, n_h, n_u]
    T* d = nullptr;  // [n_batch, horizon, n_h]

    // Solution //
    T* x;   // [n_batch, horizon+1, n_x]
    T* u;   // [n_batch, horizon, n_u]
    T* Ku;  // [n_batch, horizon, n_u, n_x]
    T* ku;  // [n_batch, horizon, n_u]
    T* P;   // [n_batch, horizon+1, n_x,n_x]
    T* p;   // [n_batch, horizon+1, n_x]
    T* mu;  // [n_batch, horizon+1, n_x]
    // Only written when n_h > 0 (equality-constrained recursion); nullptr
    // otherwise.
    T* Knu = nullptr;  // [n_batch, horizon, n_h, n_x]
    T* knu = nullptr;  // [n_batch, horizon, n_h]
    T* nu = nullptr;   // [n_batch, horizon, n_h]

    // State
    T *PA, *PB, *lin;
    T* W;      // [S_ext | r_ext] -> overwritten by [K_ext | k_ext]
    T* Ws;     // copy of [S_ext | r_ext]
    T* fac;    // [n_batch, horizon, n_ext, n_ext] factor of R_ext per stage
    int* piv;  // [n_batch, horizon, n_ext] LU pivots, used when n_h > 0

    // View of batch item i.
    BOCQP_HD Riccati<T, false> Item(size_t i) const {
        const size_t H = horizon;
        const size_t n_ext = n_u + n_h;

        Riccati<T, false> s{};

        s.n_batch = 1;
        s.horizon = horizon;
        s.n_x = n_x;
        s.n_u = n_u;
        s.gamma = gamma;
        s.eps = eps;

        // Problem views
        s.A = A + i * H * n_x * n_x;
        s.B = B + i * H * n_x * n_u;
        s.b = b + i * H * n_x;
        s.Q = Q + i * (H + 1) * n_x * n_x;
        s.q = q + i * (H + 1) * n_x;
        s.R = R + i * H * n_u * n_u;
        s.r = r + i * H * n_u;
        s.S = S + i * H * n_u * n_x;
        s.n_h = n_h;
        s.C = C + i * H * n_h * n_x;
        s.D = D + i * H * n_h * n_u;
        s.d = d + i * H * n_h;

        // Solution views
        s.x = x + i * (H + 1) * n_x;
        s.u = u + i * H * n_u;
        s.Ku = Ku + i * H * n_u * n_x;
        s.ku = ku + i * H * n_u;
        s.P = P + i * (H + 1) * n_x * n_x;
        s.p = p + i * (H + 1) * n_x;
        s.mu = mu + i * (H + 1) * n_x;
        s.Knu = Knu + i * H * n_h * n_x;
        s.knu = knu + i * H * n_h;
        s.nu = nu + i * H * n_h;

        // State views
        s.PA = PA + i * n_x * n_x;
        s.PB = PB + i * n_x * n_u;
        s.lin = lin + i * n_x;
        s.W = W + i * n_ext * (n_x + 1);
        s.Ws = Ws + i * n_ext * (n_x + 1);
        s.fac = fac + i * H * n_ext * n_ext;
        s.piv = piv + i * H * n_ext;

        return s;
    }
};

template <class T>
using RiccatiBatch = Riccati<T, true>;
template <class T>
using RiccatiItem = Riccati<T, false>;

// Calls f(field, n) for every array of a batched Riccati object, n being its
// number of elements (0 for the equality fields when n_h == 0). The factories
// use it to allocate and free all fields alike.
template <class T, class F>
void ForEachRiccatiArray(RiccatiBatch<T>& r, F&& f) {
    const size_t N = r.n_batch, H = r.horizon, nx = r.n_x, nu = r.n_u,
                 nh = r.n_h, ne = r.n_u + r.n_h;
    // Problem
    f(r.A, N * H * nx * nx);
    f(r.B, N * H * nx * nu);
    f(r.b, N * H * nx);
    f(r.Q, N * (H + 1) * nx * nx);
    f(r.q, N * (H + 1) * nx);
    f(r.R, N * H * nu * nu);
    f(r.r, N * H * nu);
    f(r.S, N * H * nu * nx);
    f(r.C, N * H * nh * nx);
    f(r.D, N * H * nh * nu);
    f(r.d, N * H * nh);
    // Solution
    f(r.x, N * (H + 1) * nx);
    f(r.u, N * H * nu);
    f(r.Ku, N * H * nu * nx);
    f(r.ku, N * H * nu);
    f(r.P, N * (H + 1) * nx * nx);
    f(r.p, N * (H + 1) * nx);
    f(r.mu, N * (H + 1) * nx);
    f(r.Knu, N * H * nh * nx);
    f(r.knu, N * H * nh);
    f(r.nu, N * H * nh);
    // State
    f(r.PA, N * nx * nx);
    f(r.PB, N * nx * nu);
    f(r.lin, N * nx);
    f(r.W, N * ne * (nx + 1));
    f(r.Ws, N * ne * (nx + 1));
    f(r.fac, N * H * ne * ne);
    f(r.piv, N * H * ne);
}

template <class T>
void RiccatiBackwardBatch(const RiccatiBatch<T>& r);
template <class T>
void RiccatiForwardBatch(const RiccatiBatch<T>& r);
// Recomputes only the linear terms (p, ku, knu) after q, r, b or d changed,
// reusing P, Ku, Knu and the stage factors of a previous RiccatiBackwardBatch
// on the same Q, R, S, A, B, C, D, gamma, eps.
template <class T>
void RiccatiBackwardLinearBatch(const RiccatiBatch<T>& r);

// Allocates (zero-initialized) every array of a Riccati object in host memory;
// the user then fills the problem fields. n_h > 0 adds the stage equality
// fields. Throws std::invalid_argument if n_h > n_u. Release with
// FreeRiccatiCpu, once.
template <class T>
RiccatiBatch<T> MakeRiccatiCpu(size_t n_batch, size_t horizon, size_t n_x,
                               size_t n_u, size_t n_h = 0);
// Frees the arrays of an object from MakeRiccatiCpu and sets them to nullptr.
template <class T>
void FreeRiccatiCpu(RiccatiBatch<T>& r);

namespace cpu {

// Returns false if a stage factorization failed.
template <class T>
bool RiccatiBackwardItem(const RiccatiItem<T>& r);
template <class T>
void RiccatiForwardItem(const RiccatiItem<T>& r);
template <class T>
void RiccatiBackwardLinearItem(const RiccatiItem<T>& r);

}  // namespace cpu

#ifdef BOCQP_HAVE_CUDA

template <class T>
void RiccatiBackwardBatch(const RiccatiBatch<T>& r, cudaStream_t stream);
template <class T>
void RiccatiForwardBatch(const RiccatiBatch<T>& r, cudaStream_t stream);
template <class T>
void RiccatiBackwardLinearBatch(const RiccatiBatch<T>& r, cudaStream_t stream);

// As MakeRiccatiCpu / FreeRiccatiCpu, in device memory: the problem fields are
// filled with cudaMemcpy.
template <class T>
RiccatiBatch<T> MakeRiccatiCuda(size_t n_batch, size_t horizon, size_t n_x,
                                size_t n_u, size_t n_h = 0);
template <class T>
void FreeRiccatiCuda(RiccatiBatch<T>& r);

// Block-cooperative device functions, only visible to nvcc: host compilers
// see BOCQP_HAVE_CUDA too (through the bocqp_cuda target) but not __device__.
#ifdef __CUDACC__
namespace cuda {

// Returns false if a stage factorization failed.
template <class T>
__device__ bool RiccatiBackwardItem(const RiccatiItem<T>& r);
template <class T>
__device__ void RiccatiForwardItem(const RiccatiItem<T>& r);
template <class T>
__device__ void RiccatiBackwardLinearItem(const RiccatiItem<T>& r);

}  // namespace cuda
#endif  // __CUDACC__

#endif  // BOCQP_HAVE_CUDA

}  // namespace bocqp

#endif  // BOCQP_RICCATI_H_
