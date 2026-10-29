#ifndef BSQP_RICCATI_H_
#define BSQP_RICCATI_H_

#include <cstddef>

#include "cpu/linalg.h"

#ifdef BSQP_HAVE_CUDA
#include <cuda_runtime_api.h>

#include "cuda/linalg.cuh"
#endif

// Marks functions callable from both host and device code; empty when the
// header is compiled without nvcc.
#ifdef __CUDACC__
#define BSQP_HD __host__ __device__
#else
#define BSQP_HD
#endif

namespace bsqp {

// All arrays are contiguous, batch-major, row-major.
// horizon is the number of control stages k = 0..horizon-1; the states live on
// k = 0..horizon, and stage k = horizon is the terminal stage (only Q, q are
// used there).

// ---- LQR, optionally with stage state-control equality constraints

template <class T, bool batched = true>
struct Riccati {
    const size_t n_batch;
    const size_t horizon;
    const size_t n_x;
    const size_t n_u;
    const size_t n_h = 0;
    size_t n_ext = 0;

    // Parameters //
    // Tikhonov regularization on R'
    T gamma = T(0);
    // dual regularization of the extended KKT system (in the equality
    // constrained version)
    T eps = T(0);

    // Problem //
    // Dynamics
    const T* A;  // [n_batch, horizon, n_x, n_x]
    const T* B;  // [n_batch, horizon, n_x, n_u]
    const T* b;  // [n_batch, horizon, n_x]
    // Cost
    const T* Q;  // [n_batch, horizon+1, n_x, n_x]
    const T* q;  // [n_batch, horizon+1, n_x]
    const T* R;  // [n_batch, horizon, n_u, n_u]
    const T* r;  // [n_batch, horizon, n_u]
    const T* S;  // [n_batch, horizon, n_u, n_x]
    // Optional stage equalities C dx + D du + d = 0, only read when n_h > 0
    // (equality-constrained recursion); n_h = 0 and nullptrs when absent.
    const T* C = nullptr;  // [n_batch, horizon, n_h, n_x]
    const T* D = nullptr;  // [n_batch, horizon, n_h, n_u]
    const T* d = nullptr;  // [n_batch, horizon, n_h]

    // Solution
    T* dx;  // [n_batch, horizon+1, n_x]
    T* du;  // [n_batch, horizon, n_u]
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
    T *PA, *PB, *lin, *Rext;
    T* W;   // [S_ext | r_ext] -> overwritten by [K_ext | k_ext]
    T* Ws;  // copy of [S_ext | r_ext]
    T* fac;
    int* piv;

    // View of batch item i.
    BSQP_HD Riccati<T, false> Item(size_t i) const {
        const size_t H = horizon;
        const size_t nx = n_x;
        const size_t nu = n_u;
        const size_t nh = n_h;

        Riccati<T, false> s{};

        s.n_batch = 1;
        s.horizon = horizon;
        s.n_x = n_x;
        s.n_u = n_u;
        s.gamma = gamma;
        s.eps = eps;

        // Problem views
        s.A = A + i * H * nx * nx;
        s.B = B + i * H * nx * nu;
        s.b = b + i * H * nx;
        s.Q = Q + i * (H + 1) * nx * nx;
        s.q = q + i * (H + 1) * nx;
        s.R = R + i * H * nu * nu;
        s.r = r + i * H * nu;
        s.S = S + i * H * nu * nx;
        s.n_h = n_h;
        s.C = C + i * H * nh * nx;
        s.D = D + i * H * nh * nu;
        s.d = d + i * H * nh;

        // Solution views
        s.dx = dx + i * (H + 1) * n_x;
        s.du = du + i * H * n_u;
        s.Ku = Ku + i * H * n_u * n_x;
        s.ku = ku + i * H * n_u;
        s.P = P + i * (H + 1) * n_x * n_x;
        s.p = p + i * (H + 1) * n_x;
        s.mu = mu + i * (H + 1) * n_x;
        s.Knu = Knu + i * H * n_h * n_x;
        s.knu = knu + i * H * n_h;
        s.nu = nu + i * H * n_h;

        // State views
        s.PA = PA + i * nx * nx;
        s.PB = PB + i * nx * nu;
        s.lin = lin + i * nx;
        s.W = W + i * ne * (nx + 1);
        s.Ws = Ws + i * ne * (nx + 1);
        s.fac = fac + i * H * ne * ne;
        s.piv = piv + i * H * ne
    }
};

using RiccatiBatch<T> = Riccati<T, true>;
using RiccatiItem<T> = Riccati<T, false>;

void RiccatiBackwardBatch(const RiccatiBatch& r);
void RiccatiForwardBatch(const RiccatiBatch& r);

namespace cpu {

void RiccatiBackwardItem(const RiccatiBatch& r);
void RiccatiForwardItem(const RiccatiBatch& r);
void RiccatiBackwardLinearItem(const RiccatiBatch& r);

}  // namespace cpu

#ifdef BSQP_HAVE_CUDA

BSQP_HD void RiccatiBackwardBatch(const RiccatiBatch& r, cudaStream_t stream);
BSQP_HD void RiccatiForwardBatch(const RiccatiBatch& r, cudaStream_t stream);

namespace cuda {

void RiccatiBackwardItem(const RiccatiBatch& r);
void RiccatiForwardItem(const RiccatiBatch& r);
void RiccatiBackwardLinearItem(const RiccatiBatch& r);

}  // namespace cuda

#endif

}  // namespace bsqp

#endif  // BSQP_RICCATI_H_
