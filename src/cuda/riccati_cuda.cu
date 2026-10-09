#include <algorithm>
#include <stdexcept>
#include <string>

#include "diffsqp/linalg_cuda.cuh"
#include "diffsqp/riccati.hpp"

namespace diffsqp {
namespace {

using cuda_la::gemm;

inline void cuda_check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// Per-block (= per batch item) views shared by both kernels.
template <class T>
struct Item {
  const T *A, *B, *b, *Q, *q, *R, *r, *S;
  T *dx, *du, *Ku, *ku, *P, *p, *mu;
  __device__ Item(const LqrProblem<T>& prob, const LqrSolution<T>& sol, size_t i) {
    const size_t horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u;
    A = prob.A + i * (horizon - 1) * n_x * n_x;
    B = prob.B + i * (horizon - 1) * n_x * n_u;
    b = prob.b + i * (horizon - 1) * n_x;

    Q = prob.Q + i * horizon * n_x * n_x;
    q = prob.q + i * horizon * n_x;
    R = prob.R + i * (horizon - 1) * n_u * n_u;
    r = prob.r + i * (horizon - 1) * n_u;
    S = prob.S + i * (horizon - 1) * n_u * n_x;

    dx = sol.dx + i * horizon * n_x;
    du = sol.du + i * (horizon - 1) * n_u;

    Ku = sol.Ku + i * (horizon - 1) * n_u * n_x;
    ku = sol.ku + i * (horizon - 1) * n_u;

    P = sol.P + i * horizon * n_x * n_x;
    p = sol.p + i * horizon * n_x;

    mu = sol.mu + i * horizon * n_x;
  }
};

// mu_k = p_k + P_k dx_k for k = 0..horizon-1 (block-cooperative).
template <class T>
__device__ void compute_mu(const Item<T>& item, int horizon, int n_x) {
  const size_t sz_xx = (size_t)n_x * n_x;
  for (int idx = threadIdx.x; idx < horizon * n_x; idx += blockDim.x) item.mu[idx] = item.p[idx];
  __syncthreads();
  for (int k = 0; k < horizon; ++k)
    gemm<false, false>(n_x, 1, n_x, item.P + k * sz_xx, n_x, item.dx + k * n_x, 1, item.mu + k * n_x, 1, true);
}

// ---------------------------------------------------------------------------
// Typical Riccati kernel: one block per batch item, Cholesky on R'.
// Scratch: PA[n_x*n_x] PB[n_x*n_u] lin[n_x] Rp[n_u*n_u] W[n_u*(n_x+1)] Ws[n_u*(n_x+1)]
// ---------------------------------------------------------------------------
template <class T>
__global__ void riccati_kernel(LqrProblem<T> prob, LqrSolution<T> sol, T* gscratch, size_t scratch_n) {
  extern __shared__ unsigned char smem_raw[];
  const int tid = threadIdx.x, n_threads = blockDim.x;
  const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u, n_cols = n_x + 1;
  const size_t sz_xx = (size_t)n_x * n_x, sz_xu = (size_t)n_x * n_u, sz_uu = (size_t)n_u * n_u, sz_ux = (size_t)n_u * n_x;
  const size_t i = blockIdx.x;
  const Item<T> item(prob, sol, i);

  T* scr = gscratch ? gscratch + i * scratch_n : reinterpret_cast<T*>(smem_raw);
  T* PA = scr;
  T* PB = PA + sz_xx;
  T* lin = PB + sz_xu;
  T* Rp = lin + n_x;
  T* W = Rp + sz_uu;           // [S' | r'] -> overwritten by [Ku | ku]
  T* Ws = W + (size_t)n_u * n_cols;

  // ---- Backward pass ----
  for (int idx = tid; idx < (int)sz_xx; idx += n_threads) item.P[(horizon - 1) * sz_xx + idx] = item.Q[(horizon - 1) * sz_xx + idx];
  for (int idx = tid; idx < n_x; idx += n_threads) item.p[(horizon - 1) * n_x + idx] = item.q[(horizon - 1) * n_x + idx];
  __syncthreads();

  for (int k = (horizon - 1) - 1; k >= 0; --k) {
    const T* Ak = item.A + k * sz_xx;
    const T* Bk = item.B + k * sz_xu;
    const T* Pn = item.P + (k + 1) * sz_xx;
    T* Pk = item.P + k * sz_xx;
    T* pk = item.p + k * n_x;

    gemm<false, false>(n_x, n_x, n_x, Pn, n_x, Ak, n_x, PA, n_x, false);
    gemm<false, false>(n_x, n_u, n_x, Pn, n_x, Bk, n_u, PB, n_u, false);
    for (int idx = tid; idx < n_x; idx += n_threads) lin[idx] = item.p[(k + 1) * n_x + idx];
    __syncthreads();
    gemm<false, false>(n_x, 1, n_x, Pn, n_x, item.b + k * n_x, 1, lin, 1, true);

    for (int idx = tid; idx < (int)sz_xx; idx += n_threads) Pk[idx] = item.Q[k * sz_xx + idx];
    for (int idx = tid; idx < n_x; idx += n_threads) pk[idx] = item.q[k * n_x + idx];
    for (int idx = tid; idx < (int)sz_uu; idx += n_threads)
      Rp[idx] = item.R[k * sz_uu + idx] + ((idx / n_u == idx % n_u) ? prob.gamma : T(0));
    for (int idx = tid; idx < n_u * n_cols; idx += n_threads) {
      const int a = idx / n_cols, c = idx % n_cols;
      W[idx] = (c < n_x) ? item.S[k * sz_ux + a * n_x + c] : item.r[k * n_u + a];
    }
    __syncthreads();

    gemm<true, false>(n_x, n_x, n_x, Ak, n_x, PA, n_x, Pk, n_x, true);      // Q' = Q + A^T P A
    gemm<true, false>(n_x, 1, n_x, Ak, n_x, lin, 1, pk, 1, true);          // q' = q + A^T lin
    gemm<true, false>(n_u, n_u, n_x, Bk, n_u, PB, n_u, Rp, n_u, true);      // R' += B^T P B
    gemm<true, false>(n_u, n_x, n_x, Bk, n_u, PA, n_x, W, n_cols, true);        // S' += B^T P A
    gemm<true, false>(n_u, 1, n_x, Bk, n_u, lin, 1, W + n_x, n_cols, true);      // r' += B^T lin

    for (int idx = tid; idx < n_u * n_cols; idx += n_threads) Ws[idx] = W[idx];
    __syncthreads();

    cuda_la::chol_factor(Rp, n_u, n_u);
    cuda_la::chol_solve(Rp, n_u, n_u, W, n_cols, n_cols);

    for (int idx = tid; idx < n_u * n_cols; idx += n_threads) {
      const int a = idx / n_cols, c = idx % n_cols;
      const T v = -W[idx];
      W[idx] = v;
      if (c < n_x) item.Ku[k * sz_ux + a * n_x + c] = v;
      else        item.ku[k * n_u + a] = v;
    }
    __syncthreads();

    gemm<true, false>(n_x, n_x, n_u, Ws, n_cols, W, n_cols, Pk, n_x, true);         // P_k += S'^T Ku
    gemm<true, false>(n_x, 1, n_u, Ws, n_cols, W + n_x, n_cols, pk, 1, true);      // p_k += S'^T ku
  }

  // ---- Forward pass ----
  for (int idx = tid; idx < n_x; idx += n_threads) item.dx[idx] = T(0);
  __syncthreads();
  for (int k = 0; k < (horizon - 1); ++k) {
    T* dxk = item.dx + k * n_x;
    T* dxn = item.dx + (k + 1) * n_x;
    T* duk = item.du + k * n_u;
    for (int idx = tid; idx < n_u; idx += n_threads) duk[idx] = item.ku[k * n_u + idx];
    for (int idx = tid; idx < n_x; idx += n_threads) dxn[idx] = item.b[k * n_x + idx];
    __syncthreads();
    gemm<false, false>(n_u, 1, n_x, item.Ku + k * sz_ux, n_x, dxk, 1, duk, 1, true);
    gemm<false, false>(n_x, 1, n_x, item.A + k * sz_xx, n_x, dxk, 1, dxn, 1, true);
    gemm<false, false>(n_x, 1, n_u, item.B + k * sz_xu, n_u, duk, 1, dxn, 1, true);
  }
  compute_mu(item, prob.horizon, n_x);
}

// ---------------------------------------------------------------------------
// Equality-constrained kernel: LU on R_ext = [R' D^T; D -eps I].
// Scratch: PA[n_x*n_x] PB[n_x*n_u] lin[n_x] Rext[n_ext*n_ext] W[n_ext*(n_x+1)] Ws[n_ext*(n_x+1)],  n_ext = n_u + n_h
// ---------------------------------------------------------------------------
template <class T>
__global__ void riccati_eq_kernel(EqLqrProblem<T> prob, EqLqrSolution<T> sol, T* gscratch, size_t scratch_n) {
  extern __shared__ unsigned char smem_raw[];
  const int tid = threadIdx.x, n_threads = blockDim.x;
  const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u, n_h = prob.n_h, n_ext = n_u + n_h, n_cols = n_x + 1;
  const size_t sz_xx = (size_t)n_x * n_x, sz_xu = (size_t)n_x * n_u, sz_uu = (size_t)n_u * n_u, sz_ux = (size_t)n_u * n_x;
  const size_t sz_hx = (size_t)n_h * n_x, sz_hu = (size_t)n_h * n_u;
  const size_t i = blockIdx.x;
  const Item<T> item(prob, sol, i);
  const T* C = prob.C + i * (horizon - 1) * sz_hx;
  const T* D = prob.D + i * (horizon - 1) * sz_hu;
  const T* d = prob.d + i * (horizon - 1) * n_h;
  T* Knu = sol.Knu + i * (horizon - 1) * sz_hx;
  T* knu = sol.knu + i * (horizon - 1) * n_h;
  T* nu_mult = sol.nu + i * (horizon - 1) * n_h;

  T* scr = gscratch ? gscratch + i * scratch_n : reinterpret_cast<T*>(smem_raw);
  T* PA = scr;
  T* PB = PA + sz_xx;
  T* lin = PB + sz_xu;
  T* Rext = lin + n_x;
  T* W = Rext + (size_t)n_ext * n_ext;   // [S_ext | r_ext] -> overwritten by [K_ext | k_ext]
  T* Ws = W + (size_t)n_ext * n_cols;

  // ---- Backward pass ----
  for (int idx = tid; idx < (int)sz_xx; idx += n_threads) item.P[(horizon - 1) * sz_xx + idx] = item.Q[(horizon - 1) * sz_xx + idx];
  for (int idx = tid; idx < n_x; idx += n_threads) item.p[(horizon - 1) * n_x + idx] = item.q[(horizon - 1) * n_x + idx];
  __syncthreads();

  for (int k = (horizon - 1) - 1; k >= 0; --k) {
    const T* Ak = item.A + k * sz_xx;
    const T* Bk = item.B + k * sz_xu;
    const T* Pn = item.P + (k + 1) * sz_xx;
    T* Pk = item.P + k * sz_xx;
    T* pk = item.p + k * n_x;

    gemm<false, false>(n_x, n_x, n_x, Pn, n_x, Ak, n_x, PA, n_x, false);
    gemm<false, false>(n_x, n_u, n_x, Pn, n_x, Bk, n_u, PB, n_u, false);
    for (int idx = tid; idx < n_x; idx += n_threads) lin[idx] = item.p[(k + 1) * n_x + idx];
    __syncthreads();
    gemm<false, false>(n_x, 1, n_x, Pn, n_x, item.b + k * n_x, 1, lin, 1, true);

    for (int idx = tid; idx < (int)sz_xx; idx += n_threads) Pk[idx] = item.Q[k * sz_xx + idx];
    for (int idx = tid; idx < n_x; idx += n_threads) pk[idx] = item.q[k * n_x + idx];
    for (int idx = tid; idx < n_ext * n_ext; idx += n_threads) {
      const int a = idx / n_ext, c = idx % n_ext;
      T v;
      if (a < n_u && c < n_u) v = item.R[k * sz_uu + a * n_u + c] + (a == c ? prob.gamma : T(0));
      else if (a < n_u)      v = D[k * sz_hu + (c - n_u) * n_u + a];
      else if (c < n_u)      v = D[k * sz_hu + (a - n_u) * n_u + c];
      else                  v = (a == c) ? -prob.eps : T(0);
      Rext[idx] = v;
    }
    for (int idx = tid; idx < n_ext * n_cols; idx += n_threads) {
      const int a = idx / n_cols, c = idx % n_cols;
      T v;
      if (a < n_u) v = (c < n_x) ? item.S[k * sz_ux + a * n_x + c] : item.r[k * n_u + a];
      else        v = (c < n_x) ? C[k * sz_hx + (a - n_u) * n_x + c] : d[k * n_h + (a - n_u)];
      W[idx] = v;
    }
    __syncthreads();

    gemm<true, false>(n_x, n_x, n_x, Ak, n_x, PA, n_x, Pk, n_x, true);
    gemm<true, false>(n_x, 1, n_x, Ak, n_x, lin, 1, pk, 1, true);
    gemm<true, false>(n_u, n_u, n_x, Bk, n_u, PB, n_u, Rext, n_ext, true);
    gemm<true, false>(n_u, n_x, n_x, Bk, n_u, PA, n_x, W, n_cols, true);
    gemm<true, false>(n_u, 1, n_x, Bk, n_u, lin, 1, W + n_x, n_cols, true);

    for (int idx = tid; idx < n_ext * n_cols; idx += n_threads) Ws[idx] = W[idx];
    __syncthreads();

    cuda_la::lu_solve(Rext, n_ext, n_ext, W, n_cols, n_cols);

    for (int idx = tid; idx < n_ext * n_cols; idx += n_threads) {
      const int a = idx / n_cols, c = idx % n_cols;
      const T v = -W[idx];
      W[idx] = v;
      if (c < n_x) {
        if (a < n_u) item.Ku[k * sz_ux + a * n_x + c] = v;
        else        Knu[k * sz_hx + (a - n_u) * n_x + c] = v;
      } else {
        if (a < n_u) item.ku[k * n_u + a] = v;
        else        knu[k * n_h + (a - n_u)] = v;
      }
    }
    __syncthreads();

    gemm<true, false>(n_x, n_x, n_ext, Ws, n_cols, W, n_cols, Pk, n_x, true);          // P_k += S_ext^T K_ext
    gemm<true, false>(n_x, 1, n_ext, Ws, n_cols, W + n_x, n_cols, pk, 1, true);       // p_k += S_ext^T k_ext
  }

  // ---- Forward pass ----
  for (int idx = tid; idx < n_x; idx += n_threads) item.dx[idx] = T(0);
  __syncthreads();
  for (int k = 0; k < (horizon - 1); ++k) {
    T* dxk = item.dx + k * n_x;
    T* dxn = item.dx + (k + 1) * n_x;
    T* duk = item.du + k * n_u;
    T* nk = nu_mult + k * n_h;
    for (int idx = tid; idx < n_u; idx += n_threads) duk[idx] = item.ku[k * n_u + idx];
    for (int idx = tid; idx < n_h; idx += n_threads) nk[idx] = knu[k * n_h + idx];
    for (int idx = tid; idx < n_x; idx += n_threads) dxn[idx] = item.b[k * n_x + idx];
    __syncthreads();
    gemm<false, false>(n_u, 1, n_x, item.Ku + k * sz_ux, n_x, dxk, 1, duk, 1, true);
    gemm<false, false>(n_h, 1, n_x, Knu + k * sz_hx, n_x, dxk, 1, nk, 1, true);
    gemm<false, false>(n_x, 1, n_x, item.A + k * sz_xx, n_x, dxk, 1, dxn, 1, true);
    gemm<false, false>(n_x, 1, n_u, item.B + k * sz_xu, n_u, duk, 1, dxn, 1, true);
  }
  compute_mu(item, prob.horizon, n_x);
}

// Launch with scratch in shared memory when item fits, else in a global workspace.
template <class T, class Prob, class Sol>
void launch(void (*kernel)(Prob, Sol, T*, size_t), const Prob& prob, const Sol& sol, size_t scratch_n,
            int n_dim, cudaStream_t stream) {
  const size_t bytes = scratch_n * sizeof(T);
  int dev = 0, optin = 0;
  cuda_check(cudaGetDevice(&dev), "cudaGetDevice");
  cuda_check(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev),
             "cudaDeviceGetAttribute");

  T* gscratch = nullptr;
  size_t smem = 0;
  if (bytes <= 48 * 1024) {
    smem = bytes;
  } else if (bytes <= (size_t)optin) {
    cuda_check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes),
               "cudaFuncSetAttribute");
    smem = bytes;
  } else {
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&gscratch), (size_t)prob.n_batch * bytes), "cudaMalloc scratch");
  }

  const int n_threads = std::min(256, std::max(32, ((n_dim * n_dim + 31) / 32) * 32));
  kernel<<<prob.n_batch, n_threads, smem, stream>>>(prob, sol, gscratch, scratch_n);
  cudaError_t e = cudaGetLastError();
  if (gscratch) {
    cudaStreamSynchronize(stream);
    cudaFree(gscratch);
  }
  cuda_check(e, "riccati kernel launch");
}

}  // namespace

template <class T>
void riccati_cuda(const LqrProblem<T>& prob, const LqrSolution<T>& sol, void* stream) {
  const size_t n_x = prob.n_x, n_u = prob.n_u;
  const size_t scratch_n = n_x * n_x + n_x * n_u + n_x + n_u * n_u + 2 * n_u * (n_x + 1);
  launch<T>(riccati_kernel<T>, prob, sol, scratch_n, std::max(prob.n_x, prob.n_u), static_cast<cudaStream_t>(stream));
}

template <class T>
void riccati_eq_cuda(const EqLqrProblem<T>& prob, const EqLqrSolution<T>& sol, void* stream) {
  const size_t n_x = prob.n_x, n_u = prob.n_u, n_ext = prob.n_u + prob.n_h;
  const size_t scratch_n = n_x * n_x + n_x * n_u + n_x + n_ext * n_ext + 2 * n_ext * (n_x + 1);
  launch<T>(riccati_eq_kernel<T>, prob, sol, scratch_n, std::max<int>(prob.n_x, (int)n_ext), static_cast<cudaStream_t>(stream));
}

#define DIFFSQP_INST(T)                                                                          \
  template void riccati_cuda<T>(const LqrProblem<T>&, const LqrSolution<T>&, void*);             \
  template void riccati_eq_cuda<T>(const EqLqrProblem<T>&, const EqLqrSolution<T>&, void*);
DIFFSQP_INST(float)
DIFFSQP_INST(double)
#undef DIFFSQP_INST

}  // namespace diffsqp
