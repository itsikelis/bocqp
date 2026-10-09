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
  const T *A, *Bm, *b, *Q, *q, *R, *r, *S;
  T *dx, *du, *Ku, *ku, *P, *p, *mu;
  __device__ Item(const LqrProblem<T>& pb, const LqrSolution<T>& s, size_t i) {
    const size_t H = pb.H, nx = pb.nx, nu = pb.nu;
    A = pb.A + i * H * nx * nx;       Bm = pb.Bm + i * H * nx * nu;   b = pb.b + i * H * nx;
    Q = pb.Q + i * (H + 1) * nx * nx; q = pb.q + i * (H + 1) * nx;
    R = pb.R + i * H * nu * nu;       r = pb.r + i * H * nu;          S = pb.S + i * H * nu * nx;
    dx = s.dx + i * (H + 1) * nx;     du = s.du + i * H * nu;
    Ku = s.Ku + i * H * nu * nx;      ku = s.ku + i * H * nu;
    P = s.P + i * (H + 1) * nx * nx;  p = s.p + i * (H + 1) * nx;     mu = s.mu + i * (H + 1) * nx;
  }
};

// mu_k = p_k + P_k dx_k for k = 0..H (block-cooperative).
template <class T>
__device__ void compute_mu(const Item<T>& it, int H, int nx) {
  const size_t xx = (size_t)nx * nx;
  for (int idx = threadIdx.x; idx < (H + 1) * nx; idx += blockDim.x) it.mu[idx] = it.p[idx];
  __syncthreads();
  for (int k = 0; k <= H; ++k)
    gemm<false, false>(nx, 1, nx, it.P + k * xx, nx, it.dx + k * nx, 1, it.mu + k * nx, 1, true);
}

// ---------------------------------------------------------------------------
// Typical Riccati kernel: one block per batch item, Cholesky on R'.
// Scratch: PA[nx*nx] PB[nx*nu] l[nx] Rp[nu*nu] W[nu*(nx+1)] Ws[nu*(nx+1)]
// ---------------------------------------------------------------------------
template <class T>
__global__ void riccati_kernel(LqrProblem<T> pb, LqrSolution<T> s, T* gscratch, size_t scratch_n) {
  extern __shared__ unsigned char smem_raw[];
  const int tid = threadIdx.x, nt = blockDim.x;
  const int H = pb.H, nx = pb.nx, nu = pb.nu, w = nx + 1;
  const size_t xx = (size_t)nx * nx, xu = (size_t)nx * nu, uu = (size_t)nu * nu, ux = (size_t)nu * nx;
  const size_t i = blockIdx.x;
  const Item<T> it(pb, s, i);

  T* scr = gscratch ? gscratch + i * scratch_n : reinterpret_cast<T*>(smem_raw);
  T* PA = scr;
  T* PB = PA + xx;
  T* l = PB + xu;
  T* Rp = l + nx;
  T* W = Rp + uu;           // [S' | r'] -> overwritten by [Ku | ku]
  T* Ws = W + (size_t)nu * w;

  // ---- Backward pass ----
  for (int idx = tid; idx < (int)xx; idx += nt) it.P[H * xx + idx] = it.Q[H * xx + idx];
  for (int idx = tid; idx < nx; idx += nt) it.p[H * nx + idx] = it.q[H * nx + idx];
  __syncthreads();

  for (int k = H - 1; k >= 0; --k) {
    const T* Ak = it.A + k * xx;
    const T* Bk = it.Bm + k * xu;
    const T* Pn = it.P + (k + 1) * xx;
    T* Pk = it.P + k * xx;
    T* pk = it.p + k * nx;

    gemm<false, false>(nx, nx, nx, Pn, nx, Ak, nx, PA, nx, false);
    gemm<false, false>(nx, nu, nx, Pn, nx, Bk, nu, PB, nu, false);
    for (int idx = tid; idx < nx; idx += nt) l[idx] = it.p[(k + 1) * nx + idx];
    __syncthreads();
    gemm<false, false>(nx, 1, nx, Pn, nx, it.b + k * nx, 1, l, 1, true);

    for (int idx = tid; idx < (int)xx; idx += nt) Pk[idx] = it.Q[k * xx + idx];
    for (int idx = tid; idx < nx; idx += nt) pk[idx] = it.q[k * nx + idx];
    for (int idx = tid; idx < (int)uu; idx += nt)
      Rp[idx] = it.R[k * uu + idx] + ((idx / nu == idx % nu) ? pb.gamma : T(0));
    for (int idx = tid; idx < nu * w; idx += nt) {
      const int a = idx / w, c = idx % w;
      W[idx] = (c < nx) ? it.S[k * ux + a * nx + c] : it.r[k * nu + a];
    }
    __syncthreads();

    gemm<true, false>(nx, nx, nx, Ak, nx, PA, nx, Pk, nx, true);      // Q' = Q + A^T P A
    gemm<true, false>(nx, 1, nx, Ak, nx, l, 1, pk, 1, true);          // q' = q + A^T l
    gemm<true, false>(nu, nu, nx, Bk, nu, PB, nu, Rp, nu, true);      // R' += B^T P B
    gemm<true, false>(nu, nx, nx, Bk, nu, PA, nx, W, w, true);        // S' += B^T P A
    gemm<true, false>(nu, 1, nx, Bk, nu, l, 1, W + nx, w, true);      // r' += B^T l

    for (int idx = tid; idx < nu * w; idx += nt) Ws[idx] = W[idx];
    __syncthreads();

    cuda_la::chol_factor(Rp, nu, nu);
    cuda_la::chol_solve(Rp, nu, nu, W, w, w);

    for (int idx = tid; idx < nu * w; idx += nt) {
      const int a = idx / w, c = idx % w;
      const T v = -W[idx];
      W[idx] = v;
      if (c < nx) it.Ku[k * ux + a * nx + c] = v;
      else        it.ku[k * nu + a] = v;
    }
    __syncthreads();

    gemm<true, false>(nx, nx, nu, Ws, w, W, w, Pk, nx, true);         // P_k += S'^T Ku
    gemm<true, false>(nx, 1, nu, Ws, w, W + nx, w, pk, 1, true);      // p_k += S'^T ku
  }

  // ---- Forward pass ----
  for (int idx = tid; idx < nx; idx += nt) it.dx[idx] = T(0);
  __syncthreads();
  for (int k = 0; k < H; ++k) {
    T* dxk = it.dx + k * nx;
    T* dxn = it.dx + (k + 1) * nx;
    T* duk = it.du + k * nu;
    for (int idx = tid; idx < nu; idx += nt) duk[idx] = it.ku[k * nu + idx];
    for (int idx = tid; idx < nx; idx += nt) dxn[idx] = it.b[k * nx + idx];
    __syncthreads();
    gemm<false, false>(nu, 1, nx, it.Ku + k * ux, nx, dxk, 1, duk, 1, true);
    gemm<false, false>(nx, 1, nx, it.A + k * xx, nx, dxk, 1, dxn, 1, true);
    gemm<false, false>(nx, 1, nu, it.Bm + k * xu, nu, duk, 1, dxn, 1, true);
  }
  compute_mu(it, H, nx);
}

// ---------------------------------------------------------------------------
// Equality-constrained kernel: LU on R_ext = [R' D^T; D -eps I].
// Scratch: PA[nx*nx] PB[nx*nu] l[nx] Rext[m*m] W[m*(nx+1)] Ws[m*(nx+1)],  m = nu + nc
// ---------------------------------------------------------------------------
template <class T>
__global__ void riccati_eq_kernel(EqLqrProblem<T> pb, EqLqrSolution<T> s, T* gscratch, size_t scratch_n) {
  extern __shared__ unsigned char smem_raw[];
  const int tid = threadIdx.x, nt = blockDim.x;
  const int H = pb.H, nx = pb.nx, nu = pb.nu, nc = pb.nc, m = nu + nc, w = nx + 1;
  const size_t xx = (size_t)nx * nx, xu = (size_t)nx * nu, uu = (size_t)nu * nu, ux = (size_t)nu * nx;
  const size_t cx = (size_t)nc * nx, cu = (size_t)nc * nu;
  const size_t i = blockIdx.x;
  const Item<T> it(pb, s, i);
  const T* C = pb.C + i * H * cx;
  const T* D = pb.D + i * H * cu;
  const T* d = pb.d + i * H * nc;
  T* Knu = s.Knu + i * H * cx;
  T* knu = s.knu + i * H * nc;
  T* nuv = s.nu + i * H * nc;

  T* scr = gscratch ? gscratch + i * scratch_n : reinterpret_cast<T*>(smem_raw);
  T* PA = scr;
  T* PB = PA + xx;
  T* l = PB + xu;
  T* Rext = l + nx;
  T* W = Rext + (size_t)m * m;   // [S_ext | r_ext] -> overwritten by [K_ext | k_ext]
  T* Ws = W + (size_t)m * w;

  // ---- Backward pass ----
  for (int idx = tid; idx < (int)xx; idx += nt) it.P[H * xx + idx] = it.Q[H * xx + idx];
  for (int idx = tid; idx < nx; idx += nt) it.p[H * nx + idx] = it.q[H * nx + idx];
  __syncthreads();

  for (int k = H - 1; k >= 0; --k) {
    const T* Ak = it.A + k * xx;
    const T* Bk = it.Bm + k * xu;
    const T* Pn = it.P + (k + 1) * xx;
    T* Pk = it.P + k * xx;
    T* pk = it.p + k * nx;

    gemm<false, false>(nx, nx, nx, Pn, nx, Ak, nx, PA, nx, false);
    gemm<false, false>(nx, nu, nx, Pn, nx, Bk, nu, PB, nu, false);
    for (int idx = tid; idx < nx; idx += nt) l[idx] = it.p[(k + 1) * nx + idx];
    __syncthreads();
    gemm<false, false>(nx, 1, nx, Pn, nx, it.b + k * nx, 1, l, 1, true);

    for (int idx = tid; idx < (int)xx; idx += nt) Pk[idx] = it.Q[k * xx + idx];
    for (int idx = tid; idx < nx; idx += nt) pk[idx] = it.q[k * nx + idx];
    for (int idx = tid; idx < m * m; idx += nt) {
      const int a = idx / m, c = idx % m;
      T v;
      if (a < nu && c < nu) v = it.R[k * uu + a * nu + c] + (a == c ? pb.gamma : T(0));
      else if (a < nu)      v = D[k * cu + (c - nu) * nu + a];
      else if (c < nu)      v = D[k * cu + (a - nu) * nu + c];
      else                  v = (a == c) ? -pb.eps : T(0);
      Rext[idx] = v;
    }
    for (int idx = tid; idx < m * w; idx += nt) {
      const int a = idx / w, c = idx % w;
      T v;
      if (a < nu) v = (c < nx) ? it.S[k * ux + a * nx + c] : it.r[k * nu + a];
      else        v = (c < nx) ? C[k * cx + (a - nu) * nx + c] : d[k * nc + (a - nu)];
      W[idx] = v;
    }
    __syncthreads();

    gemm<true, false>(nx, nx, nx, Ak, nx, PA, nx, Pk, nx, true);
    gemm<true, false>(nx, 1, nx, Ak, nx, l, 1, pk, 1, true);
    gemm<true, false>(nu, nu, nx, Bk, nu, PB, nu, Rext, m, true);
    gemm<true, false>(nu, nx, nx, Bk, nu, PA, nx, W, w, true);
    gemm<true, false>(nu, 1, nx, Bk, nu, l, 1, W + nx, w, true);

    for (int idx = tid; idx < m * w; idx += nt) Ws[idx] = W[idx];
    __syncthreads();

    cuda_la::lu_solve(Rext, m, m, W, w, w);

    for (int idx = tid; idx < m * w; idx += nt) {
      const int a = idx / w, c = idx % w;
      const T v = -W[idx];
      W[idx] = v;
      if (c < nx) {
        if (a < nu) it.Ku[k * ux + a * nx + c] = v;
        else        Knu[k * cx + (a - nu) * nx + c] = v;
      } else {
        if (a < nu) it.ku[k * nu + a] = v;
        else        knu[k * nc + (a - nu)] = v;
      }
    }
    __syncthreads();

    gemm<true, false>(nx, nx, m, Ws, w, W, w, Pk, nx, true);          // P_k += S_ext^T K_ext
    gemm<true, false>(nx, 1, m, Ws, w, W + nx, w, pk, 1, true);       // p_k += S_ext^T k_ext
  }

  // ---- Forward pass ----
  for (int idx = tid; idx < nx; idx += nt) it.dx[idx] = T(0);
  __syncthreads();
  for (int k = 0; k < H; ++k) {
    T* dxk = it.dx + k * nx;
    T* dxn = it.dx + (k + 1) * nx;
    T* duk = it.du + k * nu;
    T* nk = nuv + k * nc;
    for (int idx = tid; idx < nu; idx += nt) duk[idx] = it.ku[k * nu + idx];
    for (int idx = tid; idx < nc; idx += nt) nk[idx] = knu[k * nc + idx];
    for (int idx = tid; idx < nx; idx += nt) dxn[idx] = it.b[k * nx + idx];
    __syncthreads();
    gemm<false, false>(nu, 1, nx, it.Ku + k * ux, nx, dxk, 1, duk, 1, true);
    gemm<false, false>(nc, 1, nx, Knu + k * cx, nx, dxk, 1, nk, 1, true);
    gemm<false, false>(nx, 1, nx, it.A + k * xx, nx, dxk, 1, dxn, 1, true);
    gemm<false, false>(nx, 1, nu, it.Bm + k * xu, nu, duk, 1, dxn, 1, true);
  }
  compute_mu(it, H, nx);
}

// Launch with scratch in shared memory when it fits, else in a global workspace.
template <class T, class Prob, class Sol>
void launch(void (*kernel)(Prob, Sol, T*, size_t), const Prob& pb, const Sol& s, size_t scratch_n,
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
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&gscratch), pb.B * bytes), "cudaMalloc scratch");
  }

  const int nt = std::min(256, std::max(32, ((n_dim * n_dim + 31) / 32) * 32));
  kernel<<<pb.B, nt, smem, stream>>>(pb, s, gscratch, scratch_n);
  cudaError_t e = cudaGetLastError();
  if (gscratch) {
    cudaStreamSynchronize(stream);
    cudaFree(gscratch);
  }
  cuda_check(e, "riccati kernel launch");
}

}  // namespace

template <class T>
void riccati_cuda(const LqrProblem<T>& pb, const LqrSolution<T>& s, void* stream) {
  const size_t nx = pb.nx, nu = pb.nu;
  const size_t scratch_n = nx * nx + nx * nu + nx + nu * nu + 2 * nu * (nx + 1);
  launch<T>(riccati_kernel<T>, pb, s, scratch_n, std::max(pb.nx, pb.nu), static_cast<cudaStream_t>(stream));
}

template <class T>
void riccati_eq_cuda(const EqLqrProblem<T>& pb, const EqLqrSolution<T>& s, void* stream) {
  const size_t nx = pb.nx, nu = pb.nu, m = pb.nu + pb.nc;
  const size_t scratch_n = nx * nx + nx * nu + nx + m * m + 2 * m * (nx + 1);
  launch<T>(riccati_eq_kernel<T>, pb, s, scratch_n, std::max<int>(pb.nx, (int)m), static_cast<cudaStream_t>(stream));
}

#define DIFFSQP_INST(T)                                                                          \
  template void riccati_cuda<T>(const LqrProblem<T>&, const LqrSolution<T>&, void*);             \
  template void riccati_eq_cuda<T>(const EqLqrProblem<T>&, const EqLqrSolution<T>&, void*);
DIFFSQP_INST(float)
DIFFSQP_INST(double)
#undef DIFFSQP_INST

}  // namespace diffsqp
