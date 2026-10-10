#pragma once
// Per-batch-item Riccati recursion (solver_math.tex, Sec. 3) as block-cooperative device
// functions: every thread of the block owning the item calls them with identical arguments.
//
// EQ = false : typical recursion, Cholesky on R'.
// EQ = true  : stage equality constraints C dx + D du + d = 0, LU on R_ext = [R' D^T; D -eps I].
#include "diffsqp/common.hpp"
#include "diffsqp/linalg_cuda.cuh"

namespace diffsqp {
namespace cuda_detail {

using cuda_la::gemm;

// Per-item views into the batch-major problem / solution arrays.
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

// Per-item views of the equality-constraint data; empty (n_h = 0) for the typical recursion.
template <class T>
struct EqItem {
  int n_h = 0;
  T eps = T(0);
  const T *C = nullptr, *D = nullptr, *d = nullptr;
  T *Knu = nullptr, *knu = nullptr, *nu = nullptr;
  EqItem() = default;
  __device__ EqItem(const EqLqrProblem<T>& prob, const EqLqrSolution<T>& sol, size_t i) {
    const size_t horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u;
    n_h = prob.n_h;
    eps = prob.eps;
    C = prob.C + i * (horizon - 1) * n_h * n_x;
    D = prob.D + i * (horizon - 1) * n_h * n_u;
    d = prob.d + i * (horizon - 1) * n_h;
    Knu = sol.Knu + i * (horizon - 1) * n_h * n_x;
    knu = sol.knu + i * (horizon - 1) * n_h;
    nu = sol.nu + i * (horizon - 1) * n_h;
  }
};

// Scratch (in T) needed by riccati_backward_item; also enough for riccati_linear_backward_item.
// PA[n_x*n_x] PB[n_x*n_u] lin[n_x] Rext[n_ext*n_ext] W[n_ext*(n_x+1)] Ws[n_ext*(n_x+1)]
__host__ __device__ inline size_t riccati_scratch_n(int n_x, int n_u, int n_ext) {
  return (size_t)n_x * n_x + (size_t)n_x * n_u + n_x + (size_t)n_ext * n_ext + 2 * (size_t)n_ext * (n_x + 1);
}

// Backward pass: Ku, ku, P, p (and Knu, knu). With `fac` != nullptr the factor of R' / R_ext of
// stage k is kept at fac + k*n_ext*n_ext (pivots at piv + k*n_ext) for riccati_linear_backward_item;
// otherwise it is built in scratch and `piv` needs room for n_ext ints (EQ only).
template <class T, bool EQ>
__device__ void riccati_backward_item(const LqrProblem<T>& prob, const Item<T>& item, const EqItem<T>& eq,
                                      T* scr, T* fac, int* piv) {
  const int tid = threadIdx.x, n_threads = blockDim.x;
  const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u, n_h = EQ ? eq.n_h : 0;
  const int n_ext = n_u + n_h, n_cols = n_x + 1;
  const size_t sz_xx = (size_t)n_x * n_x, sz_xu = (size_t)n_x * n_u, sz_uu = (size_t)n_u * n_u,
               sz_ux = (size_t)n_u * n_x, sz_hx = (size_t)n_h * n_x, sz_hu = (size_t)n_h * n_u,
               sz_ee = (size_t)n_ext * n_ext;

  T* PA = scr;
  T* PB = PA + sz_xx;
  T* lin = PB + sz_xu;
  T* Rs = lin + n_x;
  T* W = Rs + sz_ee;  // [S_ext | r_ext] -> overwritten by [K_ext | k_ext]
  T* Ws = W + (size_t)n_ext * n_cols;

  for (int idx = tid; idx < (int)sz_xx; idx += n_threads) item.P[(horizon - 1) * sz_xx + idx] = item.Q[(horizon - 1) * sz_xx + idx];
  for (int idx = tid; idx < n_x; idx += n_threads) item.p[(horizon - 1) * n_x + idx] = item.q[(horizon - 1) * n_x + idx];
  __syncthreads();

  for (int k = (horizon - 1) - 1; k >= 0; --k) {
    const T* Ak = item.A + k * sz_xx;
    const T* Bk = item.B + k * sz_xu;
    const T* Pn = item.P + (k + 1) * sz_xx;
    T* Pk = item.P + k * sz_xx;
    T* pk = item.p + k * n_x;
    T* Rext = fac ? fac + k * sz_ee : Rs;
    int* pv = fac ? piv + (size_t)k * n_ext : piv;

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
      else if (a < n_u)      v = eq.D[k * sz_hu + (c - n_u) * n_u + a];
      else if (c < n_u)      v = eq.D[k * sz_hu + (a - n_u) * n_u + c];
      else                  v = (a == c) ? -eq.eps : T(0);
      Rext[idx] = v;
    }
    for (int idx = tid; idx < n_ext * n_cols; idx += n_threads) {
      const int a = idx / n_cols, c = idx % n_cols;
      T v;
      if (a < n_u) v = (c < n_x) ? item.S[k * sz_ux + a * n_x + c] : item.r[k * n_u + a];
      else        v = (c < n_x) ? eq.C[k * sz_hx + (a - n_u) * n_x + c] : eq.d[k * n_h + (a - n_u)];
      W[idx] = v;
    }
    __syncthreads();

    gemm<true, false>(n_x, n_x, n_x, Ak, n_x, PA, n_x, Pk, n_x, true);           // Q' = Q + A^T P A
    gemm<true, false>(n_x, 1, n_x, Ak, n_x, lin, 1, pk, 1, true);               // q' = q + A^T lin
    gemm<true, false>(n_u, n_u, n_x, Bk, n_u, PB, n_u, Rext, n_ext, true);      // R' += B^T P B
    gemm<true, false>(n_u, n_x, n_x, Bk, n_u, PA, n_x, W, n_cols, true);        // S' += B^T P A
    gemm<true, false>(n_u, 1, n_x, Bk, n_u, lin, 1, W + n_x, n_cols, true);     // r' += B^T lin

    for (int idx = tid; idx < n_ext * n_cols; idx += n_threads) Ws[idx] = W[idx];
    __syncthreads();

    if constexpr (EQ) {
      cuda_la::lu_factor(Rext, n_ext, n_ext, pv);
      cuda_la::lu_solve_factored(Rext, pv, n_ext, n_ext, W, n_cols, n_cols);
    } else {
      cuda_la::chol_factor(Rext, n_u, n_u);
      cuda_la::chol_solve(Rext, n_u, n_u, W, n_cols, n_cols);
    }

    for (int idx = tid; idx < n_ext * n_cols; idx += n_threads) {
      const int a = idx / n_cols, c = idx % n_cols;
      const T v = -W[idx];
      W[idx] = v;
      if (c < n_x) {
        if (a < n_u) item.Ku[k * sz_ux + a * n_x + c] = v;
        else        eq.Knu[k * sz_hx + (a - n_u) * n_x + c] = v;
      } else {
        if (a < n_u) item.ku[k * n_u + a] = v;
        else        eq.knu[k * n_h + (a - n_u)] = v;
      }
    }
    __syncthreads();

    gemm<true, false>(n_x, n_x, n_ext, Ws, n_cols, W, n_cols, Pk, n_x, true);    // P_k += S_ext^T K_ext
    gemm<true, false>(n_x, 1, n_ext, Ws, n_cols, W + n_x, n_cols, pk, 1, true); // p_k += S_ext^T k_ext
  }
}

// Backward pass for the linear terms only (p, ku, knu), reusing P, Ku, Knu and the per-stage
// factors stored by a previous riccati_backward_item with the same Q, R, S (only q, r changed).
// Uses S_ext^T k_ext = K_ext^T r_ext (from S_ext = -R_ext K_ext, R_ext symmetric):
//   p_k = q_k + A^T lin + K_ext^T r_ext,  k_ext = -R_ext^{-1} r_ext.
template <class T, bool EQ>
__device__ void riccati_linear_backward_item(const LqrProblem<T>& prob, const Item<T>& item, const EqItem<T>& eq,
                                             T* scr, const T* fac, const int* piv) {
  const int tid = threadIdx.x, n_threads = blockDim.x;
  const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u, n_h = EQ ? eq.n_h : 0;
  const int n_ext = n_u + n_h;
  const size_t sz_xx = (size_t)n_x * n_x, sz_xu = (size_t)n_x * n_u, sz_ux = (size_t)n_u * n_x,
               sz_hx = (size_t)n_h * n_x, sz_ee = (size_t)n_ext * n_ext;

  T* lin = scr;
  T* rext = lin + n_x;   // r_ext = [r'; d]
  T* kext = rext + n_ext;

  for (int idx = tid; idx < n_x; idx += n_threads) item.p[(horizon - 1) * n_x + idx] = item.q[(horizon - 1) * n_x + idx];
  __syncthreads();

  for (int k = (horizon - 1) - 1; k >= 0; --k) {
    const T* Ak = item.A + k * sz_xx;
    const T* Bk = item.B + k * sz_xu;
    const T* Pn = item.P + (k + 1) * sz_xx;
    T* pk = item.p + k * n_x;

    for (int idx = tid; idx < n_x; idx += n_threads) lin[idx] = item.p[(k + 1) * n_x + idx];
    for (int idx = tid; idx < n_x; idx += n_threads) pk[idx] = item.q[k * n_x + idx];
    for (int idx = tid; idx < n_ext; idx += n_threads) rext[idx] = idx < n_u ? item.r[k * n_u + idx] : eq.d[k * n_h + idx - n_u];
    __syncthreads();
    gemm<false, false>(n_x, 1, n_x, Pn, n_x, item.b + k * n_x, 1, lin, 1, true);  // lin = P b + p
    gemm<true, false>(n_x, 1, n_x, Ak, n_x, lin, 1, pk, 1, true);                 // q' = q + A^T lin
    gemm<true, false>(n_u, 1, n_x, Bk, n_u, lin, 1, rext, 1, true);               // r' += B^T lin

    for (int idx = tid; idx < n_ext; idx += n_threads) kext[idx] = rext[idx];
    __syncthreads();
    if constexpr (EQ) cuda_la::lu_solve_factored(fac + k * sz_ee, piv + (size_t)k * n_ext, n_ext, n_ext, kext, 1, 1);
    else              cuda_la::chol_solve(fac + k * sz_ee, n_u, n_u, kext, 1, 1);

    for (int idx = tid; idx < n_ext; idx += n_threads) {
      const T v = -kext[idx];
      if (idx < n_u) item.ku[k * n_u + idx] = v;
      else          eq.knu[k * n_h + idx - n_u] = v;
    }
    __syncthreads();

    gemm<true, false>(n_x, 1, n_u, item.Ku + k * sz_ux, n_x, rext, 1, pk, 1, true);          // p_k += Ku^T r'
    if constexpr (EQ) gemm<true, false>(n_x, 1, n_h, eq.Knu + k * sz_hx, n_x, rext + n_u, 1, pk, 1, true);  // += Knu^T d
  }
}

// Forward pass from dx_0 = 0, then mu_k = P_k dx_k + p_k (and nu_k = Knu_k dx_k + knu_k).
template <class T, bool EQ>
__device__ void riccati_forward_item(const LqrProblem<T>& prob, const Item<T>& item, const EqItem<T>& eq) {
  const int tid = threadIdx.x, n_threads = blockDim.x;
  const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u, n_h = EQ ? eq.n_h : 0;
  const size_t sz_xx = (size_t)n_x * n_x, sz_xu = (size_t)n_x * n_u, sz_ux = (size_t)n_u * n_x,
               sz_hx = (size_t)n_h * n_x;

  for (int idx = tid; idx < n_x; idx += n_threads) item.dx[idx] = T(0);
  __syncthreads();
  for (int k = 0; k < (horizon - 1); ++k) {
    T* dxk = item.dx + k * n_x;
    T* dxn = item.dx + (k + 1) * n_x;
    T* duk = item.du + k * n_u;
    for (int idx = tid; idx < n_u; idx += n_threads) duk[idx] = item.ku[k * n_u + idx];
    if constexpr (EQ) for (int idx = tid; idx < n_h; idx += n_threads) eq.nu[k * n_h + idx] = eq.knu[k * n_h + idx];
    for (int idx = tid; idx < n_x; idx += n_threads) dxn[idx] = item.b[k * n_x + idx];
    __syncthreads();
    gemm<false, false>(n_u, 1, n_x, item.Ku + k * sz_ux, n_x, dxk, 1, duk, 1, true);
    if constexpr (EQ) gemm<false, false>(n_h, 1, n_x, eq.Knu + k * sz_hx, n_x, dxk, 1, eq.nu + k * n_h, 1, true);
    gemm<false, false>(n_x, 1, n_x, item.A + k * sz_xx, n_x, dxk, 1, dxn, 1, true);
    gemm<false, false>(n_x, 1, n_u, item.B + k * sz_xu, n_u, duk, 1, dxn, 1, true);
  }

  for (int idx = tid; idx < horizon * n_x; idx += n_threads) item.mu[idx] = item.p[idx];
  __syncthreads();
  for (int k = 0; k < horizon; ++k)
    gemm<false, false>(n_x, 1, n_x, item.P + k * sz_xx, n_x, item.dx + k * n_x, 1, item.mu + k * n_x, 1, true);
}

}  // namespace cuda_detail
}  // namespace diffsqp
