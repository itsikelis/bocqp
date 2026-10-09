#pragma once
// Block-cooperative small dense linear algebra. Every function must be called
// by ALL threads of the block with identical arguments, and ends with
// __syncthreads(), so results are visible to the whole block on return.
// Matrices are row-major with an explicit leading dimension.
#include <cuda_runtime.h>

namespace diffsqp {
namespace cuda_la {

// C (m x n) = [C +] op(A) (m x k) * op(B) (k x n); C must not alias A or B.
template <bool TA, bool TB, class T>
__device__ void gemm(int m, int n, int k, const T* A, int lda, const T* B, int ldb, T* C, int ldc,
                     bool accumulate) {
  for (int idx = threadIdx.x; idx < m * n; idx += blockDim.x) {
    const int i = idx / n, j = idx % n;
    T s = T(0);
    for (int l = 0; l < k; ++l) {
      const T a = TA ? A[l * lda + i] : A[i * lda + l];
      const T b = TB ? B[j * ldb + l] : B[l * ldb + j];
      s += a * b;
    }
    T& c = C[i * ldc + j];
    c = accumulate ? c + s : s;
  }
  __syncthreads();
}

// In-place lower Cholesky A = L L^T (only the lower triangle is referenced/updated).
template <class T>
__device__ void chol_factor(T* A, int n, int ld) {
  for (int j = 0; j < n; ++j) {
    if (threadIdx.x == 0) A[j * ld + j] = sqrt(A[j * ld + j]);
    __syncthreads();
    const T d = A[j * ld + j];
    for (int i = j + 1 + threadIdx.x; i < n; i += blockDim.x) A[i * ld + j] /= d;
    __syncthreads();
    const int rem = n - j - 1;
    for (int idx = threadIdx.x; idx < rem * rem; idx += blockDim.x) {
      const int a = j + 1 + idx / rem, c = j + 1 + idx % rem;
      if (c <= a) A[a * ld + c] -= A[a * ld + j] * A[c * ld + j];
    }
    __syncthreads();
  }
}

// X (n x nrhs) <- (L L^T)^{-1} X using the factor from chol_factor.
template <class T>
__device__ void chol_solve(const T* L, int n, int ldl, T* X, int nrhs, int ldx) {
  for (int col = threadIdx.x; col < nrhs; col += blockDim.x) {
    for (int i = 0; i < n; ++i) {
      T s = X[i * ldx + col];
      for (int j = 0; j < i; ++j) s -= L[i * ldl + j] * X[j * ldx + col];
      X[i * ldx + col] = s / L[i * ldl + i];
    }
    for (int i = n - 1; i >= 0; --i) {
      T s = X[i * ldx + col];
      for (int j = i + 1; j < n; ++j) s -= L[j * ldl + i] * X[j * ldx + col];
      X[i * ldx + col] = s / L[i * ldl + i];
    }
  }
  __syncthreads();
}

// Solve A Y = X in place (X <- Y) by LU with partial pivoting; A is destroyed.
template <class T>
__device__ void lu_solve(T* A, int n, int lda, T* X, int nrhs, int ldx) {
  __shared__ int piv;
  for (int j = 0; j < n; ++j) {
    if (threadIdx.x == 0) {
      int p = j;
      T best = fabs(A[j * lda + j]);
      for (int i = j + 1; i < n; ++i) {
        const T v = fabs(A[i * lda + j]);
        if (v > best) { best = v; p = i; }
      }
      piv = p;
    }
    __syncthreads();
    const int p = piv;
    if (p != j) {
      for (int c = threadIdx.x; c < n; c += blockDim.x) {
        const T t = A[j * lda + c]; A[j * lda + c] = A[p * lda + c]; A[p * lda + c] = t;
      }
      for (int c = threadIdx.x; c < nrhs; c += blockDim.x) {
        const T t = X[j * ldx + c]; X[j * ldx + c] = X[p * ldx + c]; X[p * ldx + c] = t;
      }
    }
    __syncthreads();
    const T d = A[j * lda + j];
    for (int i = j + 1 + threadIdx.x; i < n; i += blockDim.x) A[i * lda + j] /= d;
    __syncthreads();
    const int rem = n - j - 1;
    for (int idx = threadIdx.x; idx < rem * rem; idx += blockDim.x) {
      const int i = j + 1 + idx / rem, c = j + 1 + idx % rem;
      A[i * lda + c] -= A[i * lda + j] * A[j * lda + c];
    }
    for (int idx = threadIdx.x; idx < rem * nrhs; idx += blockDim.x) {
      const int i = j + 1 + idx / nrhs, c = idx % nrhs;
      X[i * ldx + c] -= A[i * lda + j] * X[j * ldx + c];
    }
    __syncthreads();
  }
  for (int col = threadIdx.x; col < nrhs; col += blockDim.x) {
    for (int i = n - 1; i >= 0; --i) {
      T s = X[i * ldx + col];
      for (int j = i + 1; j < n; ++j) s -= A[i * lda + j] * X[j * ldx + col];
      X[i * ldx + col] = s / A[i * lda + i];
    }
  }
  __syncthreads();
}

}  // namespace cuda_la
}  // namespace diffsqp
