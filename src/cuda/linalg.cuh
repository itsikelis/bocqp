#ifndef SRC_CUDA_LINALG_CUH_
#define SRC_CUDA_LINALG_CUH_
// Block-cooperative small dense linear algebra. Every function must be called
// by ALL threads of the block with identical arguments, and ends with
// __syncthreads(), so results are visible to the whole block on return.
// Matrices are row-major with an explicit leading dimension.
#include <cuda_runtime.h>

namespace bocqp {
namespace cuda {
namespace la {

// C (m x n) = [C +] op(A) (m x k) * op(B) (k x n); C must not alias A or B.
template <bool trans_a, bool trans_b, class T>
__device__ void Gemm(int m, int n, int k, const T* A, int lda, const T* B,
                     int ldb, T* C, int ldc, bool accumulate) {
    for (int idx = threadIdx.x; idx < m * n; idx += blockDim.x) {
        const int i = idx / n, j = idx % n;
        T s = T(0);
        for (int l = 0; l < k; ++l) {
            const T a = trans_a ? A[l * lda + i] : A[i * lda + l];
            const T b = trans_b ? B[j * ldb + l] : B[l * ldb + j];
            s += a * b;
        }
        T& c = C[i * ldc + j];
        c = accumulate ? c + s : s;
    }
    __syncthreads();
}

// In-place lower Cholesky A = L L^T (only the lower triangle is
// referenced/updated). Returns false if A is not numerically positive definite
// or not finite (the factor is then unusable); block-uniform.
template <class T>
__device__ bool CholFactor(T* A, int n, int ld) {
    bool ok = true;
    for (int j = 0; j < n; ++j) {
        if (threadIdx.x == 0) A[j * ld + j] = sqrt(A[j * ld + j]);
        __syncthreads();
        const T d = A[j * ld + j];  // NaN if the pivot was negative
        ok = ok && d > T(0) && isfinite(d);
        for (int i = j + 1 + threadIdx.x; i < n; i += blockDim.x)
            A[i * ld + j] /= d;
        __syncthreads();
        const int rem = n - j - 1;
        for (int idx = threadIdx.x; idx < rem * rem; idx += blockDim.x) {
            const int a = j + 1 + idx / rem, c = j + 1 + idx % rem;
            if (c <= a) A[a * ld + c] -= A[a * ld + j] * A[c * ld + j];
        }
        __syncthreads();
    }
    return ok;
}

// X (n x nrhs) <- (L L^T)^{-1} X using the factor from CholFactor.
template <class T>
__device__ void CholSolve(const T* L, int n, int ldl, T* X, int nrhs, int ldx) {
    for (int col = threadIdx.x; col < nrhs; col += blockDim.x) {
        for (int i = 0; i < n; ++i) {
            T s = X[i * ldx + col];
            for (int j = 0; j < i; ++j) s -= L[i * ldl + j] * X[j * ldx + col];
            X[i * ldx + col] = s / L[i * ldl + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            T s = X[i * ldx + col];
            for (int j = i + 1; j < n; ++j)
                s -= L[j * ldl + i] * X[j * ldx + col];
            X[i * ldx + col] = s / L[i * ldl + i];
        }
    }
    __syncthreads();
}

// In-place LU with partial pivoting, P A = L U (unit-lower L below the
// diagonal, U on and above). piv[j] is the row swapped with row j at step j; it
// may live in global memory. Returns false on a zero or non-finite pivot;
// block-uniform.
template <class T>
__device__ bool LuFactor(T* A, int n, int lda, int* piv) {
    bool ok = true;
    for (int j = 0; j < n; ++j) {
        if (threadIdx.x == 0) {
            int p = j;
            T best = fabs(A[j * lda + j]);
            for (int i = j + 1; i < n; ++i) {
                const T v = fabs(A[i * lda + j]);
                if (v > best) {
                    best = v;
                    p = i;
                }
            }
            piv[j] = p;
        }
        __syncthreads();
        const int p = piv[j];
        if (p != j) {
            for (int c = threadIdx.x; c < n; c += blockDim.x) {
                const T t = A[j * lda + c];
                A[j * lda + c] = A[p * lda + c];
                A[p * lda + c] = t;
            }
        }
        __syncthreads();
        const T d = A[j * lda + j];
        ok = ok && d != T(0) && isfinite(d);
        for (int i = j + 1 + threadIdx.x; i < n; i += blockDim.x)
            A[i * lda + j] /= d;
        __syncthreads();
        const int rem = n - j - 1;
        for (int idx = threadIdx.x; idx < rem * rem; idx += blockDim.x) {
            const int i = j + 1 + idx / rem, c = j + 1 + idx % rem;
            A[i * lda + c] -= A[i * lda + j] * A[j * lda + c];
        }
        __syncthreads();
    }
    return ok;
}

// X (n x nrhs) <- A^{-1} X using the factor and pivots from LuFactor.
template <class T>
__device__ void LuSolve(const T* A, const int* piv, int n, int lda, T* X,
                        int nrhs, int ldx) {
    for (int col = threadIdx.x; col < nrhs; col += blockDim.x) {
        for (int j = 0; j < n; ++j) {
            const int p = piv[j];
            if (p != j) {
                const T t = X[j * ldx + col];
                X[j * ldx + col] = X[p * ldx + col];
                X[p * ldx + col] = t;
            }
        }
        for (int i = 1; i < n; ++i) {
            T s = X[i * ldx + col];
            for (int j = 0; j < i; ++j) s -= A[i * lda + j] * X[j * ldx + col];
            X[i * ldx + col] = s;
        }
        for (int i = n - 1; i >= 0; --i) {
            T s = X[i * ldx + col];
            for (int j = i + 1; j < n; ++j)
                s -= A[i * lda + j] * X[j * ldx + col];
            X[i * ldx + col] = s / A[i * lda + i];
        }
    }
    __syncthreads();
}

// Max of v over the block; every thread gets the result. blockDim.x must be a
// multiple of 32.
template <class T>
__device__ T BlockMax(T v) {
    __shared__ T warp_max[32];
    for (int o = 16; o > 0; o >>= 1) {
        const T other = __shfl_xor_sync(0xffffffffu, v, o);
        v = other > v ? other : v;
    }
    __syncthreads();  // warp_max may still be read by a previous call
    if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = v;
    __syncthreads();
    T r = warp_max[0];
    for (int w = 1; w < static_cast<int>(blockDim.x >> 5); ++w)
        r = warp_max[w] > r ? warp_max[w] : r;
    return r;
}

// Sum of v over the block; every thread gets the same (bitwise) result.
// blockDim.x must be a multiple of 32.
template <class T>
__device__ T BlockSum(T v) {
    __shared__ T warp_sum[32];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();  // warp_sum may still be read by a previous call
    if ((threadIdx.x & 31) == 0) warp_sum[threadIdx.x >> 5] = v;
    __syncthreads();
    T r = warp_sum[0];
    for (int w = 1; w < static_cast<int>(blockDim.x >> 5); ++w)
        r += warp_sum[w];
    return r;
}

}  // namespace la
}  // namespace cuda
}  // namespace bocqp

#endif  // SRC_CUDA_LINALG_CUH_
