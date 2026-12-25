#ifndef SRC_CUDA_LINALG_CUH_
#define SRC_CUDA_LINALG_CUH_
// Block-cooperative small dense linear algebra. Every function must be called
// by ALL threads of the block with identical arguments, and ends with
// __syncthreads(), so results are visible to the whole block on return.
// Matrices are row-major with an explicit leading dimension.
#include <cuda_runtime.h>

#include "common/riccati_util.h"

namespace bocqp {
namespace cuda {
namespace la {

// sum_i x[i inc_x] y[i inc_y], by the calling thread alone.
template <class T>
__device__ T Dot(int n, const T* x, int inc_x, const T* y, int inc_y) {
    T s = T(0);
    for (int i = 0; i < n; ++i) s += x[i * inc_x] * y[i * inc_y];
    return s;
}

// X (n x nrhs) <- L^{-1} X, or L^{-T} X with trans; L lower triangular.
template <bool trans, class T>
__device__ void TrsmLower(const T* L, int n, int ldl, T* X, int nrhs, int ldx) {
    for (int col = threadIdx.x; col < nrhs; col += blockDim.x) {
        T* x = X + col;
        if (trans) {
            for (int i = n - 1; i >= 0; --i)
                x[i * ldx] = (x[i * ldx] - Dot(n - i - 1, L + (i + 1) * ldl + i,
                                               ldl, x + (i + 1) * ldx, ldx)) /
                             L[i * ldl + i];
        } else {
            for (int i = 0; i < n; ++i)
                x[i * ldx] = (x[i * ldx] - Dot(i, L + i * ldl, 1, x, ldx)) /
                             L[i * ldl + i];
        }
    }
    __syncthreads();
}

// As cpu::la::SemiCholFactor; block-uniform.
template <class T>
__device__ bool SemiCholFactor(T* A, int n, int ld, int n_strict, T* diag) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) diag[i] = A[i * ld + i];
    __syncthreads();
    for (int j = 0; j < n; ++j) {
        if (threadIdx.x == 0)
            A[j * ld + j] = CholPivot(A[j * ld + j], diag[j], j >= n_strict);
        __syncthreads();
        // A rejected entry of a previous column is NaN and has spread to the
        // pivot of its row.
        const T d = A[j * ld + j];
        if (isnan(d)) return false;
        for (int i = j + 1 + threadIdx.x; i < n; i += blockDim.x) {
            const T v = A[i * ld + j];
            A[i * ld + j] = j < n_strict ? v / d
                                         : SemiCholEntry(v, d, A[i * ld + i],
                                                         diag[i], diag[j]);
        }
        __syncthreads();
        const int rem = n - j - 1;
        for (int idx = threadIdx.x; idx < rem * rem; idx += blockDim.x) {
            const int a = j + 1 + idx / rem, c = j + 1 + idx % rem;
            if (c <= a) A[a * ld + c] -= A[a * ld + j] * A[c * ld + j];
        }
        __syncthreads();
    }
    return true;
}

// As cpu::la::PivotedQr; block-uniform. v [n] and norms [m] are scratch.
template <class T>
__device__ int PivotedQr(T* A, int m, int n, T rank_tol, T* Q, int* perm, T* v,
                         T* norms) {
    for (int idx = threadIdx.x; idx < n * n; idx += blockDim.x)
        Q[idx] = idx / n == idx % n ? T(1) : T(0);
    for (int i = threadIdx.x; i < m; i += blockDim.x) perm[i] = i;
    T first = T(0);
    int j = 0;
    for (; j < m && j < n; ++j) {
        const int len = n - j;
        __syncthreads();
        for (int i = j + threadIdx.x; i < m; i += blockDim.x)
            norms[i] = Dot(len, A + i * n + j, 1, A + i * n + j, 1);
        __syncthreads();
        // Every thread finds the same pivot.
        int p = j;
        for (int i = j + 1; i < m; ++i)
            if (norms[i] > norms[p]) p = i;
        const T norm = sqrt(norms[p]);
        if (j == 0) first = norm;
        if (!(norm > rank_tol * Max(T(1), first))) break;
        const T pivot = A[p * n + j];
        const T beta = pivot > T(0) ? -norm : norm;
        const T tau = T(1) / (norm * fabs(pivot - beta));
        __syncthreads();  // every thread has read the pivot row's entries
        if (p != j) {
            for (int c = threadIdx.x; c < n; c += blockDim.x) {
                const T t = A[j * n + c];
                A[j * n + c] = A[p * n + c];
                A[p * n + c] = t;
            }
            if (threadIdx.x == 0) {
                const int t = perm[j];
                perm[j] = perm[p];
                perm[p] = t;
            }
            __syncthreads();
        }
        for (int c = threadIdx.x; c < len; c += blockDim.x) {
            T& a = A[j * n + j + c];
            v[c] = c == 0 ? a - beta : a;
            a = c == 0 ? beta : T(0);
        }
        __syncthreads();
        // The rows of A below j, then those of Q.
        const int below = m - j - 1;
        for (int i = threadIdx.x; i < below + n; i += blockDim.x) {
            T* row =
                (i < below ? A + (j + 1 + i) * n : Q + (i - below) * n) + j;
            const T s = tau * Dot(len, row, 1, v, 1);
            for (int c = 0; c < len; ++c) row[c] -= s * v[c];
        }
    }
    __syncthreads();
    return j;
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
