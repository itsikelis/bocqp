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

// X (n x nrhs) <- L^{-1} X; L lower triangular.
template <class T>
__device__ void TrsmLower(const T* L, int n, int ldl, T* X, int nrhs, int ldx) {
    for (int col = threadIdx.x; col < nrhs; col += blockDim.x) {
        T* x = X + col;
        for (int i = 0; i < n; ++i)
            x[i * ldx] =
                (x[i * ldx] - Dot(i, L + i * ldl, 1, x, ldx)) / L[i * ldl + i];
    }
    __syncthreads();
}

// sum_i w[i] x[i inc_x] y[i inc_y], for an x with many zeros that the threads
// of a warp mostly share. Tests kGroup entries of x at once: a branch after
// every load would wait for each of them in turn.
template <class T>
__device__ T SparseDot(int n, const T* w, const T* x, int inc_x, const T* y,
                       int inc_y) {
    constexpr int kGroup = 16;
    T s = T(0);
    int i = 0;
    for (; i + kGroup <= n; i += kGroup) {
        T v[kGroup];
        bool any = false;
#pragma unroll
        for (int l = 0; l < kGroup; ++l) {
            v[l] = x[(i + l) * inc_x];
            any |= v[l] != T(0);
        }
        if (!any) continue;
#pragma unroll
        for (int l = 0; l < kGroup; ++l)
            s += (w ? v[l] * w[i + l] : v[l]) * y[(i + l) * inc_y];
    }
    for (; i < n; ++i)
        s += (w ? x[i * inc_x] * w[i] : x[i * inc_x]) * y[i * inc_y];
    return s;
}

// Entry (*a, *c), c <= a, number idx < n (n + 1) / 2 of a lower triangle of
// size n: row a = n - 1 - r of the triangle is paired with row r or r - 1 to
// rows of equal length. Consecutive idx are mostly consecutive in c.
inline __device__ void LowerIndex(int idx, int n, int* a, int* c) {
    const int width = n | 1, r = idx / width, q = idx % width;
    if (q < n - r) {
        *a = n - 1 - r;
        *c = q;
    } else {
        *a = n % 2 == 0 ? r : r - 1;
        *c = q - (n - r);
    }
}

// As cpu::la::SemiCholFactor; block-uniform. The columns are eliminated in
// blocks of kCholBlock. Before column n_strict the trailing block, the Schur
// complement of the first n_strict columns, is copied to schur (symmetric,
// [n - n_strict, n - n_strict]). work [(1 + kCholBlock) n] is scratch.
template <class T>
__device__ bool SemiCholFactor(T* A, int n, int ld, int n_strict, T* schur,
                               T* work) {
    const int tid = threadIdx.x, n_threads = blockDim.x;
    const int n_schur = n - n_strict;
    T* diag = work;
    T* V = work + n;  // the current block of columns, transposed
    for (int i = tid; i < n; i += n_threads) diag[i] = A[i * ld + i];
    __syncthreads();
    int j_end = 0;
    for (int j_begin = 0; j_begin < n; j_begin = j_end) {
        j_end = j_begin + static_cast<int>(kCholBlock);
        if (j_begin < n_strict && j_end > n_strict) j_end = n_strict;
        if (j_end > n) j_end = n;
        if (j_begin == n_strict) {
            for (int idx = tid; idx < n_schur * n_schur; idx += n_threads) {
                const int a = idx / n_schur, c = idx % n_schur;
                schur[idx] = A[(n_strict + (a > c ? a : c)) * ld + n_strict +
                               (a > c ? c : a)];
            }
            __syncthreads();
        }
        if (tid == 0) {
            T& p = A[j_begin * ld + j_begin];
            p = CholPivot(p, diag[j_begin], j_begin >= n_strict);
        }
        __syncthreads();
        // The diagonal is kept up to date, the other entries of the block only
        // get the updates of its previous columns when their turn comes.
        for (int j = j_begin; j < j_end; ++j) {
            // A rejected entry of a previous column is NaN and has spread to
            // the pivot of its row.
            const T d = A[j * ld + j];
            if (isnan(d)) return false;
            for (int i = j + 1 + tid; i < n; i += n_threads) {
                const T v = A[i * ld + j] -
                            Dot(j - j_begin, A + j * ld + j_begin, 1, V + i, n);
                T& r = A[i * ld + i];
                const T l = j < n_strict
                                ? v / d
                                : SemiCholEntry(v, d, r, diag[i], diag[j]);
                A[i * ld + j] = l;
                V[(j - j_begin) * n + i] = l;
                r -= l * l;
                // The next pivot
                if (i == j + 1 && i < j_end)
                    r = CholPivot(r, diag[i], i >= n_strict);
            }
            __syncthreads();
        }
        // Trailing entries below the diagonal
        const int rem = n - j_end - 1;
        for (int idx = tid; idx < rem * (rem + 1) / 2; idx += n_threads) {
            int a, c;
            LowerIndex(idx, rem, &a, &c);
            a += j_end + 1;
            c += j_end;
            A[a * ld + c] -=
                Dot(j_end - j_begin, A + a * ld + j_begin, 1, V + c, n);
        }
        __syncthreads();
    }
    return true;
}

// As cpu::la::PivotedQr; block-uniform. Also W <- W Q for W [n_w, n]. The
// reflectors are combined, Q = I - V^T T V with the unscaled reflectors in the
// rows of V and T upper triangular, and applied to W at once. This costs much
// less than a product with Q when the rank is small. work
// [3 n^2 + n_w n + m + n] is scratch.
template <class T>
__device__ int PivotedQr(T* A, int m, int n, T rank_tol, T* Q, int* perm, T* W,
                         int n_w, T* work) {
    const int tid = threadIdx.x, n_threads = blockDim.x;
    T* V = work;          // [rank, n]
    T* Tri = V + n * n;   // [n, n] T
    T* TV = Tri + n * n;  // [rank, n] T V
    T* WV = TV + n * n;   // [n_w, rank] W V^T
    T* norms = WV + n_w * n;
    for (int i = tid; i < m; i += n_threads) perm[i] = i;
    T first = T(0);
    int j = 0;
    for (; j < m && j < n; ++j) {
        const int len = n - j;
        __syncthreads();
        for (int i = j + tid; i < m; i += n_threads)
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
            for (int c = tid; c < n; c += n_threads) {
                const T t = A[j * n + c];
                A[j * n + c] = A[p * n + c];
                A[p * n + c] = t;
            }
            if (tid == 0) {
                const int t = perm[j];
                perm[j] = perm[p];
                perm[p] = t;
            }
            __syncthreads();
        }
        T* v = V + j * n;
        for (int c = tid; c < n; c += n_threads) {
            T& a = A[j * n + c];
            v[c] = c < j ? T(0) : (c == j ? a - beta : a);
            if (c >= j) a = c == j ? beta : T(0);
        }
        __syncthreads();
        // The rows of A below j, and V v for column j of T.
        for (int i = j + 1 + tid; i < m; i += n_threads) {
            T* row = A + i * n + j;
            const T s = tau * Dot(len, row, 1, v + j, 1);
            for (int c = 0; c < len; ++c) row[c] -= s * v[j + c];
        }
        for (int i = tid; i < j; i += n_threads)
            norms[m + i] = Dot(len, V + i * n + j, 1, v + j, 1);
        __syncthreads();
        // T <- [T, -tau T V v; 0, tau]
        for (int i = tid; i <= j; i += n_threads)
            Tri[i * n + j] = i == j ? tau
                                    : -tau * Dot(j - i, Tri + i * n + i, 1,
                                                 norms + m + i, 1);
    }
    __syncthreads();
    const int rank = j;
    for (int idx = tid; idx < rank * n; idx += n_threads) {
        const int a = idx / n, c = idx % n;
        TV[idx] = Dot(rank - a, Tri + a * n + a, 1, V + a * n + c, n);
    }
    for (int idx = tid; idx < n_w * rank; idx += n_threads)
        WV[idx] = Dot(n, W + idx / rank * n, 1, V + idx % rank * n, 1);
    __syncthreads();
    for (int idx = tid; idx < n * n; idx += n_threads) {
        const int a = idx / n, c = idx % n;
        Q[idx] = (a == c ? T(1) : T(0)) - Dot(rank, V + a, n, TV + c, n);
    }
    for (int idx = tid; idx < n_w * n; idx += n_threads)
        W[idx] -= Dot(rank, WV + idx / n * rank, 1, TV + idx % n, n);
    __syncthreads();
    return rank;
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
