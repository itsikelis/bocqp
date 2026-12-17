#ifndef SRC_CUDA_RICCATI_SINGLE_CUH_
#define SRC_CUDA_RICCATI_SINGLE_CUH_
// Per-batch-item Riccati recursion (solver_math.tex, Sec. 3) as
// block-cooperative device functions: every thread of the block owning the item
// calls them with identical arguments.
//
// The functions take a single-item view, r.Item(i).
//
// has_eq = false : typical recursion, Cholesky on R'.
// has_eq = true  : stage equality constraints C x + D u + d = 0, LU on R_ext
// = [R' D^T; D -eps I].
#include "bocqp/riccati.h"
#include "cuda/linalg.cuh"

namespace bocqp {
namespace cuda {

// Backward pass: Ku, ku, P, p (and Knu, knu); keeps the factor of R_ext of
// stage k in r.fac (pivots in r.piv) for RiccatiBackwardLinearItem. Returns
// false if a stage factorization failed (see la::CholFactor, la::LuFactor), in
// which case the outputs are unusable. With has_eq the LU does not notice an
// R' that is not positive definite.
template <class T>
__device__ bool RiccatiBackwardItem(const RiccatiItem<T>& r) {
    bool has_eq = r.n_h > 0;
    bool ok = true;

    const int tid = threadIdx.x, n_threads = blockDim.x;
    const int horizon = r.horizon;
    const int n_x = r.n_x;
    const int n_u = r.n_u;
    const int n_h = has_eq ? r.n_h : 0;

    const int n_ext = n_u + n_h, n_cols = n_x + 1;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x;
    const size_t sz_xu = static_cast<size_t>(n_x) * n_u;
    const size_t sz_uu = static_cast<size_t>(n_u) * n_u;
    const size_t sz_ux = static_cast<size_t>(n_u) * n_x;
    const size_t sz_hx = static_cast<size_t>(n_h) * n_x;
    const size_t sz_hu = static_cast<size_t>(n_h) * n_u;
    const size_t sz_ee = static_cast<size_t>(n_ext) * n_ext;

    T* PA = r.PA;
    T* PB = r.PB;
    T* lin = r.lin;
    T* W = r.W;
    T* Ws = r.Ws;

    for (int idx = tid; idx < static_cast<int>(sz_xx); idx += n_threads)
        r.P[horizon * sz_xx + idx] = r.Q[horizon * sz_xx + idx];
    for (int idx = tid; idx < n_x; idx += n_threads)
        r.p[horizon * n_x + idx] = r.q[horizon * n_x + idx];
    __syncthreads();

    for (int k = horizon - 1; k >= 0; --k) {
        const T* Ak = r.A + k * sz_xx;
        const T* Bk = r.B + k * sz_xu;
        const T* Pn = r.P + (k + 1) * sz_xx;
        T* Pk = r.P + k * sz_xx;
        T* pk = r.p + k * n_x;
        T* Rext = r.fac + k * sz_ee;
        int* pv = r.piv + static_cast<size_t>(k) * n_ext;

        la::Gemm<false, false>(n_x, n_x, n_x, Pn, n_x, Ak, n_x, PA, n_x, false);
        la::Gemm<false, false>(n_x, n_u, n_x, Pn, n_x, Bk, n_u, PB, n_u, false);
        for (int idx = tid; idx < n_x; idx += n_threads)
            lin[idx] = r.p[(k + 1) * n_x + idx];
        __syncthreads();
        la::Gemm<false, false>(n_x, 1, n_x, Pn, n_x, r.b + k * n_x, 1, lin, 1,
                               true);

        for (int idx = tid; idx < static_cast<int>(sz_xx); idx += n_threads)
            Pk[idx] = r.Q[k * sz_xx + idx];
        for (int idx = tid; idx < n_x; idx += n_threads)
            pk[idx] = r.q[k * n_x + idx];
        for (int idx = tid; idx < n_ext * n_ext; idx += n_threads) {
            const int a = idx / n_ext, c = idx % n_ext;
            T v;
            if (a < n_u && c < n_u)
                v = r.R[k * sz_uu + a * n_u + c] + (a == c ? r.gamma : T(0));
            else if (a < n_u)
                v = r.D[k * sz_hu + (c - n_u) * n_u + a];
            else if (c < n_u)
                v = r.D[k * sz_hu + (a - n_u) * n_u + c];
            else
                v = (a == c) ? -r.eps : T(0);
            Rext[idx] = v;
        }
        for (int idx = tid; idx < n_ext * n_cols; idx += n_threads) {
            const int a = idx / n_cols, c = idx % n_cols;
            T v;
            if (a < n_u)
                v = (c < n_x) ? r.S[k * sz_ux + a * n_x + c] : r.r[k * n_u + a];
            else
                v = (c < n_x) ? r.C[k * sz_hx + (a - n_u) * n_x + c]
                              : r.d[k * n_h + (a - n_u)];
            W[idx] = v;
        }
        __syncthreads();

        la::Gemm<true, false>(n_x, n_x, n_x, Ak, n_x, PA, n_x, Pk, n_x,
                              true);  // Q' = Q + A^T P A
        la::Gemm<true, false>(n_x, 1, n_x, Ak, n_x, lin, 1, pk, 1,
                              true);  // q' = q + A^T lin
        la::Gemm<true, false>(n_u, n_u, n_x, Bk, n_u, PB, n_u, Rext, n_ext,
                              true);  // R' += B^T P B
        la::Gemm<true, false>(n_u, n_x, n_x, Bk, n_u, PA, n_x, W, n_cols,
                              true);  // S' += B^T P A
        la::Gemm<true, false>(n_u, 1, n_x, Bk, n_u, lin, 1, W + n_x, n_cols,
                              true);  // r' += B^T lin

        for (int idx = tid; idx < n_ext * n_cols; idx += n_threads)
            Ws[idx] = W[idx];
        __syncthreads();

        if (has_eq) {
            ok = la::LuFactor(Rext, n_ext, n_ext, pv) && ok;
            la::LuSolve(Rext, pv, n_ext, n_ext, W, n_cols, n_cols);
        } else {
            ok = la::CholFactor(Rext, n_u, n_u) && ok;
            la::CholSolve(Rext, n_u, n_u, W, n_cols, n_cols);
        }

        for (int idx = tid; idx < n_ext * n_cols; idx += n_threads) {
            const int a = idx / n_cols, c = idx % n_cols;
            const T v = -W[idx];
            W[idx] = v;
            if (c < n_x) {
                if (a < n_u)
                    r.Ku[k * sz_ux + a * n_x + c] = v;
                else
                    r.Knu[k * sz_hx + (a - n_u) * n_x + c] = v;
            } else {
                if (a < n_u)
                    r.ku[k * n_u + a] = v;
                else
                    r.knu[k * n_h + (a - n_u)] = v;
            }
        }
        __syncthreads();

        la::Gemm<true, false>(n_x, n_x, n_ext, Ws, n_cols, W, n_cols, Pk, n_x,
                              true);  // P_k += S_ext^T K_ext
        la::Gemm<true, false>(n_x, 1, n_ext, Ws, n_cols, W + n_x, n_cols, pk, 1,
                              true);  // p_k += S_ext^T k_ext

        // Ensure symmetricity of P_k (lost from rounding errors).
        for (int idx = tid; idx < static_cast<int>(sz_xx); idx += n_threads) {
            const int a = idx / n_x, c = idx % n_x;
            if (a < c)
                Pk[a * n_x + c] = Pk[c * n_x + a] =
                    T(0.5) * (Pk[a * n_x + c] + Pk[c * n_x + a]);
        }
        __syncthreads();
    }
    return ok;
}

// Forward pass from x_0 = 0, then mu_k = P_k x_k + p_k (and nu_k = Knu_k
// x_k + knu_k).
template <class T>
__device__ void RiccatiForwardItem(const RiccatiItem<T>& r) {
    bool has_eq = r.n_h > 0;

    const int tid = threadIdx.x, n_threads = blockDim.x;
    const int horizon = r.horizon, n_x = r.n_x, n_u = r.n_u,
              n_h = has_eq ? r.n_h : 0;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_ux = static_cast<size_t>(n_u) * n_x,
                 sz_hx = static_cast<size_t>(n_h) * n_x;

    for (int idx = tid; idx < n_x; idx += n_threads) r.x[idx] = T(0);
    __syncthreads();
    for (int k = 0; k < horizon; ++k) {
        T* xk = r.x + k * n_x;
        T* xn = r.x + (k + 1) * n_x;
        T* uk = r.u + k * n_u;
        for (int idx = tid; idx < n_u; idx += n_threads)
            uk[idx] = r.ku[k * n_u + idx];
        if (has_eq) {
            for (int idx = tid; idx < n_h; idx += n_threads)
                r.nu[k * n_h + idx] = r.knu[k * n_h + idx];
        }
        for (int idx = tid; idx < n_x; idx += n_threads)
            xn[idx] = r.b[k * n_x + idx];
        __syncthreads();
        la::Gemm<false, false>(n_u, 1, n_x, r.Ku + k * sz_ux, n_x, xk, 1, uk, 1,
                               true);
        if (has_eq)
            la::Gemm<false, false>(n_h, 1, n_x, r.Knu + k * sz_hx, n_x, xk, 1,
                                   r.nu + k * n_h, 1, true);
        la::Gemm<false, false>(n_x, 1, n_x, r.A + k * sz_xx, n_x, xk, 1, xn, 1,
                               true);
        la::Gemm<false, false>(n_x, 1, n_u, r.B + k * sz_xu, n_u, uk, 1, xn, 1,
                               true);
    }

    for (int idx = tid; idx < (horizon + 1) * n_x; idx += n_threads)
        r.mu[idx] = r.p[idx];
    __syncthreads();
    for (int k = 0; k <= horizon; ++k)
        la::Gemm<false, false>(n_x, 1, n_x, r.P + k * sz_xx, n_x, r.x + k * n_x,
                               1, r.mu + k * n_x, 1, true);
}

// Backward pass for the linear terms only (p, ku, knu), reusing P, Ku, Knu
// and the per-stage factors stored in `r` by a
// previous RiccatiBackwardItem with the same Q, R, S (only q, r changed).
// Uses S_ext^T k_ext = K_ext^T r_ext (from S_ext = -R_ext K_ext, R_ext
// symmetric):
//   p_k = q_k + A^T lin + K_ext^T r_ext,  k_ext = -R_ext^{-1} r_ext.
template <class T>
__device__ void RiccatiBackwardLinearItem(const RiccatiItem<T>& r) {
    bool has_eq = r.n_h > 0;

    const int tid = threadIdx.x, n_threads = blockDim.x;
    const int horizon = r.horizon;
    const int n_x = r.n_x;
    const int n_u = r.n_u;
    const int n_h = has_eq ? r.n_h : 0;
    const int n_ext = n_u + n_h;

    const size_t sz_xx = static_cast<size_t>(n_x) * n_x;
    const size_t sz_xu = static_cast<size_t>(n_x) * n_u;
    const size_t sz_ux = static_cast<size_t>(n_u) * n_x;
    const size_t sz_hx = static_cast<size_t>(n_h) * n_x;
    const size_t sz_ee = static_cast<size_t>(n_ext) * n_ext;

    T* lin = r.lin;
    T* rext = r.W;  // r_ext = [r'; d]
    T* kext = r.Ws;
    const T* fac = r.fac;
    const int* piv = r.piv;

    for (int idx = tid; idx < n_x; idx += n_threads)
        r.p[horizon * n_x + idx] = r.q[horizon * n_x + idx];
    __syncthreads();

    for (int k = horizon - 1; k >= 0; --k) {
        const T* Ak = r.A + k * sz_xx;
        const T* Bk = r.B + k * sz_xu;
        const T* Pn = r.P + (k + 1) * sz_xx;
        T* pk = r.p + k * n_x;

        for (int idx = tid; idx < n_x; idx += n_threads)
            lin[idx] = r.p[(k + 1) * n_x + idx];
        for (int idx = tid; idx < n_x; idx += n_threads)
            pk[idx] = r.q[k * n_x + idx];
        for (int idx = tid; idx < n_ext; idx += n_threads)
            rext[idx] =
                idx < n_u ? r.r[k * n_u + idx] : r.d[k * n_h + idx - n_u];
        __syncthreads();
        la::Gemm<false, false>(n_x, 1, n_x, Pn, n_x, r.b + k * n_x, 1, lin, 1,
                               true);  // lin = P b + p
        la::Gemm<true, false>(n_x, 1, n_x, Ak, n_x, lin, 1, pk, 1,
                              true);  // q' = q + A^T lin
        la::Gemm<true, false>(n_u, 1, n_x, Bk, n_u, lin, 1, rext, 1,
                              true);  // r' += B^T lin

        for (int idx = tid; idx < n_ext; idx += n_threads)
            kext[idx] = rext[idx];
        __syncthreads();
        if (has_eq)
            la::LuSolve(fac + k * sz_ee, piv + static_cast<size_t>(k) * n_ext,
                        n_ext, n_ext, kext, 1, 1);
        else
            la::CholSolve(fac + k * sz_ee, n_u, n_u, kext, 1, 1);

        for (int idx = tid; idx < n_ext; idx += n_threads) {
            const T v = -kext[idx];
            if (idx < n_u)
                r.ku[k * n_u + idx] = v;
            else
                r.knu[k * n_h + idx - n_u] = v;
        }
        __syncthreads();

        la::Gemm<true, false>(n_x, 1, n_u, r.Ku + k * sz_ux, n_x, rext, 1, pk,
                              1,
                              true);  // p_k += Ku^T r'
        if (has_eq)
            la::Gemm<true, false>(n_x, 1, n_h, r.Knu + k * sz_hx, n_x,
                                  rext + n_u, 1, pk, 1,
                                  true);  // += Knu^T d
    }
}

}  // namespace cuda
}  // namespace bocqp

#endif  // SRC_CUDA_RICCATI_SINGLE_CUH_
