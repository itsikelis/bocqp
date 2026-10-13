#ifndef SRC_CUDA_RICCATI_SINGLE_CUH_
#define SRC_CUDA_RICCATI_SINGLE_CUH_
// Per-batch-item Riccati recursion (solver_math.tex, Sec. 3) as
// block-cooperative device functions: every thread of the block owning the item
// calls them with identical arguments.
//
// The functions take single-item views, prob.AtBatchIdx(i) and
// sol.AtBatchIdx(prob, i).
//
// has_eq = false : typical recursion, Cholesky on R'.
// has_eq = true  : stage equality constraints C dx + D du + d = 0, LU on R_ext
// = [R' D^T; D -eps I].
#include "diffsqp/linalg_cuda.cuh"
#include "diffsqp/riccati.h"
#include "types/riccati_state.h"

namespace diffsqp {
namespace cuda {

using cuda_la::Gemm;

// Backward pass: Ku, ku, P, p (and Knu, knu); keeps the stage factors in
// `state` when state.fac != nullptr.
template <class T, bool has_eq>
__device__ void RiccatiBackwardSingle(const LqrParameters<T>& params,
                                      const LqrProblemSingle<T>& prob,
                                      const LqrSolutionSingle<T>& sol,
                                      const RiccatiState<T>& state) {
    const int tid = threadIdx.x, n_threads = blockDim.x;
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_h = has_eq ? prob.n_h : 0;
    const int n_ext = n_u + n_h, n_cols = n_x + 1;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_uu = static_cast<size_t>(n_u) * n_u,
                 sz_ux = static_cast<size_t>(n_u) * n_x,
                 sz_hx = static_cast<size_t>(n_h) * n_x,
                 sz_hu = static_cast<size_t>(n_h) * n_u,
                 sz_ee = static_cast<size_t>(n_ext) * n_ext;

    T *PA = state.PA, *PB = state.PB, *lin = state.lin, *W = state.W,
      *Ws = state.Ws;

    for (int idx = tid; idx < static_cast<int>(sz_xx); idx += n_threads)
        sol.P[(horizon - 1) * sz_xx + idx] =
            prob.Q[(horizon - 1) * sz_xx + idx];
    for (int idx = tid; idx < n_x; idx += n_threads)
        sol.p[(horizon - 1) * n_x + idx] = prob.q[(horizon - 1) * n_x + idx];
    __syncthreads();

    for (int k = (horizon - 1) - 1; k >= 0; --k) {
        const T* Ak = prob.A + k * sz_xx;
        const T* Bk = prob.B + k * sz_xu;
        const T* Pn = sol.P + (k + 1) * sz_xx;
        T* Pk = sol.P + k * sz_xx;
        T* pk = sol.p + k * n_x;
        T* Rext = state.fac ? state.fac + k * sz_ee : state.Rext;
        int* pv =
            state.fac ? state.piv + static_cast<size_t>(k) * n_ext : state.piv;

        Gemm<false, false>(n_x, n_x, n_x, Pn, n_x, Ak, n_x, PA, n_x, false);
        Gemm<false, false>(n_x, n_u, n_x, Pn, n_x, Bk, n_u, PB, n_u, false);
        for (int idx = tid; idx < n_x; idx += n_threads)
            lin[idx] = sol.p[(k + 1) * n_x + idx];
        __syncthreads();
        Gemm<false, false>(n_x, 1, n_x, Pn, n_x, prob.b + k * n_x, 1, lin, 1,
                           true);

        for (int idx = tid; idx < static_cast<int>(sz_xx); idx += n_threads)
            Pk[idx] = prob.Q[k * sz_xx + idx];
        for (int idx = tid; idx < n_x; idx += n_threads)
            pk[idx] = prob.q[k * n_x + idx];
        for (int idx = tid; idx < n_ext * n_ext; idx += n_threads) {
            const int a = idx / n_ext, c = idx % n_ext;
            T v;
            if (a < n_u && c < n_u)
                v = prob.R[k * sz_uu + a * n_u + c] +
                    (a == c ? params.gamma : T(0));
            else if (a < n_u)
                v = prob.D[k * sz_hu + (c - n_u) * n_u + a];
            else if (c < n_u)
                v = prob.D[k * sz_hu + (a - n_u) * n_u + c];
            else
                v = (a == c) ? -params.eps : T(0);
            Rext[idx] = v;
        }
        for (int idx = tid; idx < n_ext * n_cols; idx += n_threads) {
            const int a = idx / n_cols, c = idx % n_cols;
            T v;
            if (a < n_u)
                v = (c < n_x) ? prob.S[k * sz_ux + a * n_x + c]
                              : prob.r[k * n_u + a];
            else
                v = (c < n_x) ? prob.C[k * sz_hx + (a - n_u) * n_x + c]
                              : prob.d[k * n_h + (a - n_u)];
            W[idx] = v;
        }
        __syncthreads();

        Gemm<true, false>(n_x, n_x, n_x, Ak, n_x, PA, n_x, Pk, n_x,
                          true);  // Q' = Q + A^T P A
        Gemm<true, false>(n_x, 1, n_x, Ak, n_x, lin, 1, pk, 1,
                          true);  // q' = q + A^T lin
        Gemm<true, false>(n_u, n_u, n_x, Bk, n_u, PB, n_u, Rext, n_ext,
                          true);  // R' += B^T P B
        Gemm<true, false>(n_u, n_x, n_x, Bk, n_u, PA, n_x, W, n_cols,
                          true);  // S' += B^T P A
        Gemm<true, false>(n_u, 1, n_x, Bk, n_u, lin, 1, W + n_x, n_cols,
                          true);  // r' += B^T lin

        for (int idx = tid; idx < n_ext * n_cols; idx += n_threads)
            Ws[idx] = W[idx];
        __syncthreads();

        if constexpr (has_eq) {
            cuda_la::LuFactor(Rext, n_ext, n_ext, pv);
            cuda_la::LuSolveFactored(Rext, pv, n_ext, n_ext, W, n_cols, n_cols);
        } else {
            cuda_la::CholFactor(Rext, n_u, n_u);
            cuda_la::CholSolve(Rext, n_u, n_u, W, n_cols, n_cols);
        }

        for (int idx = tid; idx < n_ext * n_cols; idx += n_threads) {
            const int a = idx / n_cols, c = idx % n_cols;
            const T v = -W[idx];
            W[idx] = v;
            if (c < n_x) {
                if (a < n_u)
                    sol.Ku[k * sz_ux + a * n_x + c] = v;
                else
                    sol.Knu[k * sz_hx + (a - n_u) * n_x + c] = v;
            } else {
                if (a < n_u)
                    sol.ku[k * n_u + a] = v;
                else
                    sol.knu[k * n_h + (a - n_u)] = v;
            }
        }
        __syncthreads();

        Gemm<true, false>(n_x, n_x, n_ext, Ws, n_cols, W, n_cols, Pk, n_x,
                          true);  // P_k += S_ext^T K_ext
        Gemm<true, false>(n_x, 1, n_ext, Ws, n_cols, W + n_x, n_cols, pk, 1,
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
}

// Backward pass for the linear terms only (p, ku, knu), reusing P, Ku, Knu and
// the per-stage factors stored in `state` (state.fac != nullptr) by a previous
// RiccatiBackwardSingle with the same Q, R, S (only q, r changed). Uses S_ext^T
// k_ext = K_ext^T r_ext (from S_ext = -R_ext K_ext, R_ext symmetric):
//   p_k = q_k + A^T lin + K_ext^T r_ext,  k_ext = -R_ext^{-1} r_ext.
template <class T, bool has_eq>
__device__ void RiccatiLinearBackwardSingle(const LqrProblemSingle<T>& prob,
                                            const LqrSolutionSingle<T>& sol,
                                            const RiccatiState<T>& state) {
    const int tid = threadIdx.x, n_threads = blockDim.x;
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_h = has_eq ? prob.n_h : 0;
    const int n_ext = n_u + n_h;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_ux = static_cast<size_t>(n_u) * n_x,
                 sz_hx = static_cast<size_t>(n_h) * n_x,
                 sz_ee = static_cast<size_t>(n_ext) * n_ext;

    T* lin = state.lin;
    T* rext = state.W;  // r_ext = [r'; d]
    T* kext = state.Ws;
    const T* fac = state.fac;
    const int* piv = state.piv;

    for (int idx = tid; idx < n_x; idx += n_threads)
        sol.p[(horizon - 1) * n_x + idx] = prob.q[(horizon - 1) * n_x + idx];
    __syncthreads();

    for (int k = (horizon - 1) - 1; k >= 0; --k) {
        const T* Ak = prob.A + k * sz_xx;
        const T* Bk = prob.B + k * sz_xu;
        const T* Pn = sol.P + (k + 1) * sz_xx;
        T* pk = sol.p + k * n_x;

        for (int idx = tid; idx < n_x; idx += n_threads)
            lin[idx] = sol.p[(k + 1) * n_x + idx];
        for (int idx = tid; idx < n_x; idx += n_threads)
            pk[idx] = prob.q[k * n_x + idx];
        for (int idx = tid; idx < n_ext; idx += n_threads)
            rext[idx] =
                idx < n_u ? prob.r[k * n_u + idx] : prob.d[k * n_h + idx - n_u];
        __syncthreads();
        Gemm<false, false>(n_x, 1, n_x, Pn, n_x, prob.b + k * n_x, 1, lin, 1,
                           true);  // lin = P b + p
        Gemm<true, false>(n_x, 1, n_x, Ak, n_x, lin, 1, pk, 1,
                          true);  // q' = q + A^T lin
        Gemm<true, false>(n_u, 1, n_x, Bk, n_u, lin, 1, rext, 1,
                          true);  // r' += B^T lin

        for (int idx = tid; idx < n_ext; idx += n_threads)
            kext[idx] = rext[idx];
        __syncthreads();
        if constexpr (has_eq)
            cuda_la::LuSolveFactored(fac + k * sz_ee,
                                     piv + static_cast<size_t>(k) * n_ext,
                                     n_ext, n_ext, kext, 1, 1);
        else
            cuda_la::CholSolve(fac + k * sz_ee, n_u, n_u, kext, 1, 1);

        for (int idx = tid; idx < n_ext; idx += n_threads) {
            const T v = -kext[idx];
            if (idx < n_u)
                sol.ku[k * n_u + idx] = v;
            else
                sol.knu[k * n_h + idx - n_u] = v;
        }
        __syncthreads();

        Gemm<true, false>(n_x, 1, n_u, sol.Ku + k * sz_ux, n_x, rext, 1, pk, 1,
                          true);  // p_k += Ku^T r'
        if constexpr (has_eq)
            Gemm<true, false>(n_x, 1, n_h, sol.Knu + k * sz_hx, n_x, rext + n_u,
                              1, pk, 1, true);  // += Knu^T d
    }
}

// Forward pass from dx_0 = 0, then mu_k = P_k dx_k + p_k (and nu_k = Knu_k dx_k
// + knu_k).
template <class T, bool has_eq>
__device__ void RiccatiForwardSingle(const LqrProblemSingle<T>& prob,
                                     const LqrSolutionSingle<T>& sol) {
    const int tid = threadIdx.x, n_threads = blockDim.x;
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_h = has_eq ? prob.n_h : 0;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_ux = static_cast<size_t>(n_u) * n_x,
                 sz_hx = static_cast<size_t>(n_h) * n_x;

    for (int idx = tid; idx < n_x; idx += n_threads) sol.dx[idx] = T(0);
    __syncthreads();
    for (int k = 0; k < (horizon - 1); ++k) {
        T* dxk = sol.dx + k * n_x;
        T* dxn = sol.dx + (k + 1) * n_x;
        T* duk = sol.du + k * n_u;
        for (int idx = tid; idx < n_u; idx += n_threads)
            duk[idx] = sol.ku[k * n_u + idx];
        if constexpr (has_eq) {
            for (int idx = tid; idx < n_h; idx += n_threads)
                sol.nu[k * n_h + idx] = sol.knu[k * n_h + idx];
        }
        for (int idx = tid; idx < n_x; idx += n_threads)
            dxn[idx] = prob.b[k * n_x + idx];
        __syncthreads();
        Gemm<false, false>(n_u, 1, n_x, sol.Ku + k * sz_ux, n_x, dxk, 1, duk, 1,
                           true);
        if constexpr (has_eq)
            Gemm<false, false>(n_h, 1, n_x, sol.Knu + k * sz_hx, n_x, dxk, 1,
                               sol.nu + k * n_h, 1, true);
        Gemm<false, false>(n_x, 1, n_x, prob.A + k * sz_xx, n_x, dxk, 1, dxn, 1,
                           true);
        Gemm<false, false>(n_x, 1, n_u, prob.B + k * sz_xu, n_u, duk, 1, dxn, 1,
                           true);
    }

    for (int idx = tid; idx < horizon * n_x; idx += n_threads)
        sol.mu[idx] = sol.p[idx];
    __syncthreads();
    for (int k = 0; k < horizon; ++k)
        Gemm<false, false>(n_x, 1, n_x, sol.P + k * sz_xx, n_x,
                           sol.dx + k * n_x, 1, sol.mu + k * n_x, 1, true);
}

}  // namespace cuda
}  // namespace diffsqp

#endif  // SRC_CUDA_RICCATI_SINGLE_CUH_
