#ifndef SRC_TYPES_RICCATI_STATE_H_
#define SRC_TYPES_RICCATI_STATE_H_
// Working buffers of the per-item Riccati recursion, shared by the CPU (one per
// thread) and CUDA (one per block) backends.
#include <cstddef>

#include "diffsqp/riccati.h"

namespace diffsqp {

// Views into one slice of Bytes() bytes, plus the optional per-stage factors.
// The slice holds, in T's,
//   PA[n_x*n_x] PB[n_x*n_u] lin[n_x] Rext[n_ext*n_ext] W[n_ext*(n_x+1)]
//   Ws[n_ext*(n_x+1)]
// (enough for RiccatiBackwardSingle and RiccatiLinearBackwardSingle), followed
// by n_ext pivots when no `stage_piv` is given.
//
// With stage_fac != nullptr the factor of R' / R_ext of stage k is kept at
// fac + k*n_ext*n_ext (pivots at piv + k*n_ext), so that
// RiccatiLinearBackwardSingle can reuse it; otherwise it is built in Rext.
template <class T>
struct RiccatiState {
    T *PA, *PB, *lin, *Rext;
    T* W;   // [S_ext | r_ext] -> overwritten by [K_ext | k_ext]
    T* Ws;  // copy of [S_ext | r_ext]
    T* fac;
    int* piv;

    // Size of one slice. `own_piv`: reserve the n_ext pivots of the LU
    // (has_eq) in the slice, for when no `stage_piv` is passed.
    DIFFSQP_HD static size_t Bytes(int n_x, int n_u, int n_ext, bool own_piv) {
        return NumT(n_x, n_u, n_ext) * sizeof(T) +
               (own_piv ? static_cast<size_t>(n_ext) * sizeof(int) : 0);
    }

    DIFFSQP_HD RiccatiState(void* slice, int n_x, int n_u, int n_ext,
                            T* stage_fac = nullptr, int* stage_piv = nullptr)
        : fac(stage_fac), piv(stage_piv) {
        PA = static_cast<T*>(slice);
        PB = PA + static_cast<size_t>(n_x) * n_x;
        lin = PB + static_cast<size_t>(n_x) * n_u;
        Rext = lin + n_x;
        W = Rext + static_cast<size_t>(n_ext) * n_ext;
        Ws = W + static_cast<size_t>(n_ext) * (n_x + 1);
        if (!piv) piv = reinterpret_cast<int*>(PA + NumT(n_x, n_u, n_ext));
    }

    // Number of T's of the slice; must match the offsets above.
    DIFFSQP_HD static size_t NumT(int n_x, int n_u, int n_ext) {
        return static_cast<size_t>(n_x) * n_x + static_cast<size_t>(n_x) * n_u +
               n_x + static_cast<size_t>(n_ext) * n_ext +
               2 * static_cast<size_t>(n_ext) * (n_x + 1);
    }
};

}  // namespace diffsqp

#endif  // SRC_TYPES_RICCATI_STATE_H_
