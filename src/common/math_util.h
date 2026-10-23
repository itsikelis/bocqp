#ifndef SRC_COMMON_MATH_UTIL_H_
#define SRC_COMMON_MATH_UTIL_H_
// Scalar helpers shared by the CPU backend and CUDA device code: the CUDA math
// functions in nvcc's device pass, <cmath> otherwise.
#include <cmath>
#include <cstddef>

#include "bsqp/riccati.h"  // BSQP_HD

namespace bsqp {

// fmax / fmin: a NaN argument is ignored.
template <class T>
BSQP_HD T Max(T a, T b) {
#ifdef __CUDA_ARCH__
    return fmax(a, b);
#else
    return std::fmax(a, b);
#endif
}

template <class T>
BSQP_HD T Min(T a, T b) {
#ifdef __CUDA_ARCH__
    return fmin(a, b);
#else
    return std::fmin(a, b);
#endif
}

template <class T>
BSQP_HD T Sqrt(T v) {
#ifdef __CUDA_ARCH__
    return sqrt(v);
#else
    return std::sqrt(v);
#endif
}

template <class T>
BSQP_HD bool IsNegInf(T v) {
    return v == -T(INFINITY);
}

template <class T>
BSQP_HD bool IsPosInf(T v) {
    return v == T(INFINITY);
}

// NaN -> +inf, so that a NaN residual reads as a diverged one.
template <class T>
BSQP_HD T NanToInf(T v) {
    return v != v ? T(INFINITY) : v;
}

// Sizes are rounded up so that consecutive buffers (and per-item scratch
// slices) stay 16-byte aligned.
BSQP_HD inline size_t Align16(size_t bytes) {
    return (bytes + 15) & ~static_cast<size_t>(15);
}

}  // namespace bsqp

#endif  // SRC_COMMON_MATH_UTIL_H_
