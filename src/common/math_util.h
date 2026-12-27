#ifndef SRC_COMMON_MATH_UTIL_H_
#define SRC_COMMON_MATH_UTIL_H_
// Scalar helpers shared by the CPU backend and CUDA device code: the CUDA math
// functions in nvcc's device pass, <cmath> otherwise.
#include <cmath>
#include <cstddef>

#include "bocqp/riccati.h"  // BOCQP_HD

namespace bocqp {

// fmax / fmin: a NaN argument is ignored.
template <class T>
BOCQP_HD T Max(T a, T b) {
#ifdef __CUDA_ARCH__
    return fmax(a, b);
#else
    return std::fmax(a, b);
#endif
}

template <class T>
BOCQP_HD T Min(T a, T b) {
#ifdef __CUDA_ARCH__
    return fmin(a, b);
#else
    return std::fmin(a, b);
#endif
}

template <class T>
BOCQP_HD T Sqrt(T v) {
#ifdef __CUDA_ARCH__
    return sqrt(v);
#else
    return std::sqrt(v);
#endif
}

template <class T>
BOCQP_HD T Abs(T v) {
#ifdef __CUDA_ARCH__
    return fabs(v);
#else
    return std::fabs(v);
#endif
}

template <class T>
BOCQP_HD bool IsNegInf(T v) {
    return v == -T(INFINITY);
}

template <class T>
BOCQP_HD bool IsPosInf(T v) {
    return v == T(INFINITY);
}

// NaN -> +inf, so that a NaN residual reads as a diverged one.
template <class T>
BOCQP_HD T NanToInf(T v) {
    return v != v ? T(INFINITY) : v;
}

// Sizes are rounded up so that consecutive buffers (and per-item scratch
// slices) stay 16-byte aligned.
BOCQP_HD inline size_t Align16(size_t bytes) {
    return (bytes + 15) & ~static_cast<size_t>(15);
}

}  // namespace bocqp

#endif  // SRC_COMMON_MATH_UTIL_H_
