#ifndef SRC_COMMON_SCALING_UTIL_H_
#define SRC_COMMON_SCALING_UTIL_H_
// Steps of the Ruiz equilibration, shared by the CPU backend and CUDA device
// code. Equation and algorithm numbers refer to docs/ruiz_math.tex. `Problem`
// is AdmmProblem or IpmProblem, which use the same names for the fields read
// here.
// Every function handles the entries begin, begin + stride, ... of each array:
// (0, 1) for all of them, (threadIdx.x, blockDim.x) for the share of one thread
// of a block. An entry only depends on arrays that the function does not write,
// so the threads need a barrier between two functions, but not within one.
#include <cmath>
#include <cstddef>

#include "bocqp/admm.h"
#include "bocqp/ipm.h"
#include "bocqp/scaling.h"
#include "common/ipm_util.h"
#include "common/math_util.h"

namespace bocqp {

// Norms (6) of the KKT rows, in buffers of the caller.
template <class T>
struct KktRowNorms {
    T* x;    // [horizon+1, n_x] stationarity in x; k = 0 is not used
    T* u;    // [horizon, n_u] stationarity in u
    T* b;    // [horizon, n_x] dynamics
    T* d;    // [horizon, n_h] stage equalities
    T* d_K;  // [n_h_K] terminal equalities
    T* g;    // [horizon+1, n_c] inequalities
};

// Largest |a[j inc] w[j]|, j < n, and acc. NaN entries are ignored: the solvers
// find them in the residuals. The comparison does that like Max, without its
// call to fmax on the CPU.
template <class T>
BOCQP_HD T WeightedMax(T acc, int n, const T* a, int inc, const T* w) {
    for (int j = 0; j < n; ++j) {
        const T v = Abs(a[static_cast<size_t>(j) * inc]) * w[j];
        acc = v > acc ? v : acc;
    }
    return acc;
}

// The same with |a[j inc] / w[j]|.
template <class T>
BOCQP_HD T WeightedMaxInv(T acc, int n, const T* a, int inc, const T* w) {
    for (int j = 0; j < n; ++j) {
        const T v = Abs(a[static_cast<size_t>(j) * inc]) / w[j];
        acc = v > acc ? v : acc;
    }
    return acc;
}

// Inf-norm of the column of x_k[i], k >= 1, in the scaled cost matrix, without
// the cost scale.
template <class T, template <class, bool> class Problem>
BOCQP_HD T CostNormX(const Problem<T, false>& prob, int k, int i) {
    const int n_x = prob.n_x, n_u = prob.n_u;
    const QpScaling<T>& s = prob.scaling;
    const T* x = s.x + k * n_x;
    const T* Qk = prob.Q + static_cast<size_t>(k) * n_x * n_x;
    T v = WeightedMax(T(0), n_x, Qk + i * n_x, 1, x);
    if (k < static_cast<int>(prob.horizon)) {
        const T* Sk = prob.S + static_cast<size_t>(k) * n_u * n_x;
        v = WeightedMax(v, n_u, Sk + i, n_x, s.u + k * n_u);
    }
    return v * x[i];
}

// The same for u_k[i].
template <class T, template <class, bool> class Problem>
BOCQP_HD T CostNormU(const Problem<T, false>& prob, int k, int i) {
    const int n_x = prob.n_x, n_u = prob.n_u;
    const QpScaling<T>& s = prob.scaling;
    const T* u = s.u + k * n_u;
    const T* Rk = prob.R + static_cast<size_t>(k) * n_u * n_u;
    T v = WeightedMax(T(0), n_u, Rk + i * n_u, 1, u);
    if (k > 0) {
        const T* Sk = prob.S + static_cast<size_t>(k) * n_u * n_x;
        v = WeightedMax(v, n_x, Sk + i * n_x, 1, s.x + k * n_x);
    }
    return v * u[i];
}

// Norms (6) with the current scales.
template <class T, template <class, bool> class Problem>
BOCQP_HD void ComputeRowNorms(const Problem<T, false>& prob,
                              const KktRowNorms<T>& norms, int begin,
                              int stride) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c, n_h = prob.n_h, n_h_K = prob.n_h_K;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u,
                 sz_hx = static_cast<size_t>(n_h) * n_x,
                 sz_hu = static_cast<size_t>(n_h) * n_u;
    const QpScaling<T>& s = prob.scaling;
    const T cost = *s.cost;

    for (int idx = begin; idx < (horizon + 1) * n_x; idx += stride) {
        const int k = idx / n_x, i = idx % n_x;
        if (k == 0) {
            norms.x[idx] = T(1);
            continue;
        }
        T v =
            WeightedMax(T(0), n_c, prob.M + k * sz_cx + i, n_x, s.c + k * n_c);
        if (k < horizon) {
            v = WeightedMaxInv(v, n_x, prob.A + k * sz_xx + i, n_x,
                               s.x + (k + 1) * n_x);
            v = WeightedMax(v, n_h, prob.C + k * sz_hx + i, n_x, s.h + k * n_h);
        } else {
            v = WeightedMax(v, n_h_K, prob.C_K + i, n_x, s.h_K);
        }
        // The identity of the dynamics stays 1.
        norms.x[idx] =
            Max(T(1), Max(cost * CostNormX(prob, k, i), v * s.x[idx]));
    }
    for (int idx = begin; idx < horizon * n_u; idx += stride) {
        const int k = idx / n_u, i = idx % n_u;
        T v =
            WeightedMax(T(0), n_c, prob.N + k * sz_cu + i, n_u, s.c + k * n_c);
        v = WeightedMaxInv(v, n_x, prob.B + k * sz_xu + i, n_u,
                           s.x + (k + 1) * n_x);
        v = WeightedMax(v, n_h, prob.D + k * sz_hu + i, n_u, s.h + k * n_h);
        norms.u[idx] = Max(cost * CostNormU(prob, k, i), v * s.u[idx]);
    }

    // Largest entry of the scaled constraint row `row` of stage k, without the
    // scale of the row. x_0 = 0 does not count.
    auto row_max = [&](const T* on_x, const T* on_u, int row, int k) {
        T v = T(0);
        if (k > 0)
            v = WeightedMax(v, n_x, on_x + static_cast<size_t>(row) * n_x, 1,
                            s.x + k * n_x);
        if (k < horizon)
            v = WeightedMax(v, n_u, on_u + static_cast<size_t>(row) * n_u, 1,
                            s.u + k * n_u);
        return v;
    };
    for (int row = begin; row < horizon * n_x; row += stride)
        norms.b[row] =
            Max(T(1), row_max(prob.A, prob.B, row, row / n_x) / s.x[row + n_x]);
    for (int row = begin; row < horizon * n_h; row += stride)
        norms.d[row] = row_max(prob.C, prob.D, row, row / n_h) * s.h[row];
    for (int row = begin; row < n_h_K; row += stride)
        norms.d_K[row] =
            row_max(prob.C_K, static_cast<const T*>(nullptr), row, horizon) *
            s.h_K[row];
    for (int row = begin; row < (horizon + 1) * n_c; row += stride)
        norms.g[row] = row_max(prob.M, prob.N, row, row / n_c) * s.c[row];
}

// Whether a row is scaled by its norm. Zero rows are not, and neither are rows
// with infinite entries, whose scale would be 0 and wipe out the data.
template <class T>
BOCQP_HD bool IsScalable(T norm) {
    return norm > T(1e-12) && norm < T(INFINITY);
}

// All scales = 1.
template <class T, template <class, bool> class Problem>
BOCQP_HD void InitScales(const Problem<T, false>& prob, int begin, int stride) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c, n_h = prob.n_h, n_h_K = prob.n_h_K;
    const QpScaling<T>& s = prob.scaling;
    auto fill = [&](T* v, int len) {
        for (int idx = begin; idx < len; idx += stride) v[idx] = T(1);
    };
    fill(s.x, (horizon + 1) * n_x);
    fill(s.u, horizon * n_u);
    fill(s.h, horizon * n_h);
    fill(s.h_K, n_h_K);
    fill(s.c, (horizon + 1) * n_c);
    fill(s.cost, 1);
}

// Updates (5) and, for the states, (9), without the cost scale.
template <class T, template <class, bool> class Problem>
BOCQP_HD void UpdateScales(const Problem<T, false>& prob,
                           const KktRowNorms<T>& norms, int begin, int stride) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c, n_h = prob.n_h, n_h_K = prob.n_h_K;
    const QpScaling<T>& s = prob.scaling;
    auto update = [&](T* v, const T* norm, int len) {
        for (int idx = begin; idx < len; idx += stride)
            if (IsScalable(norm[idx])) v[idx] /= Sqrt(norm[idx]);
    };
    update(s.u, norms.u, horizon * n_u);
    update(s.h, norms.d, horizon * n_h);
    update(s.h_K, norms.d_K, n_h_K);
    update(s.c, norms.g, (horizon + 1) * n_c);
    for (int idx = begin; idx < horizon * n_x; idx += stride) {
        const T row = norms.b[idx], col = norms.x[idx + n_x];
        if (IsScalable(row) && IsScalable(col))
            s.x[idx + n_x] *= Sqrt(Sqrt(row / col));
    }
}

// Sum of the column norms of the scaled cost matrix and largest entry of the
// scaled linear cost, without the cost scale.
template <class T>
struct CostNorms {
    T sum, linear;
};

template <class T, template <class, bool> class Problem>
BOCQP_HD CostNorms<T> ComputeCostNorms(const Problem<T, false>& prob, int begin,
                                       int stride) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u;
    const QpScaling<T>& s = prob.scaling;
    CostNorms<T> norms{T(0), T(0)};
    auto max_linear = [&norms](T v) {
        norms.linear = v > norms.linear ? v : norms.linear;
    };
    for (int idx = n_x + begin; idx < (horizon + 1) * n_x; idx += stride) {
        norms.sum += CostNormX(prob, idx / n_x, idx % n_x);
        max_linear(Abs(prob.q[idx]) * s.x[idx]);
    }
    for (int idx = begin; idx < horizon * n_u; idx += stride) {
        norms.sum += CostNormU(prob, idx / n_u, idx % n_u);
        max_linear(Abs(prob.r[idx]) * s.u[idx]);
    }
    return norms;
}

// Cost scale (10) from the norms over all entries.
template <class T, template <class, bool> class Problem>
BOCQP_HD T CostScale(const Problem<T, false>& prob, const CostNorms<T>& norms) {
    const T n_columns = Max(T(1), T(prob.horizon) * T(prob.n_x + prob.n_u));
    const T norm = Max(norms.sum / n_columns, norms.linear);
    return IsScalable(norm) ? T(1) / norm : T(1);
}

// Limits of the exponents of the scales. A product of the scales of a row, a
// column and the cost is then at most 2^70, far from overflow in float.
constexpr int kMaxScaleExponent = 20;
constexpr int kMaxCostExponent = 30;

// Nearest power of two in the logarithm, with an exponent of at most
// max_exponent in size.
template <class T>
BOCQP_HD T RoundToPowerOfTwo(T v, int max_exponent) {
#ifndef __CUDA_ARCH__
    using std::frexp;
    using std::ldexp;
#endif
    const T limit = ldexp(T(1), max_exponent);
    int e = 0;
    const T mantissa = frexp(Min(Max(v, T(1) / limit), limit), &e);
    // v = mantissa 2^e with mantissa in [1/2, 1)
    return ldexp(T(1), mantissa < T(0.70710678118654752) ? e - 1 : e);
}

template <class T, template <class, bool> class Problem>
BOCQP_HD void RoundScales(const Problem<T, false>& prob, int begin,
                          int stride) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c, n_h = prob.n_h, n_h_K = prob.n_h_K;
    const QpScaling<T>& s = prob.scaling;
    auto round = [&](T* v, int len, int max_exponent) {
        for (int idx = begin; idx < len; idx += stride)
            v[idx] = RoundToPowerOfTwo(v[idx], max_exponent);
    };
    round(s.x, (horizon + 1) * n_x, kMaxScaleExponent);
    round(s.u, horizon * n_u, kMaxScaleExponent);
    round(s.h, horizon * n_h, kMaxScaleExponent);
    round(s.h_K, n_h_K, kMaxScaleExponent);
    round(s.c, (horizon + 1) * n_c, kMaxScaleExponent);
    round(s.cost, 1, kMaxCostExponent);
}

// Direction of the functions below: from the original to the scaled problem or
// back. Both are exact, as the scales are powers of two.
enum class ScalingDirection { kScale, kUnscale };

// v[idx] *= f * w[idx] (kScale) or /= (kUnscale).
template <class T>
BOCQP_HD void ScaleVector(T* v, int len, T f, const T* w, ScalingDirection dir,
                          int begin, int stride) {
    for (int idx = begin; idx < len; idx += stride) {
        const T a = f * w[idx];
        v[idx] = dir == ScalingDirection::kScale ? v[idx] * a : v[idx] / a;
    }
}

// v[idx] *= f / w[idx] (kScale) or /= (kUnscale).
template <class T>
BOCQP_HD void ScaleVectorInv(T* v, int len, T f, const T* w,
                             ScalingDirection dir, int begin, int stride) {
    for (int idx = begin; idx < len; idx += stride) {
        const T a = f / w[idx];
        v[idx] = dir == ScalingDirection::kScale ? v[idx] * a : v[idx] / a;
    }
}

// The same for the matrices a [n_k, rows, cols], with left [n_k, rows] and
// right [n_k, cols]: a_k <- f diag(left_k)^(+-1) a_k diag(right_k). left_inv
// selects the inverse.
template <class T>
BOCQP_HD void ScaleMatrices(T* a, int n_k, int rows, int cols, T f,
                            const T* left, bool left_inv, const T* right,
                            ScalingDirection dir, int begin, int stride) {
#ifndef __CUDA_ARCH__
    // All entries: row by row, without the divisions of the general loop.
    if (begin == 0 && stride == 1) {
        for (int row = 0; row < n_k * rows; ++row) {
            const T fl = f * (left_inv ? T(1) / left[row] : left[row]);
            const T* w = right + static_cast<size_t>(row / rows) * cols;
            T* v = a + static_cast<size_t>(row) * cols;
            if (dir == ScalingDirection::kScale) {
                for (int j = 0; j < cols; ++j) v[j] *= fl * w[j];
            } else {
                for (int j = 0; j < cols; ++j) v[j] /= fl * w[j];
            }
        }
        return;
    }
#endif
    const size_t len = static_cast<size_t>(n_k) * rows * cols;
    for (size_t idx = begin; idx < len; idx += stride) {
        const int row = idx / cols, j = idx % cols, k = row / rows;
        const T l = left_inv ? T(1) / left[row] : left[row];
        const T w = f * l * right[k * cols + j];
        a[idx] = dir == ScalingDirection::kScale ? a[idx] * w : a[idx] / w;
    }
}

// Data (2), (4) and the part (11) of the solution that both solvers have:
// x, u, mu, nu, nu_K, ksi.
template <class T, template <class, bool> class Problem>
BOCQP_HD void ScaleProblem(const Problem<T, false>& prob, ScalingDirection dir,
                           int begin, int stride) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c, n_h = prob.n_h, n_h_K = prob.n_h_K;
    const QpScaling<T>& s = prob.scaling;
    const T one = T(1), cost = *s.cost;
    const T* x_next = s.x + n_x;
    const T* x_end = s.x + horizon * n_x;
    const int len_x = (horizon + 1) * n_x, len_u = horizon * n_u,
              len_h = horizon * n_h, len_c = (horizon + 1) * n_c;
    auto matrices = [&](T* a, int n_k, int rows, int cols, T f, const T* left,
                        bool left_inv, const T* right) {
        ScaleMatrices(a, n_k, rows, cols, f, left, left_inv, right, dir, begin,
                      stride);
    };
    auto vector = [&](T* v, int len, T f, const T* w) {
        ScaleVector(v, len, f, w, dir, begin, stride);
    };
    auto vector_inv = [&](T* v, int len, T f, const T* w) {
        ScaleVectorInv(v, len, f, w, dir, begin, stride);
    };
    // Cost
    matrices(prob.Q, horizon + 1, n_x, n_x, cost, s.x, false, s.x);
    matrices(prob.R, horizon, n_u, n_u, cost, s.u, false, s.u);
    matrices(prob.S, horizon, n_u, n_x, cost, s.u, false, s.x);
    vector(prob.q, len_x, cost, s.x);
    vector(prob.r, len_u, cost, s.u);
    // Dynamics
    matrices(prob.A, horizon, n_x, n_x, one, x_next, true, s.x);
    matrices(prob.B, horizon, n_x, n_u, one, x_next, true, s.u);
    vector_inv(prob.b, horizon * n_x, one, x_next);
    // Equalities
    matrices(prob.C, horizon, n_h, n_x, one, s.h, false, s.x);
    matrices(prob.D, horizon, n_h, n_u, one, s.h, false, s.u);
    vector(prob.d, len_h, one, s.h);
    matrices(prob.C_K, 1, n_h_K, n_x, one, s.h_K, false, x_end);
    vector(prob.d_K, n_h_K, one, s.h_K);
    // Inequalities
    matrices(prob.M, horizon + 1, n_c, n_x, one, s.c, false, s.x);
    matrices(prob.N, horizon, n_c, n_u, one, s.c, false, s.u);
    vector(prob.n, len_c, one, s.c);
    vector(prob.lb, len_c, one, s.c);
    vector(prob.ub, len_c, one, s.c);
    // Solution
    vector_inv(prob.x, len_x, one, s.x);
    vector_inv(prob.u, len_u, one, s.u);
    vector(prob.mu, len_x, cost, s.x);
    vector_inv(prob.nu, len_h, cost, s.h);
    vector_inv(prob.nu_K, n_h_K, cost, s.h_K);
    vector_inv(prob.ksi, len_c, cost, s.c);
}

// ScaleProblem and the variables that only the ADMM has: z, and the penalties
// (13) of the rows, which are an output.
template <class T>
BOCQP_HD void ScaleAdmmProblem(const AdmmProblem<T, false>& prob,
                               ScalingDirection dir, int begin, int stride) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    const T* c = prob.scaling.c;
    ScaleProblem(prob, dir, begin, stride);
    ScaleVector(prob.z, n_rows, T(1), c, dir, begin, stride);
    if (dir == ScalingDirection::kScale) return;
    for (int idx = begin; idx < n_rows; idx += stride)
        prob.rho[idx] *= c[idx] * c[idx];
}

// ScaleProblem and the variables that only the IPM has. Reads prob.sides.
template <class T>
BOCQP_HD void ScaleIpmProblem(const IpmProblem<T, false>& prob,
                              ScalingDirection dir, int begin, int stride) {
    const int n_rows = (prob.horizon + 1) * prob.n_c;
    const T* c = prob.scaling.c;
    const T cost = *prob.scaling.cost;
    ScaleProblem(prob, dir, begin, stride);
    ScaleVector(prob.s_l, n_rows, T(1), c, dir, begin, stride);
    ScaleVector(prob.s_u, n_rows, T(1), c, dir, begin, stride);
    ScaleVectorInv(prob.ksi_l, n_rows, cost, c, dir, begin, stride);
    ScaleVectorInv(prob.ksi_u, n_rows, cost, c, dir, begin, stride);
    if (dir == ScalingDirection::kScale) return;
    // Bounds that are not in use have s = 1 in both problems.
    for (int idx = begin; idx < n_rows; idx += stride) {
        if (!(prob.sides[idx] & kLowerSide)) prob.s_l[idx] = T(1);
        if (!(prob.sides[idx] & kUpperSide)) prob.s_u[idx] = T(1);
    }
}

}  // namespace bocqp

#endif  // SRC_COMMON_SCALING_UTIL_H_
