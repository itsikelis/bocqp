#ifndef BOCQP_SCALING_H_
#define BOCQP_SCALING_H_

#include <cstddef>

#include "bocqp/riccati.h"

namespace bocqp {

// Diagonal scaling of the QP of AdmmProblem and IpmProblem, computed by Ruiz
// equilibration (docs/ruiz_math.tex). The solver runs on the scaled problem and
// restores the data and the solution before it returns. All scales are powers
// of two, so the data come back bit for bit. They are 1 without equilibration
// (ruiz_iters = 0).
//
// The variables are x = scaling.x * x_scaled and u = scaling.u * u_scaled; the
// constraint rows are multiplied by h, h_K, c, and the cost by `cost`. The
// dynamics row of x_{k+1} is multiplied by 1 / x_{k+1}, which keeps the
// identity that the Riccati recursion needs.
template <class T>
struct QpScaling {
    T* x;     // [n_batch, horizon+1, n_x] 1 at k = 0, as x_0 = 0
    T* u;     // [n_batch, horizon, n_u]
    T* h;     // [n_batch, horizon, n_h] stage equalities
    T* h_K;   // [n_batch, n_h_K] terminal equalities
    T* c;     // [n_batch, horizon+1, n_c] inequalities
    T* cost;  // [n_batch] always 1 in the ADMM

    // View of batch item i.
    BOCQP_HD QpScaling Item(size_t i, size_t H, size_t n_x, size_t n_u,
                            size_t n_c, size_t n_h, size_t n_h_K) const {
        QpScaling s{};
        s.x = x + i * (H + 1) * n_x;
        s.u = u + i * H * n_u;
        s.h = OffsetPtr(h, i * H * n_h);
        s.h_K = OffsetPtr(h_K, i * n_h_K);
        s.c = OffsetPtr(c, i * (H + 1) * n_c);
        s.cost = cost + i;
        return s;
    }
};

// Calls f(field, n) for every array of a batched QpScaling, n being its number
// of elements.
template <class T, class F>
void ForEachScalingArray(QpScaling<T>& s, size_t N, size_t H, size_t nx,
                         size_t nu, size_t nc, size_t nh, size_t nh_K, F&& f) {
    f(s.x, N * (H + 1) * nx);
    f(s.u, N * H * nu);
    f(s.h, N * H * nh);
    f(s.h_K, N * nh_K);
    f(s.c, N * (H + 1) * nc);
    f(s.cost, N);
}

}  // namespace bocqp

#endif  // BOCQP_SCALING_H_
