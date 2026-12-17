#ifndef SRC_COMMON_STATIONARITY_H_
#define SRC_COMMON_STATIONARITY_H_

namespace bocqp {

// Stationarity of the original QP at a primal-dual iterate.
template <class T>
struct Stationarity {
    T res;   // || H x + q + A^T y ||_inf
    T norm;  // max(||H x||, ||q||, ||A^T y||)_inf (OSQP-style normalizer)
};

}  // namespace bocqp

#endif  // SRC_COMMON_STATIONARITY_H_
