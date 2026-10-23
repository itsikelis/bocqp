#ifndef SRC_COMMON_ADMM_ITEM_H_
#define SRC_COMMON_ADMM_ITEM_H_
// Per-item ADMM pieces shared by the CPU and CUDA backends.
#include "bsqp/admm.h"
#include "common/math_util.h"

namespace bsqp {

// Step 6 (all inf-norms, NaN -> inf):
//   r_prim = |M dx + N du - z|,  norm_p = max(|M dx + N du|, |z|),
//   r_dual = |H x + q + A^T y| (QpStationarity),
//   norm_d = max(|H x|, |q|, |A^T y|).
template <class T>
struct Residuals {
    T r_prim, r_dual, norm_p, norm_d;
};

// Step 7: new rho_bar (scalar math; block-uniform on CUDA).
template <class T>
BSQP_HD T AdmmUpdateRho(T rho_bar, const Residuals<T>& r,
                        const AdmmParameters<T>& params) {
    const T tiny = T(1e-30);
    T v = rho_bar;
    if (params.rho_strategy == RhoStrategy::kResidualBalancing) {
        if (r.r_prim > params.rb_mu * r.r_dual)
            v = rho_bar * params.rb_tau;
        else if (r.r_dual > params.rb_mu * r.r_prim)
            v = rho_bar / params.rb_tau;
    } else if (params.rho_strategy == RhoStrategy::kOsqp) {
        const T p = r.r_prim / Max(r.norm_p, tiny);
        const T d = r.r_dual / Max(r.norm_d, tiny);
        const T f = Sqrt(p / Max(d, tiny));
        if (f > params.osqp_thr || f * params.osqp_thr < T(1)) v = rho_bar * f;
    }
    return Min(Max(v, params.rho_min), params.rho_max);
}

}  // namespace bsqp

#endif  // SRC_COMMON_ADMM_ITEM_H_
