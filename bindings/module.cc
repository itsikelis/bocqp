// The bocqp._bocqp extension module. Thin wrappers over the C++ API; the
// PyTorch-facing API is python/bocqp.
#include <nanobind/nanobind.h>

namespace bocqp {
namespace bindings {

void BindRiccati(nanobind::module_& m);
void BindAdmm(nanobind::module_& m);
void BindIpm(nanobind::module_& m);

}  // namespace bindings
}  // namespace bocqp

NB_MODULE(_bocqp, m) {
    m.doc() =
        "Batched Riccati / ADMM / IPM kernels (CPU: Eigen+OpenMP, GPU: CUDA); "
        "tensors passed via DLPack.";
    bocqp::bindings::BindRiccati(m);
    bocqp::bindings::BindAdmm(m);
    bocqp::bindings::BindIpm(m);
    m.attr("has_cuda") =
#ifdef BOCQP_HAVE_CUDA
        true;
#else
        false;
#endif
}
