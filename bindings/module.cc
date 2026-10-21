// The bsqp._bsqp extension module. Thin wrappers over the C++ API; the
// PyTorch-facing API is python/bsqp.
#include <nanobind/nanobind.h>

namespace bsqp {
namespace bindings {

void BindRiccati(nanobind::module_& m);
void BindAdmm(nanobind::module_& m);

}  // namespace bindings
}  // namespace bsqp

NB_MODULE(_bsqp, m) {
    m.doc() =
        "Batched Riccati / ADMM kernels (CPU: Eigen+OpenMP, GPU: CUDA); "
        "tensors passed via DLPack.";
    bsqp::bindings::BindRiccati(m);
    bsqp::bindings::BindAdmm(m);
    m.attr("has_cuda") =
#ifdef BSQP_HAVE_CUDA
        true;
#else
        false;
#endif
}
