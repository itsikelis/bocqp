// make_riccati(n_batch, horizon, n_x, n_u, n_h, float32, cuda, device):
// a Riccati handle from MakeRiccatiCpu / MakeRiccatiCuda.
// riccati_backward_batch, riccati_forward_batch(r, stream): the recursion on
// the handle's arrays, which nothing reallocates.
// Python.h has to precede the standard headers.
// clang-format off
#include <nanobind/nanobind.h>
// clang-format on

#include <cstddef>
#include <cstdint>

#include "bindings/common.h"
#include "bocqp/riccati.h"

namespace bocqp {
namespace bindings {
namespace {

using RiccatiHandle = Handle<RiccatiBatch>;

// Every array of a RiccatiBatch with its name and shape.
template <class T, class F>
void RiccatiFields(RiccatiBatch<T>& r, F&& f) {
    const size_t N = r.n_batch, H = r.horizon, nx = r.n_x, nu = r.n_u,
                 nh = r.n_h, ne = r.n_u + r.n_h;
    // Problem
    f("A", r.A, {N, H, nx, nx});
    f("B", r.B, {N, H, nx, nu});
    f("b", r.b, {N, H, nx});
    f("Q", r.Q, {N, H + 1, nx, nx});
    f("q", r.q, {N, H + 1, nx});
    f("R", r.R, {N, H, nu, nu});
    f("r", r.r, {N, H, nu});
    f("S", r.S, {N, H, nu, nx});
    f("C", r.C, {N, H, nh, nx});
    f("D", r.D, {N, H, nh, nu});
    f("d", r.d, {N, H, nh});
    // Solution
    f("x", r.x, {N, H + 1, nx});
    f("u", r.u, {N, H, nu});
    f("Ku", r.Ku, {N, H, nu, nx});
    f("ku", r.ku, {N, H, nu});
    f("P", r.P, {N, H + 1, nx, nx});
    f("p", r.p, {N, H + 1, nx});
    f("mu", r.mu, {N, H + 1, nx});
    f("Knu", r.Knu, {N, H, nh, nx});
    f("knu", r.knu, {N, H, nh});
    f("nu", r.nu, {N, H, nh});
    // State
    f("PA", r.PA, {N, nx, nx});
    f("PB", r.PB, {N, nx, nu});
    f("lin", r.lin, {N, nx});
    f("W", r.W, {N, ne, nx + 1});
    f("Ws", r.Ws, {N, ne, nx + 1});
    f("fac", r.fac, {N, H, ne, ne});
    f("piv", r.piv, {N, H, ne});
}

template <class T>
nb::object Make(size_t n_batch, size_t horizon, size_t n_x, size_t n_u,
                size_t n_h, bool cuda, int device) {
    auto fields = [](RiccatiBatch<T>& r, auto&& f) { RiccatiFields(r, f); };
    if (cuda) {
#ifdef BOCQP_HAVE_CUDA
        return MakeHandle<RiccatiBatch, T>(
            [&] { return MakeRiccatiCuda<T>(n_batch, horizon, n_x, n_u, n_h); },
            &FreeRiccatiCuda<T>, true, device, fields);
#else
        ThrowNoCuda();
#endif
    }
    return MakeHandle<RiccatiBatch, T>(
        [&] { return MakeRiccatiCpu<T>(n_batch, horizon, n_x, n_u, n_h); },
        &FreeRiccatiCpu<T>, false, 0, fields);
}

nb::object MakeRiccatiPy(size_t n_batch, size_t horizon, size_t n_x, size_t n_u,
                         size_t n_h, bool float32, bool cuda, int device) {
    return float32
               ? Make<float>(n_batch, horizon, n_x, n_u, n_h, cuda, device)
               : Make<double>(n_batch, horizon, n_x, n_u, n_h, cuda, device);
}

void BackwardPy(const RiccatiHandle& h, uintptr_t stream) {
    Solve(
        h, stream, [](auto& r) { RiccatiBackwardBatch(r); },
        [](auto& r, auto s) {
#ifdef BOCQP_HAVE_CUDA
            RiccatiBackwardBatch(r, s);
#else
            (void)r, (void)s;
#endif
        });
}

void ForwardPy(const RiccatiHandle& h, uintptr_t stream) {
    Solve(
        h, stream, [](auto& r) { RiccatiForwardBatch(r); },
        [](auto& r, auto s) {
#ifdef BOCQP_HAVE_CUDA
            RiccatiForwardBatch(r, s);
#else
            (void)r, (void)s;
#endif
        });
}

}  // namespace

void BindRiccati(nb::module_& m) {
    nb::class_<RiccatiHandle> cls(
        m, "Riccati",
        "Batched LQR (bocqp::RiccatiBatch), built by MakeRiccati. Every array "
        "is a torch tensor attribute viewing the C++ memory; fill it in place. "
        "Equality fields are None when n_h == 0.");
    DefCommon(cls);
    DefArrays(cls, [](auto& s, auto&& f) { RiccatiFields(s, f); });
    cls.def_prop_rw(
           "gamma",
           [](const RiccatiHandle& h) {
               return h.Visit(
                   [](auto& r) { return static_cast<double>(r.gamma); });
           },
           [](RiccatiHandle& h, double v) {
               h.Visit([v](auto& r) { r.gamma = decltype(r.gamma)(v); });
           },
           "Tikhonov regularization on R'.")
        .def_prop_rw(
            "eps",
            [](const RiccatiHandle& h) {
                return h.Visit(
                    [](auto& r) { return static_cast<double>(r.eps); });
            },
            [](RiccatiHandle& h, double v) {
                h.Visit([v](auto& r) { r.eps = decltype(r.eps)(v); });
            },
            "Dual regularization of the extended KKT system (n_h > 0).");

    m.def("make_riccati", &MakeRiccatiPy, nb::arg("n_batch"),
          nb::arg("horizon"), nb::arg("n_x"), nb::arg("n_u"), nb::arg("n_h"),
          nb::arg("float32"), nb::arg("cuda"), nb::arg("device"),
          "MakeRiccatiCpu / MakeRiccatiCuda.");
    m.def("riccati_backward_batch", &BackwardPy, nb::arg("r"),
          nb::arg("stream"), "RiccatiBackwardBatch.");
    m.def("riccati_forward_batch", &ForwardPy, nb::arg("r"), nb::arg("stream"),
          "RiccatiForwardBatch.");
}

}  // namespace bindings
}  // namespace bocqp
