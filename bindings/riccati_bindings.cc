// make_riccati(n_batch, horizon, n_x, n_u, n_h, n_h_K, float32, cuda, device):
// a Riccati handle from MakeRiccatiCpu / MakeRiccatiCuda.
// riccati_factorize_batch, riccati_solve_batch(r, stream): the recursion on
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
                 nh = r.n_h, nh_K = r.n_h_K;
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
    f("C_K", r.C_K, {N, nh_K, nx});
    f("d_K", r.d_K, {N, nh_K});
    // Solution
    f("x", r.x, {N, H + 1, nx});
    f("u", r.u, {N, H, nu});
    f("mu", r.mu, {N, H + 1, nx});
    f("nu", r.nu, {N, H, nh});
    f("nu_K", r.nu_K, {N, nh_K});
    f("status", r.status, {N});
    // Factors
    RiccatiFactorsFields(r.factors, N, H, nx, nu, nh, nh > 0 || nh_K > 0, f);
}

template <class T>
nb::object Make(size_t n_batch, size_t horizon, size_t n_x, size_t n_u,
                size_t n_h, size_t n_h_K, bool cuda, int device) {
    auto fields = [](RiccatiBatch<T>& r, auto&& f) { RiccatiFields(r, f); };
    if (cuda) {
#ifdef BOCQP_HAVE_CUDA
        return MakeHandle<RiccatiBatch, T>(
            [&] {
                return MakeRiccatiCuda<T>(n_batch, horizon, n_x, n_u, n_h,
                                          n_h_K);
            },
            &FreeRiccatiCuda<T>, true, device, fields);
#else
        ThrowNoCuda();
#endif
    }
    return MakeHandle<RiccatiBatch, T>(
        [&] {
            return MakeRiccatiCpu<T>(n_batch, horizon, n_x, n_u, n_h, n_h_K);
        },
        &FreeRiccatiCpu<T>, false, 0, fields);
}

nb::object MakeRiccatiPy(size_t n_batch, size_t horizon, size_t n_x, size_t n_u,
                         size_t n_h, size_t n_h_K, bool float32, bool cuda,
                         int device) {
    return float32 ? Make<float>(n_batch, horizon, n_x, n_u, n_h, n_h_K, cuda,
                                 device)
                   : Make<double>(n_batch, horizon, n_x, n_u, n_h, n_h_K, cuda,
                                  device);
}

void FactorizePy(const RiccatiHandle& h, uintptr_t stream) {
    Solve(
        h, stream, [](auto& r) { RiccatiFactorizeBatch(r); },
        [](auto& r, auto s) {
#ifdef BOCQP_HAVE_CUDA
            RiccatiFactorizeBatch(r, s);
#else
            (void)r, (void)s;
#endif
        });
}

void SolvePy(const RiccatiHandle& h, uintptr_t stream) {
    Solve(
        h, stream, [](auto& r) { RiccatiSolveBatch(r); },
        [](auto& r, auto s) {
#ifdef BOCQP_HAVE_CUDA
            RiccatiSolveBatch(r, s);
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
        "The stage (terminal) equality fields are None when n_h (n_h_K) is 0.");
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
            "rank_tol",
            [](const RiccatiHandle& h) {
                return h.Visit(
                    [](auto& r) { return static_cast<double>(r.rank_tol); });
            },
            [](RiccatiHandle& h, double v) {
                h.Visit([v](auto& r) { r.rank_tol = decltype(r.rank_tol)(v); });
            },
            "Rank tolerance of the equality constraints.");

    nb::enum_<RiccatiStatus>(m, "RiccatiStatus", nb::is_arithmetic())
        .value("SUCCESS", RiccatiStatus::kSuccess)
        .value("NOT_POSITIVE_DEFINITE", RiccatiStatus::kNotPositiveDefinite)
        .value("DEPENDENT_CONSTRAINTS", RiccatiStatus::kDependentConstraints)
        .value("INFEASIBLE", RiccatiStatus::kInfeasible);

    m.def("make_riccati", &MakeRiccatiPy, nb::arg("n_batch"),
          nb::arg("horizon"), nb::arg("n_x"), nb::arg("n_u"), nb::arg("n_h"),
          nb::arg("n_h_K"), nb::arg("float32"), nb::arg("cuda"),
          nb::arg("device"), "MakeRiccatiCpu / MakeRiccatiCuda.");
    m.def("riccati_factorize_batch", &FactorizePy, nb::arg("r"),
          nb::arg("stream"), "RiccatiFactorizeBatch.");
    m.def("riccati_solve_batch", &SolvePy, nb::arg("r"), nb::arg("stream"),
          "RiccatiSolveBatch.");
}

}  // namespace bindings
}  // namespace bocqp
