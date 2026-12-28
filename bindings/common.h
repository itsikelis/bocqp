#ifndef BINDINGS_COMMON_H_
#define BINDINGS_COMMON_H_
// Helpers shared by the Riccati, ADMM and IPM bindings.
//
// The bindings follow the C++ examples: a factory (MakeRiccatiCpu/Cuda,
// MakeAdmmCpu/Cuda, MakeIpmCpu/Cuda) allocates every array once, and the solve
// functions take the resulting struct and allocate nothing. On the Python side
// the struct is a Handle object. Its attributes are torch tensors that view the
// C++ arrays. They are built once, at creation, and are filled in place
// (prob.A[...] = ...). The arrays are freed when the handle and every view of
// it are gone.
// Python.h has to precede the standard headers.
// clang-format off
#include <nanobind/nanobind.h>
// clang-format on

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <nanobind/ndarray.h>

#include "bocqp/riccati.h"
#include "bocqp/scaling.h"

namespace bocqp {
namespace bindings {

namespace nb = nanobind;

[[noreturn]] inline void ThrowNoCuda() {
    throw std::runtime_error("bocqp was built without CUDA support");
}

#ifdef BOCQP_HAVE_CUDA
inline void CudaCheck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " +
                                 cudaGetErrorString(e));
}

// Makes `device` current for the scope and restores the previous device.
class DeviceGuard {
 public:
    explicit DeviceGuard(int device) {
        CudaCheck(cudaGetDevice(&prev_), "cudaGetDevice");
        if (device != prev_) CudaCheck(cudaSetDevice(device), "cudaSetDevice");
    }
    ~DeviceGuard() {
        int cur = prev_;
        cudaGetDevice(&cur);
        if (cur != prev_) cudaSetDevice(prev_);
    }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

 private:
    int prev_ = 0;
};
#endif

// The arrays of one factory-built struct S<T> (RiccatiBatch,
// AdmmProblemBatched or IpmProblemBatched), owned by a capsule that frees them
// with the matching Free function. The handle and every tensor view hold that
// capsule.
template <class S>
struct Owned {
    S s;
    bool cuda;
    int device;
    void (*free)(S&);
};

template <class S>
nb::capsule OwnArrays(Owned<S>* o) {
    return nb::capsule(o, [](void* p) noexcept {
        auto* owned = static_cast<Owned<S>*>(p);
#ifdef BOCQP_HAVE_CUDA
        if (owned->cuda) {
            int prev = 0;
            cudaGetDevice(&prev);
            cudaSetDevice(owned->device);
            owned->free(owned->s);
            cudaSetDevice(prev);
        } else {
            owned->free(owned->s);
        }
#else
        owned->free(owned->s);
#endif
        delete owned;
    });
}

// Every array of a RiccatiFactors with its name and shape, as "factors_...".
template <class T, class F>
void RiccatiFactorsFields(RiccatiFactors<T>& s, size_t N, size_t H, size_t nx,
                          size_t nu, size_t nh, bool has_eq, F&& f) {
    const size_t nux = nu + nx, ns = nx + nh;
    f("factors_fac", s.fac, {N, H + 1, nux, nux});
    f("factors_l", s.l, {N, H, nu});
    f("factors_p", s.p, {N, H + 1, nx});
    f("factors_Qd", s.Qd, {N, H, nu, nu});
    f("factors_Ld", s.Ld, {N, H, ns, nu});
    f("factors_perm", s.perm, {N, H, ns});
    f("factors_rho", s.rho, {N, H});
    f("factors_Ky", s.Ky, {N, H, nu, nx});
    f("factors_uy", s.uy, {N, H, nu});
    f("factors_Hc", s.Hc, {N, H + 1, nx, nx});
    f("factors_h", s.h, {N, H + 1, nx});
    f("factors_m", s.m, {N, H + 1});
    f("factors_P", s.P, {N, H + 1, nx, nx});
    f("factors_Acl", s.Acl, {N, H, nx, nx});
    f("factors_Pb", s.Pb, {N, H, nx});
    f("factors_eta", s.eta, {N, H + 1, nx});
    f("factors_vs", s.vs, {N, H, ns});
    f("factors_work", s.work,
      {N, RiccatiFactors<T>::WorkSize(nx, nu, nh, has_eq)});
}

// Every array of a QpScaling with its name and shape, as "scaling_...".
template <class T, class F>
void QpScalingFields(QpScaling<T>& s, size_t N, size_t H, size_t nx, size_t nu,
                     size_t nc, size_t nh, size_t nh_K, F&& f) {
    f("scaling_x", s.x, {N, H + 1, nx});
    f("scaling_u", s.u, {N, H, nu});
    f("scaling_h", s.h, {N, H, nh});
    f("scaling_h_K", s.h_K, {N, nh_K});
    f("scaling_c", s.c, {N, H + 1, nc});
    f("scaling_cost", s.cost, {N});
}

// Python object for a factory-built struct template S (RiccatiBatch,
// AdmmProblemBatched or IpmProblemBatched), in float32 or float64. Exactly one
// of f32 / f64 is set. views maps each array name to its tensor (None when
// absent), built once; DefArrays exposes them as read-only properties, so `h.A
// = x` raises instead of silently detaching the attribute from the C++ array.
template <template <class> class S>
struct Handle {
    Owned<S<float>>* f32 = nullptr;
    Owned<S<double>>* f64 = nullptr;
    nb::capsule memory;
    nb::dict views;

    bool IsCuda() const { return f32 ? f32->cuda : f64->cuda; }
    int Device() const { return f32 ? f32->device : f64->device; }

    // f(s) with the float or the double struct.
    template <class F>
    decltype(auto) Visit(F&& f) const {
        return f32 ? f(f32->s) : f(f64->s);
    }
};

// A torch tensor viewing `n = prod(shape)` elements at `ptr`, kept alive by
// `owner`; None when the array is absent (nullptr, i.e. zero elements).
template <class U>
nb::object View(U* ptr, std::initializer_list<size_t> shape, nb::handle owner,
                bool cuda, int device) {
    if (ptr == nullptr) return nb::none();
    nb::ndarray<nb::pytorch, U, nb::c_contig> arr(
        ptr, shape.size(), shape.begin(), owner, /*strides=*/nullptr,
        nb::dtype<U>(), cuda ? nb::device::cuda::value : nb::device::cpu::value,
        cuda ? device : 0);
    return nb::cast(std::move(arr));
}

// Allocates a struct with `make` (on `device` for CUDA) and wraps it in a
// Handle with a view of every array, listed by
// fields(s, f) -> f(name, ptr, {shape}).
template <template <class> class S, class T, class Make, class Fields>
nb::object MakeHandle(Make&& make, void (*free)(S<T>&), bool cuda, int device,
                      Fields&& fields) {
    auto* owned = new Owned<S<T>>{S<T>{}, cuda, device, free};
    try {
#ifdef BOCQP_HAVE_CUDA
        if (cuda) {
            DeviceGuard guard(device);
            owned->s = make();
        } else {
            owned->s = make();
        }
#else
        owned->s = make();
#endif
    } catch (...) {
        delete owned;
        throw;
    }
    nb::capsule memory = OwnArrays(owned);

    Handle<S> h;
    if constexpr (std::is_same_v<T, float>)
        h.f32 = owned;
    else
        h.f64 = owned;
    h.memory = memory;
    fields(owned->s, [&](const char* name, auto* ptr,
                         std::initializer_list<size_t> shape) {
        h.views[name] = View(ptr, shape, memory, cuda, device);
    });
    return nb::cast(std::move(h));
}

// One read-only property per array name of fields(s, f), returning the cached
// view.
template <template <class> class S, class Fields>
void DefArrays(nb::class_<Handle<S>>& cls, Fields&& fields) {
    S<double> dummy{};  // only the names are used
    fields(dummy, [&](const char* name, auto*, std::initializer_list<size_t>) {
        cls.def_prop_ro(name, [name](const Handle<S>& h) -> nb::object {
            return nb::borrow(PyDict_GetItemString(h.views.ptr(), name));
        });
    });
}

// Dimensions and device of a Handle, as read-only properties.
template <template <class> class S>
void DefCommon(nb::class_<Handle<S>>& cls) {
    using H = Handle<S>;
    cls.def_prop_ro("n_batch",
                    [](const H& h) {
                        return h.Visit([](auto& s) { return s.n_batch; });
                    })
        .def_prop_ro("horizon",
                     [](const H& h) {
                         return h.Visit([](auto& s) { return s.horizon; });
                     })
        .def_prop_ro(
            "n_x",
            [](const H& h) { return h.Visit([](auto& s) { return s.n_x; }); })
        .def_prop_ro(
            "n_u",
            [](const H& h) { return h.Visit([](auto& s) { return s.n_u; }); })
        .def_prop_ro(
            "n_h",
            [](const H& h) { return h.Visit([](auto& s) { return s.n_h; }); })
        .def_prop_ro(
            "n_h_K",
            [](const H& h) { return h.Visit([](auto& s) { return s.n_h_K; }); })
        .def_prop_ro("is_cuda", [](const H& h) { return h.IsCuda(); })
        .def_prop_ro("device_index",
                     [](const H& h) { return h.IsCuda() ? h.Device() : -1; })
        .def_prop_ro("is_float32", [](const H& h) { return h.f32 != nullptr; });
}

// Runs f(s, stream) for the struct of `h` with the GIL released, on h's
// device for CUDA (stream is a cudaStream_t, 0 = default stream). Nothing is
// allocated.
template <template <class> class S, class Cpu, class Cuda>
void Solve(const Handle<S>& h, uintptr_t stream, Cpu&& cpu, Cuda&& cuda) {
    if (h.IsCuda()) {
#ifdef BOCQP_HAVE_CUDA
        nb::gil_scoped_release release;
        DeviceGuard guard(h.Device());
        // Python passes the stream as an integer handle.
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
        h.Visit([&](auto& s) { cuda(s, cuda_stream); });
#else
        (void)cuda;
        ThrowNoCuda();
#endif
    } else {
        nb::gil_scoped_release release;
        h.Visit([&](auto& s) { cpu(s); });
    }
}

}  // namespace bindings
}  // namespace bocqp

#endif  // BINDINGS_COMMON_H_
