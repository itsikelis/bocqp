#ifndef BINDINGS_COMMON_H_
#define BINDINGS_COMMON_H_
// Helpers shared by the Riccati and ADMM bindings. The Python side passes its
// dataclasses (python/bsqp/types.py) as plain objects; their attributes have
// the names of the C++ struct members and the tensors arrive through DLPack.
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

#include <nanobind/ndarray.h>

#include "bsqp/qp.h"
#include "bsqp/riccati.h"

namespace bsqp {
namespace bindings {

namespace nb = nanobind;

using Cpu = nb::device::cpu;
using Cuda = nb::device::cuda;

template <class Device>
constexpr bool kIsCuda = std::is_same_v<Device, Cuda>;

template <class U>
const char* DtypeName() {
    if constexpr (std::is_same_v<U, float>) return "float32";
    if constexpr (std::is_same_v<U, double>) return "float64";
    if constexpr (std::is_same_v<U, int8_t>) return "int8";
    if constexpr (std::is_same_v<U, int32_t>) return "int32";
    return "unsupported";
}

[[noreturn]] inline void ThrowNoCuda() {
    throw std::runtime_error("bsqp was built without CUDA support");
}

// Attribute `name` of `obj` as an array of any dtype / device, without
// copying. Throws if it is None or not an array.
inline nb::ndarray<> AnyArray(nb::handle obj, const char* name) {
    const nb::object attr = nb::getattr(obj, name);
    if (attr.is_none())
        throw std::invalid_argument(std::string("'") + name + "' is required");
    nb::ndarray<> arr;
    if (!nb::try_cast(attr, arr, /*convert=*/false))
        throw nb::type_error(
            (std::string("'") + name + "' must be a tensor").c_str());
    return arr;
}

// Pointer to the data of attribute `name` of `obj`, after checking that it is
// a C-contiguous array with element type U on Device and the given shape.
// The array stays alive through `obj`. U is const for inputs.
template <class U, class Device>
U* Field(nb::handle obj, const char* name,
         std::initializer_list<size_t> shape) {
    using Elem = std::remove_const_t<U>;
    const nb::object attr = nb::getattr(obj, name);
    if (attr.is_none())
        throw std::invalid_argument(std::string("'") + name + "' is required");
    nb::ndarray<U, nb::c_contig, Device> arr;
    if (!nb::try_cast(attr, arr, /*convert=*/false))
        throw nb::type_error((std::string("'") + name +
                              "' must be a C-contiguous " + DtypeName<Elem>() +
                              (kIsCuda<Device> ? " cuda" : " cpu") + " tensor")
                                 .c_str());
    bool ok = arr.ndim() == shape.size();
    size_t j = 0;
    for (const size_t s : shape) {
        if (ok && arr.shape(j) != s) ok = false;
        ++j;
    }
    if (!ok) {
        std::string expected = "[";
        for (const size_t s : shape)
            expected += (expected.size() > 1 ? ", " : "") + std::to_string(s);
        throw std::invalid_argument(std::string("'") + name +
                                    "' must have shape " + expected + "]");
    }
    return arr.data();
}

template <class T, class Device>
const T* Input(nb::handle obj, const char* name,
               std::initializer_list<size_t> shape) {
    return Field<const T, Device>(obj, name, shape);
}

template <class U, class Device>
U* Output(nb::handle obj, const char* name,
          std::initializer_list<size_t> shape) {
    return Field<U, Device>(obj, name, shape);
}

// True for float32 problems, false for float64 (taken from problem.A).
inline bool IsFloat32(nb::handle problem) {
    const nb::ndarray<> A = AnyArray(problem, "A");
    if (A.dtype() == nb::dtype<float>()) return true;
    if (A.dtype() == nb::dtype<double>()) return false;
    throw nb::type_error("problem tensors must be float32 or float64");
}

// True when the problem has stage equalities (Python passes C, D, d together
// or not at all).
inline bool HasEq(nb::handle problem) {
    return !nb::getattr(problem, "C").is_none();
}

// Dimensions of a problem, read from the shapes of Q, R and, when present, C
// and M.
struct Dims {
    size_t n_batch, horizon, n_x, n_u, n_h = 0, n_c = 0;
};

inline Dims DimsOf(nb::handle problem, bool has_eq, bool has_ineq) {
    const nb::ndarray<> Q = AnyArray(problem, "Q"), R = AnyArray(problem, "R");
    if (Q.ndim() != 4 || Q.shape(1) < 1 || R.ndim() != 4)
        throw std::invalid_argument(
            "need Q: [n_batch, horizon+1, n_x, n_x], R: [n_batch, horizon, "
            "n_u, n_u]");
    Dims d{Q.shape(0), Q.shape(1) - 1, Q.shape(2), R.shape(2)};
    if (has_eq) {
        const nb::ndarray<> C = AnyArray(problem, "C");
        if (C.ndim() != 4)
            throw std::invalid_argument(
                "C must be [n_batch, horizon, n_h, n_x]");
        d.n_h = C.shape(2);
    }
    if (has_ineq) {
        const nb::ndarray<> M = AnyArray(problem, "M");
        if (M.ndim() != 4)
            throw std::invalid_argument(
                "M must be [n_batch, horizon+1, n_c, n_x]");
        d.n_c = M.shape(2);
    }
    return d;
}

template <class T>
T Number(nb::handle obj, const char* name) {
    return static_cast<T>(nb::cast<double>(nb::getattr(obj, name)));
}

template <class T>
LqrParameters<T> ReadLqrParameters(nb::handle obj) {
    LqrParameters<T> p{};
    p.gamma = Number<T>(obj, "gamma");
    p.eps = Number<T>(obj, "eps");
    return p;
}

// Dynamics, cost and (with has_eq) stage equalities. Problem is LqrProblem<T>
// or QpProblem<T>.
template <class T, class Device, class Problem>
void FillLqrProblem(nb::handle obj, const Dims& d, bool has_eq, Problem& p) {
    const size_t batch = d.n_batch, H = d.horizon, nx = d.n_x, nu = d.n_u;
    p.n_batch = batch;
    p.horizon = H;
    p.n_x = nx;
    p.n_u = nu;
    p.A = Input<T, Device>(obj, "A", {batch, H, nx, nx});
    p.B = Input<T, Device>(obj, "B", {batch, H, nx, nu});
    p.b = Input<T, Device>(obj, "b", {batch, H, nx});
    p.Q = Input<T, Device>(obj, "Q", {batch, H + 1, nx, nx});
    p.q = Input<T, Device>(obj, "q", {batch, H + 1, nx});
    p.R = Input<T, Device>(obj, "R", {batch, H, nu, nu});
    p.r = Input<T, Device>(obj, "r", {batch, H, nu});
    p.S = Input<T, Device>(obj, "S", {batch, H, nu, nx});
    if (!has_eq) return;
    const size_t nh = d.n_h;
    p.n_h = nh;
    p.C = Input<T, Device>(obj, "C", {batch, H, nh, nx});
    p.D = Input<T, Device>(obj, "D", {batch, H, nh, nu});
    p.d = Input<T, Device>(obj, "d", {batch, H, nh});
}

// FillLqrProblem plus the stage inequalities.
template <class T, class Device>
void FillQpProblem(nb::handle obj, const Dims& d, bool has_eq,
                   QpProblem<T>& p) {
    FillLqrProblem<T, Device>(obj, d, has_eq, p);
    const size_t batch = d.n_batch, H = d.horizon, nx = d.n_x, nu = d.n_u,
                 nc = d.n_c;
    p.n_c = nc;
    p.M = Input<T, Device>(obj, "M", {batch, H + 1, nc, nx});
    p.N = Input<T, Device>(obj, "N", {batch, H, nc, nu});
    p.n = Input<T, Device>(obj, "n", {batch, H + 1, nc});
    p.lb = Input<T, Device>(obj, "lb", {batch, H + 1, nc});
    p.ub = Input<T, Device>(obj, "ub", {batch, H + 1, nc});
}

}  // namespace bindings
}  // namespace bsqp

#endif  // BINDINGS_COMMON_H_
