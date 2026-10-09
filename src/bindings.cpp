#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <typeinfo>

#include "diffsqp/riccati.hpp"

namespace nb = nanobind;
using namespace diffsqp;

namespace {

using In = nb::ndarray<nb::ro, nb::c_contig>;
using Out = nb::ndarray<nb::c_contig>;

template <class Arr>
Arr get(nb::dict& d, const char* key) {
  if (!d.contains(key)) throw nb::key_error(key);
  try {
    // convert=false: reject wrong dtype / non-contiguous inputs instead of copying.
    return nb::cast<Arr>(d[key], false);
  } catch (const std::bad_cast&) {
    throw nb::type_error((std::string("'") + key + "' must be a C-contiguous array").c_str());
  }
}

// Validates dtype / device / shape of every array and hands out raw pointers.
template <class T>
struct Args {
  nb::dict &in, &out;
  bool cuda;
  Args(nb::dict& i, nb::dict& o, bool c) : in(i), out(o), cuda(c) {}

  template <class Arr>
  void check(const char* k, const Arr& a, std::initializer_list<int64_t> shape) const {
    if (a.dtype() != nb::dtype<T>()) throw std::invalid_argument(std::string("dtype mismatch for '") + k + "'");
    if (a.device_type() != (cuda ? (int)nb::device::cuda::value : (int)nb::device::cpu::value))
      throw std::invalid_argument(std::string("device mismatch for '") + k + "'");
    bool ok = a.ndim() == shape.size();
    size_t j = 0;
    for (int64_t s : shape) { if (ok && (int64_t)a.shape(j) != s) ok = false; ++j; }
    if (!ok) throw std::invalid_argument(std::string("bad shape for '") + k + "'");
  }
  const T* i(const char* k, std::initializer_list<int64_t> shape) const {
    In a = get<In>(in, k);
    check(k, a, shape);
    return static_cast<const T*>(a.data());
  }
  T* o(const char* k, std::initializer_list<int64_t> shape) const {
    Out a = get<Out>(out, k);
    check(k, a, shape);
    return static_cast<T*>(a.data());
  }
};

template <class T>
void fill_lqr(const Args<T>& a, LqrProblem<T>& pb, LqrSolution<T>& s, int n_batch, int horizon, int n_x, int n_u,
              double gamma) {
  pb.n_batch = n_batch; pb.horizon = horizon; pb.n_x = n_x; pb.n_u = n_u;
  pb.A = a.i("A", {n_batch, horizon - 1, n_x, n_x});
  pb.B = a.i("B", {n_batch, horizon - 1, n_x, n_u});
  pb.b = a.i("b", {n_batch, horizon - 1, n_x});
  pb.Q = a.i("Q", {n_batch, horizon, n_x, n_x});
  pb.q = a.i("q", {n_batch, horizon, n_x});
  pb.R = a.i("R", {n_batch, horizon - 1, n_u, n_u});
  pb.r = a.i("r", {n_batch, horizon - 1, n_u});
  pb.S = a.i("S", {n_batch, horizon - 1, n_u, n_x});
  pb.gamma = static_cast<T>(gamma);
  s.dx = a.o("dx", {n_batch, horizon, n_x});
  s.du = a.o("du", {n_batch, horizon - 1, n_u});
  s.Ku = a.o("Ku", {n_batch, horizon - 1, n_u, n_x});
  s.ku = a.o("ku", {n_batch, horizon - 1, n_u});
  s.P = a.o("P", {n_batch, horizon, n_x, n_x});
  s.p = a.o("p", {n_batch, horizon, n_x});
  s.mu = a.o("mu", {n_batch, horizon, n_x});
}

template <class T>
void run(nb::dict& in, nb::dict& out, bool eq, double gamma, double eps, uintptr_t stream, bool cuda,
         int n_batch, int horizon, int n_x, int n_u) {
  Args<T> a(in, out, cuda);
  void* st = reinterpret_cast<void*>(stream);
  if (!eq) {
    LqrProblem<T> pb{};
    LqrSolution<T> s{};
    fill_lqr(a, pb, s, n_batch, horizon, n_x, n_u, gamma);
    nb::gil_scoped_release release;
    if (cuda) {
#ifdef DIFFSQP_HAVE_CUDA
      riccati_cuda<T>(pb, s, st);
#else
      throw std::runtime_error("diffsqp was built without CUDA support");
#endif
    } else {
      riccati_cpu<T>(pb, s);
    }
  } else {
    const int n_h = (int)get<In>(in, "C").shape(2);
    if (n_h < 1 || n_h > n_u) throw std::invalid_argument("need 1 <= n_h <= n_u");
    EqLqrProblem<T> pb{};
    EqLqrSolution<T> s{};
    fill_lqr(a, pb, s, n_batch, horizon, n_x, n_u, gamma);
    pb.n_h = n_h;
    pb.C = a.i("C", {n_batch, horizon - 1, n_h, n_x});
    pb.D = a.i("D", {n_batch, horizon - 1, n_h, n_u});
    pb.d = a.i("d", {n_batch, horizon - 1, n_h});
    pb.eps = static_cast<T>(eps);
    s.Knu = a.o("Knu", {n_batch, horizon - 1, n_h, n_x});
    s.knu = a.o("knu", {n_batch, horizon - 1, n_h});
    s.nu = a.o("nu", {n_batch, horizon - 1, n_h});
    nb::gil_scoped_release release;
    if (cuda) {
#ifdef DIFFSQP_HAVE_CUDA
      riccati_eq_cuda<T>(pb, s, st);
#else
      throw std::runtime_error("diffsqp was built without CUDA support");
#endif
    } else {
      riccati_eq_cpu<T>(pb, s);
    }
  }
}

void dispatch(nb::dict in, nb::dict out, bool eq, double gamma, double eps, uintptr_t stream) {
  In A = get<In>(in, "A");
  In B = get<In>(in, "B");
  if (A.ndim() != 4 || B.ndim() != 4) throw std::invalid_argument("A and B must be 4-D");
  const int n_batch = (int)A.shape(0), horizon = (int)A.shape(1) + 1, n_x = (int)A.shape(2), n_u = (int)B.shape(3);
  const bool cuda = A.device_type() == nb::device::cuda::value;
  if (!cuda && A.device_type() != nb::device::cpu::value) throw std::invalid_argument("unsupported device");
  if (A.dtype() == nb::dtype<float>()) run<float>(in, out, eq, gamma, eps, stream, cuda, n_batch, horizon, n_x, n_u);
  else if (A.dtype() == nb::dtype<double>()) run<double>(in, out, eq, gamma, eps, stream, cuda, n_batch, horizon, n_x, n_u);
  else throw std::invalid_argument("dtype must be float32 or float64");
}

}  // namespace

NB_MODULE(_diffsqp, m) {
  m.doc() = "Batched Riccati / LQR kernels (CPU: Eigen+OpenMP, GPU: CUDA); arrays passed via DLPack.";
  // Typical Riccati recursion: inputs A,B,b,Q,q,R,r,S; outputs dx,du,Ku,ku,P,p,mu.
  m.def("riccati", [](nb::dict in, nb::dict out, double gamma, uintptr_t stream) {
          dispatch(in, out, false, gamma, 0.0, stream);
        },
        nb::arg("inputs"), nb::arg("outputs"), nb::arg("gamma") = 0.0, nb::arg("stream") = 0);
  // Equality-constrained recursion: additionally inputs C,D,d; outputs Knu,knu,nu.
  m.def("riccati_eq", [](nb::dict in, nb::dict out, double gamma, double eps, uintptr_t stream) {
          dispatch(in, out, true, gamma, eps, stream);
        },
        nb::arg("inputs"), nb::arg("outputs"), nb::arg("gamma") = 0.0, nb::arg("eps") = 1e-8,
        nb::arg("stream") = 0);
  m.attr("has_cuda") =
#ifdef DIFFSQP_HAVE_CUDA
      true;
#else
      false;
#endif
}
