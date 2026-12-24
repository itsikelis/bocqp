#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "bocqp/riccati.h"
#include "cpu/parallel.h"
#include "cpu/riccati_single.h"

namespace bocqp {
namespace cpu {
namespace {

template <class T>
void RunBackward(const RiccatiBatch<T>& r) {
#pragma omp parallel if (r.n_batch > 1) num_threads(BatchThreads(r.n_batch))
    {
#pragma omp for schedule(static)
        for (size_t i = 0; i < r.n_batch; ++i) {
            const RiccatiItem<T> r_i = r.Item(i);
            cpu::RiccatiBackwardItem<T>(r_i);
        }
    }
}

template <class T>
void RunForward(const RiccatiBatch<T>& r) {
#pragma omp parallel if (r.n_batch > 1) num_threads(BatchThreads(r.n_batch))
    {
#pragma omp for schedule(static)
        for (size_t i = 0; i < r.n_batch; ++i) {
            const RiccatiItem<T> r_i = r.Item(i);
            cpu::RiccatiForwardItem<T>(r_i);
        }
    }
}

template <class T>
void RunBackwardLinear(const RiccatiBatch<T>& r) {
#pragma omp parallel if (r.n_batch > 1) num_threads(BatchThreads(r.n_batch))
    {
#pragma omp for schedule(static)
        for (size_t i = 0; i < r.n_batch; ++i) {
            const RiccatiItem<T> r_i = r.Item(i);
            cpu::RiccatiBackwardLinearItem<T>(r_i);
        }
    }
}

// Whether the last RiccatiFactorize of an item failed.
inline bool FactorizationFailed(int32_t status) {
    return status ==
               static_cast<int32_t>(RiccatiStatus::kNotPositiveDefinite) ||
           status == static_cast<int32_t>(RiccatiStatus::kDependentConstraints);
}

template <class T>
void RunFactorize(const RiccatiBatch<T>& r) {
#pragma omp parallel for schedule(static) if (r.n_batch > 1) \
    num_threads(BatchThreads(r.n_batch))
    for (size_t i = 0; i < r.n_batch; ++i) {
        const RiccatiItem<T> r_i = r.Item(i);
        *r_i.status = static_cast<int32_t>(cpu::RiccatiFactorize<T>(r_i));
    }
}

template <class T>
void RunSolve(const RiccatiBatch<T>& r) {
#pragma omp parallel for schedule(static) if (r.n_batch > 1) \
    num_threads(BatchThreads(r.n_batch))
    for (size_t i = 0; i < r.n_batch; ++i) {
        const RiccatiItem<T> r_i = r.Item(i);
        if (FactorizationFailed(*r_i.status)) continue;
        *r_i.status = static_cast<int32_t>(cpu::RiccatiSolve<T>(r_i));
    }
}

}  // namespace
}  // namespace cpu

template <class T>
void RiccatiFactorizeBatch(const RiccatiBatch<T>& r) {
    cpu::RunFactorize<T>(r);
}

template <class T>
void RiccatiSolveBatch(const RiccatiBatch<T>& r) {
    cpu::RunSolve<T>(r);
}

template <class T>
void RiccatiBackwardBatch(const RiccatiBatch<T>& r) {
    return cpu::RunBackward<T>(r);
}

template <class T>
void RiccatiForwardBatch(const RiccatiBatch<T>& r) {
    return cpu::RunForward<T>(r);
}

template <class T>
void RiccatiBackwardLinearBatch(const RiccatiBatch<T>& r) {
    return cpu::RunBackwardLinear<T>(r);
}

template <class T>
RiccatiBatch<T> MakeRiccatiCpu(size_t n_batch, size_t horizon, size_t n_x,
                               size_t n_u, size_t n_h, size_t n_h_K) {
    if (n_h > n_x + n_u) throw std::invalid_argument("need n_h <= n_x + n_u");
    if (n_h_K > n_x) throw std::invalid_argument("need n_h_K <= n_x");
    // Value-initialized: every array starts as nullptr, so FreeRiccatiCpu
    // can clean up after a failed allocation.
    RiccatiBatch<T> r{};
    r.n_batch = n_batch;
    r.horizon = horizon;
    r.n_x = n_x;
    r.n_u = n_u;
    r.n_h = n_h;
    r.n_h_K = n_h_K;
    try {
        ForEachRiccatiArray(r, [](auto& ptr, size_t n) {
            using U =
                std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            ptr = n > 0 ? new U[n]() : nullptr;
        });
    } catch (...) {
        FreeRiccatiCpu(r);
        throw;
    }
    return r;
}

template <class T>
void FreeRiccatiCpu(RiccatiBatch<T>& r) {
    ForEachRiccatiArray(r, [](auto& ptr, size_t) {
        delete[] ptr;
        ptr = nullptr;
    });
}

#define BOCQP_INST(T)                                                          \
    template void RiccatiFactorizeBatch<T>(const RiccatiBatch<T>&);            \
    template void RiccatiSolveBatch<T>(const RiccatiBatch<T>&);                \
    template void RiccatiBackwardBatch<T>(const RiccatiBatch<T>&);             \
    template void RiccatiForwardBatch<T>(const RiccatiBatch<T>&);              \
    template void RiccatiBackwardLinearBatch<T>(const RiccatiBatch<T>&);       \
    template RiccatiBatch<T> MakeRiccatiCpu<T>(size_t, size_t, size_t, size_t, \
                                               size_t, size_t);                \
    template void FreeRiccatiCpu<T>(RiccatiBatch<T>&);

BOCQP_INST(float)
BOCQP_INST(double)
#undef BOCQP_INST

}  // namespace bocqp
