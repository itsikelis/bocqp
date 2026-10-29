#include <vector>

#include "bsqp/riccati.h"
#include "common/checks.h"
#include "common/riccati_state.h"
#include "cpu/riccati_single.h"

namespace bsqp {
namespace cpu {
namespace {

template <class T>
void RunBackward(const RiccatiBatch<T>& r) {
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (size_t i = 0; i < r.n_batch; ++i) {
            const RiccatiSingle<T> r_i = r.Item(i);
            cpu::RiccatiBackwardItem<T>(r_i);
        }
    }
}

template <class T>
void RunForward(const RiccatiBatch& r) {
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (size_t i = 0; i < r.n_batch; ++i) {
            const RiccatiSingle<T> r_i = r.Item(i);
            cpu::RiccatiForwardItem<T>(r_i);
        }
    }
}

}  // namespace
}  // namespace cpu

template <class T>
void RiccatiBackwardBatch(const RiccatiBatch<T>& r) {
    return cpu::RunBackward<T>(r);
}

template <class T>
void RiccatiForwardBatch(const RiccatiBatch<T>& r) {
    return cpu::RunForward<T>(r);
}

#define BSQP_INST(T)                                                \
    template void RiccatiBackwardBatch<T>(const Riccati<T, true>&); \
    template void RiccatiForwardBatch<T>(const Riccati<T, true>&);

BSQP_INST(float)
BSQP_INST(double)
#undef BSQP_INST

}  // namespace bsqp
