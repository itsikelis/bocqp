#ifndef SRC_CPU_PARALLEL_H_
#define SRC_CPU_PARALLEL_H_
// Thread count of the batch-parallel regions: at most one thread per batch
// item, so a small batch does not wake up (and wait for) the whole team. Use
// with `if (n_batch > 1)`: a single item runs without a parallel region.
#include <algorithm>
#include <cstddef>

#include <omp.h>

namespace bocqp {
namespace cpu {

inline int BatchThreads(size_t n_batch) {
    const size_t max_threads = static_cast<size_t>(omp_get_max_threads());
    return static_cast<int>(
        std::max<size_t>(1, std::min(n_batch, max_threads)));
}

}  // namespace cpu
}  // namespace bocqp

#endif  // SRC_CPU_PARALLEL_H_
