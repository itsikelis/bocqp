// Device memory for the CUDA tests. Plain host C++, like the tests, and only
// included with BOCQP_HAVE_CUDA.
#ifndef TESTS_CUDA_HELPERS_H_
#define TESTS_CUDA_HELPERS_H_

#include <cstddef>
#include <stdexcept>
#include <string>

#include <doctest/doctest.h>

#include "bocqp/riccati.h"

namespace bocqp {
namespace test {

// The CUDA tests pass with a message when there is no device.
inline bool HaveCudaDevice() {
    int count = 0;
    if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) return true;
    MESSAGE("no CUDA device, skipped");
    return false;
}

inline void CudaCheck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " +
                                 cudaGetErrorString(e));
}

// Copies `size` elements of device memory into host memory.
template <class U>
void CopyToHost(U* host, const U* device, size_t size) {
    if (size == 0) return;
    CudaCheck(
        cudaMemcpy(host, device, size * sizeof(U), cudaMemcpyDeviceToHost),
        "cudaMemcpy");
}

// Copies `size` elements of host memory into device memory.
template <class U>
void CopyToDevice(U* device, const U* host, size_t size) {
    if (size == 0) return;
    CudaCheck(
        cudaMemcpy(device, host, size * sizeof(U), cudaMemcpyHostToDevice),
        "cudaMemcpy");
}

}  // namespace test
}  // namespace bocqp

#endif  // TESTS_CUDA_HELPERS_H_
