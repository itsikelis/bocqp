cmake_minimum_required(VERSION 3.22)
project(diffsqp LANGUAGES CXX)

option(DIFFSQP_ENABLE_CUDA "Build the CUDA backend" ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python 3.8 COMPONENTS Interpreter Development.Module REQUIRED)
# scikit-build-core puts nanobind on CMAKE_PREFIX_PATH; plain cmake builds ask the interpreter.
if(NOT SKBUILD)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                  OUTPUT_VARIABLE NB_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
endif()
find_package(nanobind CONFIG REQUIRED)
find_package(OpenMP REQUIRED)
find_package(Eigen3 3.4...5 REQUIRED NO_MODULE)

nanobind_add_module(_diffsqp src/bindings.cc src/cpu/riccati_cpu.cc src/cpu/admm_cpu.cc)
target_include_directories(_diffsqp PRIVATE include src)
target_link_libraries(_diffsqp PRIVATE OpenMP::OpenMP_CXX Eigen3::Eigen)
# Parallelism is over the batch; keep Eigen itself single-threaded.
target_compile_definitions(_diffsqp PRIVATE EIGEN_DONT_PARALLELIZE)
target_compile_options(_diffsqp PRIVATE -Wall -Wextra)

if(DIFFSQP_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  # nvcc often lags the system gcc; honour the distro's pick (e.g. Arch sets NVCC_CCBIN=g++-15).
  if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER AND DEFINED ENV{NVCC_CCBIN})
    set(CMAKE_CUDA_HOST_COMPILER "$ENV{NVCC_CCBIN}")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(diffsqp_cuda STATIC src/cuda/riccati_cuda.cu src/cuda/admm_cuda.cu)
  target_include_directories(diffsqp_cuda PUBLIC include PRIVATE src)
  set_target_properties(diffsqp_cuda PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 17)
  # Static cudart so we don't clash with the libcudart torch bundles.
  target_link_libraries(diffsqp_cuda PUBLIC CUDA::cudart_static)
  target_link_libraries(_diffsqp PRIVATE diffsqp_cuda)
  target_compile_definitions(_diffsqp PRIVATE DIFFSQP_HAVE_CUDA)
endif()

install(TARGETS _diffsqp LIBRARY DESTINATION diffsqp)
