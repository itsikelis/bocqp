cmake_minimum_required(VERSION 3.22)
project(bsqp LANGUAGES CXX)

option(BSQP_ENABLE_CUDA "Build the CUDA backend" ON)
option(BSQP_BUILD_EXAMPLES "Build the examples" ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)
# No version range: Eigen's version file only accepts ranges within one major
# version, so "3.4...5" would reject 3.4.
find_package(Eigen3 REQUIRED NO_MODULE)
if(Eigen3_VERSION VERSION_LESS 3.4)
  message(FATAL_ERROR "Eigen 3.4 or newer is required, found ${Eigen3_VERSION}")
endif()

add_library(bsqp_cpu STATIC src/cpu/riccati_cpu.cc src/cpu/admm_cpu.cc)
target_include_directories(bsqp_cpu PUBLIC include PRIVATE src)
target_link_libraries(bsqp_cpu PRIVATE OpenMP::OpenMP_CXX Eigen3::Eigen)
# Parallelism is over the batch; keep Eigen itself single-threaded.
target_compile_definitions(bsqp_cpu PRIVATE EIGEN_DONT_PARALLELIZE)
target_compile_options(bsqp_cpu PRIVATE -Wall -Wextra)

if(BSQP_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  # nvcc often lags the system gcc; honour the distro's pick (e.g. Arch sets NVCC_CCBIN=g++-15).
  if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER AND DEFINED ENV{NVCC_CCBIN})
    set(CMAKE_CUDA_HOST_COMPILER "$ENV{NVCC_CCBIN}")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(bsqp_cuda STATIC src/cuda/riccati_cuda.cu src/cuda/admm_cuda.cu)
  target_include_directories(bsqp_cuda PUBLIC include PRIVATE src)
  set_target_properties(bsqp_cuda PROPERTIES CUDA_STANDARD 17)
  target_link_libraries(bsqp_cuda PUBLIC CUDA::cudart_static)
  # Makes the public headers declare the *Cuda functions.
  target_compile_definitions(bsqp_cuda PUBLIC BSQP_HAVE_CUDA)
endif()

if(BSQP_BUILD_EXAMPLES)
  file(GLOB CPU_EXAMPLES CONFIGURE_DEPENDS examples/cpu/*.cc)
  foreach(src IN LISTS CPU_EXAMPLES)
    get_filename_component(name ${src} NAME_WE)
    add_executable(${name} ${src})
    target_link_libraries(${name} PRIVATE bsqp_cpu)
  endforeach()

  if(BSQP_ENABLE_CUDA)
    file(GLOB CUDA_EXAMPLES CONFIGURE_DEPENDS examples/cuda/*.cu)
    foreach(src IN LISTS CUDA_EXAMPLES)
      get_filename_component(name ${src} NAME_WE)
      add_executable(${name} ${src})
      set_target_properties(${name} PROPERTIES CUDA_STANDARD 17)
      target_link_libraries(${name} PRIVATE bsqp_cuda)
    endforeach()
  endif()
endif()

install(TARGETS bsqp_cpu ARCHIVE DESTINATION lib)
if(BSQP_ENABLE_CUDA)
  install(TARGETS bsqp_cuda ARCHIVE DESTINATION lib)
endif()
install(DIRECTORY include/ DESTINATION include)
