cmake_minimum_required(VERSION 3.24)
project(bocqp LANGUAGES CXX)

option(BOCQP_ENABLE_CUDA "Build the CUDA backend" ON)
option(BOCQP_BUILD_EXAMPLES "Build the examples" ON)
option(BOCQP_BUILD_PYTHON "Build the nanobind Python module" OFF)
option(
  BOCQP_BUILD_TESTS
  "Build the doctest tests (fetches doctest and OSQP if not installed)"
  OFF
)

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

add_library(
  bocqp_cpu
  STATIC
  src/cpu/riccati_cpu.cc
  src/cpu/admm_cpu.cc
  src/cpu/ipm_cpu.cc
)
target_include_directories(bocqp_cpu PUBLIC include PRIVATE src)
target_link_libraries(bocqp_cpu PRIVATE OpenMP::OpenMP_CXX Eigen3::Eigen)
# Parallelism is over the batch; keep Eigen itself single-threaded.
target_compile_definitions(bocqp_cpu PRIVATE EIGEN_DONT_PARALLELIZE)
target_compile_options(bocqp_cpu PRIVATE -Wall -Wextra)

if(BOCQP_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  # nvcc often lags the system gcc; honour the distro's pick (e.g. Arch sets NVCC_CCBIN=g++-15).
  if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER AND DEFINED ENV{NVCC_CCBIN})
    set(CMAKE_CUDA_HOST_COMPILER "$ENV{NVCC_CCBIN}")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(
    bocqp_cuda
    STATIC
    src/cuda/riccati_cuda.cu
    src/cuda/admm_cuda.cu
    src/cuda/ipm_cuda.cu
  )
  target_include_directories(bocqp_cuda PUBLIC include PRIVATE src)
  set_target_properties(bocqp_cuda PROPERTIES CUDA_STANDARD 17)
  # Without a cap the solver kernels use up to 255 registers, which leaves few
  # threads per batch item (see ThreadsPerItem) and costs up to 1.5x in time.
  target_compile_options(
    bocqp_cuda
    PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-maxrregcount=128>
  )
  target_link_libraries(bocqp_cuda PUBLIC CUDA::cudart_static)
  # Makes the public headers declare the *Cuda functions.
  target_compile_definitions(bocqp_cuda PUBLIC BOCQP_HAVE_CUDA)
endif()

if(BOCQP_BUILD_EXAMPLES)
  file(GLOB CPU_EXAMPLES CONFIGURE_DEPENDS examples/cpu/*.cc)
  foreach(src IN LISTS CPU_EXAMPLES)
    get_filename_component(name ${src} NAME_WE)
    add_executable(${name} ${src})
    target_link_libraries(${name} PRIVATE bocqp_cpu)
  endforeach()

  if(BOCQP_ENABLE_CUDA)
    file(GLOB CUDA_EXAMPLES CONFIGURE_DEPENDS examples/cuda/*.cu)
    foreach(src IN LISTS CUDA_EXAMPLES)
      get_filename_component(name ${src} NAME_WE)
      add_executable(${name} ${src})
      set_target_properties(${name} PROPERTIES CUDA_STANDARD 17)
      target_link_libraries(${name} PRIVATE bocqp_cuda)
    endforeach()
  endif()
endif()

if(BOCQP_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(BOCQP_BUILD_PYTHON)
  find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
  # scikit-build-core puts nanobind on CMAKE_PREFIX_PATH; plain cmake builds ask the interpreter.
  if(NOT SKBUILD)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
      OUTPUT_VARIABLE NB_DIR
      OUTPUT_STRIP_TRAILING_WHITESPACE
      COMMAND_ERROR_IS_FATAL ANY
    )
    list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
  endif()
  find_package(nanobind CONFIG REQUIRED)

  # The static libraries end up in a shared module.
  set_target_properties(bocqp_cpu PROPERTIES POSITION_INDEPENDENT_CODE ON)
  nanobind_add_module(_bocqp NB_STATIC bindings/module.cc
                      bindings/riccati_bindings.cc bindings/admm_bindings.cc
                      bindings/ipm_bindings.cc
  )
  target_include_directories(_bocqp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(_bocqp PRIVATE bocqp_cpu)
  target_compile_options(_bocqp PRIVATE -Wall -Wextra)
  if(BOCQP_ENABLE_CUDA)
    set_target_properties(bocqp_cuda PROPERTIES POSITION_INDEPENDENT_CODE ON)
    # bocqp_cuda links the static cudart, so it does not clash with the
    # libcudart that torch bundles.
    target_link_libraries(_bocqp PRIVATE bocqp_cuda)
  endif()
  install(TARGETS _bocqp LIBRARY DESTINATION bocqp)
endif()

# A wheel only carries the Python package.
if(NOT SKBUILD)
  install(TARGETS bocqp_cpu ARCHIVE DESTINATION lib)
  if(BOCQP_ENABLE_CUDA)
    install(TARGETS bocqp_cuda ARCHIVE DESTINATION lib)
  endif()
  install(DIRECTORY include/ DESTINATION include)
endif()
