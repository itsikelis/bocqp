cmake_minimum_required(VERSION 3.22)
project(diffsqp LANGUAGES CXX)

option(DIFFSQP_ENABLE_CUDA "Build the CUDA backend" ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python 3.8 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_VARIABLE NB_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)
find_package(OpenMP REQUIRED)
find_package(Eigen3 3.4 REQUIRED NO_MODULE)

nanobind_add_module(_diffsqp src/bindings.cpp src/cpu/riccati_cpu.cpp)
target_include_directories(_diffsqp PRIVATE include)
target_link_libraries(_diffsqp PRIVATE OpenMP::OpenMP_CXX Eigen3::Eigen)
# Parallelism is over the batch; keep Eigen itself single-threaded.
target_compile_definitions(_diffsqp PRIVATE EIGEN_DONT_PARALLELIZE)
target_compile_options(_diffsqp PRIVATE -Wall -Wextra)

if(DIFFSQP_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(diffsqp_cuda STATIC src/cuda/riccati_cuda.cu)
  target_include_directories(diffsqp_cuda PUBLIC include)
  set_target_properties(diffsqp_cuda PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 17)
  target_link_libraries(diffsqp_cuda PUBLIC CUDA::cudart)
  target_link_libraries(_diffsqp PRIVATE diffsqp_cuda)
  target_compile_definitions(_diffsqp PRIVATE DIFFSQP_HAVE_CUDA)
endif()

# Drop the module next to the Python package so PYTHONPATH=python just works.
set_target_properties(_diffsqp PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/diffsqp")
