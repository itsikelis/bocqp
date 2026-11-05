# doctest and OSQP (the reference solver) come from an installed package when
# find_package finds one, otherwise FetchContent downloads and builds them.
# -DFETCHCONTENT_TRY_FIND_PACKAGE_MODE=NEVER always downloads.
include(FetchContent)

FetchContent_Declare(
  doctest
  URL https://github.com/doctest/doctest/archive/refs/tags/v2.4.12.tar.gz
  FIND_PACKAGE_ARGS 2.4 CONFIG)
set(DOCTEST_WITH_TESTS OFF CACHE BOOL "" FORCE)
set(DOCTEST_NO_INSTALL ON CACHE BOOL "" FORCE)

FetchContent_Declare(
  osqp
  URL https://github.com/osqp/osqp/archive/refs/tags/v1.0.0.tar.gz
  FIND_PACKAGE_ARGS 1.0 CONFIG)
set(OSQP_BUILD_SHARED_LIB OFF CACHE BOOL "" FORCE)
set(OSQP_BUILD_DEMO_EXE OFF CACHE BOOL "" FORCE)
set(OSQP_BUILD_UNITTESTS OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(doctest osqp)
# OSQP's own build names the target osqpstatic; the installed package exports
# it as osqp::osqpstatic.
if(NOT TARGET osqp::osqpstatic)
  add_library(osqp::osqpstatic ALIAS osqpstatic)
endif()

add_executable(bsqp_tests main.cc test_admm_cpu.cc)
target_link_libraries(bsqp_tests PRIVATE bsqp_cpu doctest::doctest
                                         osqp::osqpstatic)
# Tests include their helpers as "tests/...", like the bindings.
target_include_directories(bsqp_tests PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_options(bsqp_tests PRIVATE -Wall -Wextra)

if(BSQP_ENABLE_CUDA)
  # Host C++ only: links bsqp_cuda, which brings BSQP_HAVE_CUDA and cudart.
  target_sources(bsqp_tests PRIVATE test_admm_cuda.cc)
  target_link_libraries(bsqp_tests PRIVATE bsqp_cuda)
endif()

add_test(NAME bsqp_tests COMMAND bsqp_tests)
