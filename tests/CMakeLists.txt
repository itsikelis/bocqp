# doctest and OSQP (the reference solver) come from an installed package when
# find_package finds one, otherwise FetchContent downloads and builds them.
# -DFETCHCONTENT_TRY_FIND_PACKAGE_MODE=NEVER always downloads.
include(FetchContent)

FetchContent_Declare(
  doctest
  URL https://github.com/doctest/doctest/archive/refs/tags/v2.4.12.tar.gz
  FIND_PACKAGE_ARGS 2.4 CONFIG
)
set(DOCTEST_WITH_TESTS OFF CACHE BOOL "" FORCE)
set(DOCTEST_NO_INSTALL ON CACHE BOOL "" FORCE)

FetchContent_Declare(
  osqp
  URL https://github.com/osqp/osqp/archive/refs/tags/v1.0.0.tar.gz
  FIND_PACKAGE_ARGS 1.0 CONFIG
)
set(OSQP_BUILD_SHARED_LIB OFF CACHE BOOL "" FORCE)
set(OSQP_BUILD_DEMO_EXE OFF CACHE BOOL "" FORCE)
set(OSQP_BUILD_UNITTESTS OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(doctest osqp)
# OSQP's own build names the target osqpstatic; the installed package exports
# it as osqp::osqpstatic.
if(NOT TARGET osqp::osqpstatic)
  add_library(osqp::osqpstatic ALIAS osqpstatic)
endif()

add_executable(
  bocqp_tests
  main.cc
  test_riccati_cpu.cc
  test_admm_cpu.cc
  test_ipm_cpu.cc
)
target_link_libraries(
  bocqp_tests
  PRIVATE bocqp_cpu doctest::doctest osqp::osqpstatic
)
# Tests include their helpers as "tests/...", like the bindings.
target_include_directories(bocqp_tests PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_options(bocqp_tests PRIVATE -Wall -Wextra)

if(BOCQP_ENABLE_CUDA)
  # Host C++ only: links bocqp_cuda, which brings BOCQP_HAVE_CUDA and cudart.
  target_sources(
    bocqp_tests
    PRIVATE test_riccati_cuda.cc test_admm_cuda.cc test_ipm_cuda.cc
  )
  target_link_libraries(bocqp_tests PRIVATE bocqp_cuda)
endif()

add_test(NAME bocqp_tests COMMAND bocqp_tests)
