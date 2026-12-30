kokkoskernels_include_directories(${CMAKE_BINARY_DIR}/test_common)
kokkoskernels_include_directories(REQUIRED_DURING_INSTALLATION_TESTING ${PACKAGE_SOURCE_DIR}/test_common)

kokkoskernels_include_directories(${CMAKE_CURRENT_BINARY_DIR})
kokkoskernels_include_directories(REQUIRED_DURING_INSTALLATION_TESTING ${CMAKE_CURRENT_SOURCE_DIR})

#####################
#                   #
# Define unit-tests #
#                   #
#####################

set(TEST_TYPE_COMBOS "")
foreach(EXEC IN LISTS EXEC_SPACES)
  foreach(LAYOUT IN LISTS LAYOUTS)
    foreach(SCALAR IN LISTS FLOATS)
      string(APPEND TEST_TYPE_COMBOS "test_types_combination<${${SCALAR}_CPP_TYPE}, ${${LAYOUT}_CPP_TYPE}, ${${EXEC}_CPP_TYPE}>, ")
    endforeach()
  endforeach()
endforeach()
string(REGEX REPLACE "..$" "" TEST_TYPE_COMBOS ${TEST_TYPE_COMBOS})

configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/Test_Blas_Types.h.in"
    "${CMAKE_CURRENT_BINARY_DIR}/Test_Blas_Types.h"
    @ONLY
)

set(TEST_MAIN ${PACKAGE_SOURCE_DIR}/test_common/Test_Main.cpp)

kokkoskernels_add_unit_test(
  blas_typed
  SOURCES ${TEST_MAIN} Test_Blas_Level1.cpp
  COMPONENTS blas)

#####################
#                   #
# Add GPU backends  #
#                   #
#####################
set(TEST_MAIN ${PACKAGE_SOURCE_DIR}/test_common/Test_Main.cpp)
if(KOKKOS_ENABLE_CUDA)
  kokkoskernels_add_unit_test(
    blas_cuda
    SOURCES ${TEST_MAIN} backends/Test_Cuda_Blas.cpp
    COMPONENTS blas)
endif()

if(KOKKOS_ENABLE_HIP)
  kokkoskernels_add_unit_test(
    blas_hip
    SOURCES ${TEST_MAIN} backends/Test_HIP_Blas.cpp
    COMPONENTS blas)
endif()

if(KOKKOS_ENABLE_SYCL)
  kokkoskernels_add_unit_test(
    blas_sycl
    SOURCES ${TEST_MAIN} backends/Test_SYCL_Blas.cpp
    COMPONENTS blas)
endif()



#####################
#                   #
# Add CPU backends  #
#                   #
#####################
if(KOKKOS_ENABLE_SERIAL)
  kokkoskernels_add_unit_test(
    blas_serial
    SOURCES ${TEST_MAIN} backends/Test_Serial_Blas.cpp
    COMPONENTS blas)
endif()

if(KOKKOS_ENABLE_OPENMP)
  kokkoskernels_add_unit_test(
    blas_openmp
    SOURCES ${TEST_MAIN} backends/Test_OpenMP_Blas.cpp
    COMPONENTS blas)
endif()

if(KOKKOS_ENABLE_THREADS)
  kokkoskernels_add_unit_test(
    blas_threads
    SOURCES ${TEST_MAIN} backends/Test_Threads_Blas.cpp
    COMPONENTS blas)
endif()
