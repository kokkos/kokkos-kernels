// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef TEST_BLAS_LEVEL1_CPP
#define TEST_BLAS_LEVEL1_CPP

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>
#include <KokkosKernels_config.h>

#if defined(KOKKOSKERNELS_TEST_ETI_ONLY) && !defined(KOKKOSKERNELS_ETI_ONLY)
#define KOKKOSKERNELS_ETI_ONLY
#endif
template <typename T>
class BLAS_Tests : public ::testing::Test {
 protected:
  static void SetUpTestCase() {}

  static void TearDownTestCase() {}

  std::vector<std::pair<int, int>> vector_lengths{{0, 5}, {13, 5}, {789, 1}};
};

#include <Test_Blas_Types.h>

TYPED_TEST_SUITE(BLAS_Tests, type_combos);

#include "Test_Blas1_nrm2.hpp"

#endif  // TEST_BLAS_LEVEL1_CPP
