// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include "Test_Batched_Householder_Common.hpp"

#if defined(KOKKOSKERNELS_INST_FLOAT)
TEST_F(TestCategory, batched_scalar_teamvector_householder_float) {
  ::Test::Householder::test_batched_householder<TestDevice, float, KokkosBatched::Mode::TeamVector>();
}
#endif

#if defined(KOKKOSKERNELS_INST_DOUBLE)
TEST_F(TestCategory, batched_scalar_teamvector_householder_double) {
  ::Test::Householder::test_batched_householder<TestDevice, double, KokkosBatched::Mode::TeamVector>();
}
#endif

#if defined(KOKKOSKERNELS_INST_COMPLEX_FLOAT)
TEST_F(TestCategory, batched_scalar_teamvector_householder_scomplex) {
  ::Test::Householder::test_batched_householder<TestDevice, Kokkos::complex<float>, KokkosBatched::Mode::TeamVector>();
}
#endif

#if defined(KOKKOSKERNELS_INST_COMPLEX_DOUBLE)
TEST_F(TestCategory, batched_scalar_teamvector_householder_dcomplex) {
  ::Test::Householder::test_batched_householder<TestDevice, Kokkos::complex<double>, KokkosBatched::Mode::TeamVector>();
}
#endif
