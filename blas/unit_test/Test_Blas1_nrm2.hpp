// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>
#include <Kokkos_Random.hpp>
#include <KokkosBlas1_nrm2.hpp>
#include <KokkosKernels_TestUtils.hpp>

namespace Test {
template <class ViewTypeA, class Device>
void impl_test_nrm2(int N) {
  using ScalarA = typename ViewTypeA::value_type;
  using AT = KokkosKernels::ArithTraits<ScalarA>;

  TestUtils::view_stride_adapter<ViewTypeA> a("a", N);

  Kokkos::Random_XorShift64_Pool<typename Device::execution_space> rand_pool(13718);

  ScalarA randStart, randEnd;
  TestUtils::getRandomBounds(1.0, randStart, randEnd);
  Kokkos::fill_random(a.d_view, rand_pool, randStart, randEnd);

  Kokkos::deep_copy(a.h_base, a.d_base);

  double eps = TestUtils::selectEpsilonForScalarType<ScalarA>(1e-7, 2e-5, 0.1);

  typename AT::mag_type expected_result = 0;
  for (int i = 0; i < N; i++) {
    expected_result += AT::abs(a.h_view(i)) * AT::abs(a.h_view(i));
  }
  expected_result = KokkosKernels::ArithTraits<typename AT::mag_type>::sqrt(expected_result);

  typename AT::mag_type nonconst_result = KokkosBlas::nrm2(a.d_view);
  EXPECT_NEAR_KK(nonconst_result, expected_result, eps * expected_result);

  typename AT::mag_type const_result = KokkosBlas::nrm2(a.d_view_const);
  EXPECT_NEAR_KK(const_result, expected_result, eps * expected_result);
}

template <class ViewTypeA, class Device>
void impl_test_nrm2_mv(int N, int K) {
  typedef typename ViewTypeA::value_type ScalarA;
  typedef KokkosKernels::ArithTraits<ScalarA> AT;

  TestUtils::view_stride_adapter<ViewTypeA> a("A", N, K);

  Kokkos::Random_XorShift64_Pool<typename Device::execution_space> rand_pool(13718);

  ScalarA randStart, randEnd;
  TestUtils::getRandomBounds(1.0, randStart, randEnd);
  Kokkos::fill_random(a.d_view, rand_pool, randStart, randEnd);

  Kokkos::deep_copy(a.h_base, a.d_base);

  typename AT::mag_type* expected_result = new typename AT::mag_type[K];
  for (int j = 0; j < K; j++) {
    expected_result[j] = typename AT::mag_type();
    for (int i = 0; i < N; i++) {
      expected_result[j] += AT::abs(a.h_view(i, j)) * AT::abs(a.h_view(i, j));
    }
    expected_result[j] = KokkosKernels::ArithTraits<typename AT::mag_type>::sqrt(expected_result[j]);
  }

  double eps = TestUtils::selectEpsilonForScalarType<ScalarA>(1e-7, 2e-5, 0.1);

  Kokkos::View<typename AT::mag_type*, Kokkos::HostSpace> r("Dot::Result", K);

  KokkosBlas::nrm2(r, a.d_view);
  Kokkos::fence();
  for (int k = 0; k < K; k++) {
    typename AT::mag_type nonconst_result = r(k);
    EXPECT_NEAR_KK(nonconst_result, expected_result[k], eps * expected_result[k]);
  }

  KokkosBlas::nrm2(r, a.d_view_const);
  Kokkos::fence();
  for (int k = 0; k < K; k++) {
    typename AT::mag_type const_result = r(k);
    EXPECT_NEAR_KK(const_result, expected_result[k], eps * expected_result[k]);
  }

  delete[] expected_result;
}
}  // namespace Test

template <class Scalar, class Layout, class ExecSpace>
int test_nrm2(std::vector<std::pair<int, int>>& vector_lengths) {
  using view_type = Kokkos::View<Scalar*, Layout, ExecSpace>;
  for (auto pair : vector_lengths) Test::impl_test_nrm2<view_type, ExecSpace>(pair.first);

  const int Nbig = TestUtils::is_half_v<Scalar> ? 128 : 1024;
  Test::impl_test_nrm2<view_type, ExecSpace>(Nbig);
  // Test::impl_test_nrm2<view_type, ExecSpace>(132231);

#if (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
  using strided_view_type = Kokkos::View<Scalar*, Kokkos::LayoutStride, ExecSpace>;
  for (auto pair : vector_lengths) Test::impl_test_nrm2<strided_view_type, ExecSpace>(pair.first);
  Test::impl_test_nrm2<strided_view_type, ExecSpace>(Nbig);
  // Test::impl_test_nrm2<view_type, ExecSpace>(132231);
#endif

  return 1;
}

template <class Scalar, class Layout, class ExecSpace>
int test_nrm2_mv(std::vector<std::pair<int, int>>& vector_lengths) {
  const int Nbig = TestUtils::is_half_v<Scalar> ? 128 : 1024;
  using view_type = Kokkos::View<Scalar**, Layout, ExecSpace>;
  for (auto pair : vector_lengths) Test::impl_test_nrm2_mv<view_type, ExecSpace>(pair.first, pair.second);
  Test::impl_test_nrm2_mv<view_type, ExecSpace>(Nbig, 5);
  // Test::impl_test_nrm2_mv<view_type, ExecSpace>(132231,5);

#if (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
  using strided_view_type = Kokkos::View<Scalar**, Kokkos::LayoutStride, ExecSpace>;
  for (auto pair : vector_lengths) Test::impl_test_nrm2_mv<strided_view_type, ExecSpace>(pair.first, pair.second);
  Test::impl_test_nrm2_mv<strided_view_type, ExecSpace>(Nbig, 5);
  // Test::impl_test_nrm2_mv<view_type, ExecSpace>(132231,5);
#endif

  return 1;
}

TYPED_TEST(BLAS_Tests, nrm2) {
  Kokkos::Profiling::pushRegion("BLAS_Typed_Tests::nrm2");
  test_nrm2<typename TypeParam::scalar_type,
	    typename TypeParam::layout_type,
	    typename TypeParam::execution_space>(this->vector_lengths);
  Kokkos::Profiling::popRegion();
}

TYPED_TEST(BLAS_Tests, nrm2_mv) {
  Kokkos::Profiling::pushRegion("BLAS_Typed_Tests::nrm2");
  test_nrm2_mv<typename TypeParam::scalar_type,
	       typename TypeParam::layout_type,
	       typename TypeParam::execution_space>(this->vector_lengths);
  Kokkos::Profiling::popRegion();
}
