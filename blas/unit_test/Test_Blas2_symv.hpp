// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <stdexcept>
#include <vector>
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>
#include <Kokkos_Random.hpp>

#include <KokkosKernels_ArithTraits.hpp>
#include <KokkosBlas2_symv.hpp>

#include <KokkosKernels_TestUtils.hpp>

namespace Test {

// Call hemv if Hermitian is true, symv otherwise
template <bool Hermitian, class... Args>
void call_symv(const Args&... args) {
  if constexpr (Hermitian) {
    KokkosBlas::hemv(args...);
  } else {
    KokkosBlas::symv(args...);
  }
}

// Reference implementation, only reads the triangle of A selected by uplo. If
// Hermitian is true, the imaginary part of the diagonal is ignored.
template <bool Hermitian, class Scalar, class AMatrix, class XVector, class YVector>
void serial_symv(const char uplo, const Scalar alpha, const AMatrix& A, const XVector& X, const Scalar beta,
                 const YVector& Y) {
  using KAT_S       = KokkosKernels::ArithTraits<Scalar>;
  const int numRows = A.extent_int(0);
  const bool upper  = (uplo == 'U') || (uplo == 'u');

  for (int i = 0; i < numRows; ++i) {
    Y(i) = (beta == KAT_S::zero()) ? KAT_S::zero() : Scalar(beta * Y(i));
  }
  if (alpha == KAT_S::zero()) return;

  for (int i = 0; i < numRows; ++i) {
    const int jBegin = upper ? i : 0;
    const int jEnd   = upper ? numRows : i + 1;
    for (int j = jBegin; j < jEnd; ++j) {
      const Scalar a_ij = (Hermitian && i == j) ? Scalar(KAT_S::real(A(i, j))) : Scalar(A(i, j));
      const Scalar a_ji = Hermitian ? Scalar(KAT_S::conj(a_ij)) : a_ij;
      Y(i) += alpha * a_ij * X(j);
      if (i != j) Y(j) += alpha * a_ji * X(i);
    }
  }
}

// Small integer valued case for which the products are known. The two
// triangles of the matrix are different so that reading the wrong one, for
// instance because of the layout, makes the test fail.
template <bool Hermitian, class Scalar, class Layout, class Device>
void symv_analytic_test() {
  using execution_space = typename Device::execution_space;
  using mat_type        = Kokkos::View<Scalar**, Layout, Device>;
  using vec_type        = Kokkos::View<Scalar*, Layout, Device>;

  constexpr int numRows = 5;
  const int Avals[5][5] = {{4, -4, 0, -2, -2}, {2, -5, -1, -4, 5}, {0, 5, 5, 4, 3}, {3, 3, -1, 5, -4}, {5, 0, 0, 5, 4}};
  const int Xvals[numRows]      = {2, 0, -3, 3, -4};
  const int Yvals[numRows]      = {-4, 4, -1, -2, -5};
  const int AXlower[numRows]    = {-3, -2, -18, 4, 9};
  const int AXupper[numRows]    = {10, -37, -15, 15, -41};
  const std::vector<int> coeffs = {0, 1, 2, -3};

  execution_space space{};
  mat_type A("A", numRows, numRows);
  vec_type X("X", numRows), Y("Y", numRows);
  auto A_h = Kokkos::create_mirror_view(A);
  auto X_h = Kokkos::create_mirror_view(X);
  auto Y_h = Kokkos::create_mirror_view(Y);
  for (int i = 0; i < numRows; ++i) {
    X_h(i) = Scalar(Xvals[i]);
    for (int j = 0; j < numRows; ++j) A_h(i, j) = Scalar(Avals[i][j]);
  }
  Kokkos::deep_copy(A, A_h);
  Kokkos::deep_copy(X, X_h);

  for (const char* uplo : {"U", "u", "L", "l"}) {
    const int* AX = (uplo[0] == 'U' || uplo[0] == 'u') ? AXupper : AXlower;
    for (int alpha : coeffs) {
      for (int beta : coeffs) {
        for (int i = 0; i < numRows; ++i) Y_h(i) = Scalar(Yvals[i]);
        Kokkos::deep_copy(Y, Y_h);
        call_symv<Hermitian>(space, uplo, Scalar(alpha), A, X, Scalar(beta), Y);
        Kokkos::deep_copy(Y_h, Y);
        // Everything is a small integer: the results are exact
        for (int i = 0; i < numRows; ++i) {
          EXPECT_EQ(Y_h(i), Scalar(beta * Yvals[i] + alpha * AX[i]))
              << "uplo=" << uplo << ", alpha=" << alpha << ", beta=" << beta << ", row " << i;
        }
      }
    }
  }
}

// Same as above with complex values. The imaginary part of the diagonal is not
// zero, hemv should ignore it.
template <class Scalar, class Layout, class Device>
void hemv_analytic_test() {
  using execution_space = typename Device::execution_space;
  using mag_type        = typename KokkosKernels::ArithTraits<Scalar>::mag_type;
  using mat_type        = Kokkos::View<Scalar**, Layout, Device>;
  using vec_type        = Kokkos::View<Scalar*, Layout, Device>;

  const auto S = [](int re, int im) { return Scalar(mag_type(re), mag_type(im)); };

  constexpr int numRows    = 3;
  const Scalar Avals[3][3] = {
      {S(4, 7), S(1, -2), S(-3, 1)}, {S(2, 5), S(-1, 3), S(2, 2)}, {S(1, -4), S(3, -1), S(5, -6)}};
  const Scalar Xvals[numRows]   = {S(1, 2), S(-2, 1), S(3, -1)};
  const Scalar Yvals[numRows]   = {S(-4, 1), S(4, -3), S(-1, 2)};
  const Scalar AXupper[numRows] = {S(-4, 19), S(7, 7), S(12, -6)};
  const Scalar AXlower[numRows] = {S(12, 31), S(4, 8), S(19, -2)};
  const Scalar coeffs[]         = {S(0, 0), S(1, 0), S(2, -3)};

  execution_space space{};
  mat_type A("A", numRows, numRows);
  vec_type X("X", numRows), Y("Y", numRows);
  auto A_h = Kokkos::create_mirror_view(A);
  auto X_h = Kokkos::create_mirror_view(X);
  auto Y_h = Kokkos::create_mirror_view(Y);
  for (int i = 0; i < numRows; ++i) {
    X_h(i) = Xvals[i];
    for (int j = 0; j < numRows; ++j) A_h(i, j) = Avals[i][j];
  }
  Kokkos::deep_copy(A, A_h);
  Kokkos::deep_copy(X, X_h);

  const auto check = [&](const char* uplo, const Scalar alpha, const Scalar beta) {
    const Scalar* AX = (uplo[0] == 'U' || uplo[0] == 'u') ? AXupper : AXlower;
    Kokkos::deep_copy(Y_h, Y);
    for (int i = 0; i < numRows; ++i) {
      EXPECT_EQ(Y_h(i), Scalar(beta * Yvals[i] + alpha * AX[i]))
          << "uplo=" << uplo << ", alpha=" << alpha << ", beta=" << beta << ", row " << i;
    }
  };
  const auto resetY = [&]() {
    for (int i = 0; i < numRows; ++i) Y_h(i) = Yvals[i];
    Kokkos::deep_copy(Y, Y_h);
  };

  for (const char* uplo : {"U", "u", "L", "l"}) {
    for (Scalar alpha : coeffs) {
      for (Scalar beta : coeffs) {
        resetY();
        KokkosBlas::hemv(space, uplo, alpha, A, X, beta, Y);
        check(uplo, alpha, beta);
      }
    }

    // hemv is also available through the Hermitian parameter of symv
    resetY();
    KokkosBlas::symv<execution_space, mat_type, vec_type, vec_type, true>(space, uplo, coeffs[1], A, X, coeffs[1], Y);
    check(uplo, coeffs[1], coeffs[1]);
    resetY();
    KokkosBlas::symv<mat_type, vec_type, vec_type, true>(uplo, coeffs[1], A, X, coeffs[1], Y);
    check(uplo, coeffs[1], coeffs[1]);
  }
}

// Compare with the reference implementation using random values. The triangle
// that should not be referenced is filled with NaN.
template <bool Hermitian, class ViewTypeA, class ViewTypeX, class ViewTypeY, class Device>
void symv_test(const int numRows) {
  using execution_space = typename Device::execution_space;
  using Scalar          = typename ViewTypeA::non_const_value_type;
  using KAT_S           = KokkosKernels::ArithTraits<Scalar>;
  using mag_type        = typename KAT_S::mag_type;

  execution_space space{};
  TestUtils::view_stride_adapter<ViewTypeA> A("A", numRows, numRows);
  TestUtils::view_stride_adapter<ViewTypeX> X("X", numRows);
  TestUtils::view_stride_adapter<ViewTypeY> Y("Y", numRows);
  TestUtils::view_stride_adapter<ViewTypeY> Yini("Yini", numRows);
  Kokkos::View<Scalar*, Kokkos::HostSpace> Yref("Yref", numRows);

  // The entries are small enough for half precision not to overflow
  constexpr double maxVal = std::is_integral_v<mag_type> ? 10.0 : 1.0;
  Kokkos::Random_XorShift64_Pool<execution_space> rand_pool(13718);
  Scalar randStart, randEnd;
  TestUtils::getRandomBounds(maxVal, randStart, randEnd);
  Kokkos::fill_random(space, A.d_view, rand_pool, randStart, randEnd);
  Kokkos::fill_random(space, X.d_view, rand_pool, randStart, randEnd);
  Kokkos::fill_random(space, Yini.d_view, rand_pool, randStart, randEnd);
  space.fence();
  Kokkos::deep_copy(X.h_base, X.d_base);
  Kokkos::deep_copy(Yini.h_base, Yini.d_base);

  constexpr bool hasNan = !std::is_integral_v<mag_type>;
  std::vector<Scalar> coeffs{KAT_S::zero(), KAT_S::one(), Scalar(mag_type(3))};
  if constexpr (KAT_S::is_complex) coeffs.push_back(Scalar(mag_type(1), mag_type(-2)));

  // |alpha| and |beta| are at most 3, |a_ij| and |x_j| at most sqrt(2)*maxVal
  // The results are exact with integers.
  double tol = 0.0;
  if constexpr (!std::is_integral_v<mag_type>) {
    tol = 10.0 * (numRows + 1) * 3.0 * 2.0 * maxVal * maxVal *
          static_cast<double>(KokkosKernels::ArithTraits<mag_type>::eps());
  }

  for (char uplo : {'U', 'L'}) {
    Kokkos::fill_random(space, A.d_view, rand_pool, randStart, randEnd);
    space.fence();
    Kokkos::deep_copy(A.h_base, A.d_base);
    if constexpr (hasNan) {
      for (int i = 0; i < numRows; ++i) {
        for (int j = 0; j < numRows; ++j) {
          if (uplo == 'U' ? j < i : j > i) A.h_view(i, j) = KAT_S::nan();
        }
      }
      Kokkos::deep_copy(A.d_base, A.h_base);
    }

    const char uploStr[] = {uplo, '\0'};
    for (Scalar alpha : coeffs) {
      for (Scalar beta : coeffs) {
        Kokkos::deep_copy(Y.d_base, Yini.d_base);
        for (int i = 0; i < numRows; ++i) Yref(i) = Yini.h_view(i);
        serial_symv<Hermitian>(uplo, alpha, A.h_view, X.h_view, beta, Yref);

        // A and x can be passed with const or non-const values
        if (alpha == KAT_S::one()) {
          call_symv<Hermitian>(uploStr, alpha, A.d_view, X.d_view, beta, Y.d_view);
        } else {
          call_symv<Hermitian>(space, uploStr, alpha, A.d_view_const, X.d_view_const, beta, Y.d_view);
        }
        Kokkos::fence();
        Kokkos::deep_copy(Y.h_base, Y.d_base);

        int numErrors = 0;
        for (int i = 0; i < numRows; ++i) {
          // Written so that a NaN is an error
          if (!(static_cast<double>(KAT_S::abs(Scalar(Y.h_view(i) - Yref(i)))) <= tol)) ++numErrors;
        }
        EXPECT_EQ(numErrors, 0) << "uplo=" << uplo << ", N=" << numRows << ", alpha=" << alpha << ", beta=" << beta;
      }
    }

    // When beta is zero, y does not need to be initialized
    if constexpr (hasNan) {
      Kokkos::deep_copy(Yref, KAT_S::zero());
      serial_symv<Hermitian>(uplo, KAT_S::one(), A.h_view, X.h_view, KAT_S::zero(), Yref);
      for (Scalar alpha : {KAT_S::zero(), KAT_S::one()}) {
        Kokkos::deep_copy(Y.d_base, KAT_S::nan());
        call_symv<Hermitian>(space, uploStr, alpha, A.d_view, X.d_view, KAT_S::zero(), Y.d_view);
        space.fence();
        Kokkos::deep_copy(Y.h_base, Y.d_base);
        int numErrors = 0;
        for (int i = 0; i < numRows; ++i) {
          if (!(static_cast<double>(KAT_S::abs(Scalar(Y.h_view(i) - Scalar(alpha * Yref(i))))) <= tol)) ++numErrors;
        }
        EXPECT_EQ(numErrors, 0) << "NaN in y with beta=0, uplo=" << uplo << ", N=" << numRows << ", alpha=" << alpha;
      }
    }
  }
}

template <bool Hermitian, class Scalar, class Layout, class Device>
void symv_invalid_args_test() {
  Kokkos::View<Scalar**, Layout, Device> A("A", 4, 4), rectangular("rectangular", 4, 5);
  Kokkos::View<Scalar*, Layout, Device> x("x", 4), y("y", 4), tooLong("too long", 5);
  const Scalar one = KokkosKernels::ArithTraits<Scalar>::one();

  EXPECT_THROW(call_symv<Hermitian>("N", one, A, x, one, y), std::runtime_error);
  EXPECT_THROW(call_symv<Hermitian>("U", one, rectangular, x, one, y), std::runtime_error);
  EXPECT_THROW(call_symv<Hermitian>("U", one, A, tooLong, one, y), std::runtime_error);
  EXPECT_THROW(call_symv<Hermitian>("U", one, A, x, one, tooLong), std::runtime_error);
}

}  // namespace Test

template <bool Hermitian, class Scalar, class Layout, class Device>
void test_symv_layout() {
  using mat_type = Kokkos::View<Scalar**, Layout, Device>;
  using vec_type = Kokkos::View<Scalar*, Layout, Device>;

  Test::symv_analytic_test<Hermitian, Scalar, Layout, Device>();
  if constexpr (Hermitian && KokkosKernels::ArithTraits<Scalar>::is_complex) {
    Test::hemv_analytic_test<Scalar, Layout, Device>();
  }
  Test::symv_invalid_args_test<Hermitian, Scalar, Layout, Device>();
  for (int numRows : {0, 1, 17, 132, 1023}) {
    Test::symv_test<Hermitian, mat_type, vec_type, vec_type, Device>(numRows);
  }
}

template <bool Hermitian, class Scalar, class Device>
void test_symv() {
#if defined(KOKKOSKERNELS_INST_LAYOUTLEFT) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
  test_symv_layout<Hermitian, Scalar, Kokkos::LayoutLeft, Device>();
#endif

#if defined(KOKKOSKERNELS_INST_LAYOUTRIGHT) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
  test_symv_layout<Hermitian, Scalar, Kokkos::LayoutRight, Device>();
#endif

#if !defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS)
  // Strided vectors, then a strided matrix
  using mat_ll     = Kokkos::View<Scalar**, Kokkos::LayoutLeft, Device>;
  using mat_stride = Kokkos::View<Scalar**, Kokkos::LayoutStride, Device>;
  using vec_ll     = Kokkos::View<Scalar*, Kokkos::LayoutLeft, Device>;
  using vec_stride = Kokkos::View<Scalar*, Kokkos::LayoutStride, Device>;
  Test::symv_test<Hermitian, mat_ll, vec_stride, vec_ll, Device>(132);
  Test::symv_test<Hermitian, mat_ll, vec_ll, vec_stride, Device>(132);
  Test::symv_test<Hermitian, mat_stride, vec_stride, vec_stride, Device>(132);
#endif
}

#if defined(KOKKOSKERNELS_INST_HALF) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS) && !KOKKOS_HALF_T_IS_FLOAT)
TEST_F(TestCategory, symv_half) { test_symv<false, Kokkos::Experimental::half_t, TestDevice>(); }
TEST_F(TestCategory, hemv_half) { test_symv<true, Kokkos::Experimental::half_t, TestDevice>(); }
#endif

#if defined(KOKKOSKERNELS_INST_FLOAT) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
TEST_F(TestCategory, symv_float) { test_symv<false, float, TestDevice>(); }
TEST_F(TestCategory, hemv_float) { test_symv<true, float, TestDevice>(); }
#endif

#if defined(KOKKOSKERNELS_INST_DOUBLE) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
TEST_F(TestCategory, symv_double) { test_symv<false, double, TestDevice>(); }
TEST_F(TestCategory, hemv_double) { test_symv<true, double, TestDevice>(); }
#endif

#if defined(KOKKOSKERNELS_INST_COMPLEX_FLOAT) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
TEST_F(TestCategory, symv_complex_float) { test_symv<false, Kokkos::complex<float>, TestDevice>(); }
TEST_F(TestCategory, hemv_complex_float) { test_symv<true, Kokkos::complex<float>, TestDevice>(); }
#endif

#if defined(KOKKOSKERNELS_INST_COMPLEX_DOUBLE) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
TEST_F(TestCategory, symv_complex_double) { test_symv<false, Kokkos::complex<double>, TestDevice>(); }
TEST_F(TestCategory, hemv_complex_double) { test_symv<true, Kokkos::complex<double>, TestDevice>(); }
#endif

#if defined(KOKKOSKERNELS_INST_INT) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
TEST_F(TestCategory, symv_int) { test_symv<false, int, TestDevice>(); }
TEST_F(TestCategory, hemv_int) { test_symv<true, int, TestDevice>(); }
#endif
