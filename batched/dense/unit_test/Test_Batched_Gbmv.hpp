// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
/// \author Yuuichi Asahi (yuuichi.asahi@cea.fr)
#include <concepts>
#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>
#include <Kokkos_Random.hpp>
#include <KokkosBatched_Util.hpp>
#include <KokkosBatched_Gbmv.hpp>
#include "KokkosKernels_TestUtils.hpp"

using namespace KokkosBatched;

namespace Test {
namespace Gbmv {

template <typename T, typename M>
struct ParamTag {
  using trans = T;
  using mode  = M;
};

template <typename DeviceType, typename AlphaType, typename AViewType, typename XViewType, typename BetaType,
          typename YViewType, typename ParamTagType>
struct Functor_BatchedGbmv {
  using execution_space = typename DeviceType::execution_space;
  using member_type     = typename Kokkos::TeamPolicy<execution_space>::member_type;
  using ArgMode         = typename ParamTagType::mode;
  using ArgTrans        = typename ParamTagType::trans;

  AViewType m_A;
  XViewType m_x;
  YViewType m_y;
  AlphaType m_alpha;
  BetaType m_beta;
  int m_kl, m_ku;

  Functor_BatchedGbmv(const AlphaType alpha, const AViewType &A, const XViewType &x, const BetaType beta,
                      const YViewType &y, const int kl, const int ku)
      : m_A(A), m_x(x), m_y(y), m_alpha(alpha), m_beta(beta), m_kl(kl), m_ku(ku) {}

  KOKKOS_INLINE_FUNCTION
  void operator()(const member_type &member, int &info) const {
    const int k = member.league_rank();

    auto sub_A = Kokkos::subview(m_A, k, Kokkos::ALL(), Kokkos::ALL());
    auto sub_x = Kokkos::subview(m_x, k, Kokkos::ALL());
    auto sub_y = Kokkos::subview(m_y, k, Kokkos::ALL());

    if constexpr (std::same_as<ArgMode, KokkosBatched::Mode::Serial>) {
      Kokkos::single(Kokkos::PerTeam(member), [&]() {
        info += KokkosBatched::SerialGbmv<ArgTrans>::invoke(m_alpha, sub_A, sub_x, m_beta, sub_y, m_kl, m_ku);
      });
    } else if constexpr (std::same_as<ArgMode, KokkosBatched::Mode::Team>) {
      const int r = KokkosBatched::TeamGbmv<member_type, ArgTrans>::invoke(member, m_alpha, sub_A, sub_x, m_beta, sub_y,
                                                                           m_kl, m_ku);
      // Count the return value once per team
      Kokkos::single(Kokkos::PerTeam(member), [&]() { info += r; });
    } else if constexpr (std::same_as<ArgMode, KokkosBatched::Mode::TeamVector>) {
      const int r = KokkosBatched::TeamVectorGbmv<member_type, ArgTrans>::invoke(member, m_alpha, sub_A, sub_x, m_beta,
                                                                                 sub_y, m_kl, m_ku);
      // Count the return value once per team
      Kokkos::single(Kokkos::PerTeam(member), [&]() { info += r; });
    }
  }

  inline int run() {
    using value_type        = typename AViewType::non_const_value_type;
    std::string name_region = std::same_as<ArgMode, KokkosBatched::Mode::Serial> ? "KokkosBatched::Test::SerialGbmv"
                              : std::same_as<ArgMode, KokkosBatched::Mode::Team>
                                  ? "KokkosBatched::Test::TeamGbmv"
                                  : "KokkosBatched::Test::TeamVectorGbmv";
    const std::string name_value_type = KokkosKernels::ArithTraits<value_type>::name();
    std::string name                  = name_region + name_value_type;
    int info_sum                      = 0;
    Kokkos::Profiling::pushRegion(name.c_str());
    const int league_size = m_A.extent_int(0);
    using policy_type     = Kokkos::TeamPolicy<execution_space>;
    // Use vector length > 1 (if supported) to test the nested parallelism (ThreadVectorRange) in Team mode
    const int vector_length = std::same_as<ArgMode, KokkosBatched::Mode::Serial>
                                  ? 1
                                  : Kokkos::min(8, static_cast<int>(policy_type::vector_length_max()));
    policy_type policy(league_size, Kokkos::AUTO, vector_length);
    Kokkos::parallel_reduce(name.c_str(), policy, *this, info_sum);
    Kokkos::Profiling::popRegion();
    return info_sum;
  }
};

template <typename DeviceType, typename ParamTagType, typename ScalarType, typename AViewType, typename XViewType,
          typename YViewType>
int run_gbmv(const ScalarType alpha, const AViewType &A, const XViewType &x, const ScalarType beta, const YViewType &y,
             const int kl, const int ku) {
  auto info = Functor_BatchedGbmv<DeviceType, ScalarType, AViewType, XViewType, ScalarType, YViewType, ParamTagType>(
                  alpha, A, x, beta, y, kl, ku)
                  .run();
  Kokkos::fence();
  return info;
}

/// \brief Host reference of y := alpha*op(A)*x + beta*y with a batched dense matrix A (Nb x m x n)
/// following the BLAS semantics (quick return if m == 0 or n == 0, y is not read if beta == 0)
template <typename ArgTrans, typename ScalarType, typename HostAViewType, typename HostXViewType,
          typename HostYViewType>
void gbmv_reference(const ScalarType alpha, const HostAViewType &A, const HostXViewType &x, const ScalarType beta,
                    const HostYViewType &y) {
  using ats              = KokkosKernels::ArithTraits<ScalarType>;
  const int Nb           = A.extent_int(0);
  const int m            = A.extent_int(1);
  const int n            = A.extent_int(2);
  constexpr bool notrans = std::same_as<ArgTrans, KokkosBatched::Trans::NoTranspose>;
  const int lenx = notrans ? n : m, leny = notrans ? m : n;
  if (m == 0 || n == 0) return;

  for (int ib = 0; ib < Nb; ib++) {
    for (int r = 0; r < leny; r++) {
      ScalarType sum(0);
      for (int c = 0; c < lenx; c++) {
        ScalarType a = notrans ? A(ib, r, c) : A(ib, c, r);
        if constexpr (std::same_as<ArgTrans, KokkosBatched::Trans::ConjTranspose>) a = ats::conj(a);
        sum += a * x(ib, c);
      }
      y(ib, r) = beta == ScalarType(0) ? ScalarType(alpha * sum) : ScalarType(alpha * sum + beta * y(ib, r));
    }
  }
}

/// \brief Implementation details of batched gbmv analytical test
///        to confirm y := alpha*op( A )*x + beta*y is computed correctly
///        alpha = 1.5, beta = 1.2, kl = 2, ku = 2
///        3x4 matrix               4x4 matrix               5x4 matrix
///        A: [[1, -3, -2,  0],     A: [[1, -3, -2,  0],     A: [[1, -3, -2,  0],
///            [3,  3, -1, -2],         [3,  3, -1, -2],         [3,  3, -1, -2],
///            [2,  1,  9,  5]]         [2,  1,  9,  5],         [2,  1,  9,  5],
///                                     [0,  2, -5, 27]]         [0,  2, -5, 27],
///                                                              [0,  0,  2,  3]]
///
///        In band storage (lda = kl + ku + 1 = 5), * is not referenced (set to NaN in the test)
///        AB: [[*,  *, -2, -2],    AB: [[*,  *, -2, -2],    AB: [[*,  *, -2, -2],
///             [*, -3, -1,  5],         [*, -3, -1,  5],         [*, -3, -1,  5],
///             [1,  3,  9,  *],         [1,  3,  9, 27],         [1,  3,  9, 27],
///             [3,  1,  *,  *],         [3,  1, -5,  *],         [3,  1, -5,  3],
///             [2,  *,  *,  *]]         [2,  2,  *,  *]]         [2,  2,  2,  *]]
///
///        NoTranspose: x = [1, 2, 3, 4], y = [5, 6, ..., m+4]
///        Ref: [-10.5 4.2 84.9]   Ref: [-10.5 4.2 84.9 155.1]   Ref: [-10.5 4.2 84.9 155.1 37.8]
///
///        Transpose / ConjTranspose: x = [1, 2, ..., m], y = [5, 6, 7, 8]
///        Ref: [25.5 16.2 42.9 26.1]   Ref: [25.5 28.2 12.9 188.1]   Ref: [25.5 28.2 27.9 210.6]
///
/// \param[in] Nb Batch size of matrices
template <typename DeviceType, typename ScalarType, typename LayoutType, typename ParamTagType>
void impl_test_batched_gbmv_analytical(const std::size_t Nb) {
  using ats               = typename KokkosKernels::ArithTraits<ScalarType>;
  using RealType          = typename ats::mag_type;
  using View2DType        = Kokkos::View<ScalarType **, LayoutType, DeviceType>;
  using StridedView2DType = Kokkos::View<ScalarType **, Kokkos::LayoutStride, DeviceType>;
  using View3DType        = Kokkos::View<ScalarType ***, LayoutType, DeviceType>;
  using ArgTrans          = typename ParamTagType::trans;

  constexpr bool notrans = std::same_as<ArgTrans, KokkosBatched::Trans::NoTranspose>;
  constexpr int kl = 2, ku = 2, ldab = kl + ku + 1, N = 4;
  const ScalarType alpha = 1.5, beta = 1.2;
  const RealType eps = 1.0e2 * ats::epsilon();

  // Band entries {row in AB, column, value}: rows 0-2 of the matrix, then the entries added by rows 3 and 4
  struct BandEntry {
    int r, c;
    double v;
  };
  const BandEntry rows012[] = {{0, 2, -2}, {0, 3, -2}, {1, 1, -3}, {1, 2, -1}, {1, 3, 5}, {2, 0, 1},
                               {2, 1, 3},  {2, 2, 9},  {3, 0, 3},  {3, 1, 1},  {4, 0, 2}};
  const BandEntry row3[]    = {{2, 3, 27}, {3, 2, -5}, {4, 1, 2}};
  const BandEntry row4[]    = {{3, 3, 3}, {4, 2, 2}};

  const double ref_n[3][5] = {{-10.5, 4.2, 84.9}, {-10.5, 4.2, 84.9, 155.1}, {-10.5, 4.2, 84.9, 155.1, 37.8}};
  const double ref_t[3][4] = {{25.5, 16.2, 42.9, 26.1}, {25.5, 28.2, 12.9, 188.1}, {25.5, 28.2, 27.9, 210.6}};

  for (int icase = 0; icase < 3; icase++) {
    const int m    = 3 + icase;
    const int lenx = notrans ? N : m, leny = notrans ? m : N;

    View3DType AB("AB", Nb, ldab, N);
    View2DType x("x", Nb, lenx), y("y", Nb, leny);

    // Testing incx argument with strided views
    const std::size_t inc = 2;
    Kokkos::LayoutStride layout_x{Nb, inc, static_cast<std::size_t>(lenx), Nb * inc},
        layout_y{Nb, inc, static_cast<std::size_t>(leny), Nb * inc};
    StridedView2DType x_s("x_s", layout_x), y_s("y_s", layout_y);

    auto h_AB = Kokkos::create_mirror_view(AB);
    auto h_x  = Kokkos::create_mirror_view(x);
    auto h_y  = Kokkos::create_mirror_view(y);

    // Elements outside the band must not be referenced
    Kokkos::deep_copy(h_AB, ats::nan());
    for (std::size_t ib = 0; ib < Nb; ib++) {
      for (const auto &e : rows012) h_AB(ib, e.r, e.c) = static_cast<ScalarType>(e.v);
      if (m > 3)
        for (const auto &e : row3) h_AB(ib, e.r, e.c) = static_cast<ScalarType>(e.v);
      if (m > 4)
        for (const auto &e : row4) h_AB(ib, e.r, e.c) = static_cast<ScalarType>(e.v);
      for (int i = 0; i < lenx; i++) h_x(ib, i) = static_cast<ScalarType>(i + 1);
      for (int i = 0; i < leny; i++) h_y(ib, i) = static_cast<ScalarType>(i + 5);
    }

    Kokkos::deep_copy(AB, h_AB);
    Kokkos::deep_copy(x, h_x);
    Kokkos::deep_copy(y, h_y);
    Kokkos::deep_copy(x_s, x);
    Kokkos::deep_copy(y_s, y);

    auto info = run_gbmv<DeviceType, ParamTagType>(alpha, AB, x, beta, y, kl, ku);
    EXPECT_EQ(info, 0);

    // With strided views
    info = run_gbmv<DeviceType, ParamTagType>(alpha, AB, x_s, beta, y_s, kl, ku);
    EXPECT_EQ(info, 0);

    // Check if y:= alpha*op( A )*x + beta*y
    View2DType y_s_copy("y_s_copy", Nb, leny);
    Kokkos::deep_copy(y_s_copy, y_s);
    auto h_y_out   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, y);
    auto h_y_s_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, y_s_copy);
    for (std::size_t ib = 0; ib < Nb; ib++) {
      for (int i = 0; i < leny; i++) {
        const ScalarType ref = static_cast<ScalarType>(notrans ? ref_n[icase][i] : ref_t[icase][i]);
        EXPECT_NEAR_KK(h_y_out(ib, i), ref, eps);
        EXPECT_NEAR_KK(h_y_s_out(ib, i), ref, eps);
      }
    }
  }
}

/// \brief Implementation details of batched gbmv test
///        Compares against a dense reference for random band matrices.
///        Also checks that beta == 0 does not read y, alpha == 0 does not read A and x,
///        and elements outside the band are not referenced (they are set to NaN).
///
/// \param[in] Nb Batch size of matrices
/// \param[in] m Number of rows of matrix A
/// \param[in] n Number of columns of matrix A
/// \param[in] kl Number of subdiagonals of matrix A
/// \param[in] ku Number of superdiagonals of matrix A
/// \param[in] lda_pad Extra leading dimension of the band storage (lda = kl + ku + 1 + lda_pad)
template <typename DeviceType, typename ScalarType, typename LayoutType, typename ParamTagType>
void impl_test_batched_gbmv(const int Nb, const int m, const int n, const int kl, const int ku, const int lda_pad) {
  using ats        = typename KokkosKernels::ArithTraits<ScalarType>;
  using RealType   = typename ats::mag_type;
  using View2DType = Kokkos::View<ScalarType **, LayoutType, DeviceType>;
  using View3DType = Kokkos::View<ScalarType ***, LayoutType, DeviceType>;
  using ArgTrans   = typename ParamTagType::trans;

  constexpr bool notrans = std::same_as<ArgTrans, KokkosBatched::Trans::NoTranspose>;
  const int lenx = notrans ? n : m, leny = notrans ? m : n;
  const int ldab = kl + ku + 1 + lda_pad;

  View3DType tmp_A("tmp_A", Nb, m, n), AB("AB", Nb, ldab, n), AB_nan("AB_nan", Nb, ldab, n);
  View2DType x("x", Nb, lenx), x_nan("x_nan", Nb, lenx), y("y", Nb, leny), y_nan("y_nan", Nb, leny);

  // Create a random matrix A, x and y
  using execution_space = typename DeviceType::execution_space;
  Kokkos::Random_XorShift64_Pool<execution_space> rand_pool(13718);
  ScalarType randStart, randEnd;

  KokkosKernels::Impl::getRandomBounds(1.0, randStart, randEnd);
  Kokkos::fill_random(tmp_A, rand_pool, randStart, randEnd);
  Kokkos::fill_random(x, rand_pool, randStart, randEnd);
  Kokkos::fill_random(y, rand_pool, randStart, randEnd);
  Kokkos::deep_copy(AB_nan, ats::nan());
  Kokkos::deep_copy(x_nan, ats::nan());
  Kokkos::deep_copy(y_nan, ats::nan());

  // Band storage AB(ku + i - j, j) = A(i, j), elements outside the band are NaN
  // Dense A (zero outside the band) used for the reference
  auto h_tmp_A = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, tmp_A);
  auto h_AB    = Kokkos::create_mirror_view(Kokkos::HostSpace{}, AB);
  Kokkos::View<ScalarType ***, Kokkos::LayoutRight, Kokkos::HostSpace> h_A("h_A", Nb, m, n);
  Kokkos::deep_copy(h_AB, ats::nan());
  for (int ib = 0; ib < Nb; ib++) {
    for (int j = 0; j < n; j++) {
      for (int i = Kokkos::max(0, j - ku); i <= Kokkos::min(m - 1, j + kl); i++) {
        h_AB(ib, ku + i - j, j) = h_tmp_A(ib, i, j);
        h_A(ib, i, j)           = h_tmp_A(ib, i, j);
      }
    }
  }
  Kokkos::deep_copy(AB, h_AB);

  auto h_x      = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, x);
  auto h_y_init = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, y);

  const RealType eps = 1.0e2 * ats::epsilon();
  const ScalarType alpha(1.5), beta(1.2), zero(0);

  auto check = [&](const char *label, const ScalarType a, const auto &AB_in, const auto &x_in, const ScalarType b,
                   const auto &y_in) {
    View2DType y_out("y_out", Nb, leny);
    Kokkos::deep_copy(y_out, y_in);
    // Always allocate, so that the reference does not overwrite y_in on host backends
    auto h_y_ref = Kokkos::create_mirror(Kokkos::HostSpace{}, y_in);
    Kokkos::deep_copy(h_y_ref, y_in);

    auto info = run_gbmv<DeviceType, ParamTagType>(a, AB_in, x_in, b, y_out, kl, ku);
    EXPECT_EQ(info, 0) << label;

    gbmv_reference<ArgTrans>(a, h_A, h_x, b, h_y_ref);
    auto h_y_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, y_out);
    for (int ib = 0; ib < Nb; ib++) {
      for (int i = 0; i < leny; i++) {
        EXPECT_NEAR_KK(h_y_out(ib, i), h_y_ref(ib, i), eps)
            << label << ": m = " << m << ", n = " << n << ", kl = " << kl << ", ku = " << ku << ", lda = " << ldab
            << ", ib = " << ib << ", i = " << i;
      }
    }
  };

  // Check if y := alpha*op( A )*x + beta*y
  check("alpha != 0, beta != 0", alpha, AB, x, beta, y);

  // Quick return (m == 0 or n == 0) leaves y unchanged, so NaN inputs are only used otherwise
  if (m > 0 && n > 0) {
    // beta == 0: y must not be read
    check("beta == 0, y = NaN", alpha, AB, x, zero, y_nan);

    // alpha == 0: A and x must not be read
    check("alpha == 0, A = x = NaN", zero, AB_nan, x_nan, beta, y);

    // alpha == 0 and beta == 0: y = 0
    check("alpha == 0, beta == 0", zero, AB_nan, x_nan, zero, y_nan);
  }
}

}  // namespace Gbmv
}  // namespace Test

template <typename DeviceType, typename ScalarType, typename LayoutType, typename ParamTagType>
void test_batched_gbmv_layout() {
  Test::Gbmv::impl_test_batched_gbmv_analytical<DeviceType, ScalarType, LayoutType, ParamTagType>(1);
  Test::Gbmv::impl_test_batched_gbmv_analytical<DeviceType, ScalarType, LayoutType, ParamTagType>(2);
  const int sizes[] = {0, 1, 3, 5, 8};
  const int bands[] = {0, 1, 3};
  for (int m : sizes) {
    for (int n : sizes) {
      for (int kl : bands) {
        for (int ku : bands) {
          for (int lda_pad = 0; lda_pad < 2; lda_pad++) {
            Test::Gbmv::impl_test_batched_gbmv<DeviceType, ScalarType, LayoutType, ParamTagType>(2, m, n, kl, ku,
                                                                                                 lda_pad);
          }
        }
      }
    }
  }
}

template <typename DeviceType, typename ScalarType, typename ParamTagType>
int test_batched_gbmv() {
#if defined(KOKKOSKERNELS_INST_LAYOUTLEFT)
  {
    using LayoutType = Kokkos::LayoutLeft;
    test_batched_gbmv_layout<DeviceType, ScalarType, LayoutType, ParamTagType>();
  }
#endif
#if defined(KOKKOSKERNELS_INST_LAYOUTRIGHT)
  {
    using LayoutType = Kokkos::LayoutRight;
    test_batched_gbmv_layout<DeviceType, ScalarType, LayoutType, ParamTagType>();
  }
#endif

  return 0;
}

#if defined(KOKKOSKERNELS_INST_FLOAT)
TEST_F(TestCategory, test_batched_serial_gbmv_n_float) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::NoTranspose, KokkosBatched::Mode::Serial>;
  test_batched_gbmv<TestDevice, float, param_tag_type>();
}
TEST_F(TestCategory, test_batched_serial_gbmv_t_float) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::Transpose, KokkosBatched::Mode::Serial>;
  test_batched_gbmv<TestDevice, float, param_tag_type>();
}
TEST_F(TestCategory, test_batched_serial_gbmv_c_float) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::ConjTranspose, KokkosBatched::Mode::Serial>;
  test_batched_gbmv<TestDevice, float, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_gbmv_n_float) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::NoTranspose, KokkosBatched::Mode::Team>;
  test_batched_gbmv<TestDevice, float, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_gbmv_t_float) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::Transpose, KokkosBatched::Mode::Team>;
  test_batched_gbmv<TestDevice, float, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_gbmv_c_float) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::ConjTranspose, KokkosBatched::Mode::Team>;
  test_batched_gbmv<TestDevice, float, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_vector_gbmv_n_float) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::NoTranspose, KokkosBatched::Mode::TeamVector>;
  test_batched_gbmv<TestDevice, float, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_vector_gbmv_t_float) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::Transpose, KokkosBatched::Mode::TeamVector>;
  test_batched_gbmv<TestDevice, float, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_vector_gbmv_c_float) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::ConjTranspose, KokkosBatched::Mode::TeamVector>;
  test_batched_gbmv<TestDevice, float, param_tag_type>();
}
#endif

#if defined(KOKKOSKERNELS_INST_DOUBLE)
TEST_F(TestCategory, test_batched_serial_gbmv_n_double) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::NoTranspose, KokkosBatched::Mode::Serial>;
  test_batched_gbmv<TestDevice, double, param_tag_type>();
}
TEST_F(TestCategory, test_batched_serial_gbmv_t_double) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::Transpose, KokkosBatched::Mode::Serial>;
  test_batched_gbmv<TestDevice, double, param_tag_type>();
}
TEST_F(TestCategory, test_batched_serial_gbmv_c_double) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::ConjTranspose, KokkosBatched::Mode::Serial>;
  test_batched_gbmv<TestDevice, double, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_gbmv_n_double) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::NoTranspose, KokkosBatched::Mode::Team>;
  test_batched_gbmv<TestDevice, double, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_gbmv_t_double) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::Transpose, KokkosBatched::Mode::Team>;
  test_batched_gbmv<TestDevice, double, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_gbmv_c_double) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::ConjTranspose, KokkosBatched::Mode::Team>;
  test_batched_gbmv<TestDevice, double, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_vector_gbmv_n_double) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::NoTranspose, KokkosBatched::Mode::TeamVector>;
  test_batched_gbmv<TestDevice, double, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_vector_gbmv_t_double) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::Transpose, KokkosBatched::Mode::TeamVector>;
  test_batched_gbmv<TestDevice, double, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_vector_gbmv_c_double) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::ConjTranspose, KokkosBatched::Mode::TeamVector>;
  test_batched_gbmv<TestDevice, double, param_tag_type>();
}
#endif

#if defined(KOKKOSKERNELS_INST_COMPLEX_FLOAT)
TEST_F(TestCategory, test_batched_serial_gbmv_n_fcomplex) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::NoTranspose, KokkosBatched::Mode::Serial>;
  test_batched_gbmv<TestDevice, Kokkos::complex<float>, param_tag_type>();
}
TEST_F(TestCategory, test_batched_serial_gbmv_t_fcomplex) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::Transpose, KokkosBatched::Mode::Serial>;
  test_batched_gbmv<TestDevice, Kokkos::complex<float>, param_tag_type>();
}
TEST_F(TestCategory, test_batched_serial_gbmv_c_fcomplex) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::ConjTranspose, KokkosBatched::Mode::Serial>;
  test_batched_gbmv<TestDevice, Kokkos::complex<float>, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_gbmv_n_fcomplex) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::NoTranspose, KokkosBatched::Mode::Team>;
  test_batched_gbmv<TestDevice, Kokkos::complex<float>, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_gbmv_t_fcomplex) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::Transpose, KokkosBatched::Mode::Team>;
  test_batched_gbmv<TestDevice, Kokkos::complex<float>, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_gbmv_c_fcomplex) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::ConjTranspose, KokkosBatched::Mode::Team>;
  test_batched_gbmv<TestDevice, Kokkos::complex<float>, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_vector_gbmv_n_fcomplex) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::NoTranspose, KokkosBatched::Mode::TeamVector>;
  test_batched_gbmv<TestDevice, Kokkos::complex<float>, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_vector_gbmv_t_fcomplex) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::Transpose, KokkosBatched::Mode::TeamVector>;
  test_batched_gbmv<TestDevice, Kokkos::complex<float>, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_vector_gbmv_c_fcomplex) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::ConjTranspose, KokkosBatched::Mode::TeamVector>;
  test_batched_gbmv<TestDevice, Kokkos::complex<float>, param_tag_type>();
}
#endif

#if defined(KOKKOSKERNELS_INST_COMPLEX_DOUBLE)
TEST_F(TestCategory, test_batched_serial_gbmv_n_dcomplex) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::NoTranspose, KokkosBatched::Mode::Serial>;
  test_batched_gbmv<TestDevice, Kokkos::complex<double>, param_tag_type>();
}
TEST_F(TestCategory, test_batched_serial_gbmv_t_dcomplex) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::Transpose, KokkosBatched::Mode::Serial>;
  test_batched_gbmv<TestDevice, Kokkos::complex<double>, param_tag_type>();
}
TEST_F(TestCategory, test_batched_serial_gbmv_c_dcomplex) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::ConjTranspose, KokkosBatched::Mode::Serial>;
  test_batched_gbmv<TestDevice, Kokkos::complex<double>, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_gbmv_n_dcomplex) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::NoTranspose, KokkosBatched::Mode::Team>;
  test_batched_gbmv<TestDevice, Kokkos::complex<double>, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_gbmv_t_dcomplex) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::Transpose, KokkosBatched::Mode::Team>;
  test_batched_gbmv<TestDevice, Kokkos::complex<double>, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_gbmv_c_dcomplex) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::ConjTranspose, KokkosBatched::Mode::Team>;
  test_batched_gbmv<TestDevice, Kokkos::complex<double>, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_vector_gbmv_n_dcomplex) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::NoTranspose, KokkosBatched::Mode::TeamVector>;
  test_batched_gbmv<TestDevice, Kokkos::complex<double>, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_vector_gbmv_t_dcomplex) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::Transpose, KokkosBatched::Mode::TeamVector>;
  test_batched_gbmv<TestDevice, Kokkos::complex<double>, param_tag_type>();
}
TEST_F(TestCategory, test_batched_team_vector_gbmv_c_dcomplex) {
  using param_tag_type = ::Test::Gbmv::ParamTag<KokkosBatched::Trans::ConjTranspose, KokkosBatched::Mode::TeamVector>;
  test_batched_gbmv<TestDevice, Kokkos::complex<double>, param_tag_type>();
}
#endif
