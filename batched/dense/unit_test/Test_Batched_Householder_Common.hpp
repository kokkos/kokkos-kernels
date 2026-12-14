// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef TEST_BATCHED_HOUSEHOLDER_COMMON_HPP
#define TEST_BATCHED_HOUSEHOLDER_COMMON_HPP

/// Shared test driver for the Serial, Team and TeamVector Householder / ApplyHouseholder kernels.

#include "gtest/gtest.h"
#include "Kokkos_Core.hpp"

#include "KokkosBatched_Householder_Decl.hpp"
#include "KokkosBatched_ApplyHouseholder_Decl.hpp"

#include "KokkosKernels_TestUtils.hpp"
#include "KokkosKernels_ExecSpaceUtils.hpp"

namespace Test {
namespace Householder {

/// Maps an execution mode onto the corresponding Householder / ApplyHouseholder kernels.
template <typename ArgMode>
struct Kernels;

// Serial kernels are run by a single thread of the team so that the same driver can be reused.
template <>
struct Kernels<KokkosBatched::Mode::Serial> {
  template <typename MemberType, typename xViewType, typename tauViewType>
  KOKKOS_INLINE_FUNCTION static void householder(const MemberType &member, const xViewType &x, const tauViewType &tau) {
    Kokkos::single(Kokkos::PerTeam(member),
                   [&]() { KokkosBatched::SerialHouseholder<KokkosBatched::Side::Left>::invoke(x, tau); });
  }

  template <typename ArgSide, typename ArgTrans, typename MemberType, typename uViewType, typename tauViewType,
            typename AViewType, typename wViewType>
  KOKKOS_INLINE_FUNCTION static void apply(const MemberType &member, const uViewType &u2, const tauViewType &tau,
                                           const AViewType &A, const wViewType &w) {
    Kokkos::single(Kokkos::PerTeam(member),
                   [&]() { KokkosBatched::SerialApplyHouseholder<ArgSide, ArgTrans>::invoke(u2, tau, A, w); });
  }
};

template <>
struct Kernels<KokkosBatched::Mode::TeamVector> {
  template <typename MemberType, typename xViewType, typename tauViewType>
  KOKKOS_INLINE_FUNCTION static void householder(const MemberType &member, const xViewType &x, const tauViewType &tau) {
    KokkosBatched::TeamVectorHouseholder<KokkosBatched::Side::Left>::invoke(member, x, tau);
  }

  template <typename ArgSide, typename ArgTrans, typename MemberType, typename uViewType, typename tauViewType,
            typename AViewType, typename wViewType>
  KOKKOS_INLINE_FUNCTION static void apply(const MemberType &member, const uViewType &u2, const tauViewType &tau,
                                           const AViewType &A, const wViewType &w) {
    KokkosBatched::TeamVectorApplyHouseholder<MemberType, ArgSide, ArgTrans>::invoke(member, u2, tau, A, w);
  }
};

/// A single team handles one m x n matrix A:
///   - xl (length m) and xr (length n) are reduced in place to the reflectors Hl and Hr
///   - y  = Hl^H xl_orig                       (rank-1 left apply; must be [beta, 0, ..., 0])
///   - LN = Hl A,  LT = Hl^H A (Trans::Transpose),  LC = Hl^H A (Trans::ConjTranspose),  LR = Hl^H (Hl A)
///   - RN = A Hr,  RT = A Hr^H (Trans::Transpose),  RC = A Hr^H (Trans::ConjTranspose),  RR = (A Hr) Hr^H
/// The host compares LN/LT/LC/RN/RT/RC against the explicit H = I - u u^H / tau (u = [1; u2]) and LR/RR
/// against A. Transpose and ConjTranspose both request H^H, in all modes and on both sides.
template <typename ArgMode, typename VecViewType, typename MatViewType>
struct Functor_TestBatchedHouseholder {
  VecViewType xl, xr, taul, taur, wl, wr, y;
  MatViewType LN, LT, LC, LR, RN, RT, RC, RR;

  template <typename MemberType>
  KOKKOS_INLINE_FUNCTION void operator()(const MemberType &member) const {
    using KokkosBatched::Side;
    using KokkosBlas::Trans;
    using K = Kernels<ArgMode>;

    const int m = xl.extent_int(0), n = xr.extent_int(0);
    auto u2l = Kokkos::subview(xl, Kokkos::pair<int, int>(1, m));
    auto u2r = Kokkos::subview(xr, Kokkos::pair<int, int>(1, n));

    K::householder(member, xl, taul);
    member.team_barrier();
    K::householder(member, xr, taur);
    member.team_barrier();

    K::template apply<Side::Left, Trans::Transpose>(member, u2l, taul, y, wl);
    member.team_barrier();
    K::template apply<Side::Left, Trans::NoTranspose>(member, u2l, taul, LN, wl);
    member.team_barrier();
    K::template apply<Side::Left, Trans::Transpose>(member, u2l, taul, LT, wl);
    member.team_barrier();
    K::template apply<Side::Left, Trans::ConjTranspose>(member, u2l, taul, LC, wl);
    member.team_barrier();
    K::template apply<Side::Left, Trans::NoTranspose>(member, u2l, taul, LR, wl);
    member.team_barrier();
    K::template apply<Side::Left, Trans::Transpose>(member, u2l, taul, LR, wl);
    member.team_barrier();

    K::template apply<Side::Right, Trans::NoTranspose>(member, u2r, taur, RN, wr);
    member.team_barrier();
    K::template apply<Side::Right, Trans::Transpose>(member, u2r, taur, RT, wr);
    member.team_barrier();
    K::template apply<Side::Right, Trans::ConjTranspose>(member, u2r, taur, RC, wr);
    member.team_barrier();
    K::template apply<Side::Right, Trans::NoTranspose>(member, u2r, taur, RR, wr);
    member.team_barrier();
    K::template apply<Side::Right, Trans::Transpose>(member, u2r, taur, RR, wr);
  }
};

/// chi1_scale and x2_scale multiply x(0) and x(1:) of the reflector inputs x (not A): the reflector u and tau
/// are invariant under a common scale, while beta scales with x, so the x-dependent checks use a tolerance
/// relative to the larger scale
template <typename DeviceType, typename ArgLayout, typename Scalar, typename ArgMode>
void impl_test_batched_householder(const int m, const int n, const bool zero_tail, const int vector_length,
                                   const typename KokkosKernels::ArithTraits<Scalar>::mag_type chi1_scale,
                                   const typename KokkosKernels::ArithTraits<Scalar>::mag_type x2_scale) {
  using execution_space = typename DeviceType::execution_space;
  using VecViewType     = Kokkos::View<Scalar *, DeviceType>;
  using MatViewType     = Kokkos::View<Scalar **, ArgLayout, DeviceType>;
  using KAT             = KokkosKernels::ArithTraits<Scalar>;
  using mag_type        = typename KAT::mag_type;

  // Non-real entries make tau complex, so H != H^H and the Transpose paths are actually exercised.
  auto make_scalar = [](const double re, const double im) {
    if constexpr (KAT::is_complex) {
      return Scalar(re, im);
    } else {
      return Scalar(re + im);
    }
  };

  VecViewType xl("xl", m), xr("xr", n), taul("taul", 1), taur("taur", 1), wl("wl", n), wr("wr", m), y("y", m);
  MatViewType A("A", m, n), LN("LN", m, n), LT("LT", m, n), LC("LC", m, n), LR("LR", m, n), RN("RN", m, n),
      RT("RT", m, n), RC("RC", m, n), RR("RR", m, n);

  auto A_h  = Kokkos::create_mirror_view(A);
  auto xl_h = Kokkos::create_mirror_view(xl);
  auto xr_h = Kokkos::create_mirror_view(xr);
  // zero_tail keeps the non-real chi1 but zeroes x(1:), which must still produce a real beta
  for (int i = 0; i < m; ++i) xl_h(i) = (zero_tail && i > 0) ? KAT::zero() : make_scalar(i + 1, 2 * i + 1);
  for (int j = 0; j < n; ++j) xr_h(j) = (zero_tail && j > 0) ? KAT::zero() : make_scalar(2 - j, j + 1);
  // the reference norms are formed from the O(1) entries and the scales relative to the larger one, so that
  // they cannot under/overflow themselves
  const mag_type x_scale    = Kokkos::max(chi1_scale, x2_scale);
  const mag_type chi1_ratio = chi1_scale / x_scale, x2_ratio = x2_scale / x_scale;
  mag_type norm_xl = KAT::abs(xl_h(0)) * KAT::abs(xl_h(0)) * chi1_ratio * chi1_ratio;
  mag_type norm_xr = KAT::abs(xr_h(0)) * KAT::abs(xr_h(0)) * chi1_ratio * chi1_ratio;
  for (int i = 1; i < m; ++i) norm_xl += KAT::abs(xl_h(i)) * KAT::abs(xl_h(i)) * x2_ratio * x2_ratio;
  for (int j = 1; j < n; ++j) norm_xr += KAT::abs(xr_h(j)) * KAT::abs(xr_h(j)) * x2_ratio * x2_ratio;
  norm_xl = Kokkos::sqrt(norm_xl) * x_scale;
  norm_xr = Kokkos::sqrt(norm_xr) * x_scale;
  for (int i = 0; i < m; ++i) xl_h(i) *= (i == 0 ? chi1_scale : x2_scale);
  for (int j = 0; j < n; ++j) xr_h(j) *= (j == 0 ? chi1_scale : x2_scale);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) A_h(i, j) = make_scalar(i + 1 + 0.25 * j, 0.5 * (i - j));
  Kokkos::deep_copy(xl, xl_h);
  Kokkos::deep_copy(xr, xr_h);
  Kokkos::deep_copy(A, A_h);
  Kokkos::deep_copy(y, xl_h);
  for (auto &M : {LN, LT, LC, LR, RN, RT, RC, RR}) Kokkos::deep_copy(M, A);

  Functor_TestBatchedHouseholder<ArgMode, VecViewType, MatViewType> functor{xl, xr, taul, taur, wl, wr, y, LN,
                                                                            LT, LC, LR,   RN,   RT, RC, RR};
  Kokkos::parallel_for("KokkosBatched::Test::Householder",
                       Kokkos::TeamPolicy<execution_space>(1, Kokkos::AUTO, vector_length), functor);
  Kokkos::fence();

  Kokkos::deep_copy(xl_h, xl);
  Kokkos::deep_copy(xr_h, xr);
  auto taul_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, taul);
  auto taur_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, taur);
  auto y_h    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, y);
  auto LN_h   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, LN);
  auto LT_h   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, LT);
  auto LC_h   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, LC);
  auto LR_h   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, LR);
  auto RN_h   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, RN);
  auto RT_h   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, RT);
  auto RC_h   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, RC);
  auto RR_h   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, RR);

  // entries of A, u and 1/tau are all O(10) at most; beta and y scale with x
  const mag_type tol   = 1e3 * KAT::eps() * (m + n);
  const mag_type tol_x = tol * x_scale;

  // u = [1; u2]; the factorization overwrote x(0) with beta and x(1:) with u2
  auto ul               = [&](const int i) { return i == 0 ? KAT::one() : xl_h(i); };
  auto ur               = [&](const int j) { return j == 0 ? KAT::one() : xr_h(j); };
  const Scalar inv_taul = KAT::one() / taul_h(0), inv_taur = KAT::one() / taur_h(0);

  // beta = x(0) after the reduction must be real with |beta| = ||x_orig|| (LAPACK convention, R real-diagonal)
  EXPECT_NEAR_KK(Kokkos::imag(xl_h(0)), mag_type(0), tol_x);
  EXPECT_NEAR_KK(KAT::abs(xl_h(0)), norm_xl, tol_x);
  EXPECT_NEAR_KK(Kokkos::imag(xr_h(0)), mag_type(0), tol_x);
  EXPECT_NEAR_KK(KAT::abs(xr_h(0)), norm_xr, tol_x);

  // y = Hl^H xl_orig = beta e1
  for (int i = 0; i < m; ++i) EXPECT_NEAR_KK(y_h(i), i == 0 ? xl_h(0) : KAT::zero(), tol_x);

  // (H A)(i, j) = A(i, j) - inv_tau * u(i) * s(j),  s(j) = sum_k conj(u(k)) A(k, j)
  for (int j = 0; j < n; ++j) {
    Scalar s = KAT::zero();
    for (int k = 0; k < m; ++k) s += KAT::conj(ul(k)) * A_h(k, j);
    for (int i = 0; i < m; ++i) {
      EXPECT_NEAR_KK(LN_h(i, j), A_h(i, j) - inv_taul * ul(i) * s, tol);
      EXPECT_NEAR_KK(LT_h(i, j), A_h(i, j) - KAT::conj(inv_taul) * ul(i) * s, tol);
      EXPECT_NEAR_KK(LC_h(i, j), A_h(i, j) - KAT::conj(inv_taul) * ul(i) * s, tol);
      EXPECT_NEAR_KK(LR_h(i, j), A_h(i, j), tol);
    }
  }

  // (A H)(i, j) = A(i, j) - inv_tau * r(i) * conj(u(j)),  r(i) = sum_k A(i, k) u(k)
  for (int i = 0; i < m; ++i) {
    Scalar r = KAT::zero();
    for (int k = 0; k < n; ++k) r += A_h(i, k) * ur(k);
    for (int j = 0; j < n; ++j) {
      EXPECT_NEAR_KK(RN_h(i, j), A_h(i, j) - inv_taur * r * KAT::conj(ur(j)), tol);
      EXPECT_NEAR_KK(RT_h(i, j), A_h(i, j) - KAT::conj(inv_taur) * r * KAT::conj(ur(j)), tol);
      EXPECT_NEAR_KK(RC_h(i, j), A_h(i, j) - KAT::conj(inv_taur) * r * KAT::conj(ur(j)), tol);
      EXPECT_NEAR_KK(RR_h(i, j), A_h(i, j), tol);
    }
  }
}

template <typename DeviceType, typename Scalar, typename ArgMode>
void test_batched_householder() {
  using execution_space = typename DeviceType::execution_space;
  using KAT             = KokkosKernels::ArithTraits<Scalar>;
  using mag_type        = typename KAT::mag_type;
  // {m, n, zero_tail}: includes the degenerate length-1 reflector on each side and longer zero-tail reflectors,
  // both of which exercise the zero-norm branch with a non-real chi1 for complex scalars
  constexpr int cases[][3] = {{1, 1, 0}, {1, 4, 0}, {4, 1, 0}, {2, 3, 0}, {5, 5, 0}, {9, 6, 0}, {3, 2, 1}, {6, 5, 1}};
  // both layouts select different loop nests in the TeamVector kernels; multiple vector lanes exercise them
  const int vector_lengths[] = {1, Kokkos::min(8, KokkosKernels::Impl::kk_get_max_vector_size<execution_space>())};
  // {chi1_scale, x2_scale}: entries of magnitude sfmin square to zero and entries of magnitude sqrt(rmax)
  // square to infinity, although the norms of such x are representable; the reflector must be formed from a
  // scaled x. For subnormal x (sfmin / 256) the scale is clamped at sfmin and the scaled entries are far below
  // one, so that 1 / (scale |chi1_s - alpha_s|) overflows although u2 is O(1). With x(0) dominant, the scaled
  // tail squares to zero although the tail is O(1) and must still be reflected away (chi1 = 1e153, x2 = 1e-10 in
  // double is enough; sqrt(rmax) / eps works for all precisions)
  const mag_type one = 1, sfmin = KAT::sfmin(), sqrt_rmax = Kokkos::sqrt(KAT::rmax());
  const mag_type scales[][2] = {
      {one, one}, {sfmin, sfmin}, {sfmin / 256, sfmin / 256}, {sqrt_rmax, sqrt_rmax}, {sqrt_rmax / KAT::eps(), one}};
  for (const auto &c : cases) {
    for (const int vl : vector_lengths) {
      for (const auto &sc : scales) {
#if defined(KOKKOSKERNELS_INST_LAYOUTLEFT)
        impl_test_batched_householder<DeviceType, Kokkos::LayoutLeft, Scalar, ArgMode>(c[0], c[1], c[2] != 0, vl, sc[0],
                                                                                       sc[1]);
#endif
#if defined(KOKKOSKERNELS_INST_LAYOUTRIGHT)
        impl_test_batched_householder<DeviceType, Kokkos::LayoutRight, Scalar, ArgMode>(c[0], c[1], c[2] != 0, vl,
                                                                                        sc[0], sc[1]);
#endif
      }
    }
  }
}

}  // namespace Householder
}  // namespace Test

#endif  // TEST_BATCHED_HOUSEHOLDER_COMMON_HPP
