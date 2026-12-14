// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef TEST_BATCHED_TEAMQR_COMMON_HPP
#define TEST_BATCHED_TEAMQR_COMMON_HPP

/// Shared test driver for the Team and TeamVector QR / ApplyQ kernels.
/// Included by Test_Batched_TeamQR.hpp and Test_Batched_TeamVectorQR.hpp.

#include "gtest/gtest.h"
#include "Kokkos_Core.hpp"
#include "Kokkos_Random.hpp"

#include "KokkosBatched_QR_Decl.hpp"
#include "KokkosBatched_ApplyQ_Decl.hpp"

#include "KokkosKernels_TestUtils.hpp"
#include "KokkosKernels_ExecSpaceUtils.hpp"

namespace Test {
namespace TeamQR {

/// For each matrix A (m x n) of the batch:
///   - factor A = QR in place with QR<ArgMode>
///   - form Q and Q^H with ApplyQ<Left,{NoTranspose,Transpose}> on identities
///   - check Q^H Q = I and that Q^H obtained via ApplyQ matches conj(Q)^T
///   - check ApplyQ<Right,NoTranspose> / ApplyQ<Right,Transpose> on identities
///   - check Q^H A = R (upper trapezoidal, matching the factored A)
///   - check ApplyQ on a rank-1 B: Q^H * A(:, 0) on the left, e_0^T * Q and (e_0^T * Q) * Q^H on the right
template <typename ArgMode, typename MatricesType, typename TauViewType, typename WorkViewType, typename ErrorViewType>
struct Functor_TestBatchedTeamQR {
  using Scalar   = typename MatricesType::non_const_value_type;
  using KAT      = KokkosKernels::ArithTraits<Scalar>;
  using mag_type = typename KAT::mag_type;

  MatricesType As, Bs, Qs, Qts, Is;
  TauViewType taus, bs;
  WorkViewType ws;
  ErrorViewType error;
  mag_type tol;

  Functor_TestBatchedTeamQR(const MatricesType &As_, const MatricesType &Bs_, const MatricesType &Qs_,
                            const MatricesType &Qts_, const MatricesType &Is_, const TauViewType &taus_,
                            const TauViewType &bs_, const WorkViewType &ws_, const ErrorViewType &error_,
                            const mag_type tol_)
      : As(As_), Bs(Bs_), Qs(Qs_), Qts(Qts_), Is(Is_), taus(taus_), bs(bs_), ws(ws_), error(error_), tol(tol_) {}

  // written as !(<= tol) so that a NaN/Inf residual counts as a mismatch
  KOKKOS_INLINE_FUNCTION bool mismatch(const Scalar &actual, const Scalar &expected) const {
    return !(Kokkos::abs(actual - expected) <= tol);
  }

  template <typename MemberType, typename ViewType>
  KOKKOS_INLINE_FUNCTION static void set_identity(const MemberType &member, const ViewType &Q) {
    const int m = Q.extent_int(0), n = Q.extent_int(1);
    Kokkos::parallel_for(Kokkos::TeamThreadRange(member, m * n), [&](const int ij) {
      const int i = ij / n, j = ij % n;
      Q(i, j) = (i == j) ? KAT::one() : KAT::zero();
    });
  }

  template <typename MemberType, typename ViewType>
  KOKKOS_INLINE_FUNCTION static void copy(const MemberType &member, const ViewType &src, const ViewType &dst) {
    const int m = src.extent_int(0), n = src.extent_int(1);
    Kokkos::parallel_for(Kokkos::TeamThreadRange(member, m * n), [&](const int ij) {
      const int i = ij / n, j = ij % n;
      dst(i, j) = src(i, j);
    });
  }

  template <typename MemberType>
  KOKKOS_INLINE_FUNCTION void operator()(const MemberType &member) const {
    const int k = member.league_rank();
    const int m = As.extent_int(1), n = As.extent_int(2);
    const int wlen = Kokkos::max(m, n);

    auto A   = Kokkos::subview(As, k, Kokkos::ALL, Kokkos::ALL);
    auto B   = Kokkos::subview(Bs, k, Kokkos::ALL, Kokkos::ALL);
    auto Q   = Kokkos::subview(Qs, k, Kokkos::ALL, Kokkos::ALL);
    auto Qt  = Kokkos::subview(Qts, k, Kokkos::ALL, Kokkos::ALL);
    auto I   = Kokkos::subview(Is, k, Kokkos::ALL, Kokkos::ALL);
    auto tau = Kokkos::subview(taus, k, Kokkos::ALL);
    auto b   = Kokkos::subview(bs, k, Kokkos::ALL);
    auto w   = Kokkos::subview(ws, Kokkos::pair<int, int>(k * wlen, (k + 1) * wlen));

    int err = 0, lcl = 0;

    // b = A(:, 0)
    Kokkos::parallel_for(Kokkos::TeamThreadRange(member, m), [&](const int i) { b(i) = A(i, 0); });
    member.team_barrier();

    // A = QR
    KokkosBatched::QR<MemberType, ArgMode, KokkosBlas::Algo::QR::Unblocked>::invoke(member, A, tau, w);
    member.team_barrier();

    // Q = Q * I, Qt = Q^H * I
    set_identity(member, Q);
    set_identity(member, Qt);
    member.team_barrier();
    KokkosBatched::ApplyQ<MemberType, KokkosBatched::Side::Left, KokkosBlas::Trans::NoTranspose, ArgMode,
                          KokkosBlas::Algo::ApplyQ::Unblocked>::invoke(member, A, tau, Q, w);
    member.team_barrier();
    KokkosBatched::ApplyQ<MemberType, KokkosBatched::Side::Left, KokkosBlas::Trans::Transpose, ArgMode,
                          KokkosBlas::Algo::ApplyQ::Unblocked>::invoke(member, A, tau, Qt, w);
    member.team_barrier();

    // I = Q^H * Q
    copy(member, Q, I);
    member.team_barrier();
    KokkosBatched::ApplyQ<MemberType, KokkosBatched::Side::Left, KokkosBlas::Trans::Transpose, ArgMode,
                          KokkosBlas::Algo::ApplyQ::Unblocked>::invoke(member, A, tau, I, w);
    member.team_barrier();

    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(member, m * m),
        [&](const int ij, int &update) {
          const int i = ij / m, j = ij % m;
          if (mismatch(Q(i, j), KAT::conj(Qt(j, i)))) ++update;
          const Scalar expected = (i == j) ? KAT::one() : KAT::zero();
          if (mismatch(I(i, j), expected)) ++update;
        },
        lcl);
    err += lcl;

    // Right apply: I * Q should equal Q, then (I * Q) * Q^H should recover I
    set_identity(member, I);
    member.team_barrier();
    KokkosBatched::ApplyQ<MemberType, KokkosBatched::Side::Right, KokkosBlas::Trans::NoTranspose, ArgMode,
                          KokkosBlas::Algo::ApplyQ::Unblocked>::invoke(member, A, tau, I, w);
    member.team_barrier();
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(member, m * m),
        [&](const int ij, int &update) {
          const int i = ij / m, j = ij % m;
          if (mismatch(I(i, j), Q(i, j))) ++update;
        },
        lcl);
    err += lcl;

    KokkosBatched::ApplyQ<MemberType, KokkosBatched::Side::Right, KokkosBlas::Trans::Transpose, ArgMode,
                          KokkosBlas::Algo::ApplyQ::Unblocked>::invoke(member, A, tau, I, w);
    member.team_barrier();
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(member, m * m),
        [&](const int ij, int &update) {
          const int i = ij / m, j = ij % m;
          const Scalar expected = (i == j) ? KAT::one() : KAT::zero();
          if (mismatch(I(i, j), expected)) ++update;
        },
        lcl);
    err += lcl;

    // B = Q^H * A_orig should be R: upper part matches the factored A, strictly lower part is zero
    KokkosBatched::ApplyQ<MemberType, KokkosBatched::Side::Left, KokkosBlas::Trans::Transpose, ArgMode,
                          KokkosBlas::Algo::ApplyQ::Unblocked>::invoke(member, A, tau, B, w);
    member.team_barrier();
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(member, m * n),
        [&](const int ij, int &update) {
          const int i = ij / n, j = ij % n;
          const Scalar expected = (i <= j) ? A(i, j) : KAT::zero();
          if (mismatch(B(i, j), expected)) ++update;
        },
        lcl);
    err += lcl;

    // rank-1 B: b = Q^H * A_orig(:, 0) should be R(:, 0)
    KokkosBatched::ApplyQ<MemberType, KokkosBatched::Side::Left, KokkosBlas::Trans::Transpose, ArgMode,
                          KokkosBlas::Algo::ApplyQ::Unblocked>::invoke(member, A, tau, b, w);
    member.team_barrier();
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(member, m),
        [&](const int i, int &update) {
          const Scalar expected = (i == 0) ? A(0, 0) : KAT::zero();
          if (mismatch(b(i), expected)) ++update;
        },
        lcl);
    err += lcl;

    // rank-1 B on the right: b^T = e_0^T * Q is the first row of Q, then b^T * Q^H recovers e_0^T
    Kokkos::parallel_for(Kokkos::TeamThreadRange(member, m),
                         [&](const int i) { b(i) = (i == 0) ? KAT::one() : KAT::zero(); });
    member.team_barrier();
    KokkosBatched::ApplyQ<MemberType, KokkosBatched::Side::Right, KokkosBlas::Trans::NoTranspose, ArgMode,
                          KokkosBlas::Algo::ApplyQ::Unblocked>::invoke(member, A, tau, b, w);
    member.team_barrier();
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(member, m),
        [&](const int i, int &update) {
          if (mismatch(b(i), Q(0, i))) ++update;
        },
        lcl);
    err += lcl;

    KokkosBatched::ApplyQ<MemberType, KokkosBatched::Side::Right, KokkosBlas::Trans::Transpose, ArgMode,
                          KokkosBlas::Algo::ApplyQ::Unblocked>::invoke(member, A, tau, b, w);
    member.team_barrier();
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(member, m),
        [&](const int i, int &update) {
          const Scalar expected = (i == 0) ? KAT::one() : KAT::zero();
          if (mismatch(b(i), expected)) ++update;
        },
        lcl);
    err += lcl;

    Kokkos::single(Kokkos::PerTeam(member), [&]() { error(k) = err; });
  }
};

template <typename DeviceType, typename ArgLayout, typename Scalar, typename ArgMode>
void impl_test_batched_team_qr(const int numMat, const int numRows, const int numCols, const int vector_length) {
  using execution_space = typename DeviceType::execution_space;
  using MatricesType    = Kokkos::View<Scalar ***, ArgLayout, DeviceType>;
  using TauViewType     = Kokkos::View<Scalar **, ArgLayout, DeviceType>;
  using WorkViewType    = Kokkos::View<Scalar *, DeviceType>;
  using ErrorViewType   = Kokkos::View<int *, DeviceType>;
  using KAT             = KokkosKernels::ArithTraits<Scalar>;
  using mag_type        = typename KAT::mag_type;

  const int max_rows_cols = Kokkos::max(numRows, numCols);

  MatricesType As("A", numMat, numRows, numCols), Bs("B", numMat, numRows, numCols), Qs("Q", numMat, numRows, numRows),
      Qts("Qt", numMat, numRows, numRows), Is("I", numMat, numRows, numRows);
  TauViewType taus("tau", numMat, Kokkos::min(numRows, numCols)), bs("b", numMat, numRows);
  WorkViewType ws("w", static_cast<size_t>(numMat) * max_rows_cols);
  ErrorViewType error("error", numMat);

  constexpr double max_val = 10;
  {
    Kokkos::Random_XorShift64_Pool<execution_space> rand_pool(2718);
    Scalar randStart, randEnd;
    TestUtils::getRandomBounds(max_val, randStart, randEnd);
    Kokkos::fill_random(execution_space{}, As, rand_pool, randStart, randEnd);
  }
  Kokkos::deep_copy(Bs, As);

  const mag_type tol = KAT::eps() * max_rows_cols * max_rows_cols * max_val;

  Functor_TestBatchedTeamQR<ArgMode, MatricesType, TauViewType, WorkViewType, ErrorViewType> functor(
      As, Bs, Qs, Qts, Is, taus, bs, ws, error, tol);
  Kokkos::TeamPolicy<execution_space> policy(numMat, Kokkos::AUTO, vector_length);
  Kokkos::parallel_for("KokkosBatched::Test::TeamQR", policy, functor);
  Kokkos::fence();

  auto error_h     = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, error);
  int global_error = 0;
  for (int k = 0; k < numMat; ++k) global_error += error_h(k);
  EXPECT_EQ(global_error, 0);
}

template <typename DeviceType, typename Scalar, typename ArgMode>
void test_batched_team_qr() {
  using execution_space = typename DeviceType::execution_space;
  // {numMat, numRows, numCols}: square, tall, wide (both exercise the min(m,n) reflector count), and tiny cases
  constexpr int cases[][3] = {{0, 5, 5},   {1, 1, 1},  {1, 2, 1},    {1, 4, 3},    {1, 2, 3},   {64, 7, 7},
                              {64, 10, 6}, {64, 3, 5}, {16, 20, 20}, {16, 24, 16}, {16, 12, 20}};
  // both layouts select different loop nests in the TeamVector kernels; multiple vector lanes exercise them
  const int vector_lengths[] = {1, Kokkos::min(8, KokkosKernels::Impl::kk_get_max_vector_size<execution_space>())};
  for (const auto &c : cases) {
    for (const int vl : vector_lengths) {
#if defined(KOKKOSKERNELS_INST_LAYOUTLEFT)
      impl_test_batched_team_qr<DeviceType, Kokkos::LayoutLeft, Scalar, ArgMode>(c[0], c[1], c[2], vl);
#endif
#if defined(KOKKOSKERNELS_INST_LAYOUTRIGHT)
      impl_test_batched_team_qr<DeviceType, Kokkos::LayoutRight, Scalar, ArgMode>(c[0], c[1], c[2], vl);
#endif
    }
  }
}

}  // namespace TeamQR
}  // namespace Test

#endif  // TEST_BATCHED_TEAMQR_COMMON_HPP
