// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBATCHED_APPLY_Q_TEAMVECTOR_IMPL_HPP
#define KOKKOSBATCHED_APPLY_Q_TEAMVECTOR_IMPL_HPP

/// \author Kyungjoo Kim (kyukim@sandia.gov)

#include "KokkosBatched_Util.hpp"
#include "KokkosBatched_ApplyQ_TeamVector_Internal.hpp"

namespace KokkosBatched {
namespace Impl {
template <typename AViewType, typename tViewType, typename BViewType, typename wViewType>
KOKKOS_INLINE_FUNCTION static int checkTeamVectorApplyQInput([[maybe_unused]] const AViewType &A,
                                                             [[maybe_unused]] const tViewType &t,
                                                             [[maybe_unused]] const BViewType &B,
                                                             [[maybe_unused]] const wViewType &w) {
  static_assert(Kokkos::is_view_v<AViewType>,
                "KokkosBatched::TeamVectorApplyQ::invoke: AViewType must be a Kokkos::View");
  static_assert(AViewType::rank() == 2, "KokkosBatched::TeamVectorApplyQ::invoke: AViewType must have rank 2");

  static_assert(Kokkos::is_view_v<tViewType>,
                "KokkosBatched::TeamVectorApplyQ::invoke: tViewType must be a Kokkos::View");
  static_assert(tViewType::rank() == 1, "KokkosBatched::TeamVectorApplyQ::invoke: tViewType must have rank 1");

  static_assert(Kokkos::is_view_v<BViewType>,
                "KokkosBatched::TeamVectorApplyQ::invoke: BViewType must be a Kokkos::View");
  static_assert(BViewType::rank() == 1 || BViewType::rank() == 2,
                "KokkosBatched::TeamVectorApplyQ::invoke: BViewType must have rank 1 or 2");

  static_assert(Kokkos::is_view_v<wViewType>,
                "KokkosBatched::TeamVectorApplyQ::invoke: wViewType must be a Kokkos::View");
  static_assert(wViewType::rank() == 1, "KokkosBatched::TeamVectorApplyQ::invoke: wViewType must have rank 1");

#ifndef NDEBUG
  if (!w.span_is_contiguous()) {
    Kokkos::printf("KokkosBatched::TeamVectorApplyQ::invoke: w must have a contiguous span.");
    return 1;
  }
  // A = QR stores min(A.extent(0), A.extent(1)) reflectors
  if (t.extent_int(0) < Kokkos::min(A.extent_int(0), A.extent_int(1))) {
    Kokkos::printf("KokkosBatched::TeamVectorApplyQ::invoke: t.extent(0) is less than min(A.extent(0), A.extent(1)).");
    return 1;
  }
#endif
  return 0;
}
}  // namespace Impl

///
/// TeamVector Impl
/// ===============

template <typename MemberType>
struct TeamVectorApplyQ<MemberType, Side::Left, Trans::NoTranspose, Algo::ApplyQ::Unblocked> {
  template <typename AViewType, typename tViewType, typename BViewType, typename wViewType>
  KOKKOS_INLINE_FUNCTION static int invoke(const MemberType &member, const AViewType &A, const tViewType &t,
                                           const BViewType &B, const wViewType &w) {
    if (const int info = Impl::checkTeamVectorApplyQInput(A, t, B, w)) return info;

    // Quick return if possible
    if (B.size() == 0) return 0;

    constexpr size_t B_rank = BViewType::rank();
    // a rank-1 B is the m-by-1 column vector b, so Q * b is well-defined
    const size_t B_extent_1 = B_rank == 1 ? 1 : B.extent(1);
    const size_t B_stride_1 = B_rank == 1 ? 1 : B.stride(1);
    const int k             = Kokkos::min(A.extent_int(0), A.extent_int(1));

    return TeamVectorApplyQ_LeftForwardInternal::invoke(member, B.extent(0), B_extent_1, k, A.data(), A.stride(0),
                                                        A.stride(1), t.data(), t.stride(0), B.data(), B.stride(0),
                                                        B_stride_1, w.data());
  }
};

template <typename MemberType>
struct TeamVectorApplyQ<MemberType, Side::Left, Trans::Transpose, Algo::ApplyQ::Unblocked> {
  template <typename AViewType, typename tViewType, typename BViewType, typename wViewType>
  KOKKOS_INLINE_FUNCTION static int invoke(const MemberType &member, const AViewType &A, const tViewType &t,
                                           const BViewType &B, const wViewType &w) {
    if (const int info = Impl::checkTeamVectorApplyQInput(A, t, B, w)) return info;

    // Quick return if possible
    if (B.size() == 0) return 0;

    constexpr size_t B_rank = BViewType::rank();
    // a rank-1 B is the m-by-1 column vector b, so Q * b is well-defined
    const size_t B_extent_1 = B_rank == 1 ? 1 : B.extent(1);
    const size_t B_stride_1 = B_rank == 1 ? 1 : B.stride(1);
    const int k             = Kokkos::min(A.extent_int(0), A.extent_int(1));

    return TeamVectorApplyQ_LeftBackwardInternal::invoke(member, B.extent(0), B_extent_1, k, A.data(), A.stride(0),
                                                         A.stride(1), t.data(), t.stride(0), B.data(), B.stride(0),
                                                         B_stride_1, w.data());
  }
};

template <typename MemberType>
struct TeamVectorApplyQ<MemberType, Side::Right, Trans::NoTranspose, Algo::ApplyQ::Unblocked> {
  template <typename AViewType, typename tViewType, typename BViewType, typename wViewType>
  KOKKOS_INLINE_FUNCTION static int invoke(const MemberType &member, const AViewType &A, const tViewType &t,
                                           const BViewType &B, const wViewType &w) {
    if (const int info = Impl::checkTeamVectorApplyQInput(A, t, B, w)) return info;

    // Quick return if possible
    if (B.size() == 0) return 0;

    constexpr size_t B_rank = BViewType::rank();
    // a rank-1 B is the 1-by-n row vector b^T, so b^T * Q is well-defined
    const size_t B_extent_0 = B_rank == 1 ? 1 : B.extent(0);
    const size_t B_extent_1 = B_rank == 1 ? B.extent(0) : B.extent(1);
    const size_t B_stride_0 = B_rank == 1 ? 1 : B.stride(0);
    const size_t B_stride_1 = B_rank == 1 ? B.stride(0) : B.stride(1);
    const int k             = Kokkos::min(A.extent_int(0), A.extent_int(1));

    return TeamVectorApplyQ_RightForwardInternal::invoke(member, B_extent_0, B_extent_1, k, A.data(), A.stride(0),
                                                         A.stride(1), t.data(), t.stride(0), B.data(), B_stride_0,
                                                         B_stride_1, w.data());
  }
};

template <typename MemberType>
struct TeamVectorApplyQ<MemberType, Side::Right, Trans::Transpose, Algo::ApplyQ::Unblocked> {
  template <typename AViewType, typename tViewType, typename BViewType, typename wViewType>
  KOKKOS_INLINE_FUNCTION static int invoke(const MemberType &member, const AViewType &A, const tViewType &t,
                                           const BViewType &B, const wViewType &w) {
    if (const int info = Impl::checkTeamVectorApplyQInput(A, t, B, w)) return info;

    // Quick return if possible
    if (B.size() == 0) return 0;

    constexpr size_t B_rank = BViewType::rank();
    // a rank-1 B is the 1-by-n row vector b^T, so b^T * Q is well-defined
    const size_t B_extent_0 = B_rank == 1 ? 1 : B.extent(0);
    const size_t B_extent_1 = B_rank == 1 ? B.extent(0) : B.extent(1);
    const size_t B_stride_0 = B_rank == 1 ? 1 : B.stride(0);
    const size_t B_stride_1 = B_rank == 1 ? B.stride(0) : B.stride(1);
    const int k             = Kokkos::min(A.extent_int(0), A.extent_int(1));

    return TeamVectorApplyQ_RightBackwardInternal::invoke(member, B_extent_0, B_extent_1, k, A.data(), A.stride(0),
                                                          A.stride(1), t.data(), t.stride(0), B.data(), B_stride_0,
                                                          B_stride_1, w.data());
  }
};

}  // namespace KokkosBatched

#endif
