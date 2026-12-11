// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBATCHED_QR_TEAMVECTOR_IMPL_HPP
#define KOKKOSBATCHED_QR_TEAMVECTOR_IMPL_HPP

/// \author Kyungjoo Kim (kyukim@sandia.gov)

#include "KokkosBatched_Util.hpp"
#include "KokkosBatched_QR_TeamVector_Internal.hpp"

namespace KokkosBatched {

///
/// TeamVector Impl
/// ===============

template <typename MemberType>
struct TeamVectorQR<MemberType, Algo::QR::Unblocked> {
  template <typename AViewType, typename tViewType, typename wViewType>
  KOKKOS_INLINE_FUNCTION static int invoke(const MemberType &member, const AViewType &A, const tViewType &t,
                                           const wViewType &w) {
    static_assert(Kokkos::is_view_v<AViewType>,
                  "KokkosBatched::TeamVectorQR::invoke: AViewType must be a Kokkos::View");
    static_assert(AViewType::rank() == 2, "KokkosBatched::TeamVectorQR::invoke: AViewType must have rank 2");

    static_assert(Kokkos::is_view_v<tViewType>,
                  "KokkosBatched::TeamVectorQR::invoke: tViewType must be a Kokkos::View");
    static_assert(tViewType::rank() == 1, "KokkosBatched::TeamVectorQR::invoke: tViewType must have rank 1");

    static_assert(Kokkos::is_view_v<wViewType>,
                  "KokkosBatched::TeamVectorQR::invoke: wViewType must be a Kokkos::View");
    static_assert(wViewType::rank() == 1, "KokkosBatched::TeamVectorQR::invoke: wViewType must have rank 1");

#ifndef NDEBUG
    if (!w.span_is_contiguous()) {
      Kokkos::printf("KokkosBatched::TeamVectorQR::invoke: w must have a contiguous span.");
      return 1;
    }
    // one reflector per column of the leading min(m, n) block
    if (t.extent_int(0) < Kokkos::min(A.extent_int(0), A.extent_int(1))) {
      Kokkos::printf("KokkosBatched::TeamVectorQR::invoke: t.extent(0) is less than min(A.extent(0), A.extent(1)).");
      return 1;
    }
#endif

    return TeamVectorQR_Internal::invoke(member, A.extent(0), A.extent(1), A.data(), A.stride(0), A.stride(1), t.data(),
                                         t.stride(0), w.data());
  }
};

}  // namespace KokkosBatched

#endif
