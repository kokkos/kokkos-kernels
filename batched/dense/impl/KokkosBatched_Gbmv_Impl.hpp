// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBATCHED_GBMV_IMPL_HPP_
#define KOKKOSBATCHED_GBMV_IMPL_HPP_

#include <concepts>
#include <KokkosBlas_util.hpp>
#include <KokkosBatched_Util.hpp>
#include "KokkosBatched_Gbmv_Internal.hpp"

namespace KokkosBatched {
namespace Impl {

/// \brief Returns the number of rows m of the band matrix A.
/// m is the length of y for NoTranspose and the length of x for Transpose/ConjTranspose.
template <typename ArgTrans, typename XViewType, typename YViewType>
KOKKOS_INLINE_FUNCTION int gbmv_num_rows(const XViewType &x, const YViewType &y) {
  if constexpr (std::same_as<ArgTrans, Trans::NoTranspose>) {
    return y.extent_int(0);
  } else {
    return x.extent_int(0);
  }
}

template <typename ArgTrans, typename AViewType, typename XViewType, typename YViewType>
KOKKOS_INLINE_FUNCTION static int check_gbmv_input([[maybe_unused]] const AViewType &A,
                                                   [[maybe_unused]] const XViewType &x,
                                                   [[maybe_unused]] const YViewType &y, [[maybe_unused]] const int kl,
                                                   [[maybe_unused]] const int ku) {
  static_assert(Kokkos::is_view_v<AViewType>, "KokkosBatched::gbmv: AViewType is not a Kokkos::View.");
  static_assert(Kokkos::is_view_v<XViewType>, "KokkosBatched::gbmv: XViewType is not a Kokkos::View.");
  static_assert(Kokkos::is_view_v<YViewType>, "KokkosBatched::gbmv: YViewType is not a Kokkos::View.");
  static_assert(AViewType::rank == 2, "KokkosBatched::gbmv: AViewType must have rank 2.");
  static_assert(XViewType::rank == 1, "KokkosBatched::gbmv: XViewType must have rank 1.");
  static_assert(YViewType::rank == 1, "KokkosBatched::gbmv: YViewType must have rank 1.");

#ifndef NDEBUG
  if (kl < 0) {
    Kokkos::printf("KokkosBatched::gbmv: input parameter kl must not be less than 0: kl = %d\n", kl);
    return 1;
  }

  if (ku < 0) {
    Kokkos::printf("KokkosBatched::gbmv: input parameter ku must not be less than 0: ku = %d\n", ku);
    return 1;
  }

  const int lda = A.extent_int(0);
  if (lda < (kl + ku + 1)) {
    Kokkos::printf(
        "KokkosBatched::gbmv: leading dimension of A must be at least kl + ku + 1: "
        "lda = %d, kl = %d, ku = %d\n",
        lda, kl, ku);
    return 1;
  }

  // n is the number of columns of A. x (NoTranspose) or y (Transpose/ConjTranspose) must have length n.
  const int n = A.extent_int(1);
  if constexpr (std::same_as<ArgTrans, Trans::NoTranspose>) {
    if (x.extent_int(0) != n) {
      Kokkos::printf(
          "KokkosBatched::gbmv: Dimensions of A and x do not match: A: %d x %d, x: %d\n"
          "x.extent(0) must be equal to A.extent(1)\n",
          lda, n, x.extent_int(0));
      return 1;
    }
  } else {
    if (y.extent_int(0) != n) {
      Kokkos::printf(
          "KokkosBatched::gbmv: Dimensions of A and y do not match: A: %d x %d, y: %d\n"
          "y.extent(0) must be equal to A.extent(1) for Transpose/ConjTranspose\n",
          lda, n, y.extent_int(0));
      return 1;
    }
  }
#endif
  return 0;
}
}  // namespace Impl

// Serial gbmv interface
// A: alpha * A * x    + beta * y (NoTrans)
// A: alpha * A**T * x + beta * y (Trans)
// A: alpha * A**H * x + beta * y (ConjTrans)
template <typename ArgTrans>
template <typename AlphaType, typename AViewType, typename XViewType, typename BetaType, typename YViewType>
KOKKOS_INLINE_FUNCTION int SerialGbmv<ArgTrans>::invoke(const AlphaType alpha, const AViewType &A, const XViewType &x,
                                                        const BetaType beta, const YViewType &y, const int kl,
                                                        const int ku) {
  auto info = Impl::check_gbmv_input<ArgTrans>(A, x, y, kl, ku);
  if (info) return info;

  const int m = Impl::gbmv_num_rows<ArgTrans>(x, y), n = A.extent_int(1);

  // Quick return if possible
  if ((m == 0) || (n == 0) || (alpha == AlphaType(0) && beta == BetaType(1))) return 0;

  using op = std::conditional_t<std::same_as<ArgTrans, Trans::ConjTranspose>, KokkosBlas::Impl::OpConj,
                                KokkosBlas::Impl::OpID>;
  return Impl::SerialGbmvInternal::invoke<ArgTrans>(op(), m, n, kl, ku, alpha, A.data(), A.stride(0), A.stride(1),
                                                    x.data(), x.stride(0), beta, y.data(), y.stride(0));
}

// Team gbmv interface
// A: alpha * A * x    + beta * y (NoTrans)
// A: alpha * A**T * x + beta * y (Trans)
// A: alpha * A**H * x + beta * y (ConjTrans)
template <typename MemberType, typename ArgTrans>
template <typename AlphaType, typename AViewType, typename XViewType, typename BetaType, typename YViewType>
KOKKOS_INLINE_FUNCTION int TeamGbmv<MemberType, ArgTrans>::invoke(const MemberType &member, const AlphaType alpha,
                                                                  const AViewType &A, const XViewType &x,
                                                                  const BetaType beta, const YViewType &y, const int kl,
                                                                  const int ku) {
  auto info = Impl::check_gbmv_input<ArgTrans>(A, x, y, kl, ku);
  if (info) return info;

  const int m = Impl::gbmv_num_rows<ArgTrans>(x, y), n = A.extent_int(1);

  // Quick return if possible
  if ((m == 0) || (n == 0) || (alpha == AlphaType(0) && beta == BetaType(1))) return 0;

  using op = std::conditional_t<std::same_as<ArgTrans, Trans::ConjTranspose>, KokkosBlas::Impl::OpConj,
                                KokkosBlas::Impl::OpID>;
  return Impl::TeamGbmvInternal::invoke<ArgTrans>(member, op(), m, n, kl, ku, alpha, A.data(), A.stride(0), A.stride(1),
                                                  x.data(), x.stride(0), beta, y.data(), y.stride(0));
}

// TeamVector gbmv interface
// A: alpha * A * x    + beta * y (NoTrans)
// A: alpha * A**T * x + beta * y (Trans)
// A: alpha * A**H * x + beta * y (ConjTrans)
template <typename MemberType, typename ArgTrans>
template <typename AlphaType, typename AViewType, typename XViewType, typename BetaType, typename YViewType>
KOKKOS_INLINE_FUNCTION int TeamVectorGbmv<MemberType, ArgTrans>::invoke(const MemberType &member, const AlphaType alpha,
                                                                        const AViewType &A, const XViewType &x,
                                                                        const BetaType beta, const YViewType &y,
                                                                        const int kl, const int ku) {
  auto info = Impl::check_gbmv_input<ArgTrans>(A, x, y, kl, ku);
  if (info) return info;

  const int m = Impl::gbmv_num_rows<ArgTrans>(x, y), n = A.extent_int(1);

  // Quick return if possible
  if ((m == 0) || (n == 0) || (alpha == AlphaType(0) && beta == BetaType(1))) return 0;

  using op = std::conditional_t<std::same_as<ArgTrans, Trans::ConjTranspose>, KokkosBlas::Impl::OpConj,
                                KokkosBlas::Impl::OpID>;
  return Impl::TeamVectorGbmvInternal::invoke<ArgTrans>(member, op(), m, n, kl, ku, alpha, A.data(), A.stride(0),
                                                        A.stride(1), x.data(), x.stride(0), beta, y.data(),
                                                        y.stride(0));
}

}  // namespace KokkosBatched

#endif  // KOKKOSBATCHED_GBMV_IMPL_HPP_
