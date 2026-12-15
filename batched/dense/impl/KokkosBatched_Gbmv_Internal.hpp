// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBATCHED_GBMV_INTERNAL_HPP_
#define KOKKOSBATCHED_GBMV_INTERNAL_HPP_

/// \author Yuuichi Asahi (yuuichi.asahi@cea.fr)

#include <concepts>
#include <Kokkos_Core.hpp>
#include "KokkosBatched_Util.hpp"

namespace KokkosBatched {
namespace Impl {

/// \brief Computes one element of op(A)*x for a band matrix A in LAPACK band storage
///        NoTranspose: (A*x)(idx) = sum_j A(idx, j) x(j) over the band of row idx
///        Transpose/ConjTranspose: (op(A)*x)(idx) = sum_i op(A(i, idx)) x(i) over the band of column idx
template <typename ArgTrans, typename Op, typename ValueType>
KOKKOS_INLINE_FUNCTION ValueType gbmv_dot(Op op, const int idx, const int m, const int n, const int kl, const int ku,
                                          const ValueType *KOKKOS_RESTRICT A, const int as0, const int as1,
                                          const ValueType *KOKKOS_RESTRICT x, const int xs0) {
  ValueType sum(0);
  if constexpr (std::same_as<ArgTrans, Trans::NoTranspose>) {
    // Band limits for row i
    const int i = idx, j_start = Kokkos::max(0, i - kl), j_end = Kokkos::min(n - 1, i + ku);
    for (int j = j_start; j <= j_end; ++j) {
      // AB[ku + i - j, j] = A[i, j]
      sum += A[(ku + i - j) * as0 + j * as1] * x[j * xs0];
    }
  } else {
    // Band limits for column j
    const int j = idx, i_start = Kokkos::max(0, j - ku), i_end = Kokkos::min(m - 1, j + kl);
    for (int i = i_start; i <= i_end; ++i) {
      // AB[ku + i - j, j] = A[i, j]
      sum += op(A[(ku + i - j) * as0 + j * as1]) * x[i * xs0];
    }
  }
  return sum;
}

/// \brief y := alpha * op(A)*x + beta * y for one element of y
///        If beta == 0, y is not read (it may contain NaN or Inf on input).
///        If alpha == 0, A and x are not read.
template <typename ArgTrans, typename Op, typename AlphaType, typename ValueType, typename BetaType>
KOKKOS_INLINE_FUNCTION void gbmv_update(Op op, const int idx, const int m, const int n, const int kl, const int ku,
                                        const AlphaType alpha, const ValueType *KOKKOS_RESTRICT A, const int as0,
                                        const int as1, const ValueType *KOKKOS_RESTRICT x, const int xs0,
                                        const BetaType beta, /**/ ValueType *KOKKOS_RESTRICT y, const int ys0) {
  ValueType tmp(0);
  if (alpha != AlphaType(0)) tmp = alpha * gbmv_dot<ArgTrans>(op, idx, m, n, kl, ku, A, as0, as1, x, xs0);
  if (beta != BetaType(0)) tmp += beta * y[idx * ys0];
  y[idx * ys0] = tmp;
}

///
/// Serial Internal Impl
/// ====================

struct SerialGbmvInternal {
  template <typename ArgTrans, typename Op, typename AlphaType, typename ValueType, typename BetaType>
  KOKKOS_INLINE_FUNCTION static int invoke(Op op, const int m, const int n, const int kl, const int ku,
                                           const AlphaType alpha, const ValueType *KOKKOS_RESTRICT A, const int as0,
                                           const int as1, const ValueType *KOKKOS_RESTRICT x, const int xs0,
                                           const BetaType beta, /**/ ValueType *KOKKOS_RESTRICT y, const int ys0);
};

template <typename ArgTrans, typename Op, typename AlphaType, typename ValueType, typename BetaType>
KOKKOS_INLINE_FUNCTION int SerialGbmvInternal::invoke(Op op, const int m, const int n, const int kl, const int ku,
                                                      const AlphaType alpha, const ValueType *KOKKOS_RESTRICT A,
                                                      const int as0, const int as1, const ValueType *KOKKOS_RESTRICT x,
                                                      const int xs0, const BetaType beta,
                                                      /**/ ValueType *KOKKOS_RESTRICT y, const int ys0) {
  // y has length m (NoTranspose) or n (Transpose/ConjTranspose)
  // Each element of y is computed sequentially
  const int leny = std::same_as<ArgTrans, Trans::NoTranspose> ? m : n;
  for (int idx = 0; idx < leny; ++idx) {
    gbmv_update<ArgTrans>(op, idx, m, n, kl, ku, alpha, A, as0, as1, x, xs0, beta, y, ys0);
  }

  return 0;
}

///
/// Team Internal Impl
/// ==================

struct TeamGbmvInternal {
  template <typename ArgTrans, typename MemberType, typename Op, typename AlphaType, typename ValueType,
            typename BetaType>
  KOKKOS_INLINE_FUNCTION static int invoke(const MemberType &member, Op op, const int m, const int n, const int kl,
                                           const int ku, const AlphaType alpha, const ValueType *KOKKOS_RESTRICT A,
                                           const int as0, const int as1, const ValueType *KOKKOS_RESTRICT x,
                                           const int xs0, const BetaType beta, /**/ ValueType *KOKKOS_RESTRICT y,
                                           const int ys0);
};

template <typename ArgTrans, typename MemberType, typename Op, typename AlphaType, typename ValueType,
          typename BetaType>
KOKKOS_INLINE_FUNCTION int TeamGbmvInternal::invoke(const MemberType &member, Op op, const int m, const int n,
                                                    const int kl, const int ku, const AlphaType alpha,
                                                    const ValueType *KOKKOS_RESTRICT A, const int as0, const int as1,
                                                    const ValueType *KOKKOS_RESTRICT x, const int xs0,
                                                    const BetaType beta, /**/ ValueType *KOKKOS_RESTRICT y,
                                                    const int ys0) {
  // y has length m (NoTranspose) or n (Transpose/ConjTranspose)
  // Each element of y is computed by one team thread (TeamThreadRange).
  // The summation over the band is distributed over the vector lanes (ThreadVectorRange).
  //   Transpose/ConjTranspose (as zgbmv): y(j) := alpha * sum_i op(A(i, j)) x(i) + beta * y(j)
  //   NoTranspose (loop order i -> j):    y(i) := alpha * sum_j A(i, j) x(j) + beta * y(i)
  // so that each element of y is updated only once from a temporary (no atomics needed).
  const int leny = std::same_as<ArgTrans, Trans::NoTranspose> ? m : n;
  Kokkos::parallel_for(Kokkos::TeamThreadRange(member, leny), [&](const int idx) {
    ValueType temp(0);
    if (alpha != AlphaType(0)) {  // alpha == 0: A and x are not read
      if constexpr (std::same_as<ArgTrans, Trans::NoTranspose>) {
        // Band limits for row i: i - kl <= j <= i + ku
        const int i = idx, j_start = Kokkos::max(0, i - kl), j_end = Kokkos::min(n - 1, i + ku);
        const int len = Kokkos::max(0, j_end - j_start + 1);  // empty if i > n - 1 + kl
        Kokkos::parallel_reduce(
            Kokkos::ThreadVectorRange(member, len),
            [&](const int k, ValueType &ltemp) {
              const int j = j_start + k;
              // AB[ku + i - j, j] = A[i, j]
              ltemp += A[(ku + i - j) * as0 + j * as1] * x[j * xs0];
            },
            temp);
      } else {
        // Band limits for column j: j - ku <= i <= j + kl
        const int j = idx, i_start = Kokkos::max(0, j - ku), i_end = Kokkos::min(m - 1, j + kl);
        const int len = Kokkos::max(0, i_end - i_start + 1);  // empty if j > m - 1 + ku
        Kokkos::parallel_reduce(
            Kokkos::ThreadVectorRange(member, len),
            [&](const int k, ValueType &ltemp) {
              const int i = i_start + k;
              // AB[ku + i - j, j] = A[i, j]
              ltemp += op(A[(ku + i - j) * as0 + j * as1]) * x[i * xs0];
            },
            temp);
      }
    }

    // temp is available on all vector lanes: update y only once from a single lane
    Kokkos::single(Kokkos::PerThread(member), [&]() {
      ValueType ytmp = alpha * temp;
      if (beta != BetaType(0)) ytmp += beta * y[idx * ys0];  // beta == 0: y is not read
      y[idx * ys0] = ytmp;
    });
  });

  return 0;
}

///
/// TeamVector Internal Impl
/// ========================

struct TeamVectorGbmvInternal {
  template <typename ArgTrans, typename MemberType, typename Op, typename AlphaType, typename ValueType,
            typename BetaType>
  KOKKOS_INLINE_FUNCTION static int invoke(const MemberType &member, Op op, const int m, const int n, const int kl,
                                           const int ku, const AlphaType alpha, const ValueType *KOKKOS_RESTRICT A,
                                           const int as0, const int as1, const ValueType *KOKKOS_RESTRICT x,
                                           const int xs0, const BetaType beta, /**/ ValueType *KOKKOS_RESTRICT y,
                                           const int ys0);
};

template <typename ArgTrans, typename MemberType, typename Op, typename AlphaType, typename ValueType,
          typename BetaType>
KOKKOS_INLINE_FUNCTION int TeamVectorGbmvInternal::invoke(const MemberType &member, Op op, const int m, const int n,
                                                          const int kl, const int ku, const AlphaType alpha,
                                                          const ValueType *KOKKOS_RESTRICT A, const int as0,
                                                          const int as1, const ValueType *KOKKOS_RESTRICT x,
                                                          const int xs0, const BetaType beta,
                                                          /**/ ValueType *KOKKOS_RESTRICT y, const int ys0) {
  // y has length m (NoTranspose) or n (Transpose/ConjTranspose)
  // Each element of y is computed by one vector lane of one team thread
  const int leny = std::same_as<ArgTrans, Trans::NoTranspose> ? m : n;
  Kokkos::parallel_for(Kokkos::TeamVectorRange(member, leny), [&](const int idx) {
    gbmv_update<ArgTrans>(op, idx, m, n, kl, ku, alpha, A, as0, as1, x, xs0, beta, y, ys0);
  });

  return 0;
}

}  // namespace Impl
}  // namespace KokkosBatched

#endif  // KOKKOSBATCHED_GBMV_INTERNAL_HPP_
