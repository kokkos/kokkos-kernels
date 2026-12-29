// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBATCHED_SYPMV_INTERNAL_HPP_
#define KOKKOSBATCHED_SYPMV_INTERNAL_HPP_
#include <concepts>
#include <Kokkos_Core.hpp>
#include "KokkosBatched_Util.hpp"

namespace KokkosBatched {
namespace Impl {

/// \brief Computes one element of A*x for a symmetric/hermitian matrix A in packed storage
///        (A*x)(i) = sym_op(A(i, i)) x(i) + sum_{j != i} A(i, j) x(j)
///        where only the triangle specified by ArgUplo is stored and the other triangle is
///        obtained from A(i, j) = op(A(j, i))
template <typename ArgUplo, typename Op, typename SymOp, typename ValueType>
KOKKOS_INLINE_FUNCTION ValueType sypmv_dot(Op op, SymOp sym_op, const int i, const int n,
                                           const ValueType *KOKKOS_RESTRICT ap, const int as0,
                                           const ValueType *KOKKOS_RESTRICT x, const int xs0) {
  if constexpr (std::same_as<ArgUplo, KokkosBatched::Uplo::Lower>) {
    // Lower triangular specific implementation
    auto index    = [&](const int i0, const int i1) { return (i1 * (2 * n - i1 - 1) / 2 + i0) * as0; };
    ValueType sum = sym_op(ap[index(i, i)]) * x[i * xs0];
    // Lower triangle:
    // A[i, j] * x[j], j < i
    for (int j = 0; j < i; j++) {
      sum += ap[index(i, j)] * x[j * xs0];
    }
    // Hermitian contribution:
    // conj(A[j, i]) * x[j], j > i
    for (int j = i + 1; j < n; j++) {
      sum += op(ap[index(j, i)]) * x[j * xs0];
    }
    return sum;
  } else {
    // Upper triangular specific implementation
    auto index    = [&](const int i0, const int i1) { return (i1 * (i1 + 1) / 2 + i0) * as0; };
    ValueType sum = sym_op(ap[index(i, i)]) * x[i * xs0];
    // Upper triangle:
    // A[i, j] * x[j], j > i
    for (int j = i + 1; j < n; j++) {
      sum += ap[index(i, j)] * x[j * xs0];
    }
    // Hermitian contribution:
    // conj(A[j, i]) * x[j], j < i
    for (int j = 0; j < i; j++) {
      sum += op(ap[index(j, i)]) * x[j * xs0];
    }
    return sum;
  }
}

/// \brief y := alpha * A*x + beta * y for one element of y
///        If beta == 0, y is not read (it may contain NaN or Inf on input).
///        If alpha == 0, A and x are not read.
template <typename ArgUplo, typename Op, typename SymOp, typename ScalarType, typename ValueType>
KOKKOS_INLINE_FUNCTION void sypmv_update(Op op, SymOp sym_op, const int idx, const int n, const ScalarType alpha,
                                         const ValueType *KOKKOS_RESTRICT ap, const int as0,
                                         const ValueType *KOKKOS_RESTRICT x, const int xs0, const ScalarType beta,
                                         ValueType *KOKKOS_RESTRICT y, const int ys0) {
  ValueType tmp(0);
  if (alpha != ScalarType(0)) tmp = alpha * sypmv_dot<ArgUplo>(op, sym_op, idx, n, ap, as0, x, xs0);
  if (beta != ScalarType(0)) tmp += beta * y[idx * ys0];
  y[idx * ys0] = tmp;
}

///
/// Serial Internal Impl
/// ====================

struct SerialSypmvInternal {
  template <typename ArgUplo, typename Op, typename SymOp, typename ScalarType, typename ValueType>
  KOKKOS_INLINE_FUNCTION static int invoke(Op op, SymOp sym_op, const int n, const ScalarType alpha,
                                           const ValueType *KOKKOS_RESTRICT ap, const int as0,
                                           const ValueType *KOKKOS_RESTRICT x, const int xs0, const ScalarType beta,
                                           ValueType *KOKKOS_RESTRICT y, const int ys0);
};

template <typename ArgUplo, typename Op, typename SymOp, typename ScalarType, typename ValueType>
KOKKOS_INLINE_FUNCTION int SerialSypmvInternal::invoke(Op op, SymOp sym_op, const int n, const ScalarType alpha,
                                                       const ValueType *KOKKOS_RESTRICT ap, const int as0,
                                                       const ValueType *KOKKOS_RESTRICT x, const int xs0,
                                                       const ScalarType beta, ValueType *KOKKOS_RESTRICT y,
                                                       const int ys0) {
  // Each element of y is computed sequentially
  for (int idx = 0; idx < n; ++idx) {
    sypmv_update<ArgUplo>(op, sym_op, idx, n, alpha, ap, as0, x, xs0, beta, y, ys0);
  }

  return 0;
}

///
/// Team Internal Impl
/// ==================

struct TeamSypmvInternal {
  template <typename ArgUplo, typename MemberType, typename Op, typename SymOp, typename ScalarType, typename ValueType>
  KOKKOS_INLINE_FUNCTION static int invoke(const MemberType &member, Op op, SymOp sym_op, const int n,
                                           const ScalarType alpha, const ValueType *KOKKOS_RESTRICT ap, const int as0,
                                           const ValueType *KOKKOS_RESTRICT x, const int xs0, const ScalarType beta,
                                           ValueType *KOKKOS_RESTRICT y, const int ys0);
};

template <typename ArgUplo, typename MemberType, typename Op, typename SymOp, typename ScalarType, typename ValueType>
KOKKOS_INLINE_FUNCTION int TeamSypmvInternal::invoke(const MemberType &member, Op op, SymOp sym_op, const int n,
                                                     const ScalarType alpha, const ValueType *KOKKOS_RESTRICT ap,
                                                     const int as0, const ValueType *KOKKOS_RESTRICT x, const int xs0,
                                                     const ScalarType beta, ValueType *KOKKOS_RESTRICT y,
                                                     const int ys0) {
  // Each element of y is computed by one team thread (TeamThreadRange).
  // The summations over the lower and upper triangles are distributed over the vector lanes (ThreadVectorRange).
  Kokkos::parallel_for(Kokkos::TeamThreadRange(member, n), [&](const int i) {
    ValueType sum(0);
    if (alpha != ScalarType(0)) {  // alpha == 0: A and x are not read
      if constexpr (std::same_as<ArgUplo, KokkosBatched::Uplo::Lower>) {
        // Lower triangular specific implementation
        auto index = [&](const int i0, const int i1) { return (i1 * (2 * n - i1 - 1) / 2 + i0) * as0; };
        // Lower triangle:
        // A[i, j] * x[j], j < i
        ValueType sum_lower(0);
        Kokkos::parallel_reduce(
            Kokkos::ThreadVectorRange(member, i),
            [&](const int j, ValueType &update) { update += ap[index(i, j)] * x[j * xs0]; },
            sum_lower);  // end of parallel_reduce

        // Hermitian contribution:
        // conj(A[j, i]) * x[j], j > i
        ValueType sum_upper(0);
        Kokkos::parallel_reduce(
            Kokkos::ThreadVectorRange(member, (n - i - 1)),
            [&](const int j, ValueType &update) { update += op(ap[index(j + i + 1, i)]) * x[(j + i + 1) * xs0]; },
            sum_upper);  // end of parallel_reduce

        sum = sym_op(ap[index(i, i)]) * x[i * xs0] + sum_lower + sum_upper;
      } else {
        // Upper triangular specific implementation
        auto index = [&](const int i0, const int i1) { return (i1 * (i1 + 1) / 2 + i0) * as0; };
        // Upper triangle:
        // A[i, j] * x[j], j > i
        ValueType sum_upper(0);
        Kokkos::parallel_reduce(
            Kokkos::ThreadVectorRange(member, (n - i - 1)),
            [&](const int j, ValueType &update) { update += ap[index(i, j + i + 1)] * x[(j + i + 1) * xs0]; },
            sum_upper);  // end of parallel_reduce

        // Hermitian contribution:
        // conj(A[j, i]) * x[j], j < i
        ValueType sum_lower(0);
        Kokkos::parallel_reduce(
            Kokkos::ThreadVectorRange(member, i),
            [&](const int j, ValueType &update) { update += op(ap[index(j, i)]) * x[j * xs0]; },
            sum_lower);  // end of parallel_reduce

        sum = sym_op(ap[index(i, i)]) * x[i * xs0] + sum_lower + sum_upper;
      }
    }

    // sum is available on all vector lanes: update y only once from a single lane
    Kokkos::single(Kokkos::PerThread(member), [&]() {
      ValueType ytmp = alpha * sum;
      if (beta != ScalarType(0)) ytmp += beta * y[i * ys0];  // beta == 0: y is not read
      y[i * ys0] = ytmp;
    });
  });

  return 0;
}

///
/// TeamVector Internal Impl
/// ========================

struct TeamVectorSypmvInternal {
  template <typename ArgUplo, typename MemberType, typename Op, typename SymOp, typename ScalarType, typename ValueType>
  KOKKOS_INLINE_FUNCTION static int invoke(const MemberType &member, Op op, SymOp sym_op, const int n,
                                           const ScalarType alpha, const ValueType *KOKKOS_RESTRICT ap, const int as0,
                                           const ValueType *KOKKOS_RESTRICT x, const int xs0, const ScalarType beta,
                                           ValueType *KOKKOS_RESTRICT y, const int ys0);
};

template <typename ArgUplo, typename MemberType, typename Op, typename SymOp, typename ScalarType, typename ValueType>
KOKKOS_INLINE_FUNCTION int TeamVectorSypmvInternal::invoke(const MemberType &member, Op op, SymOp sym_op, const int n,
                                                           const ScalarType alpha, const ValueType *KOKKOS_RESTRICT ap,
                                                           const int as0, const ValueType *KOKKOS_RESTRICT x,
                                                           const int xs0, const ScalarType beta,
                                                           ValueType *KOKKOS_RESTRICT y, const int ys0) {
  // Each element of y is computed by one vector lane of one team thread
  Kokkos::parallel_for(Kokkos::TeamVectorRange(member, n), [&](const int idx) {
    sypmv_update<ArgUplo>(op, sym_op, idx, n, alpha, ap, as0, x, xs0, beta, y, ys0);
  });

  return 0;
}

}  // namespace Impl
}  // namespace KokkosBatched

#endif  // KOKKOSBATCHED_SYPMV_INTERNAL_HPP_
