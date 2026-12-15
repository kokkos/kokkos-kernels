// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBATCHED_GBMV_HPP
#define KOKKOSBATCHED_GBMV_HPP

#include <concepts>
#include "KokkosBatched_Util.hpp"

namespace KokkosBatched {

/// \brief Serial Batched Gbmv:
///
/// Performs one of the matrix-vector operations
///   y := alpha*op(A)*x + beta*y,
///   where alpha and beta are scalars, A is an m by n band matrix with kl sub-diagonals and ku super-diagonals,
///   op(A) = A (ArgTrans==NoTranspose), op(A) = A**T (ArgTrans==Transpose) or op(A) = A**H
///   (ArgTrans==ConjTranspose).
///   x and y are vectors of length n and m (NoTranspose) or m and n (Transpose, ConjTranspose).
///
/// \tparam ArgTrans: Type indicating the form of op(A): Trans::NoTranspose, Trans::Transpose or
/// Trans::ConjTranspose
template <typename ArgTrans>
struct SerialGbmv {
  static_assert(KokkosBlas::is_trans_v<ArgTrans>,
                "KokkosBatched::gbmv: Use Trans::NoTranspose, Trans::Transpose or Trans::ConjTranspose");

  /// \tparam AlphaType: Scalar type of alpha
  /// \tparam AViewType: Input type for the matrix A, needs to be a 2D view
  /// \tparam XViewType: Input type for the vector x, needs to be a 1D view
  /// \tparam BetaType: Scalar type of beta
  /// \tparam YViewType: Input/Output type for the vector y, needs to be a 1D view
  ///
  /// \param[in] alpha: Scalar alpha
  /// \param[in] A: A is a (lda, n) matrix with lda >= kl + ku + 1 holding the band matrix in LAPACK band storage:
  /// A(ku + i - j, j) = A_dense(i, j) for max(0, j - ku) <= i <= min(m - 1, j + kl). Elements in A that do not
  /// correspond to elements in the band matrix (such as the top left ku by ku triangle) are not referenced.
  /// \param[in] x: x is a vector of length n (NoTranspose) or m (Transpose, ConjTranspose)
  /// \param[in] beta: Scalar beta. When beta is zero, y need not be set on input
  /// \param[in,out] y: y is a vector of length m (NoTranspose) or n (Transpose, ConjTranspose).
  /// On exit, y is overwritten by alpha*op(A)*x + beta*y
  /// \param[in] kl: The number of subdiagonals within the band of A. kl >= 0
  /// \param[in] ku: The number of superdiagonals within the band of A. ku >= 0
  ///
  /// The number of columns n is A.extent(1). The number of rows m is y.extent(0) (NoTranspose) or x.extent(0)
  /// (Transpose, ConjTranspose).
  ///
  /// No nested parallel_for is used inside of the function.
  ///
  template <typename AlphaType, typename AViewType, typename XViewType, typename BetaType, typename YViewType>
  KOKKOS_INLINE_FUNCTION static int invoke(const AlphaType alpha, const AViewType &A, const XViewType &x,
                                           const BetaType beta, const YViewType &y, const int kl, const int ku);
};

/// \brief Team Batched Gbmv:
///
/// Performs one of the matrix-vector operations
///   y := alpha*op(A)*x + beta*y,
///   where alpha and beta are scalars, A is an m by n band matrix with kl sub-diagonals and ku super-diagonals,
///   op(A) = A (ArgTrans==NoTranspose), op(A) = A**T (ArgTrans==Transpose) or op(A) = A**H
///   (ArgTrans==ConjTranspose).
///   x and y are vectors of length n and m (NoTranspose) or m and n (Transpose, ConjTranspose).
///
/// \tparam MemberType: Member type of the Kokkos team policy
/// \tparam ArgTrans: Type indicating the form of op(A): Trans::NoTranspose, Trans::Transpose or
/// Trans::ConjTranspose
template <typename MemberType, typename ArgTrans>
struct TeamGbmv {
  static_assert(KokkosBlas::is_trans_v<ArgTrans>,
                "KokkosBatched::gbmv: Use Trans::NoTranspose, Trans::Transpose or Trans::ConjTranspose");

  /// \tparam AlphaType: Scalar type of alpha
  /// \tparam AViewType: Input type for the matrix A, needs to be a 2D view
  /// \tparam XViewType: Input type for the vector x, needs to be a 1D view
  /// \tparam BetaType: Scalar type of beta
  /// \tparam YViewType: Input/Output type for the vector y, needs to be a 1D view
  ///
  /// \param[in] member: Kokkos team member
  /// \param[in] alpha: Scalar alpha
  /// \param[in] A: A is a (lda, n) matrix with lda >= kl + ku + 1 holding the band matrix in LAPACK band storage:
  /// A(ku + i - j, j) = A_dense(i, j) for max(0, j - ku) <= i <= min(m - 1, j + kl). Elements in A that do not
  /// correspond to elements in the band matrix (such as the top left ku by ku triangle) are not referenced.
  /// \param[in] x: x is a vector of length n (NoTranspose) or m (Transpose, ConjTranspose)
  /// \param[in] beta: Scalar beta. When beta is zero, y need not be set on input
  /// \param[in,out] y: y is a vector of length m (NoTranspose) or n (Transpose, ConjTranspose).
  /// On exit, y is overwritten by alpha*op(A)*x + beta*y
  /// \param[in] kl: The number of subdiagonals within the band of A. kl >= 0
  /// \param[in] ku: The number of superdiagonals within the band of A. ku >= 0
  ///
  /// The number of columns n is A.extent(1). The number of rows m is y.extent(0) (NoTranspose) or x.extent(0)
  /// (Transpose, ConjTranspose).
  ///
  /// The elements of y are distributed over the team threads (TeamThreadRange) and the summation over the band
  /// for each element is distributed over the vector lanes (ThreadVectorRange).
  ///
  template <typename AlphaType, typename AViewType, typename XViewType, typename BetaType, typename YViewType>
  KOKKOS_INLINE_FUNCTION static int invoke(const MemberType &member, const AlphaType alpha, const AViewType &A,
                                           const XViewType &x, const BetaType beta, const YViewType &y, const int kl,
                                           const int ku);
};

/// \brief TeamVector Batched Gbmv:
///
/// Performs one of the matrix-vector operations
///   y := alpha*op(A)*x + beta*y,
///   where alpha and beta are scalars, A is an m by n band matrix with kl sub-diagonals and ku super-diagonals,
///   op(A) = A (ArgTrans==NoTranspose), op(A) = A**T (ArgTrans==Transpose) or op(A) = A**H
///   (ArgTrans==ConjTranspose).
///   x and y are vectors of length n and m (NoTranspose) or m and n (Transpose, ConjTranspose).
///
/// \tparam MemberType: Member type of the Kokkos team policy
/// \tparam ArgTrans: Type indicating the form of op(A): Trans::NoTranspose, Trans::Transpose or
/// Trans::ConjTranspose
template <typename MemberType, typename ArgTrans>
struct TeamVectorGbmv {
  static_assert(KokkosBlas::is_trans_v<ArgTrans>,
                "KokkosBatched::gbmv: Use Trans::NoTranspose, Trans::Transpose or Trans::ConjTranspose");

  /// \tparam AlphaType: Scalar type of alpha
  /// \tparam AViewType: Input type for the matrix A, needs to be a 2D view
  /// \tparam XViewType: Input type for the vector x, needs to be a 1D view
  /// \tparam BetaType: Scalar type of beta
  /// \tparam YViewType: Input/Output type for the vector y, needs to be a 1D view
  ///
  /// \param[in] member: Kokkos team member
  /// \param[in] alpha: Scalar alpha
  /// \param[in] A: A is a (lda, n) matrix with lda >= kl + ku + 1 holding the band matrix in LAPACK band storage:
  /// A(ku + i - j, j) = A_dense(i, j) for max(0, j - ku) <= i <= min(m - 1, j + kl). Elements in A that do not
  /// correspond to elements in the band matrix (such as the top left ku by ku triangle) are not referenced.
  /// \param[in] x: x is a vector of length n (NoTranspose) or m (Transpose, ConjTranspose)
  /// \param[in] beta: Scalar beta. When beta is zero, y need not be set on input
  /// \param[in,out] y: y is a vector of length m (NoTranspose) or n (Transpose, ConjTranspose).
  /// On exit, y is overwritten by alpha*op(A)*x + beta*y
  /// \param[in] kl: The number of subdiagonals within the band of A. kl >= 0
  /// \param[in] ku: The number of superdiagonals within the band of A. ku >= 0
  ///
  /// The number of columns n is A.extent(1). The number of rows m is y.extent(0) (NoTranspose) or x.extent(0)
  /// (Transpose, ConjTranspose).
  ///
  /// The elements of y are distributed over the team threads and vector lanes (TeamVectorRange).
  ///
  template <typename AlphaType, typename AViewType, typename XViewType, typename BetaType, typename YViewType>
  KOKKOS_INLINE_FUNCTION static int invoke(const MemberType &member, const AlphaType alpha, const AViewType &A,
                                           const XViewType &x, const BetaType beta, const YViewType &y, const int kl,
                                           const int ku);
};

}  // namespace KokkosBatched

#include "KokkosBatched_Gbmv_Impl.hpp"

#endif  // KOKKOSBATCHED_GBMV_HPP
