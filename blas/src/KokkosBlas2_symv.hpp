// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS2_SYMV_HPP_
#define KOKKOSBLAS2_SYMV_HPP_

/// \file KokkosBlas2_symv.hpp
/// \brief BLAS 2 symmetric and Hermitian matrix-vector multiplication kernels.

#include <KokkosBlas1_scal.hpp>
#include <KokkosBlas2_symv_spec.hpp>
#include <KokkosKernels_ArithTraits.hpp>
#include <KokkosKernels_helpers.hpp>
#include <KokkosKernels_Error.hpp>
#include <sstream>
#include <type_traits>

namespace KokkosBlas {

/// \brief Dense symmetric matrix-vector multiply: y = beta*y + alpha*A*x.
///
/// Only the triangle of A selected by uplo is referenced, the other one is
/// deduced by symmetry. For complex scalars A is symmetric, not Hermitian: no
/// entry is conjugated.
///
/// \tparam ExecutionSpace Kokkos execution space where the kernel runs
/// \tparam AViewType Input symmetric matrix, as a rank 2 Kokkos::View
/// \tparam XViewType Input vector, as a rank 1 Kokkos::View
/// \tparam YViewType Output vector, as a nonconst rank 1 Kokkos::View
/// \tparam Hermitian If true A is Hermitian instead of symmetric, see hemv
///
/// \param space [in] execution space instance on which to run the
///   kernel. This may contain information about which stream to
///   run on.
/// \param uplo [in] "U" or "u" if the upper triangle of A is stored, "L" or
///   "l" if the lower triangle of A is stored, regardless of the layout of A.
///   All characters after the first are ignored.
/// \param alpha [in] Input coefficient of A*x
/// \param A [in] Input symmetric matrix, as a rank 2 Kokkos::View
/// \param x [in] Input vector, as a rank 1 Kokkos::View
/// \param beta [in] Input coefficient of y
/// \param y [in/out] Output vector, as a nonconst rank 1 Kokkos::View
template <class ExecutionSpace, class AViewType, class XViewType, class YViewType, bool Hermitian = false>
void symv(const ExecutionSpace& space, const char uplo[], typename AViewType::const_value_type& alpha,
          const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta, const YViewType& y) {
  static_assert(Kokkos::is_execution_space_v<ExecutionSpace>,
                "KokkosBlas::symv: ExecutionSpace must be a valid Kokkos execution space.");
  static_assert(Kokkos::is_view_v<AViewType>, "KokkosBlas::symv: AViewType must be a Kokkos::View.");
  static_assert(Kokkos::is_view_v<XViewType>, "KokkosBlas::symv: XViewType must be a Kokkos::View.");
  static_assert(Kokkos::is_view_v<YViewType>, "KokkosBlas::symv: YViewType must be a Kokkos::View.");
  static_assert(static_cast<int>(AViewType::rank()) == 2, "KokkosBlas::symv: AViewType must have rank 2.");
  static_assert(static_cast<int>(XViewType::rank()) == 1, "KokkosBlas::symv: XViewType must have rank 1.");
  static_assert(static_cast<int>(YViewType::rank()) == 1, "KokkosBlas::symv: YViewType must have rank 1.");
  static_assert(!std::is_const_v<typename YViewType::value_type>,
                "KokkosBlas::symv: YViewType must have non-const values.");
  static_assert(Kokkos::SpaceAccessibility<ExecutionSpace, typename AViewType::memory_space>::accessible,
                "KokkosBlas::symv: AViewType must be accessible from ExecutionSpace");
  static_assert(Kokkos::SpaceAccessibility<ExecutionSpace, typename XViewType::memory_space>::accessible,
                "KokkosBlas::symv: XViewType must be accessible from ExecutionSpace");
  static_assert(Kokkos::SpaceAccessibility<ExecutionSpace, typename YViewType::memory_space>::accessible,
                "KokkosBlas::symv: YViewType must be accessible from ExecutionSpace");

  constexpr const char* name = Hermitian ? "KokkosBlas::hemv" : "KokkosBlas::symv";

  // Check compatibility of dimensions at run time.
  if ((A.extent(0) != A.extent(1)) || (A.extent(0) != x.extent(0)) || (A.extent(1) != y.extent(0))) {
    std::ostringstream os;
    os << name << ": A.extent(0), A.extent(1), x.extent(0) and "
       << "y.extent(0) should all be equal, however their respective "
       << "values are: " << A.extent(0) << ", " << A.extent(1) << ", " << x.extent(0) << " and " << y.extent(0);
    KokkosKernels::Impl::throw_runtime_exception(os.str());
  }

  if (uplo[0] != 'U' && uplo[0] != 'u' && uplo[0] != 'L' && uplo[0] != 'l') {
    std::ostringstream os;
    os << name << ": uplo[0] = '" << uplo[0] << "'. Valid values are 'U', 'u', 'L' and 'l'.";
    KokkosKernels::Impl::throw_runtime_exception(os.str());
  }

  // Nothing to update
  if (y.extent(0) == 0) return;

  // A and x are not referenced when alpha is zero: y = beta*y
  if (alpha == KokkosKernels::ArithTraits<typename AViewType::non_const_value_type>::zero()) {
    using KAT_Y = KokkosKernels::ArithTraits<typename YViewType::non_const_value_type>;
    if (beta == KAT_Y::zero()) {
      // Some TPLs propagate NaN and Inf in scal when beta is zero, but y may not be initialized
      Kokkos::deep_copy(space, y, KAT_Y::zero());
    } else {
      KokkosBlas::scal(space, y, beta, y);
    }
    return;
  }

  using ALayout = typename AViewType::array_layout;

  // Minimize the number of Impl::SYMV instantiations, by
  // standardizing on particular View specializations for its template
  // parameters.
  using AVT = Kokkos::View<typename AViewType::const_value_type**, ALayout, ExecutionSpace,
                           Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  using XVT = Kokkos::View<typename XViewType::const_value_type*,
                           typename KokkosKernels::Impl::GetUnifiedLayoutPreferring<XViewType, ALayout>::array_layout,
                           ExecutionSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  using YVT = Kokkos::View<typename YViewType::non_const_value_type*,
                           typename KokkosKernels::Impl::GetUnifiedLayoutPreferring<YViewType, ALayout>::array_layout,
                           ExecutionSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  AVT A_internal = KokkosKernels::Impl::unificationCast<AVT>(A);
  XVT x_internal = KokkosKernels::Impl::unificationCast<XVT>(x);
  YVT y_internal = KokkosKernels::Impl::unificationCast<YVT>(y);

  Impl::SYMV<ExecutionSpace, AVT, XVT, YVT, Hermitian>::symv(space, uplo, alpha, A_internal, x_internal, beta,
                                                             y_internal);
}

/// \brief Dense Hermitian matrix-vector multiply: y = beta*y + alpha*A*x.
///
/// Only the triangle of A selected by uplo is referenced, the other one is its
/// conjugate transpose. The imaginary part of the diagonal is assumed to be
/// zero and is ignored. For real scalars this is the same as symv.
///
/// \tparam ExecutionSpace Kokkos execution space where the kernel runs
/// \tparam AViewType Input Hermitian matrix, as a rank 2 Kokkos::View
/// \tparam XViewType Input vector, as a rank 1 Kokkos::View
/// \tparam YViewType Output vector, as a nonconst rank 1 Kokkos::View
///
/// \param space [in] execution space instance on which to run the
///   kernel. This may contain information about which stream to
///   run on.
/// \param uplo [in] "U" or "u" if the upper triangle of A is stored, "L" or
///   "l" if the lower triangle of A is stored, regardless of the layout of A.
///   All characters after the first are ignored.
/// \param alpha [in] Input coefficient of A*x
/// \param A [in] Input Hermitian matrix, as a rank 2 Kokkos::View
/// \param x [in] Input vector, as a rank 1 Kokkos::View
/// \param beta [in] Input coefficient of y
/// \param y [in/out] Output vector, as a nonconst rank 1 Kokkos::View
template <class ExecutionSpace, class AViewType, class XViewType, class YViewType>
void hemv(const ExecutionSpace& space, const char uplo[], typename AViewType::const_value_type& alpha,
          const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta, const YViewType& y) {
  symv<ExecutionSpace, AViewType, XViewType, YViewType, true>(space, uplo, alpha, A, x, beta, y);
}

/// \brief Dense symmetric matrix-vector multiply: y = beta*y + alpha*A*x.
///
/// Only the triangle of A selected by uplo is referenced, the other one is
/// deduced by symmetry. For complex scalars A is symmetric, not Hermitian: no
/// entry is conjugated.
///
/// \tparam AViewType Input symmetric matrix, as a rank 2 Kokkos::View
/// \tparam XViewType Input vector, as a rank 1 Kokkos::View
/// \tparam YViewType Output vector, as a nonconst rank 1 Kokkos::View
/// \tparam Hermitian If true A is Hermitian instead of symmetric, see hemv
///
/// \param uplo [in] "U" or "u" if the upper triangle of A is stored, "L" or
///   "l" if the lower triangle of A is stored, regardless of the layout of A.
///   All characters after the first are ignored.
/// \param alpha [in] Input coefficient of A*x
/// \param A [in] Input symmetric matrix, as a rank 2 Kokkos::View
/// \param x [in] Input vector, as a rank 1 Kokkos::View
/// \param beta [in] Input coefficient of y
/// \param y [in/out] Output vector, as a nonconst rank 1 Kokkos::View
template <class AViewType, class XViewType, class YViewType, bool Hermitian = false>
void symv(const char uplo[], typename AViewType::const_value_type& alpha, const AViewType& A, const XViewType& x,
          typename YViewType::const_value_type& beta, const YViewType& y) {
  using execution_space = typename AViewType::execution_space;
  symv<execution_space, AViewType, XViewType, YViewType, Hermitian>(execution_space{}, uplo, alpha, A, x, beta, y);
}

/// \brief Dense Hermitian matrix-vector multiply: y = beta*y + alpha*A*x.
///
/// Only the triangle of A selected by uplo is referenced, the other one is its
/// conjugate transpose. The imaginary part of the diagonal is assumed to be
/// zero and is ignored. For real scalars this is the same as symv.
///
/// \tparam AViewType Input Hermitian matrix, as a rank 2 Kokkos::View
/// \tparam XViewType Input vector, as a rank 1 Kokkos::View
/// \tparam YViewType Output vector, as a nonconst rank 1 Kokkos::View
///
/// \param uplo [in] "U" or "u" if the upper triangle of A is stored, "L" or
///   "l" if the lower triangle of A is stored, regardless of the layout of A.
///   All characters after the first are ignored.
/// \param alpha [in] Input coefficient of A*x
/// \param A [in] Input Hermitian matrix, as a rank 2 Kokkos::View
/// \param x [in] Input vector, as a rank 1 Kokkos::View
/// \param beta [in] Input coefficient of y
/// \param y [in/out] Output vector, as a nonconst rank 1 Kokkos::View
template <class AViewType, class XViewType, class YViewType>
void hemv(const char uplo[], typename AViewType::const_value_type& alpha, const AViewType& A, const XViewType& x,
          typename YViewType::const_value_type& beta, const YViewType& y) {
  hemv(typename AViewType::execution_space{}, uplo, alpha, A, x, beta, y);
}

}  // namespace KokkosBlas
#endif  // KOKKOSBLAS2_SYMV_HPP_
