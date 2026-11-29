// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS1_NRM1_HPP_
#define KOKKOSBLAS1_NRM1_HPP_

#include <KokkosBlas1_nrm1_spec.hpp>
#include <KokkosKernels_helpers.hpp>
#include <KokkosKernels_Error.hpp>

namespace KokkosBlas {

/// \brief Return the nrm1 of the vector x.
///
/// \tparam execution_space a Kokkos execution space where the kernel will run.
/// \tparam XView Type of the first vector x; a 1-D Kokkos::View.
///
/// \param space [in] the execution space instance, possibly containing a
/// stream/queue where the kernel will be executed.
/// \param x [in] Input 1-D View.
///
/// \return The nrm1 product result; a single value.
template <class execution_space, class XView,
          typename std::enable_if<Kokkos::is_execution_space<execution_space>::value, int>::type = 0>
typename KokkosKernels::Details::InnerProductSpaceTraits<typename XView::non_const_value_type>::mag_type nrm1(
    const execution_space& space, const XView& x) {
  static_assert(Kokkos::is_execution_space_v<execution_space>,
                "KokkosBlas::nrm1: execution_space must be a Kokkos::execution_space.");
  static_assert(Kokkos::is_view_v<XView>, "KokkosBlas::nrm1: XView must be a Kokkos::View.");
  static_assert(Kokkos::SpaceAccessibility<execution_space, typename XView::memory_space>::accessible,
                "KokkosBlas::nrm1: XView must be accessible from execution_space");
  static_assert(XView::rank == 1,
                "KokkosBlas::nrm1: "
                "Both Vector inputs must have rank 1.");
  using mag_type =
      typename KokkosKernels::Details::InnerProductSpaceTraits<typename XView::non_const_value_type>::mag_type;

  using XView_Internal = Kokkos::View<typename XView::const_value_type*,
                                      typename KokkosKernels::Impl::GetUnifiedLayout<XView>::array_layout,
                                      execution_space, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;

  using RVector_Internal = Kokkos::View<mag_type, KokkosKernels::default_layout, Kokkos::HostSpace,
                                        Kokkos::MemoryTraits<Kokkos::Unmanaged> >;

  mag_type result;
  RVector_Internal R = RVector_Internal(&result);
  XView_Internal X   = KokkosKernels::Impl::unificationCast<XView_Internal>(x);

  Impl::Nrm1<execution_space, RVector_Internal, XView_Internal>::nrm1(space, R, X);
  space.fence();
  return result;
}

/// \brief Return the nrm1 of the vector x.
///
/// \tparam XView Type of the first vector x; a 1-D Kokkos::View.
///
/// \param x [in] Input 1-D View.
///
/// \return The nrm1 product result; a single value.
template <class XView>
typename KokkosKernels::Details::InnerProductSpaceTraits<typename XView::non_const_value_type>::mag_type nrm1(
    const XView& x) {
  return nrm1(typename XView::execution_space{}, x);
}

/// \brief R(j) = nrm1(X(i,j))
///
/// Replace each entry in R with the nrm1olute value (magnitude) of the
/// corresponding entry in X.
/// This function is non-blocking and thread-safe
///
/// \tparam execution_space a Kokkos execution space where the kernel will run.
/// \tparam RMV rank-0 or rank-1 Kokkos::View specialization.
/// \tparam XView rank-1 or rank-2 Kokkos::View specialization.  It must have
///   the same rank as RMV, and its entries must be assignable to
///   those of RMV.
///
/// \param space [in] the execution space instance, possibly containing a
/// stream/queue where the kernel will be executed.
/// \param R [out] Output 1-D View containing the result
/// \param X [in] Input 1-D View.
template <class execution_space, class RV, class XView>
void nrm1(const execution_space& space, const RV& R, const XView& X,
          typename std::enable_if<Kokkos::is_view<RV>::value, int>::type = 0) {
  static_assert(Kokkos::is_view_v<RV>,
                "KokkosBlas::nrm1: "
                "R is not a Kokkos::View.");
  static_assert(Kokkos::is_view_v<XView>,
                "KokkosBlas::nrm1: "
                "X is not a Kokkos::View.");
  static_assert(!std::is_const_v<typename RV::value_type>,
                "KokkosBlas::nrm1: R is const.  "
                "It must be nonconst, because it is an output argument "
                "(we have to be able to write to its entries).");
  static_assert(((RV::rank == 0) && (XView::rank == 1)) || ((RV::rank == 1) && (XView::rank == 2)),
                "KokkosBlas::nrm1: "
                "RV and XView must either have rank 0 and 1 or rank 1 and 2.");
  static_assert(Kokkos::SpaceAccessibility<execution_space, typename XView::memory_space>::accessible,
                "KokkosBlas::nrm1: execution_space cannot access data in XView");

  using mag_type =
      typename KokkosKernels::Details::InnerProductSpaceTraits<typename XView::non_const_value_type>::mag_type;
  static_assert(std::is_same_v<typename RV::value_type, mag_type>,
                "KokkosBlas::nrm1: R must have the magnitude type of"
                "the xvectors value_type it is an output argument "
                "(we have to be able to write to its entries).");

  // Check compatibility of dimensions at run time.
  if constexpr ((RV::rank == 1) && (XView::rank == 2)) {
    if (X.extent(1) != R.extent(0)) {
      std::ostringstream os;
      os << "KokkosBlas::nrm1 (MV): Dimensions of R and X do not match: "
         << "R: " << R.extent(0) << ", X: " << X.extent(0) << " x " << X.extent(1);
      KokkosKernels::Impl::throw_runtime_exception(os.str());
    }
  }

  using UnifiedXLayout  = typename KokkosKernels::Impl::GetUnifiedLayout<XView>::array_layout;
  using UnifiedRVLayout = typename KokkosKernels::Impl::GetUnifiedLayoutPreferring<RV, UnifiedXLayout>::array_layout;
  using UnifiedRVDevice =
      std::conditional_t<Kokkos::SpaceAccessibility<Kokkos::HostSpace, typename RV::memory_space>::assignable,
                         Kokkos::HostSpace, execution_space>;

  // Create unmanaged versions of the input Views.  RV and XView may be
  // rank 1 or rank 2.
  using RV_Internal    = Kokkos::View<typename RV::non_const_data_type, UnifiedRVLayout, UnifiedRVDevice,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged> >;
  using XView_Internal = Kokkos::View<typename XView::const_data_type, UnifiedXLayout, execution_space,
                                      Kokkos::MemoryTraits<Kokkos::Unmanaged> >;

  RV_Internal R_internal    = KokkosKernels::Impl::unificationCast<RV_Internal>(R);
  XView_Internal X_internal = KokkosKernels::Impl::unificationCast<XView_Internal>(X);

  Impl::Nrm1<execution_space, RV_Internal, XView_Internal>::nrm1(space, R_internal, X_internal);
}

/// \brief R(j) = nrm1(X(i,j))
///
/// Replace each entry in R with the nrm1olute value (magnitude) of the
/// corresponding entry in X.
/// This function is non-blocking and thread-safe. The kernel is executed in the
/// default stream/queue associated with the execution space of XView.
///
/// \tparam RMV 1-D or 2-D Kokkos::View specialization.
/// \tparam XView 1-D or 2-D Kokkos::View specialization.  It must have
///   the same rank as RMV, and its entries must be assignable to
///   those of RMV.
///
/// \param R [out] Output 1-D View containing the result
/// \param X [in] Input 1-D View.
template <class RV, class XView>
void nrm1(const RV& R, const XView& X, typename std::enable_if<Kokkos::is_view<RV>::value, int>::type = 0) {
  nrm1(typename XView::execution_space{}, R, X);
}

/// \brief Return the nrm1 of the vector x via asum (the actual blas name).
template <class XView>
typename KokkosKernels::Details::InnerProductSpaceTraits<typename XView::non_const_value_type>::mag_type asum(
    const XView& x) {
  return nrm1(x);
}

}  // namespace KokkosBlas

#endif  // KOKKOSBLAS1_NRM1_HPP_
