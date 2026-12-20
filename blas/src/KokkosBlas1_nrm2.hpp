// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS1_NRM2_HPP_
#define KOKKOSBLAS1_NRM2_HPP_

#include <KokkosBlas1_nrm2_spec.hpp>
#include <KokkosBlas_serial_nrm2.hpp>
#include <KokkosKernels_helpers.hpp>
#include <KokkosKernels_Error.hpp>

namespace KokkosBlas {

/// \brief Return the nrm2 of the vector x.
///
/// \tparam execution_space a Kokkos execution space where the kernel will run.
/// \tparam XView Type of the first vector x; a 1-D Kokkos::View.
///
/// \param space [in] the execution space instance, possibly containing a
/// stream/queue where the kernel will be executed.
/// \param x [in] Input 1-D View.
///
/// \return The nrm2 product result; a single value.
template <class execution_space, class XView>
  requires Kokkos::is_execution_space_v<execution_space>
typename KokkosKernels::Details::InnerProductSpaceTraits<typename XView::non_const_value_type>::mag_type nrm2(
    const execution_space& space, const XView& X) {
  static_assert(Kokkos::is_view_v<XView>, "KokkosBlas::nrm2: XView must be a Kokkos::View.");
  static_assert(Kokkos::SpaceAccessibility<execution_space, typename XView::memory_space>::accessible,
                "KokkosBlas::nrm2: XView must be accessible from execution_space");
  static_assert(XView::rank == 1, "KokkosBlas::nrm2: XView must have rank 1.");
  using mag_type =
      typename KokkosKernels::Details::InnerProductSpaceTraits<typename XView::non_const_value_type>::mag_type;

  using XView_TPL = Kokkos::View<typename XView::const_value_type*, Kokkos::LayoutStride, execution_space,
				 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  using XView_ETI = Kokkos::View<typename XView::const_value_type*,
				 std::conditional_t<std::is_same_v<typename XView::array_layout, Kokkos::LayoutStride>,
						    typename XView::array_layout, Kokkos::LayoutLeft>,
				 execution_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  using RView_Internal = Kokkos::View<mag_type, Kokkos::LayoutLeft, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  using XView_Internal = std::conditional_t<Impl::nrm2_tpl_spec_avail<execution_space, RView_Internal, XView_TPL>::value,
					    XView_TPL, XView_ETI>;

  mag_type result;
  RView_Internal R_internal = RView_Internal(&result);
  XView_Internal X_internal = X;

  Impl::Nrm2<execution_space, RView_Internal, XView_Internal>::nrm2(space, R_internal, X_internal, true);
  space.fence();
  return result;
}

/// \brief Return the nrm2 of the vector x.
///
/// The kernel is executed in the default stream/queue associated
/// with the execution space of XView.
///
/// \tparam XView Type of the first vector x; a 1-D Kokkos::View.
///
/// \param x [in] Input 1-D View.
///
/// \return The nrm2 product result; a single value.
template <class XView>
typename KokkosKernels::Details::InnerProductSpaceTraits<typename XView::non_const_value_type>::mag_type nrm2(
    const XView& X) {
  return nrm2(typename XView::execution_space{}, X);
}

/// \brief R(i,j) = nrm2(X(i,j))
///
/// Replace each entry in R with the nrm2olute value (magnitude) of the
/// corresponding entry in X.
/// This function is non-blocking and thread-safe
///
/// \tparam execution_space a Kokkos execution space where the kernel will run.
/// \tparam RView 0-D or 1-D Kokkos::View specialization.
/// \tparam XView 1-D or 2-D Kokkos::View specialization.  It must have
///   the same rank as RView, and its entries must be assignable to
///   those of RView.
///
/// \param space [in] the execution space instance, possibly containing a
/// stream/queue where the kernel will be executed.
/// \param R [out] Output View containing results (rank 0 or 1).
/// \param X [in] Input View (rank 1 or 2).
template <class execution_space, class RView, class XView>
void nrm2(const execution_space& space, const RView& R, const XView& X) {
  static_assert(Kokkos::is_execution_space_v<execution_space>,
                "KokkosBlas::nrm2: space is not a Kokkos execution space.");
  static_assert(Kokkos::is_view_v<RView>, "KokkosBlas::nrm2: R is not a Kokkos::View.");
  static_assert(Kokkos::is_view_v<XView>, "KokkosBlas::nrm2: X is not a Kokkos::View.");
  static_assert(Kokkos::SpaceAccessibility<execution_space, typename XView::memory_space>::accessible,
                "KokkosBlas::nrm2: X cannot be accessed from execution_space.");
  static_assert(!std::is_const_v<typename RView::value_type>,
                "KokkosBlas::nrm2: R is const.  "
                "It must be nonconst, because it is an output argument "
                "(we have to be able to write to its entries).");
  static_assert(((RView::rank == 0) && (XView::rank == 1)) || ((RView::rank == 1) && (XView::rank == 2)),
                "KokkosBlas::nrm2: RView and XView must either have rank 0 and 1 or rank 1 and 2.");

  using mag_type =
      typename KokkosKernels::Details::InnerProductSpaceTraits<typename XView::non_const_value_type>::mag_type;
  static_assert(std::is_same_v<typename RView::value_type, mag_type>,
                "KokkosBlas::nrm2: R must have the magnitude type of"
                "the xvectors value_type it is an output argument "
                "(we have to be able to write to its entries).");

  // Check compatibility of dimensions at run time.
  if constexpr ((RView::rank == 1) && (XView::rank == 2)) {
    if (X.extent(1) != R.extent(0)) {
      std::ostringstream os;
      os << "KokkosBlas::nrm2 (MV): Dimensions of R and X do not match: "
         << "R: " << R.extent(0) << ", X: " << X.extent(0) << " x " << X.extent(1);
      KokkosKernels::Impl::throw_runtime_exception(os.str());
    }
  }

  using UnifiedXLayout  = typename KokkosKernels::Impl::GetUnifiedLayout<XView>::array_layout;
  using UnifiedRViewDevice =
      std::conditional_t<Kokkos::SpaceAccessibility<Kokkos::HostSpace, typename RView::memory_space>::assignable,
                         Kokkos::HostSpace, execution_space>;

  // Create unmanaged versions of the input Views.
  // RView is rank 0 or 1 so it is unified to LayoutLeft or LayoutStride
  // XView uses UnifiedXLayout defined above.
  using RView_Internal = Kokkos::View<typename RView::non_const_data_type,
				      std::conditional_t<std::is_same_v<typename RView::array_layout, Kokkos::LayoutStride>,
							 typename RView::array_layout, Kokkos::LayoutLeft>,
				      UnifiedRViewDevice,
				      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using XView_Internal = Kokkos::View<typename XView::const_data_type, UnifiedXLayout, execution_space,
                                      Kokkos::MemoryTraits<Kokkos::Unmanaged> >;

  RView_Internal R_internal = KokkosKernels::Impl::unificationCast<RView_Internal>(R);
  XView_Internal X_internal = KokkosKernels::Impl::unificationCast<XView_Internal>(X);

  Impl::Nrm2<execution_space, RView_Internal, XView_Internal>::nrm2(space, R_internal, X_internal, true);
}

/// \brief R(i,j) = nrm2(X(i,j))
///
/// Replace each entry in R with the nrm2olute value (magnitude) of the
/// corresponding entry in X.
/// This function is non-blocking and thread-safe
/// The kernel is executed in the default stream/queue associated
/// with the execution space of XView.
///
/// \tparam RView 0-D or 1-D Kokkos::View specialization.
/// \tparam XView 1-D or 2-D Kokkos::View specialization.  It must have
///   the same rank as RView, and its entries must be assignable to
///   those of RView.
///
///    where the kernel will be executed.
/// \param R [out] Output View containing results (rank 0 or 1).
/// \param X [in] Input View (rank 1 or 2).
template <class RView, class XView>
  requires Kokkos::is_view_v<RView>
void nrm2(const RView& R, const XView& X) {
  nrm2(typename XView::execution_space{}, R, X);
}

///
/// Serial nrm2
///
template <class XView>
KOKKOS_INLINE_FUNCTION
    typename KokkosKernels::Details::InnerProductSpaceTraits<typename XView::non_const_value_type>::mag_type
    serial_nrm2(const XView X) {
  static_assert(Kokkos::is_view_v<XView>, "KokkosBlas::serial_nrm2: XView is not a Kokkos::View");
  static_assert(XView::rank == 1, "KokkosBlas::serial_nrm2: XView must have rank 1");

  return Impl::serial_nrm2(X.extent(0), X.data(), X.stride(0));
}

template <class RView, class XView>
KOKKOS_INLINE_FUNCTION int serial_nrm2(const XView X, const RView& R) {
  // Do some compile time check when debug is enabled
  static_assert(Kokkos::is_view_v<XView>, "KokkosBlas::serial_nrm2: XView is not a Kokkos::View");
  static_assert(Kokkos::is_view_v<RView>, "KokkosBlas::serial_nrm2: RView is not a Kokkos::View");
  static_assert(!std::is_const_v<typename RView::value_type>,
                "KokkosBlas::serial_nrm2: R is const.  "
                "It must be nonconst, because it is an output argument "
                "(we have to be able to write to its entries).");
  static_assert(((RView::rank == 0) && (XView::rank == 1)) || ((RView::rank == 1) && (XView::rank == 2)),
                "KokkosBlas::serial_nrm2: RView and XView must either have rank 0 and 1 or rank 1 and 2.");

#ifndef NDEBUG
  using norm_type =
      typename KokkosKernels::Details::InnerProductSpaceTraits<typename XView::non_const_value_type>::mag_type;
  static_assert(std::is_same_v<typename RView::non_const_value_type, norm_type>,
                "KokkosBlas::serial_nrm2: RView must have same value_type as"
                " KokkosKernels::ArithTraits<XView::value_type>::mag_type");

  if (R.extent(0) != X.extent(1)) {
    Kokkos::printf(
        "KokkosBlas::serial_nrm2 (MV): Dimensions of R and X do not match,"
        " R: %d and X: %d x %d.\n",
        R.extent_int(0), X.extent_int(0), X.extent_int(1));
    return 1;
  }
#endif  // NDEBUG
  if constexpr (XView::rank() == 1)
    Impl::serial_nrm2(X.extent(0), X.data(), X.stride(0), R.data());
  else
    Impl::serial_nrm2(X.extent(0), X.extent(1), X.data(), X.stride(0), X.stride(1), R.data(), R.stride(0));
  return 0;
}

}  // namespace KokkosBlas

#endif  // KOKKOSBLAS1_NRM2_HPP_
