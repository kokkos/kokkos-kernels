// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBLAS2_SYMV_SPEC_HPP_
#define KOKKOSBLAS2_SYMV_SPEC_HPP_

#include "KokkosKernels_config.h"
#include "Kokkos_Core.hpp"
#include <Kokkos_Profiling_ScopedRegion.hpp>

#include <KokkosKernels_ArithTraits.hpp>

#if !defined(KOKKOSKERNELS_ETI_ONLY) || KOKKOSKERNELS_IMPL_COMPILE_LIBRARY
#include <KokkosBlas2_symv_impl.hpp>
#endif

namespace KokkosBlas {
namespace Impl {
// Specialization struct which defines whether a specialization exists
template <class ExecutionSpace, class AViewType, class XViewType, class YViewType>
struct symv_eti_spec_avail {
  enum : bool { value = false };
};
}  // namespace Impl
}  // namespace KokkosBlas

//
// Macro for declaration of full specialization availability
// KokkosBlas::Impl::SYMV.  This is NOT for users!!!  All
// the declarations of full specializations go in this header file.
// We may spread out definitions (see _INST macro below) across one or
// more .cpp files.
//
#define KOKKOSBLAS2_SYMV_ETI_SPEC_AVAIL(SCALAR, LAYOUT, EXEC_SPACE)                                           \
  template <>                                                                                                 \
  struct symv_eti_spec_avail<                                                                                 \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<const SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,              \
      Kokkos::View<SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> > > {                 \
    enum : bool { value = true };                                                                             \
  };

// Include the actual specialization declarations
#include <KokkosBlas2_symv_tpl_spec_avail.hpp>
#include <generated_specializations_hpp/KokkosBlas2_symv_eti_spec_avail.hpp>

namespace KokkosBlas {
namespace Impl {

//
// symv
//

// Implementation of KokkosBlas::symv and KokkosBlas::hemv (Hermitian is true).
template <class ExecutionSpace, class AViewType, class XViewType, class YViewType, bool Hermitian,
          bool tpl_spec_avail = symv_tpl_spec_avail<ExecutionSpace, AViewType, XViewType, YViewType, Hermitian>::value,
          bool eti_spec_avail = symv_eti_spec_avail<ExecutionSpace, AViewType, XViewType, YViewType>::value>
struct SYMV {
  static void symv(const ExecutionSpace& space, const char uplo[], typename AViewType::const_value_type& alpha,
                   const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta,
                   const YViewType& y);
};

#if !defined(KOKKOSKERNELS_ETI_ONLY) || KOKKOSKERNELS_IMPL_COMPILE_LIBRARY
template <class ExecutionSpace, class AViewType, class XViewType, class YViewType, bool Hermitian>
struct SYMV<ExecutionSpace, AViewType, XViewType, YViewType, Hermitian, false, KOKKOSKERNELS_IMPL_COMPILE_LIBRARY> {
  static void symv(const ExecutionSpace& space, const char uplo[], typename AViewType::const_value_type& alpha,
                   const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta,
                   const YViewType& y) {
    Kokkos::Profiling::ScopedRegion region(
        Hermitian ? (KOKKOSKERNELS_IMPL_COMPILE_LIBRARY ? "KokkosBlas::hemv[ETI]" : "KokkosBlas::hemv[noETI]")
                  : (KOKKOSKERNELS_IMPL_COMPILE_LIBRARY ? "KokkosBlas::symv[ETI]" : "KokkosBlas::symv[noETI]"));
    // For real scalars, a Hermitian matrix is a symmetric matrix
    constexpr bool conjugate =
        Hermitian && KokkosKernels::ArithTraits<typename AViewType::non_const_value_type>::is_complex;
    generalSymvImpl<ExecutionSpace, AViewType, XViewType, YViewType, conjugate>(space, uplo, alpha, A, x, beta, y);
  }
};
#endif

}  // namespace Impl
}  // namespace KokkosBlas

//
// Macro for declaration of full specialization of
// KokkosBlas::Impl::SYMV.  This is NOT for users!!!
// All the declarations of full specializations go in this header
// file.  We may spread out definitions (see _DEF macro below) across
// one or more .cpp files.
//

#define KOKKOSBLAS2_SYMV_ETI_SPEC_DECL(SCALAR, LAYOUT, EXEC_SPACE)                                              \
  extern template struct SYMV<                                                                                  \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,   \
      Kokkos::View<const SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,                \
      Kokkos::View<SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, false, false, true>; \
  extern template struct SYMV<                                                                                  \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,   \
      Kokkos::View<const SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,                \
      Kokkos::View<SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, false, true>;

#include <generated_specializations_hpp/KokkosBlas2_symv_eti_spec_decl.hpp>

#define KOKKOSBLAS2_SYMV_ETI_SPEC_INST(SCALAR, LAYOUT, EXEC_SPACE)                                              \
  template struct SYMV<                                                                                         \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,   \
      Kokkos::View<const SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,                \
      Kokkos::View<SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, false, false, true>; \
  template struct SYMV<                                                                                         \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,   \
      Kokkos::View<const SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,                \
      Kokkos::View<SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, false, true>;

#include <KokkosBlas2_symv_tpl_spec_decl.hpp>

#endif  // KOKKOSBLAS2_SYMV_SPEC_HPP_
