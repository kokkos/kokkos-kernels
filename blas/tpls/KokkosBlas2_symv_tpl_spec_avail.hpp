// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_HPP_
#define KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_HPP_

#include "KokkosBlas_Host_tpl.hpp"

namespace KokkosBlas {
namespace Impl {
// Specialization struct which defines whether a specialization exists
// Hermitian is false for symv and true for hemv
template <class ExecutionSpace, class AViewType, class XViewType, class YViewType, bool Hermitian>
struct symv_tpl_spec_avail {
  enum : bool { value = false };
};

// Generic Host side BLAS (could be MKL or whatever)
#if defined(KOKKOSKERNELS_ENABLE_TPL_BLAS)

#define KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_BLAS(SCALAR, LAYOUT, HERMITIAN)                                     \
  template <typename ExecSpace>                                                                             \
    requires(std::is_same_v<typename ExecSpace::memory_space, Kokkos::HostSpace>)                           \
  struct symv_tpl_spec_avail<                                                                               \
      ExecSpace, Kokkos::View<const SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<const SCALAR*, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,             \
      Kokkos::View<SCALAR*, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, HERMITIAN> {      \
    enum : bool { value = true };                                                                           \
  };

// symv
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_BLAS(double, Kokkos::LayoutLeft, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_BLAS(float, Kokkos::LayoutLeft, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_BLAS(double, Kokkos::LayoutRight, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_BLAS(float, Kokkos::LayoutRight, false)
// csymv and zsymv are part of LAPACK, not of BLAS
#if defined(KOKKOSBLAS_IMPL_HOST_COMPLEX_SYMV)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_BLAS(Kokkos::complex<double>, Kokkos::LayoutLeft, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_BLAS(Kokkos::complex<float>, Kokkos::LayoutLeft, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_BLAS(Kokkos::complex<double>, Kokkos::LayoutRight, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_BLAS(Kokkos::complex<float>, Kokkos::LayoutRight, false)
#endif

// hemv, chemv and zhemv are part of BLAS
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_BLAS(double, Kokkos::LayoutLeft, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_BLAS(float, Kokkos::LayoutLeft, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_BLAS(Kokkos::complex<double>, Kokkos::LayoutLeft, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_BLAS(Kokkos::complex<float>, Kokkos::LayoutLeft, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_BLAS(double, Kokkos::LayoutRight, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_BLAS(float, Kokkos::LayoutRight, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_BLAS(Kokkos::complex<double>, Kokkos::LayoutRight, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_BLAS(Kokkos::complex<float>, Kokkos::LayoutRight, true)

#endif

// cuBLAS
#ifdef KOKKOSKERNELS_ENABLE_TPL_CUBLAS

#define KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_CUBLAS(SCALAR, LAYOUT, HERMITIAN)                                         \
  template <>                                                                                                     \
  struct symv_tpl_spec_avail<                                                                                     \
      Kokkos::Cuda, Kokkos::View<const SCALAR**, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<const SCALAR*, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,                \
      Kokkos::View<SCALAR*, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, HERMITIAN> {         \
    enum : bool { value = true };                                                                                 \
  };

// Note BMK: We use the same layout for A, X and Y because the SYMV
// interface will switch the layouts of X and Y to that of A.
// So this TPL version will match any layout combination, as long
// as none are LayoutStride.

// symv
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_CUBLAS(double, Kokkos::LayoutLeft, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_CUBLAS(float, Kokkos::LayoutLeft, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_CUBLAS(Kokkos::complex<double>, Kokkos::LayoutLeft, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_CUBLAS(Kokkos::complex<float>, Kokkos::LayoutLeft, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_CUBLAS(double, Kokkos::LayoutRight, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_CUBLAS(float, Kokkos::LayoutRight, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_CUBLAS(Kokkos::complex<double>, Kokkos::LayoutRight, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_CUBLAS(Kokkos::complex<float>, Kokkos::LayoutRight, false)

// hemv: a LayoutRight matrix is seen by cuBLAS as its transpose, which for a complex
// Hermitian matrix is its conjugate. The native implementation is used instead.
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_CUBLAS(double, Kokkos::LayoutLeft, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_CUBLAS(float, Kokkos::LayoutLeft, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_CUBLAS(Kokkos::complex<double>, Kokkos::LayoutLeft, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_CUBLAS(Kokkos::complex<float>, Kokkos::LayoutLeft, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_CUBLAS(double, Kokkos::LayoutRight, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_CUBLAS(float, Kokkos::LayoutRight, true)

#endif

// rocBLAS
#ifdef KOKKOSKERNELS_ENABLE_TPL_ROCBLAS

#define KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ROCBLAS(SCALAR, LAYOUT, HERMITIAN)                                      \
  template <>                                                                                                   \
  struct symv_tpl_spec_avail<                                                                                   \
      Kokkos::HIP, Kokkos::View<const SCALAR**, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<const SCALAR*, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,               \
      Kokkos::View<SCALAR*, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, HERMITIAN> {        \
    enum : bool { value = true };                                                                               \
  };

// symv
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ROCBLAS(double, Kokkos::LayoutLeft, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ROCBLAS(float, Kokkos::LayoutLeft, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ROCBLAS(Kokkos::complex<double>, Kokkos::LayoutLeft, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ROCBLAS(Kokkos::complex<float>, Kokkos::LayoutLeft, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ROCBLAS(double, Kokkos::LayoutRight, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ROCBLAS(float, Kokkos::LayoutRight, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ROCBLAS(Kokkos::complex<double>, Kokkos::LayoutRight, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ROCBLAS(Kokkos::complex<float>, Kokkos::LayoutRight, false)

// hemv: a LayoutRight matrix is seen by rocBLAS as its transpose, which for a complex
// Hermitian matrix is its conjugate. The native implementation is used instead.
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ROCBLAS(double, Kokkos::LayoutLeft, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ROCBLAS(float, Kokkos::LayoutLeft, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ROCBLAS(Kokkos::complex<double>, Kokkos::LayoutLeft, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ROCBLAS(Kokkos::complex<float>, Kokkos::LayoutLeft, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ROCBLAS(double, Kokkos::LayoutRight, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ROCBLAS(float, Kokkos::LayoutRight, true)

#endif

#ifdef KOKKOSKERNELS_ENABLE_TPL_MKL

#if defined(KOKKOS_ENABLE_SYCL)

#define KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ONEMKL(SCALAR, LAYOUT, HERMITIAN)                                         \
  template <>                                                                                                     \
  struct symv_tpl_spec_avail<                                                                                     \
      Kokkos::SYCL, Kokkos::View<const SCALAR**, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<const SCALAR*, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,                \
      Kokkos::View<SCALAR*, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, HERMITIAN> {         \
    enum : bool { value = true };                                                                                 \
  };

// symv
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ONEMKL(double, Kokkos::LayoutLeft, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ONEMKL(float, Kokkos::LayoutLeft, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ONEMKL(Kokkos::complex<double>, Kokkos::LayoutLeft, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ONEMKL(Kokkos::complex<float>, Kokkos::LayoutLeft, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ONEMKL(double, Kokkos::LayoutRight, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ONEMKL(float, Kokkos::LayoutRight, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ONEMKL(Kokkos::complex<double>, Kokkos::LayoutRight, false)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ONEMKL(Kokkos::complex<float>, Kokkos::LayoutRight, false)

// hemv
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ONEMKL(double, Kokkos::LayoutLeft, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ONEMKL(float, Kokkos::LayoutLeft, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ONEMKL(Kokkos::complex<double>, Kokkos::LayoutLeft, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ONEMKL(Kokkos::complex<float>, Kokkos::LayoutLeft, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ONEMKL(double, Kokkos::LayoutRight, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ONEMKL(float, Kokkos::LayoutRight, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ONEMKL(Kokkos::complex<double>, Kokkos::LayoutRight, true)
KOKKOSBLAS2_SYMV_TPL_SPEC_AVAIL_ONEMKL(Kokkos::complex<float>, Kokkos::LayoutRight, true)

#endif

#endif

}  // namespace Impl
}  // namespace KokkosBlas

#endif
