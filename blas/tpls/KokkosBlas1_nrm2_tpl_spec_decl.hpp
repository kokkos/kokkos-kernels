// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_HPP_
#define KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_HPP_

namespace KokkosBlas {
namespace Impl {

namespace {
template <class RV, class XV>
inline void nrm2_print_specialization() {
#ifdef KOKKOSKERNELS_ENABLE_CHECK_SPECIALIZATION
  printf("KokkosBlas1::nrm2<> TPL Blas specialization for < %s , %s >\n", typeid(RV).name(), typeid(XV).name());
#endif
}
}  // namespace
}  // namespace Impl
}  // namespace KokkosBlas

// Generic Host side BLAS (could be MKL or whatever)
#ifdef KOKKOSKERNELS_ENABLE_TPL_BLAS
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <KokkosBlas_Host_tpl.hpp>

namespace KokkosBlas {
namespace Impl {

template <class RView, class XView>
void blas_nrm2_wrapper(RView& R, const XView& X, const bool& take_sqrt) {
  using Scalar = typename XView::non_const_value_type;
  using KAT = KokkosKernels::ArithTraits<Scalar>;
  using mag_type = typename KAT::mag_type;

  Kokkos::Profiling::ScopedRegion region("KokkosBlas::nrm2[TPL_BLAS," + KAT::name() + "]");
  nrm2_print_specialization<RView, XView>();
  if constexpr (KAT::is_complex) {
    R() = HostBlas<std::complex<mag_type>>::nrm2(X.extent_int(0), reinterpret_cast<const std::complex<mag_type>*>(X.data()), X.stride(0));
  } else {
    R() = HostBlas<Scalar>::nrm2(X.extent_int(0), X.data(), X.stride(0));
  }
  if (!take_sqrt) R() = R() * R();
}

#define KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_BLAS(SCALAR) \
  template <typename ExecSpace, bool ETI_SPEC_AVAIL> \
    requires(std::is_same_v<typename ExecSpace::memory_space, Kokkos::HostSpace>) \
  struct Nrm2<ExecSpace, \
              Kokkos::View<typename KokkosKernels::Details::InnerProductSpaceTraits<SCALAR>::mag_type, Kokkos::LayoutLeft, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>, \
              Kokkos::View<const SCALAR*, Kokkos::LayoutStride, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>, \
              1, true, ETI_SPEC_AVAIL> { \
    using RV = Kokkos::View<typename KokkosKernels::Details::InnerProductSpaceTraits<SCALAR>::mag_type, Kokkos::LayoutLeft, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>; \
    using XV = Kokkos::View<const SCALAR*, Kokkos::LayoutStride, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>; \
    using size_type = typename XV::size_type; \
\
    static void nrm2(const ExecSpace& /*space*/, RV& R, const XV& X, const bool& take_sqrt) { \
	blas_nrm2_wrapper(R, X, take_sqrt);		\
    } \
  };

KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_BLAS(float)
KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_BLAS(double)
KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_BLAS(Kokkos::complex<float>)
KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_BLAS(Kokkos::complex<double>)

}  // namespace Impl
}  // namespace KokkosBlas

#endif

#ifdef KOKKOSKERNELS_ENABLE_TPL_CUBLAS
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

template <class RView, class XView>
void cublas_nrm2_wrapper(const Kokkos::Cuda& space, const RView& R, const XView& X, const bool& take_sqrt) {
  using Scalar = typename XView::non_const_value_type;
  Kokkos::Profiling::ScopedRegion region("KokkosBlas::nrm2[TPL_CUBLAS," + KokkosKernels::ArithTraits<Scalar>::name() + "]");
  nrm2_print_specialization<RView, XView>();

  KokkosBlas::Impl::CudaBlasSingleton& s = KokkosBlas::Impl::CudaBlasSingleton::singleton(space.cuda_device());
  KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, space.cuda_stream()));
  if constexpr (std::is_same_v<Scalar, float>) {
    KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSnrm2(s.handle, X.extent_int(0), X.data(), 1, &R()));
  } else if constexpr (std::is_same_v<Scalar, double>) {
    KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasDnrm2(s.handle, X.extent_int(0), X.data(), 1, &R()));
  } else if constexpr (std::is_same_v<Scalar, Kokkos::complex<float>>) {
    KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasScnrm2(s.handle, X.extent_int(0), reinterpret_cast<const cuComplex*>(X.data()), 1, &R()));
  } else if constexpr (std::is_same_v<Scalar, Kokkos::complex<double>>) {
    KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasDznrm2(s.handle, X.extent_int(0), reinterpret_cast<const cuDoubleComplex*>(X.data()), 1, &R()));
  }
  KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, NULL));

  if (!take_sqrt) R() = R() * R();
}

#define KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_CUBLAS(SCALAR)                                                              \
  template <bool ETI_SPEC_AVAIL>                                                                                   \
  struct Nrm2<                                                                                                     \
      Kokkos::Cuda,                                                                                                \
      Kokkos::View<typename KokkosKernels::Details::InnerProductSpaceTraits<SCALAR>::mag_type, Kokkos::LayoutLeft, Kokkos::HostSpace,            \
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>,                                                       \
      Kokkos::View<const SCALAR*, Kokkos::LayoutStride, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged>>, 1, \
      true, ETI_SPEC_AVAIL> {                                                                                      \
    using RV = Kokkos::View<typename KokkosKernels::Details::InnerProductSpaceTraits<SCALAR>::mag_type, Kokkos::LayoutLeft, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;   \
    using XV =                                                                                                     \
        Kokkos::View<const SCALAR*, Kokkos::LayoutStride, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;  \
                                                                                                                   \
    static void nrm2(const Kokkos::Cuda& space, RV& R, const XV& X, const bool& take_sqrt) {                       \
      cublas_nrm2_wrapper(space, R, X, take_sqrt);				                                   \
    }                                                                                                              \
  };

KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_CUBLAS(float)
KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_CUBLAS(double)
KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_CUBLAS(Kokkos::complex<float>)
KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_CUBLAS(Kokkos::complex<double>)

}  // namespace Impl
}  // namespace KokkosBlas

#endif

#ifdef KOKKOSKERNELS_ENABLE_TPL_ROCBLAS
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

template <class RView, class XView>
void rocblas_nrm2_wrapper(const Kokkos::HIP& space, RView& R, const XView& X, const bool& take_sqrt) {
  using Scalar = typename XView::non_const_value_type;
  Kokkos::Profiling::ScopedRegion region("KokkosBlas::nrm2[TPL_ROCBLAS," + KokkosKernels::ArithTraits<Scalar>::name() + "]");
  nrm2_print_specialization<RView, XView>();
  KokkosBlas::Impl::RocBlasSingleton& s = KokkosBlas::Impl::RocBlasSingleton::singleton();
  KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_set_stream(s.handle, space.hip_stream()));
  if constexpr (std::is_same_v<Scalar, float>) {
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_snrm2(s.handle, X.extent_int(0), X.data(), 1, &R()));
  } else if constexpr (std::is_same_v<Scalar, double>) {
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_dnrm2(s.handle, X.extent_int(0), X.data(), 1, &R()));
  } else if constexpr (std::is_same_v<Scalar, Kokkos::complex<float>>) {
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_scnrm2(s.handle, X.extent_int(0), reinterpret_cast<const rocblas_float_complex*>(X.data()), 1, &R()));
  } else if constexpr (std::is_same_v<Scalar, Kokkos::complex<double>>) {
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_dznrm2(s.handle, X.extent_int(0), reinterpret_cast<const rocblas_double_complex*>(X.data()), 1, &R()));
  }
  KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_set_stream(s.handle, NULL));
  if (!take_sqrt) R() = R() * R();
}

#define KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_ROCBLAS(SCALAR)                                                                   \
  template <bool ETI_SPEC_AVAIL>                                                                                         \
  struct Nrm2<                                                                                                           \
      Kokkos::HIP,                                                                                                       \
      Kokkos::View<typename KokkosKernels::Details::InnerProductSpaceTraits<SCALAR>::mag_type, Kokkos::LayoutLeft, Kokkos::HostSpace,                  \
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>,                                                             \
      Kokkos::View<const SCALAR*, Kokkos::LayoutStride, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged>>, 1,        \
      true, ETI_SPEC_AVAIL> {                                                                                            \
    using RV = Kokkos::View<typename KokkosKernels::Details::InnerProductSpaceTraits<SCALAR>::mag_type, Kokkos::LayoutLeft, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;         \
    using XV = Kokkos::View<const SCALAR*, Kokkos::LayoutStride, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;  \
                                                                                                                         \
    static void nrm2(const Kokkos::HIP& space, RV& R, const XV& X, const bool& take_sqrt) {                              \
      rocblas_nrm2_wrapper(space, R, X, take_sqrt);                                                                      \
    }                                                                                                                    \
  };

KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_ROCBLAS(float)
KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_ROCBLAS(double)
KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_ROCBLAS(Kokkos::complex<float>)
KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_ROCBLAS(Kokkos::complex<double>)

}  // namespace Impl
}  // namespace KokkosBlas

#endif

#if defined(KOKKOSKERNELS_ENABLE_TPL_MKL) && defined(KOKKOS_ENABLE_SYCL)
#include <mkl.h>
#include <oneapi/mkl/blas.hpp>
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

template <class RView, class XView>
void onemkl_nrm2_wrapper(const Kokkos::SYCL& space, RView& R, const XView& X, const bool& take_sqrt) {
  using Scalar = typename XView::non_const_value_type;
  using KAT    = KokkosKernels::ArithTraits<Scalar>;

  Kokkos::Profiling::ScopedRegion region("KokkosBlas::nrm2[TPL_ONEMKL," + KAT::name() + "]");
  nrm2_print_specialization<RView, XView>();
  Kokkos::View<typename RV::value_type, Kokkos::SYCL> device_result("device_result");
  if constexpr (KAT::is_complex) {
    oneapi::mkl::blas::row_major::nrm2(space.sycl_queue(), X.extent_int(0),
				       reinterpret_cast<const std::complex<typename KAT::mag_type>*>(X.data()), 1,
				       device_result.data());
  } else {
    oneapi::mkl::blas::row_major::nrm2(space.sycl_queue(), X.extent_int(0), X.data(), 1, device_result.data());
  }
  Kokkos::deep_copy(R, device_result);
  if (!take_sqrt) R() = R() * R();
}

#define KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_ONEMKL(SCALAR)                                         \
  template <bool ETI_SPEC_AVAIL>                                                                                       \
  struct Nrm2<                                                                                                         \
      Kokkos::SYCL,                                                                                                    \
      Kokkos::View<typename KokkosKernels::Details::InnerProductSpaceTraits<SCALAR>::mag_type, Kokkos::LayoutLeft, Kokkos::HostSpace,           \
                   Kokkos::MemoryTraits<Kokkos::Unmanaged> >,                                                          \
      Kokkos::View<const SCALAR*, Kokkos::LayoutStride, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, 1, \
      true, ETI_SPEC_AVAIL> {                                                                                          \
    using RV = Kokkos::View<typename KokkosKernels::Details::InnerProductSpaceTraits<SCALAR>::mag_type, Kokkos::LayoutLeft, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;      \
    using XV =                                                                                                         \
        Kokkos::View<const SCALAR*, Kokkos::LayoutStride, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;  \
                                                                                                                       \
    static void nrm2(const Kokkos::SYCL& space, RV& R, const XV& X, const bool& take_sqrt) {                           \
      onemkl_nrm2_wrapper(space, R, X, take_sqrt);				\
    }                                                                                                                  \
  };

KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_ONEMKL(float)
KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_ONEMKL(double)
KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_ONEMKL(Kokkos::complex<float>)
KOKKOSBLAS1_NRM2_TPL_SPEC_DECL_ONEMKL(Kokkos::complex<double>)

}  // namespace Impl
}  // namespace KokkosBlas

#endif  // KOKKOSKERNELS_ENABLE_TPL_MKL && KOKKOS_ENABLE_SYCL

#endif
