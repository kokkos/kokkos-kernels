// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS1_ROT_TPL_SPEC_DECL_HPP_
#define KOKKOSBLAS1_ROT_TPL_SPEC_DECL_HPP_

namespace KokkosBlas {
namespace Impl {

namespace {
template <class ExecutionSpace, class VectorView, class ScalarView>
inline void rot_print_specialization() {
#ifdef KOKKOSKERNELS_ENABLE_CHECK_SPECIALIZATION
  printf("KokkosBlas::rot<> TPL Blas specialization for < %s, %s, %s >\n", typeid(VectorView).name(),
         typeid(ScalarView).name(), typeid(ExecutionSpace).name());
#endif
}
}  // namespace
}  // namespace Impl
}  // namespace KokkosBlas

// Generic Host side BLAS (could be MKL or whatever)
#ifdef KOKKOSKERNELS_ENABLE_TPL_BLAS
#include "KokkosBlas_Host_tpl.hpp"

namespace KokkosBlas {
namespace Impl {

#define KOKKOSBLAS1_ROT_TPL_SPEC_DECL_BLAS(SCALAR)                                                                       \
  template <typename ExecSpace, bool ETI_SPEC_AVAIL>                                                                     \
    requires std::is_same_v<typename ExecSpace::memory_space, Kokkos::HostSpace>                                         \
  struct Rot<ExecSpace, Kokkos::View<SCALAR*, Kokkos::LayoutLeft, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>,   \
             Kokkos::View<typename KokkosKernels::ArithTraits<SCALAR>::mag_type, Kokkos::LayoutLeft, ExecSpace,          \
                          Kokkos::MemoryTraits<Kokkos::Unmanaged>>,                                                      \
             Kokkos::View<SCALAR, Kokkos::LayoutLeft, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>, true,         \
             ETI_SPEC_AVAIL> {                                                                                           \
    using VectorView    = Kokkos::View<SCALAR*, Kokkos::LayoutLeft, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>; \
    using MagnitudeView = Kokkos::View<typename KokkosKernels::ArithTraits<SCALAR>::mag_type, Kokkos::LayoutLeft,        \
                                       ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;                              \
    using ScalarView    = Kokkos::View<SCALAR, Kokkos::LayoutLeft, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;  \
    static void rot(ExecSpace const& /*space*/, VectorView const& X, VectorView const& Y, MagnitudeView const& c,        \
                    ScalarView const& s) {                                                                               \
      Kokkos::Profiling::pushRegion("KokkosBlas::rot[TPL_BLAS," + KokkosKernels::ArithTraits<SCALAR>::name() + "]");     \
      rot_print_specialization<ExecSpace, VectorView, ScalarView>();                                                     \
      if constexpr (std::is_same_v<SCALAR, float>) {                                                                     \
        HostBlas<float>::rot(X.extent_int(0), X.data(), 1, Y.data(), 1, c.data(), s.data());                             \
      } else if constexpr (std::is_same_v<SCALAR, double>) {                                                             \
        HostBlas<double>::rot(X.extent_int(0), X.data(), 1, Y.data(), 1, c.data(), s.data());                            \
      } else if constexpr (std::is_same_v<SCALAR, Kokkos::complex<float>>) {                                             \
        HostBlas<std::complex<float>>::rot(X.extent_int(0), reinterpret_cast<std::complex<float>*>(X.data()), 1,         \
                                           reinterpret_cast<std::complex<float>*>(Y.data()), 1, c.data(),                \
                                           reinterpret_cast<std::complex<float>*>(s.data()));                            \
      } else if constexpr (std::is_same_v<SCALAR, Kokkos::complex<double>>) {                                            \
        HostBlas<std::complex<double>>::rot(X.extent_int(0), reinterpret_cast<std::complex<double>*>(X.data()), 1,       \
                                            reinterpret_cast<std::complex<double>*>(Y.data()), 1, c.data(),              \
                                            reinterpret_cast<std::complex<double>*>(s.data()));                          \
      }                                                                                                                  \
      Kokkos::Profiling::popRegion();                                                                                    \
    }                                                                                                                    \
  };

KOKKOSBLAS1_ROT_TPL_SPEC_DECL_BLAS(float)
KOKKOSBLAS1_ROT_TPL_SPEC_DECL_BLAS(double)
KOKKOSBLAS1_ROT_TPL_SPEC_DECL_BLAS(Kokkos::complex<float>)
KOKKOSBLAS1_ROT_TPL_SPEC_DECL_BLAS(Kokkos::complex<double>)

}  // namespace Impl
}  // namespace KokkosBlas

#endif  // KOKKOSKERNELS_ENABLE_TPL_BLAS

// cuBLAS
#ifdef KOKKOSKERNELS_ENABLE_TPL_CUBLAS
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

template <class VectorView, class MagnitudeView, class ScalarView>
void cublas_rot_wrapper(Kokkos::Cuda const& space, VectorView const& X, VectorView const& Y, MagnitudeView const& c,
                        ScalarView const& s) {
  using Scalar = typename VectorView::non_const_value_type;

  KokkosBlas::Impl::CudaBlasSingleton& singleton = KokkosBlas::Impl::CudaBlasSingleton::singleton();
  KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(singleton.handle, space.cuda_stream()));
  cublasPointerMode_t pointer_mode;
  KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasGetPointerMode(singleton.handle, &pointer_mode));
  KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetPointerMode(singleton.handle, CUBLAS_POINTER_MODE_DEVICE));
  if constexpr (std::is_same_v<Scalar, float>) {
    cublasSrot(singleton.handle, X.extent_int(0), X.data(), 1, Y.data(), 1, c.data(), s.data());
  } else if constexpr (std::is_same_v<Scalar, double>) {
    cublasDrot(singleton.handle, X.extent_int(0), X.data(), 1, Y.data(), 1, c.data(), s.data());
  } else if constexpr (std::is_same_v<Scalar, Kokkos::complex<float>>) {
    cublasCrot(singleton.handle, X.extent_int(0), reinterpret_cast<cuComplex*>(X.data()), 1,
               reinterpret_cast<cuComplex*>(Y.data()), 1, c.data(), reinterpret_cast<cuComplex*>(s.data()));
  } else if constexpr (std::is_same_v<Scalar, Kokkos::complex<double>>) {
    cublasZrot(singleton.handle, X.extent_int(0), reinterpret_cast<cuDoubleComplex*>(X.data()), 1,
               reinterpret_cast<cuDoubleComplex*>(Y.data()), 1, c.data(), reinterpret_cast<cuDoubleComplex*>(s.data()));
  }
  KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetPointerMode(singleton.handle, pointer_mode));
}

#define KOKKOSBLAS1_ROT_TPL_SPEC_DECL_CUBLAS(SCALAR)                                                                   \
  template <bool ETI_SPEC_AVAIL>                                                                                       \
  struct Rot<Kokkos::Cuda,                                                                                             \
             Kokkos::View<SCALAR*, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged>>,         \
             Kokkos::View<typename KokkosKernels::ArithTraits<SCALAR>::mag_type, Kokkos::LayoutLeft, Kokkos::Cuda,     \
                          Kokkos::MemoryTraits<Kokkos::Unmanaged>>,                                                    \
             Kokkos::View<SCALAR, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged>>, true,    \
             ETI_SPEC_AVAIL> {                                                                                         \
    using VectorView =                                                                                                 \
        Kokkos::View<SCALAR*, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;              \
    using MagnitudeView = Kokkos::View<typename KokkosKernels::ArithTraits<SCALAR>::mag_type, Kokkos::LayoutLeft,      \
                                       Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;                         \
    using ScalarView =                                                                                                 \
        Kokkos::View<SCALAR, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;               \
    static void rot(Kokkos::Cuda const& space, VectorView const& X, VectorView const& Y, MagnitudeView const& c,       \
                    ScalarView const& s) {                                                                             \
      Kokkos::Profiling::pushRegion("KokkosBlas::rot[TPL_CUBLAS," + KokkosKernels::ArithTraits<SCALAR>::name() + "]"); \
      rot_print_specialization<Kokkos::Cuda, VectorView, ScalarView>();                                                \
      cublas_rot_wrapper(space, X, Y, c, s);                                                                           \
      Kokkos::Profiling::popRegion();                                                                                  \
    }                                                                                                                  \
  };

KOKKOSBLAS1_ROT_TPL_SPEC_DECL_CUBLAS(float)
KOKKOSBLAS1_ROT_TPL_SPEC_DECL_CUBLAS(double)
KOKKOSBLAS1_ROT_TPL_SPEC_DECL_CUBLAS(Kokkos::complex<float>)
KOKKOSBLAS1_ROT_TPL_SPEC_DECL_CUBLAS(Kokkos::complex<double>)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_CUBLAS

// rocBLAS
#ifdef KOKKOSKERNELS_ENABLE_TPL_ROCBLAS
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

template <class VectorView, class MagnitudeView, class ScalarView>
void rocblas_rot_wrapper(Kokkos::HIP const& space, VectorView const& X, VectorView const& Y, MagnitudeView const& c,
                         ScalarView const& s) {
  using Scalar = typename VectorView::non_const_value_type;

  KokkosBlas::Impl::RocBlasSingleton& singleton = KokkosBlas::Impl::RocBlasSingleton::singleton();
  KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_set_stream(singleton.handle, space.hip_stream()));
  if constexpr (std::is_same_v<Scalar, float>) {
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(
        rocblas_srot(singleton.handle, X.extent_int(0), X.data(), 1, Y.data(), 1, c.data(), s.data()));
  } else if constexpr (std::is_same_v<Scalar, double>) {
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(
        rocblas_drot(singleton.handle, X.extent_int(0), X.data(), 1, Y.data(), 1, c.data(), s.data()));
  } else if constexpr (std::is_same_v<Scalar, Kokkos::complex<float>>) {
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_crot(singleton.handle, X.extent_int(0),
                                                   reinterpret_cast<rocblas_float_complex*>(X.data()), 1,
                                                   reinterpret_cast<rocblas_float_complex*>(Y.data()), 1, c.data(),
                                                   reinterpret_cast<rocblas_float_complex*>(s.data())));
  } else if constexpr (std::is_same_v<Scalar, Kokkos::complex<double>>) {
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_zrot(singleton.handle, X.extent_int(0),
                                                   reinterpret_cast<rocblas_double_complex*>(X.data()), 1,
                                                   reinterpret_cast<rocblas_double_complex*>(Y.data()), 1, c.data(),
                                                   reinterpret_cast<rocblas_double_complex*>(s.data())));
  }
  KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_set_stream(singleton.handle, NULL));
}

#define KOKKOSBLAS1_ROT_TPL_SPEC_DECL_ROCBLAS(SCALAR)                                                                  \
  template <bool ETI_SPEC_AVAIL>                                                                                       \
  struct Rot<Kokkos::HIP,                                                                                              \
             Kokkos::View<SCALAR*, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged>>,          \
             Kokkos::View<typename KokkosKernels::ArithTraits<SCALAR>::mag_type, Kokkos::LayoutLeft, Kokkos::HIP,      \
                          Kokkos::MemoryTraits<Kokkos::Unmanaged>>,                                                    \
             Kokkos::View<SCALAR, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged>>, true,     \
             ETI_SPEC_AVAIL> {                                                                                         \
    using VectorView =                                                                                                 \
        Kokkos::View<SCALAR*, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;               \
    using MagnitudeView = Kokkos::View<typename KokkosKernels::ArithTraits<SCALAR>::mag_type, Kokkos::LayoutLeft,      \
                                       Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;                          \
    using ScalarView = Kokkos::View<SCALAR, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged>>; \
    static void rot(Kokkos::HIP const& space, VectorView const& X, VectorView const& Y, MagnitudeView const& c,        \
                    ScalarView const& s) {                                                                             \
      Kokkos::Profiling::pushRegion("KokkosBlas::rot[TPL_ROCBLAS," + KokkosKernels::ArithTraits<SCALAR>::name() +      \
                                    "]");                                                                              \
      rot_print_specialization<Kokkos::HIP, VectorView, ScalarView>();                                                 \
      rocblas_rot_wrapper(space, X, Y, c, s);                                                                          \
      Kokkos::Profiling::popRegion();                                                                                  \
    }                                                                                                                  \
  };

KOKKOSBLAS1_ROT_TPL_SPEC_DECL_ROCBLAS(float)
KOKKOSBLAS1_ROT_TPL_SPEC_DECL_ROCBLAS(double)
KOKKOSBLAS1_ROT_TPL_SPEC_DECL_ROCBLAS(Kokkos::complex<float>)
KOKKOSBLAS1_ROT_TPL_SPEC_DECL_ROCBLAS(Kokkos::complex<double>)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_ROCBLAS

#endif
