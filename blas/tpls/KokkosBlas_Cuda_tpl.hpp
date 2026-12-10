// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS_CUDA_TPL_HPP_
#define KOKKOSBLAS_CUDA_TPL_HPP_

#if defined(KOKKOSKERNELS_ENABLE_TPL_CUBLAS)
#include <KokkosBlas_tpl_spec.hpp>
#include <map>
#include <mutex>

namespace KokkosBlas {
namespace Impl {

CudaBlasSingleton::CudaBlasSingleton(int device) {
  cudaSetDevice(device);
  cublasStatus_t stat = cublasCreate(&handle);
  if (stat != CUBLAS_STATUS_SUCCESS) Kokkos::abort("CUBLAS initialization failed\n");
}

CudaBlasSingleton::~CudaBlasSingleton() { cublasDestroy(handle); }

namespace {
struct PerDeviceHandles {
  std::mutex mutex;
  // Destroyed in Kokkos::finalize (like KokkosKernels::Impl::Singleton), not at static destruction.
  std::map<int, CudaBlasSingleton*> instances;
};

PerDeviceHandles& per_device_handles() {
  static PerDeviceHandles s;
  return s;
}
}  // namespace

CudaBlasSingleton& CudaBlasSingleton::singleton(int device) {
  // cuBLAS calls must be issued with the handle's device being current.
  cudaSetDevice(device);
  auto& s = per_device_handles();
  std::lock_guard<std::mutex> lock(s.mutex);
  auto it = s.instances.find(device);
  if (it == s.instances.end()) {
    it = s.instances.emplace(device, new CudaBlasSingleton(device)).first;
    Kokkos::push_finalize_hook([device]() {
      auto& hs = per_device_handles();
      std::lock_guard<std::mutex> hlock(hs.mutex);
      auto found = hs.instances.find(device);
      if (found != hs.instances.end()) {
        delete found->second;
        hs.instances.erase(found);
      }
    });
  }
  return *it->second;
}

CudaBlasSingleton& CudaBlasSingleton::singleton() {
  int device = 0;
  cudaGetDevice(&device);
  return singleton(device);
}

bool CudaBlasSingleton::is_initialized() {
  auto& s = per_device_handles();
  std::lock_guard<std::mutex> lock(s.mutex);
  return !s.instances.empty();
}

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // defined (KOKKOSKERNELS_ENABLE_TPL_CUBLAS)

#endif  // KOKKOSBLAS_CUDA_TPL_HPP_
