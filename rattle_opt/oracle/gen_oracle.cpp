// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
//
// Frozen upstream oracle & pinned CPU-0 baseline benchmark for kokkos-kernels
// Step 1 (rattle-opt).
//
// Exact kernel semantics verified against upstream headers at commit 69e6aa36c:
//   1. CSR SpMV (f64):
//      sparse/impl/KokkosSparse_spmv_impl.hpp:229-299
//      (spmv_beta_no_transpose, Kokkos::Serial, dobeta != 0 && != 1, non-conj)
//      4-lane split accumulator: tmp1, tmp2, tmp3, tmp4; remainder -> tmp1;
//      y[i] = (y[i] * beta) + alpha * (((tmp1 + tmp2) + tmp3) + tmp4).
//   2. Batched GEMM (f64, 8x8, row-major contiguous batch):
//      batched/dense/impl/KokkosBatched_Gemm_Serial_Internal.hpp:67-131
//      blas/impl/KokkosBlas_util.hpp:109-115 (Host: mb = 4, nb = 4)
//      batched/dense/impl/KokkosBatched_InnerGemmFixC_Serial_Impl.hpp:575-638
//      blas/impl/KokkosBlas1_serial_scal_impl.hpp:17-43
//      SerialScaleInternal(beta, C) followed by four 4x4 InnerGemmFixC tiles.
//   3. BLAS1 dot + axpby (f64):
//      blas/impl/KokkosBlas1_dot_impl.hpp:60-68 +
//      common/src/KokkosKernels_InnerProductSpaceTraits.hpp:230 (sum += x[i]*y[i])
//      blas/impl/KokkosBlas1_axpby_impl.hpp:140-146
//      (y[i] = alpha * x[i] + beta * y[i], with explicit beta == 0 guard).

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

// Deterministic SplitMix64 PRNG (zero external dependencies)
struct SplitMix64 {
  uint64_t state;
  explicit constexpr SplitMix64(uint64_t seed) : state(seed) {}
  uint64_t next_u64() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z          = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  // Uniform in [-1.0, 1.0) with 53 bits of precision
  double next_f64_sym() {
    const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    return 2.0 * u - 1.0;
  }
};

uint64_t fnv1a_64(const void* data, size_t nbytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h    = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < nbytes; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 0x100000001b3ULL;
  }
  return h;
}

template <typename T>
void write_bin(const std::string& path, const T* data, size_t count) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    std::cerr << "ERROR: cannot open " << path << " for writing\n";
    std::exit(1);
  }
  out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
  if (!out) {
    std::cerr << "ERROR: failed writing " << path << "\n";
    std::exit(1);
  }
}

// ---------------------------------------------------------------------------
// 1. Upstream Kokkos::Serial CSR SpMV (exact formula)
//    Source: sparse/impl/KokkosSparse_spmv_impl.hpp:244-297
// ---------------------------------------------------------------------------
void upstream_serial_spmv_f64(int32_t nrow, const int32_t* __restrict__ row_map_ptr,
                              const int32_t* __restrict__ col_idx_ptr, const double* __restrict__ values_ptr,
                              double alpha, const double* __restrict__ x_ptr, double beta,
                              double* __restrict__ y_ptr) {
  if (nrow <= 0) return;
  const double zero = 0.0;
  if (alpha == zero) {
    if (beta == zero) {
      for (int32_t i = 0; i < nrow; ++i) y_ptr[i] = zero;
    } else if (beta != 1.0) {
      for (int32_t i = 0; i < nrow; ++i) y_ptr[i] *= beta;
    }
    return;
  }
  for (int32_t i = 0; i < nrow; ++i) {
    const int32_t jbeg  = row_map_ptr[i];
    const int32_t jend  = row_map_ptr[i + 1];
    int32_t j           = jbeg;
    const int32_t jdist = (jend - jbeg) / 4;
    double tmp1 = 0.0, tmp2 = 0.0, tmp3 = 0.0, tmp4 = 0.0;
    for (int32_t jj = 0; jj < jdist; ++jj) {
      const double value1  = values_ptr[j];
      const double value2  = values_ptr[j + 1];
      const double value3  = values_ptr[j + 2];
      const double value4  = values_ptr[j + 3];
      const int32_t col1   = col_idx_ptr[j];
      const int32_t col2   = col_idx_ptr[j + 1];
      const int32_t col3   = col_idx_ptr[j + 2];
      const int32_t col4   = col_idx_ptr[j + 3];
      const double x_val1  = x_ptr[col1];
      const double x_val2  = x_ptr[col2];
      const double x_val3  = x_ptr[col3];
      const double x_val4  = x_ptr[col4];
      tmp1 += value1 * x_val1;
      tmp2 += value2 * x_val2;
      tmp3 += value3 * x_val3;
      tmp4 += value4 * x_val4;
      j += 4;
    }
    for (; j < jend; ++j) {
      tmp1 += values_ptr[j] * x_ptr[col_idx_ptr[j]];
    }
    // dobeta == 2 (general beta)
    const double y_val = y_ptr[i] * beta;
    y_ptr[i]           = y_val + alpha * (tmp1 + tmp2 + tmp3 + tmp4);
  }
}

// ---------------------------------------------------------------------------
// 2. Upstream KokkosBatched::SerialGemm<NT, NT, Algo::Gemm::Blocked> (Host)
//    Host block size mb = nb = 4 (blas/impl/KokkosBlas_util.hpp:109-115)
//    Inner kernel: InnerGemmFixC<4,4>
//    (batched/dense/impl/KokkosBatched_InnerGemmFixC_Serial_Impl.hpp:575-638)
// ---------------------------------------------------------------------------
inline void inner_gemm_fix_c_4x4(int as0, int as1, int bs0, int bs1, int cs0, int cs1, double alpha,
                                 const double* __restrict__ A, const double* __restrict__ B, int k,
                                 double* __restrict__ C) {
  if (k <= 0) return;

  double c_00 = 0.0, c_01 = 0.0, c_02 = 0.0, c_03 = 0.0;
  double c_10 = 0.0, c_11 = 0.0, c_12 = 0.0, c_13 = 0.0;
  double c_20 = 0.0, c_21 = 0.0, c_22 = 0.0, c_23 = 0.0;
  double c_30 = 0.0, c_31 = 0.0, c_32 = 0.0, c_33 = 0.0;

  const int i0 = 0 * as0, i1 = 1 * as0, i2 = 2 * as0, i3 = 3 * as0;
  const int j0 = 0 * bs1, j1 = 1 * bs1, j2 = 2 * bs1, j3 = 3 * bs1;

  for (int p = 0; p < k; ++p) {
    const double a_0p = A[i0 + p * as1];
    const double b_p0 = B[p * bs0 + j0];
    const double a_1p = A[i1 + p * as1];
    const double b_p1 = B[p * bs0 + j1];
    const double a_2p = A[i2 + p * as1];
    const double b_p2 = B[p * bs0 + j2];
    const double a_3p = A[i3 + p * as1];
    const double b_p3 = B[p * bs0 + j3];

    c_00 += a_0p * b_p0;
    c_01 += a_0p * b_p1;
    c_02 += a_0p * b_p2;
    c_03 += a_0p * b_p3;
    c_10 += a_1p * b_p0;
    c_11 += a_1p * b_p1;
    c_12 += a_1p * b_p2;
    c_13 += a_1p * b_p3;
    c_20 += a_2p * b_p0;
    c_21 += a_2p * b_p1;
    c_22 += a_2p * b_p2;
    c_23 += a_2p * b_p3;
    c_30 += a_3p * b_p0;
    c_31 += a_3p * b_p1;
    c_32 += a_3p * b_p2;
    c_33 += a_3p * b_p3;
  }

  C[0 * cs0 + 0 * cs1] += alpha * c_00;
  C[0 * cs0 + 1 * cs1] += alpha * c_01;
  C[0 * cs0 + 2 * cs1] += alpha * c_02;
  C[0 * cs0 + 3 * cs1] += alpha * c_03;
  C[1 * cs0 + 0 * cs1] += alpha * c_10;
  C[1 * cs0 + 1 * cs1] += alpha * c_11;
  C[1 * cs0 + 2 * cs1] += alpha * c_12;
  C[1 * cs0 + 3 * cs1] += alpha * c_13;
  C[2 * cs0 + 0 * cs1] += alpha * c_20;
  C[2 * cs0 + 1 * cs1] += alpha * c_21;
  C[2 * cs0 + 2 * cs1] += alpha * c_22;
  C[2 * cs0 + 3 * cs1] += alpha * c_23;
  C[3 * cs0 + 0 * cs1] += alpha * c_30;
  C[3 * cs0 + 1 * cs1] += alpha * c_31;
  C[3 * cs0 + 2 * cs1] += alpha * c_32;
  C[3 * cs0 + 3 * cs1] += alpha * c_33;
}

void upstream_batched_gemm_8x8_f64(int nbatch, double alpha, const double* __restrict__ A_batch,
                                   const double* __restrict__ B_batch, double beta,
                                   double* __restrict__ C_batch) {
  constexpr int M = 8, N = 8, K = 8, MB = 4, NB = 4;
  constexpr int as0 = K, as1 = 1, bs0 = N, bs1 = 1, cs0 = N, cs1 = 1;
  constexpr int stride_a = M * K, stride_b = K * N, stride_c = M * N;

  for (int b = 0; b < nbatch; ++b) {
    const double* __restrict__ A = A_batch + b * stride_a;
    const double* __restrict__ B = B_batch + b * stride_b;
    double* __restrict__ C       = C_batch + b * stride_c;

    // SerialSetInternal / SerialScaleInternal (row-major: cs0 > cs1)
    if (beta == 0.0) {
      for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) C[i * cs0 + j * cs1] = 0.0;
    } else if (beta != 1.0) {
      for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) C[i * cs0 + j * cs1] = C[i * cs0 + j * cs1] * beta;
    }

    if (alpha != 0.0) {
      for (int i = 0; i < M; i += MB) {
        for (int j = 0; j < N; j += NB) {
          inner_gemm_fix_c_4x4(as0, as1, bs0, bs1, cs0, cs1, alpha, A + i * as0, B + j * bs1, K,
                               C + i * cs0 + j * cs1);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Upstream KokkosBlas::dot and KokkosBlas::axpby (f64, Kokkos::Serial)
//    Sources: blas/impl/KokkosBlas1_dot_impl.hpp:60-68
//             common/src/KokkosKernels_InnerProductSpaceTraits.hpp:230
//             blas/impl/KokkosBlas1_axpby_impl.hpp:140-146
// ---------------------------------------------------------------------------
double upstream_serial_dot_f64(int n, const double* __restrict__ x, const double* __restrict__ y) {
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    sum += x[i] * y[i];
  }
  return sum;
}

void upstream_serial_axpby_f64(int n, double alpha, const double* __restrict__ x, double beta,
                               double* __restrict__ y) {
  if (beta == 0.0) {
    for (int i = 0; i < n; ++i) {
      y[i] = alpha * x[i];
    }
  } else {
    for (int i = 0; i < n; ++i) {
      y[i] = alpha * x[i] + beta * y[i];
    }
  }
}

double median_ns(std::vector<double>& samples) {
  std::sort(samples.begin(), samples.end());
  const size_t n = samples.size();
  if (n % 2 == 1) return samples[n / 2];
  return 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
}

// Prevent dead-code elimination without disturbing memory ordering unduly
volatile double g_sink = 0.0;

template <typename T>
inline void do_not_optimize(T const& value) {
  asm volatile("" : : "r,m"(value) : "memory");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string out_dir = (argc > 1) ? argv[1] : ".";

  constexpr int32_t SPMV_NROWS = 4096;
  constexpr int32_t SPMV_NNZ_PER_ROW = 16;
  constexpr int32_t SPMV_NNZ   = SPMV_NROWS * SPMV_NNZ_PER_ROW;
  constexpr double SPMV_ALPHA  = 1.2345678901234567;
  constexpr double SPMV_BETA   = -0.7654321098765432;

  constexpr int GEMM_NBATCH = 1024;
  constexpr int GEMM_M = 8, GEMM_N = 8, GEMM_K = 8;
  constexpr double GEMM_ALPHA = 1.3754321098765432;
  constexpr double GEMM_BETA  = -0.4218751234567891;

  constexpr int BLAS_N = 65536;
  constexpr double BLAS_ALPHA = 1.6180339887498949;
  constexpr double BLAS_BETA  = -0.3819660112501051;

  constexpr int WARMUP_ROUNDS = 5;
  constexpr int TIMED_ROUNDS  = 25;

  // --- 1. Generate CSR SpMV inputs (8 banded + 8 scattered, strictly sorted unique) ---
  SplitMix64 rng_spmv(0x504D565F32303236ULL);  // "SPMV_2026"
  std::vector<int32_t> spmv_row_ptr(SPMV_NROWS + 1);
  std::vector<int32_t> spmv_col_idx(SPMV_NNZ);
  std::vector<double> spmv_values(SPMV_NNZ);
  std::vector<double> spmv_x(SPMV_NROWS);
  std::vector<double> spmv_y0(SPMV_NROWS);

  spmv_row_ptr[0] = 0;
  for (int32_t i = 0; i < SPMV_NROWS; ++i) {
    std::array<int32_t, SPMV_NNZ_PER_ROW> cols{};
    int count = 0;
    // 8 banded neighbors centered around diagonal i
    for (int offset = -4; offset <= 3; ++offset) {
      int32_t c = (i + offset + SPMV_NROWS) % SPMV_NROWS;
      cols[count++] = c;
    }
    // 8 deterministic pseudo-random scattered columns, avoiding duplicates
    while (count < SPMV_NNZ_PER_ROW) {
      int32_t c = static_cast<int32_t>(rng_spmv.next_u64() % static_cast<uint64_t>(SPMV_NROWS));
      bool dup  = false;
      for (int k = 0; k < count; ++k) {
        if (cols[k] == c) {
          dup = true;
          break;
        }
      }
      if (!dup) cols[count++] = c;
    }
    std::sort(cols.begin(), cols.end());
    const int32_t base = i * SPMV_NNZ_PER_ROW;
    spmv_row_ptr[i + 1] = base + SPMV_NNZ_PER_ROW;
    for (int k = 0; k < SPMV_NNZ_PER_ROW; ++k) {
      spmv_col_idx[base + k] = cols[k];
      spmv_values[base + k]  = rng_spmv.next_f64_sym();
    }
  }
  for (int32_t i = 0; i < SPMV_NROWS; ++i) {
    spmv_x[i]  = rng_spmv.next_f64_sym();
    spmv_y0[i] = rng_spmv.next_f64_sym();
  }

  std::vector<double> spmv_y_ref = spmv_y0;
  upstream_serial_spmv_f64(SPMV_NROWS, spmv_row_ptr.data(), spmv_col_idx.data(), spmv_values.data(), SPMV_ALPHA,
                           spmv_x.data(), SPMV_BETA, spmv_y_ref.data());

  // --- 2. Generate Batched GEMM inputs ---
  SplitMix64 rng_gemm(0x47454D4D5F385838ULL);  // "GEMM_8X8"
  const size_t gemm_elems = static_cast<size_t>(GEMM_NBATCH) * GEMM_M * GEMM_N;
  std::vector<double> gemm_a(gemm_elems);
  std::vector<double> gemm_b(gemm_elems);
  std::vector<double> gemm_c0(gemm_elems);
  for (size_t i = 0; i < gemm_elems; ++i) {
    gemm_a[i]  = rng_gemm.next_f64_sym();
    gemm_b[i]  = rng_gemm.next_f64_sym();
    gemm_c0[i] = rng_gemm.next_f64_sym();
  }

  std::vector<double> gemm_c_ref = gemm_c0;
  upstream_batched_gemm_8x8_f64(GEMM_NBATCH, GEMM_ALPHA, gemm_a.data(), gemm_b.data(), GEMM_BETA, gemm_c_ref.data());

  // --- 3. Generate BLAS1 dot + axpby inputs ---
  SplitMix64 rng_blas(0x424C4153315F3634ULL);  // "BLAS1_64"
  std::vector<double> blas_x(BLAS_N);
  std::vector<double> blas_y0(BLAS_N);
  for (int i = 0; i < BLAS_N; ++i) {
    blas_x[i]  = rng_blas.next_f64_sym();
    blas_y0[i] = rng_blas.next_f64_sym();
  }

  const double dot_ref = upstream_serial_dot_f64(BLAS_N, blas_x.data(), blas_y0.data());
  std::vector<double> axpby_y_ref = blas_y0;
  upstream_serial_axpby_f64(BLAS_N, BLAS_ALPHA, blas_x.data(), BLAS_BETA, axpby_y_ref.data());

  // --- Dump binary fixtures ---
  const double spmv_params[2] = {SPMV_ALPHA, SPMV_BETA};
  write_bin(out_dir + "/in_spmv_params.bin", spmv_params, 2);
  write_bin(out_dir + "/in_spmv_row_ptr.bin", spmv_row_ptr.data(), spmv_row_ptr.size());
  write_bin(out_dir + "/in_spmv_col_idx.bin", spmv_col_idx.data(), spmv_col_idx.size());
  write_bin(out_dir + "/in_spmv_values.bin", spmv_values.data(), spmv_values.size());
  write_bin(out_dir + "/in_spmv_x.bin", spmv_x.data(), spmv_x.size());
  write_bin(out_dir + "/in_spmv_y0.bin", spmv_y0.data(), spmv_y0.size());
  write_bin(out_dir + "/ref_spmv_y.bin", spmv_y_ref.data(), spmv_y_ref.size());

  const double gemm_params[2] = {GEMM_ALPHA, GEMM_BETA};
  write_bin(out_dir + "/in_gemm_params.bin", gemm_params, 2);
  write_bin(out_dir + "/in_gemm_a.bin", gemm_a.data(), gemm_a.size());
  write_bin(out_dir + "/in_gemm_b.bin", gemm_b.data(), gemm_b.size());
  write_bin(out_dir + "/in_gemm_c0.bin", gemm_c0.data(), gemm_c0.size());
  write_bin(out_dir + "/ref_gemm_c.bin", gemm_c_ref.data(), gemm_c_ref.size());

  const double blas_params[2] = {BLAS_ALPHA, BLAS_BETA};
  write_bin(out_dir + "/in_blas_params.bin", blas_params, 2);
  write_bin(out_dir + "/in_blas_x.bin", blas_x.data(), blas_x.size());
  write_bin(out_dir + "/in_blas_y0.bin", blas_y0.data(), blas_y0.size());
  write_bin(out_dir + "/ref_dot.bin", &dot_ref, 1);
  write_bin(out_dir + "/ref_axpby_y.bin", axpby_y_ref.data(), axpby_y_ref.size());

  // --- Print FNV-1a hashes of golden outputs ---
  std::cout << std::hex << std::setfill('0');
  std::cout << "=== GOLDEN FNV-1a 64-bit HASHES ===\n";
  std::cout << "ref_spmv_y.bin   : 0x" << std::setw(16)
            << fnv1a_64(spmv_y_ref.data(), spmv_y_ref.size() * sizeof(double)) << "\n";
  std::cout << "ref_gemm_c.bin   : 0x" << std::setw(16)
            << fnv1a_64(gemm_c_ref.data(), gemm_c_ref.size() * sizeof(double)) << "\n";
  std::cout << "ref_dot.bin      : 0x" << std::setw(16)
            << fnv1a_64(&dot_ref, sizeof(double)) << " (value=" << std::dec << std::setprecision(17) << dot_ref
            << std::hex << ")\n";
  std::cout << "ref_axpby_y.bin  : 0x" << std::setw(16)
            << fnv1a_64(axpby_y_ref.data(), axpby_y_ref.size() * sizeof(double)) << "\n";
  std::cout << std::dec;

  // --- Pinned baseline timing (25 rounds after 5 warmup rounds) ---
  using clock = std::chrono::steady_clock;

  // 1. SpMV
  std::vector<double> spmv_y(SPMV_NROWS);
  std::vector<double> spmv_ns(TIMED_ROUNDS);
  for (int r = 0; r < WARMUP_ROUNDS + TIMED_ROUNDS; ++r) {
    std::memcpy(spmv_y.data(), spmv_y0.data(), spmv_y0.size() * sizeof(double));
    do_not_optimize(spmv_y.data());
    const auto t0 = clock::now();
    upstream_serial_spmv_f64(SPMV_NROWS, spmv_row_ptr.data(), spmv_col_idx.data(), spmv_values.data(), SPMV_ALPHA,
                             spmv_x.data(), SPMV_BETA, spmv_y.data());
    const auto t1 = clock::now();
    do_not_optimize(spmv_y.data());
    if (r >= WARMUP_ROUNDS) {
      spmv_ns[r - WARMUP_ROUNDS] = std::chrono::duration<double, std::nano>(t1 - t0).count();
    }
  }
  if (std::memcmp(spmv_y.data(), spmv_y_ref.data(), spmv_y.size() * sizeof(double)) != 0) {
    std::cerr << "ERROR: SpMV timed run mismatch vs ref!\n";
    return 1;
  }

  // 2. Batched GEMM 8x8
  std::vector<double> gemm_c(gemm_elems);
  std::vector<double> gemm_ns(TIMED_ROUNDS);
  for (int r = 0; r < WARMUP_ROUNDS + TIMED_ROUNDS; ++r) {
    std::memcpy(gemm_c.data(), gemm_c0.data(), gemm_c0.size() * sizeof(double));
    do_not_optimize(gemm_c.data());
    const auto t0 = clock::now();
    upstream_batched_gemm_8x8_f64(GEMM_NBATCH, GEMM_ALPHA, gemm_a.data(), gemm_b.data(), GEMM_BETA, gemm_c.data());
    const auto t1 = clock::now();
    do_not_optimize(gemm_c.data());
    if (r >= WARMUP_ROUNDS) {
      gemm_ns[r - WARMUP_ROUNDS] = std::chrono::duration<double, std::nano>(t1 - t0).count();
    }
  }
  if (std::memcmp(gemm_c.data(), gemm_c_ref.data(), gemm_c.size() * sizeof(double)) != 0) {
    std::cerr << "ERROR: GEMM timed run mismatch vs ref!\n";
    return 1;
  }

  // 3a. BLAS1 dot
  std::vector<double> dot_ns(TIMED_ROUNDS);
  double dot_val = 0.0;
  for (int r = 0; r < WARMUP_ROUNDS + TIMED_ROUNDS; ++r) {
    do_not_optimize(blas_x.data());
    do_not_optimize(blas_y0.data());
    const auto t0 = clock::now();
    dot_val       = upstream_serial_dot_f64(BLAS_N, blas_x.data(), blas_y0.data());
    const auto t1 = clock::now();
    do_not_optimize(dot_val);
    if (r >= WARMUP_ROUNDS) {
      dot_ns[r - WARMUP_ROUNDS] = std::chrono::duration<double, std::nano>(t1 - t0).count();
    }
  }
  if (std::memcmp(&dot_val, &dot_ref, sizeof(double)) != 0) {
    std::cerr << "ERROR: dot timed run mismatch vs ref!\n";
    return 1;
  }
  g_sink = dot_val;

  // 3b. BLAS1 axpby
  std::vector<double> axpby_y(BLAS_N);
  std::vector<double> axpby_ns(TIMED_ROUNDS);
  for (int r = 0; r < WARMUP_ROUNDS + TIMED_ROUNDS; ++r) {
    std::memcpy(axpby_y.data(), blas_y0.data(), blas_y0.size() * sizeof(double));
    do_not_optimize(axpby_y.data());
    const auto t0 = clock::now();
    upstream_serial_axpby_f64(BLAS_N, BLAS_ALPHA, blas_x.data(), BLAS_BETA, axpby_y.data());
    const auto t1 = clock::now();
    do_not_optimize(axpby_y.data());
    if (r >= WARMUP_ROUNDS) {
      axpby_ns[r - WARMUP_ROUNDS] = std::chrono::duration<double, std::nano>(t1 - t0).count();
    }
  }
  if (std::memcmp(axpby_y.data(), axpby_y_ref.data(), axpby_y.size() * sizeof(double)) != 0) {
    std::cerr << "ERROR: axpby timed run mismatch vs ref!\n";
    return 1;
  }

  const double spmv_med_ns  = median_ns(spmv_ns);
  const double gemm_med_ns  = median_ns(gemm_ns);
  const double dot_med_ns   = median_ns(dot_ns);
  const double axpby_med_ns = median_ns(axpby_ns);
  const double gemm_flops   = static_cast<double>(GEMM_NBATCH) * 2.0 * GEMM_M * GEMM_N * GEMM_K;
  const double gemm_gflops  = gemm_flops / gemm_med_ns;  // FLOP / ns == GFLOP/s

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "\n=== SHIPPED BASELINE TIMINGS (median of " << TIMED_ROUNDS << " rounds after " << WARMUP_ROUNDS
            << " warmup) ===\n";
  std::cout << "SpMV (4096x4096, nnz=65536)        : " << spmv_med_ns << " ns total | "
            << (spmv_med_ns / static_cast<double>(SPMV_NNZ)) << " ns/nnz\n";
  std::cout << "Batched GEMM (1024x 8x8x8)         : " << gemm_med_ns << " ns total | "
            << (gemm_med_ns / static_cast<double>(GEMM_NBATCH)) << " ns/batch-gemm | " << gemm_gflops
            << " GFLOP/s\n";
  std::cout << "BLAS1 dot   (N=65536)              : " << dot_med_ns << " ns total | "
            << (dot_med_ns / static_cast<double>(BLAS_N)) << " ns/elem\n";
  std::cout << "BLAS1 axpby (N=65536)              : " << axpby_med_ns << " ns total | "
            << (axpby_med_ns / static_cast<double>(BLAS_N)) << " ns/elem\n";
  std::cout << "All timed outputs verified bit-identical to golden fixtures.\n";

  return 0;
}
