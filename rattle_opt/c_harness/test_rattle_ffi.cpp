// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
//
// Direct C++ FFI parity & pinned CPU-0 multi-arm benchmark harness for
// libkokkos_kernels_rattle.so (`shipped` vs `rattle-base` vs `rattle-opt`).

#include "kokkos_kernels_rattle.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

template <typename T>
std::vector<T> load_bin(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    std::fprintf(stderr, "ERROR: failed to open %s\n", path.c_str());
    std::exit(1);
  }
  const size_t sz = static_cast<size_t>(f.tellg());
  f.seekg(0);
  std::vector<T> v(sz / sizeof(T));
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(sz));
  if (!f) {
    std::fprintf(stderr, "ERROR: failed reading %s\n", path.c_str());
    std::exit(1);
  }
  return v;
}

uint64_t ulp_diff_f64(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return 0;
  if (std::isnan(a) || std::isnan(b)) return UINT64_MAX;
  uint64_t ua, ub;
  std::memcpy(&ua, &a, 8);
  std::memcpy(&ub, &b, 8);
  if ((ua & 0x7FFFFFFFFFFFFFFFULL) == 0 && (ub & 0x7FFFFFFFFFFFFFFFULL) == 0) {
    return (ua == ub) ? 0ULL : 1ULL;
  }
  int64_t ia = (ua & 0x8000000000000000ULL)
                   ? static_cast<int64_t>(0x8000000000000000ULL - ua)
                   : static_cast<int64_t>(ua);
  int64_t ib = (ub & 0x8000000000000000ULL)
                   ? static_cast<int64_t>(0x8000000000000000ULL - ub)
                   : static_cast<int64_t>(ub);
  const __int128 d = static_cast<__int128>(ia) - static_cast<__int128>(ib);
  return static_cast<uint64_t>(d < 0 ? -d : d);
}

struct ParityStats {
  double max_abs;
  uint64_t max_ulp;
  size_t bit_diffs;
};

ParityStats compare_f64_vec(const std::vector<double>& got, const std::vector<double>& ref) {
  ParityStats s{0.0, 0, 0};
  if (got.size() != ref.size()) {
    s.max_abs = std::numeric_limits<double>::infinity();
    s.max_ulp = UINT64_MAX;
    s.bit_diffs = 1;
    return s;
  }
  for (size_t i = 0; i < got.size(); ++i) {
    uint64_t ug, ur;
    std::memcpy(&ug, &got[i], 8);
    std::memcpy(&ur, &ref[i], 8);
    if (ug != ur) ++s.bit_diffs;
    s.max_abs = std::max(s.max_abs, std::abs(got[i] - ref[i]));
    s.max_ulp = std::max(s.max_ulp, ulp_diff_f64(got[i], ref[i]));
  }
  return s;
}

template <typename T>
inline void do_not_optimize(T const& value) {
  asm volatile("" : : "r,m"(value) : "memory");
}

// ---------------------------------------------------------------------------
// Shipped upstream Kokkos::Serial reference kernels (matching oracle/gen_oracle.cpp)
// ---------------------------------------------------------------------------

void shipped_spmv_f64(int32_t nrow, const int32_t* __restrict__ row_map_ptr,
                      const int32_t* __restrict__ col_idx_ptr, const double* __restrict__ values_ptr,
                      double alpha, const double* __restrict__ x_ptr, double beta,
                      double* __restrict__ y_ptr) {
  if (nrow <= 0) return;
  for (int32_t i = 0; i < nrow; ++i) {
    const int32_t jbeg = row_map_ptr[i];
    const int32_t jend = row_map_ptr[i + 1];
    int32_t j = jbeg;
    const int32_t jdist = (jend - jbeg) / 4;
    double tmp1 = 0.0, tmp2 = 0.0, tmp3 = 0.0, tmp4 = 0.0;
    for (int32_t jj = 0; jj < jdist; ++jj) {
      const double value1 = values_ptr[j];
      const double value2 = values_ptr[j + 1];
      const double value3 = values_ptr[j + 2];
      const double value4 = values_ptr[j + 3];
      const int32_t col1 = col_idx_ptr[j];
      const int32_t col2 = col_idx_ptr[j + 1];
      const int32_t col3 = col_idx_ptr[j + 2];
      const int32_t col4 = col_idx_ptr[j + 3];
      tmp1 += value1 * x_ptr[col1];
      tmp2 += value2 * x_ptr[col2];
      tmp3 += value3 * x_ptr[col3];
      tmp4 += value4 * x_ptr[col4];
      j += 4;
    }
    for (; j < jend; ++j) {
      tmp1 += values_ptr[j] * x_ptr[col_idx_ptr[j]];
    }
    const double y_val = y_ptr[i] * beta;
    y_ptr[i] = y_val + alpha * (tmp1 + tmp2 + tmp3 + tmp4);
  }
}

inline void shipped_inner_gemm_4x4(int as0, int as1, int bs0, int bs1, int cs0, int cs1, double alpha,
                                   const double* __restrict__ A, const double* __restrict__ B, int k,
                                   double* __restrict__ C) {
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
    c_00 += a_0p * b_p0; c_01 += a_0p * b_p1; c_02 += a_0p * b_p2; c_03 += a_0p * b_p3;
    c_10 += a_1p * b_p0; c_11 += a_1p * b_p1; c_12 += a_1p * b_p2; c_13 += a_1p * b_p3;
    c_20 += a_2p * b_p0; c_21 += a_2p * b_p1; c_22 += a_2p * b_p2; c_23 += a_2p * b_p3;
    c_30 += a_3p * b_p0; c_31 += a_3p * b_p1; c_32 += a_3p * b_p2; c_33 += a_3p * b_p3;
  }
  C[0 * cs0 + 0 * cs1] += alpha * c_00; C[0 * cs0 + 1 * cs1] += alpha * c_01;
  C[0 * cs0 + 2 * cs1] += alpha * c_02; C[0 * cs0 + 3 * cs1] += alpha * c_03;
  C[1 * cs0 + 0 * cs1] += alpha * c_10; C[1 * cs0 + 1 * cs1] += alpha * c_11;
  C[1 * cs0 + 2 * cs1] += alpha * c_12; C[1 * cs0 + 3 * cs1] += alpha * c_13;
  C[2 * cs0 + 0 * cs1] += alpha * c_20; C[2 * cs0 + 1 * cs1] += alpha * c_21;
  C[2 * cs0 + 2 * cs1] += alpha * c_22; C[2 * cs0 + 3 * cs1] += alpha * c_23;
  C[3 * cs0 + 0 * cs1] += alpha * c_30; C[3 * cs0 + 1 * cs1] += alpha * c_31;
  C[3 * cs0 + 2 * cs1] += alpha * c_32; C[3 * cs0 + 3 * cs1] += alpha * c_33;
}

void shipped_batched_gemm_8x8_f64(int nbatch, double alpha, const double* __restrict__ A_batch,
                                  const double* __restrict__ B_batch, double beta,
                                  double* __restrict__ C_batch) {
  constexpr int M = 8, N = 8, K = 8, MB = 4, NB = 4;
  constexpr int as0 = K, as1 = 1, bs0 = N, bs1 = 1, cs0 = N, cs1 = 1;
  for (int b = 0; b < nbatch; ++b) {
    const double* __restrict__ A = A_batch + b * 64;
    const double* __restrict__ B = B_batch + b * 64;
    double* __restrict__ C = C_batch + b * 64;
    if (beta == 0.0) {
      for (int i = 0; i < 64; ++i) C[i] = 0.0;
    } else if (beta != 1.0) {
      for (int i = 0; i < 64; ++i) C[i] = C[i] * beta;
    }
    if (alpha != 0.0) {
      for (int i = 0; i < M; i += MB) {
        for (int j = 0; j < N; j += NB) {
          shipped_inner_gemm_4x4(as0, as1, bs0, bs1, cs0, cs1, alpha, A + i * as0, B + j * bs1, K,
                                 C + i * cs0 + j * cs1);
        }
      }
    }
  }
}

double shipped_dot_f64(int n, const double* __restrict__ x, const double* __restrict__ y) {
  double sum = 0.0;
  for (int i = 0; i < n; ++i) sum += x[i] * y[i];
  return sum;
}

void shipped_axpby_f64(int n, double alpha, const double* __restrict__ x, double beta,
                       double* __restrict__ y) {
  if (beta == 0.0) {
    for (int i = 0; i < n; ++i) y[i] = alpha * x[i];
  } else {
    for (int i = 0; i < n; ++i) y[i] = alpha * x[i] + beta * y[i];
  }
}

template <typename PrepFn, typename RunFn>
double bench_median_ns(PrepFn&& prep, RunFn&& run, int warmup, int rounds) {
  for (int i = 0; i < warmup; ++i) {
    prep();
    run();
  }
  std::vector<double> samples;
  samples.reserve(static_cast<size_t>(rounds));
  for (int r = 0; r < rounds; ++r) {
    prep();
    const auto t0 = std::chrono::steady_clock::now();
    run();
    const auto t1 = std::chrono::steady_clock::now();
    samples.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
  }
  std::sort(samples.begin(), samples.end());
  const size_t n = samples.size();
  return (n % 2 == 1) ? samples[n / 2] : 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
}

}  // namespace

int main(int argc, char** argv) {
  std::string oracle_dir = "oracle";
  int rounds = 25;
  int warmup = 5;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--oracle-dir") == 0 && i + 1 < argc) {
      oracle_dir = argv[++i];
    } else if (std::strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) {
      rounds = std::atoi(argv[++i]);
    }
  }

  // Load frozen oracle fixtures
  auto spmv_params = load_bin<double>(oracle_dir + "/in_spmv_params.bin");
  auto spmv_row_i32 = load_bin<int32_t>(oracle_dir + "/in_spmv_row_ptr.bin");
  auto spmv_col_i32 = load_bin<int32_t>(oracle_dir + "/in_spmv_col_idx.bin");
  auto spmv_vals = load_bin<double>(oracle_dir + "/in_spmv_values.bin");
  auto spmv_x = load_bin<double>(oracle_dir + "/in_spmv_x.bin");
  auto spmv_y0 = load_bin<double>(oracle_dir + "/in_spmv_y0.bin");
  auto ref_spmv_y = load_bin<double>(oracle_dir + "/ref_spmv_y.bin");

  auto gemm_params = load_bin<double>(oracle_dir + "/in_gemm_params.bin");
  auto gemm_a = load_bin<double>(oracle_dir + "/in_gemm_a.bin");
  auto gemm_b = load_bin<double>(oracle_dir + "/in_gemm_b.bin");
  auto gemm_c0 = load_bin<double>(oracle_dir + "/in_gemm_c0.bin");
  auto ref_gemm_c = load_bin<double>(oracle_dir + "/ref_gemm_c.bin");

  auto blas_params = load_bin<double>(oracle_dir + "/in_blas_params.bin");
  auto blas_x = load_bin<double>(oracle_dir + "/in_blas_x.bin");
  auto blas_y0 = load_bin<double>(oracle_dir + "/in_blas_y0.bin");
  auto ref_dot_v = load_bin<double>(oracle_dir + "/ref_dot.bin");
  auto ref_axpby_y = load_bin<double>(oracle_dir + "/ref_axpby_y.bin");

  std::vector<uint32_t> spmv_row_u32(spmv_row_i32.size());
  for (size_t i = 0; i < spmv_row_i32.size(); ++i) {
    if (spmv_row_i32[i] < 0) return 1;
    spmv_row_u32[i] = static_cast<uint32_t>(spmv_row_i32[i]);
  }
  std::vector<uint32_t> spmv_col_u32(spmv_col_i32.size());
  for (size_t i = 0; i < spmv_col_i32.size(); ++i) {
    if (spmv_col_i32[i] < 0) return 1;
    spmv_col_u32[i] = static_cast<uint32_t>(spmv_col_i32[i]);
  }

  const size_t nrows = spmv_y0.size();
  const size_t nnz = spmv_vals.size();
  const size_t gemm_elems = gemm_c0.size();
  const size_t nbatch = gemm_elems / 64;
  const size_t blas_n = blas_x.size();

  int fails = 0;
  auto check_stats = [&](const char* name, ParityStats s, bool exact_zero, double tol) {
    const bool ok = exact_zero ? (s.bit_diffs == 0 && s.max_ulp == 0) : (s.max_abs <= tol);
    std::printf("PARITY %-28s : %-4s (max_abs=%.3e, max_ulp=%llu, bit_diffs=%zu)\n",
                name, ok ? "PASS" : "FAIL", s.max_abs, static_cast<unsigned long long>(s.max_ulp),
                s.bit_diffs);
    if (!ok) ++fails;
  };

  // --- 1. SpMV parity ---
  std::vector<double> spmv_y_ship = spmv_y0;
  shipped_spmv_f64(static_cast<int32_t>(nrows), spmv_row_i32.data(), spmv_col_i32.data(),
                   spmv_vals.data(), spmv_params[0], spmv_x.data(), spmv_params[1], spmv_y_ship.data());
  check_stats("spmv_csr_f64 shipped", compare_f64_vec(spmv_y_ship, ref_spmv_y), true, 0.0);

  std::vector<double> spmv_y_base = spmv_y0;
  kk_rattle_spmv_csr_f64_base(spmv_row_u32.data(), spmv_row_u32.size(),
                              spmv_col_u32.data(), spmv_col_u32.size(),
                              spmv_vals.data(), spmv_vals.size(),
                              spmv_params[0], spmv_x.data(), spmv_x.size(),
                              spmv_params[1], spmv_y_base.data(), spmv_y_base.size());
  check_stats("spmv_csr_f64 rattle-base", compare_f64_vec(spmv_y_base, ref_spmv_y), true, 0.0);

  std::vector<double> spmv_y_opt = spmv_y0;
  kk_rattle_spmv_csr_f64_opt(spmv_row_u32.data(), spmv_row_u32.size(),
                             spmv_col_u32.data(), spmv_col_u32.size(),
                             spmv_vals.data(), spmv_vals.size(),
                             spmv_params[0], spmv_x.data(), spmv_x.size(),
                             spmv_params[1], spmv_y_opt.data(), spmv_y_opt.size());
  check_stats("spmv_csr_f64 rattle-opt", compare_f64_vec(spmv_y_opt, ref_spmv_y), false, 1e-13);

  // --- 2. Batched GEMM 8x8 parity ---
  std::vector<double> gemm_c_ship = gemm_c0;
  shipped_batched_gemm_8x8_f64(static_cast<int>(nbatch), gemm_params[0], gemm_a.data(), gemm_b.data(),
                               gemm_params[1], gemm_c_ship.data());
  check_stats("batched_gemm_8x8 shipped", compare_f64_vec(gemm_c_ship, ref_gemm_c), true, 0.0);

  std::vector<double> gemm_c_base = gemm_c0;
  kk_rattle_batched_gemm_8x8_f64_base(gemm_params[0], gemm_a.data(), gemm_elems,
                                      gemm_b.data(), gemm_elems,
                                      gemm_params[1], gemm_c_base.data(), gemm_elems);
  check_stats("batched_gemm_8x8 rattle-base", compare_f64_vec(gemm_c_base, ref_gemm_c), true, 0.0);

  std::vector<double> gemm_c_opt = gemm_c0;
  kk_rattle_batched_gemm_8x8_f64_opt(gemm_params[0], gemm_a.data(), gemm_elems,
                                     gemm_b.data(), gemm_elems,
                                     gemm_params[1], gemm_c_opt.data(), gemm_elems);
  check_stats("batched_gemm_8x8 rattle-opt", compare_f64_vec(gemm_c_opt, ref_gemm_c), false, 1e-13);

  // --- 3. BLAS1 dot parity ---
  const double dot_ship = shipped_dot_f64(static_cast<int>(blas_n), blas_x.data(), blas_y0.data());
  const double dot_base = kk_rattle_blas_dot_f64_base(blas_x.data(), blas_n, blas_y0.data(), blas_n);
  const double dot_opt = kk_rattle_blas_dot_f64_opt(blas_x.data(), blas_n, blas_y0.data(), blas_n);
  check_stats("blas_dot_f64 shipped", compare_f64_vec({dot_ship}, ref_dot_v), true, 0.0);
  check_stats("blas_dot_f64 rattle-base", compare_f64_vec({dot_base}, ref_dot_v), true, 0.0);
  // For N=65536 random values in [-1, 1], |dot| ~ 80.85 and sum |x_i y_i| ~ 16384 (cond ~ 200).
  // Compare relative error vs frozen sequential ref AND vs 80-bit extended-precision reference.
  long double dot_ld = 0.0L;
  for (size_t i = 0; i < blas_n; ++i) {
    dot_ld += static_cast<long double>(blas_x[i]) * static_cast<long double>(blas_y0[i]);
  }
  const double dot_abs = std::abs(dot_opt - ref_dot_v[0]);
  const double dot_rel = dot_abs / std::max(1.0, std::abs(ref_dot_v[0]));
  const double dot_opt_err_ld = std::abs(dot_opt - static_cast<double>(dot_ld));
  const double dot_ref_err_ld = std::abs(ref_dot_v[0] - static_cast<double>(dot_ld));
  const bool dot_opt_ok = (dot_rel <= 1e-13) && (dot_abs <= 1e-12);
  std::printf("PARITY %-28s : %-4s (max_abs=%.3e, rel=%.3e, max_ulp=%llu, err_vs_ld=%.3e vs seq_err=%.3e)\n",
              "blas_dot_f64 rattle-opt", dot_opt_ok ? "PASS" : "FAIL", dot_abs, dot_rel,
              static_cast<unsigned long long>(ulp_diff_f64(dot_opt, ref_dot_v[0])),
              dot_opt_err_ld, dot_ref_err_ld);
  if (!dot_opt_ok) ++fails;

  // --- 4. BLAS1 axpby parity ---
  std::vector<double> axpby_y_ship = blas_y0;
  shipped_axpby_f64(static_cast<int>(blas_n), blas_params[0], blas_x.data(), blas_params[1],
                    axpby_y_ship.data());
  check_stats("blas_axpby_f64 shipped", compare_f64_vec(axpby_y_ship, ref_axpby_y), true, 0.0);

  std::vector<double> axpby_y_base = blas_y0;
  kk_rattle_blas_axpby_f64_base(blas_params[0], blas_x.data(), blas_n,
                                blas_params[1], axpby_y_base.data(), blas_n);
  check_stats("blas_axpby_f64 rattle-base", compare_f64_vec(axpby_y_base, ref_axpby_y), true, 0.0);

  std::vector<double> axpby_y_opt = blas_y0;
  kk_rattle_blas_axpby_f64_opt(blas_params[0], blas_x.data(), blas_n,
                               blas_params[1], axpby_y_opt.data(), blas_n);
  check_stats("blas_axpby_f64 rattle-opt", compare_f64_vec(axpby_y_opt, ref_axpby_y), false, 1e-13);

  // --- Edge-case check: NaN-safe beta == 0.0 overwrite ---
  std::vector<double> nan_y(37, std::numeric_limits<double>::quiet_NaN());
  kk_rattle_blas_axpby_f64_opt(2.0, blas_x.data(), 37, 0.0, nan_y.data(), 37);
  bool nan_ok = true;
  for (size_t i = 0; i < 37; ++i) {
    if (std::isnan(nan_y[i]) || nan_y[i] != 2.0 * blas_x[i]) nan_ok = false;
  }
  std::printf("PARITY %-28s : %s\n", "axpby_opt beta=0 NaN-safe", nan_ok ? "PASS" : "FAIL");
  if (!nan_ok) ++fails;

  if (fails != 0) {
    std::fprintf(stderr, "FAILED %d parity checks!\n", fails);
    return 1;
  }

  // --- Pinned CPU-0 Multi-Arm Benchmarks ---
  std::printf("\n=== Pinned CPU-0 Multi-Arm Benchmarks (warmup=%d, rounds=%d) ===\n", warmup, rounds);
  std::vector<double> spmv_y(nrows);
  const double t_spmv_ship = bench_median_ns(
      [&]() { std::memcpy(spmv_y.data(), spmv_y0.data(), nrows * sizeof(double)); do_not_optimize(spmv_y.data()); },
      [&]() {
        shipped_spmv_f64(static_cast<int32_t>(nrows), spmv_row_i32.data(), spmv_col_i32.data(),
                         spmv_vals.data(), spmv_params[0], spmv_x.data(), spmv_params[1], spmv_y.data());
        do_not_optimize(spmv_y.data());
      },
      warmup, rounds);
  const double t_spmv_base = bench_median_ns(
      [&]() { std::memcpy(spmv_y.data(), spmv_y0.data(), nrows * sizeof(double)); do_not_optimize(spmv_y.data()); },
      [&]() {
        kk_rattle_spmv_csr_f64_base(spmv_row_u32.data(), spmv_row_u32.size(),
                                    spmv_col_u32.data(), spmv_col_u32.size(),
                                    spmv_vals.data(), spmv_vals.size(),
                                    spmv_params[0], spmv_x.data(), spmv_x.size(),
                                    spmv_params[1], spmv_y.data(), spmv_y.size());
        do_not_optimize(spmv_y.data());
      },
      warmup, rounds);
  const double t_spmv_opt = bench_median_ns(
      [&]() { std::memcpy(spmv_y.data(), spmv_y0.data(), nrows * sizeof(double)); do_not_optimize(spmv_y.data()); },
      [&]() {
        kk_rattle_spmv_csr_f64_opt(spmv_row_u32.data(), spmv_row_u32.size(),
                                   spmv_col_u32.data(), spmv_col_u32.size(),
                                   spmv_vals.data(), spmv_vals.size(),
                                   spmv_params[0], spmv_x.data(), spmv_x.size(),
                                   spmv_params[1], spmv_y.data(), spmv_y.size());
        do_not_optimize(spmv_y.data());
      },
      warmup, rounds);

  std::vector<double> gemm_c(gemm_elems);
  const double t_gemm_ship = bench_median_ns(
      [&]() { std::memcpy(gemm_c.data(), gemm_c0.data(), gemm_elems * sizeof(double)); do_not_optimize(gemm_c.data()); },
      [&]() {
        shipped_batched_gemm_8x8_f64(static_cast<int>(nbatch), gemm_params[0], gemm_a.data(), gemm_b.data(),
                                     gemm_params[1], gemm_c.data());
        do_not_optimize(gemm_c.data());
      },
      warmup, rounds);
  const double t_gemm_base = bench_median_ns(
      [&]() { std::memcpy(gemm_c.data(), gemm_c0.data(), gemm_elems * sizeof(double)); do_not_optimize(gemm_c.data()); },
      [&]() {
        kk_rattle_batched_gemm_8x8_f64_base(gemm_params[0], gemm_a.data(), gemm_elems,
                                            gemm_b.data(), gemm_elems,
                                            gemm_params[1], gemm_c.data(), gemm_elems);
        do_not_optimize(gemm_c.data());
      },
      warmup, rounds);
  const double t_gemm_opt = bench_median_ns(
      [&]() { std::memcpy(gemm_c.data(), gemm_c0.data(), gemm_elems * sizeof(double)); do_not_optimize(gemm_c.data()); },
      [&]() {
        kk_rattle_batched_gemm_8x8_f64_opt(gemm_params[0], gemm_a.data(), gemm_elems,
                                           gemm_b.data(), gemm_elems,
                                           gemm_params[1], gemm_c.data(), gemm_elems);
        do_not_optimize(gemm_c.data());
      },
      warmup, rounds);

  volatile double sink = 0.0;
  const double t_dot_ship = bench_median_ns(
      [&]() { do_not_optimize(blas_x.data()); do_not_optimize(blas_y0.data()); },
      [&]() { double v = shipped_dot_f64(static_cast<int>(blas_n), blas_x.data(), blas_y0.data()); sink = v; do_not_optimize(v); },
      warmup, rounds);
  const double t_dot_base = bench_median_ns(
      [&]() { do_not_optimize(blas_x.data()); do_not_optimize(blas_y0.data()); },
      [&]() { double v = kk_rattle_blas_dot_f64_base(blas_x.data(), blas_n, blas_y0.data(), blas_n); sink = v; do_not_optimize(v); },
      warmup, rounds);
  const double t_dot_opt = bench_median_ns(
      [&]() { do_not_optimize(blas_x.data()); do_not_optimize(blas_y0.data()); },
      [&]() { double v = kk_rattle_blas_dot_f64_opt(blas_x.data(), blas_n, blas_y0.data(), blas_n); sink = v; do_not_optimize(v); },
      warmup, rounds);
  (void)sink;

  std::vector<double> axpby_y(blas_n);
  const double t_axpby_ship = bench_median_ns(
      [&]() { std::memcpy(axpby_y.data(), blas_y0.data(), blas_n * sizeof(double)); do_not_optimize(axpby_y.data()); },
      [&]() {
        shipped_axpby_f64(static_cast<int>(blas_n), blas_params[0], blas_x.data(), blas_params[1], axpby_y.data());
        do_not_optimize(axpby_y.data());
      },
      warmup, rounds);
  const double t_axpby_base = bench_median_ns(
      [&]() { std::memcpy(axpby_y.data(), blas_y0.data(), blas_n * sizeof(double)); do_not_optimize(axpby_y.data()); },
      [&]() {
        kk_rattle_blas_axpby_f64_base(blas_params[0], blas_x.data(), blas_n, blas_params[1], axpby_y.data(), blas_n);
        do_not_optimize(axpby_y.data());
      },
      warmup, rounds);
  const double t_axpby_opt = bench_median_ns(
      [&]() { std::memcpy(axpby_y.data(), blas_y0.data(), blas_n * sizeof(double)); do_not_optimize(axpby_y.data()); },
      [&]() {
        kk_rattle_blas_axpby_f64_opt(blas_params[0], blas_x.data(), blas_n, blas_params[1], axpby_y.data(), blas_n);
        do_not_optimize(axpby_y.data());
      },
      warmup, rounds);

  const double gemm_flops = static_cast<double>(nbatch) * 2.0 * 8.0 * 8.0 * 8.0;
  std::printf("%-20s | %12s | %12s | %12s | %9s | %9s\n",
              "Kernel", "Shipped", "Rattle-Base", "Rattle-Opt", "Opt/Ship", "Opt/Base");
  std::printf("---------------------+--------------+--------------+--------------+-----------+----------\n");
  std::printf("%-20s | %7.3f ns/nz| %7.3f ns/nz| %7.3f ns/nz| %8.2fx | %8.2fx\n",
              "spmv_csr_f64",
              t_spmv_ship / static_cast<double>(nnz),
              t_spmv_base / static_cast<double>(nnz),
              t_spmv_opt / static_cast<double>(nnz),
              t_spmv_ship / t_spmv_opt, t_spmv_base / t_spmv_opt);
  std::printf("%-20s | %7.2f ns/m | %7.2f ns/m | %7.2f ns/m | %8.2fx | %8.2fx\n",
              "batched_gemm_8x8",
              t_gemm_ship / static_cast<double>(nbatch),
              t_gemm_base / static_cast<double>(nbatch),
              t_gemm_opt / static_cast<double>(nbatch),
              t_gemm_ship / t_gemm_opt, t_gemm_base / t_gemm_opt);
  std::printf("  (GEMM GFLOP/s)     | %7.2f GF/s | %7.2f GF/s | %7.2f GF/s |\n",
              gemm_flops / t_gemm_ship, gemm_flops / t_gemm_base, gemm_flops / t_gemm_opt);
  std::printf("%-20s | %7.3f ns/el| %7.3f ns/el| %7.3f ns/el| %8.2fx | %8.2fx\n",
              "blas_dot_f64",
              t_dot_ship / static_cast<double>(blas_n),
              t_dot_base / static_cast<double>(blas_n),
              t_dot_opt / static_cast<double>(blas_n),
              t_dot_ship / t_dot_opt, t_dot_base / t_dot_opt);
  std::printf("%-20s | %7.3f ns/el| %7.3f ns/el| %7.3f ns/el| %8.2fx | %8.2fx\n",
              "blas_axpby_f64",
              t_axpby_ship / static_cast<double>(blas_n),
              t_axpby_base / static_cast<double>(blas_n),
              t_axpby_opt / static_cast<double>(blas_n),
              t_axpby_ship / t_axpby_opt, t_axpby_base / t_axpby_opt);
  std::printf("\nTotal median times (ns):\n");
  std::printf("  spmv_csr_f64     : ship=%.1f  base=%.1f  opt=%.1f\n", t_spmv_ship, t_spmv_base, t_spmv_opt);
  std::printf("  batched_gemm_8x8 : ship=%.1f  base=%.1f  opt=%.1f\n", t_gemm_ship, t_gemm_base, t_gemm_opt);
  std::printf("  blas_dot_f64     : ship=%.1f  base=%.1f  opt=%.1f\n", t_dot_ship, t_dot_base, t_dot_opt);
  std::printf("  blas_axpby_f64   : ship=%.1f  base=%.1f  opt=%.1f\n", t_axpby_ship, t_axpby_base, t_axpby_opt);
  std::printf("ALL DIRECT KOKKOS-KERNELS RATTLE FFI PARITY CHECKS PASSED.\n");
  return 0;
}
