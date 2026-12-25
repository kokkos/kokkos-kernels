// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
//
// C ABI header for libkokkos_kernels_rattle.so
// (0-axiom proved x86-64 Linux Rattle kernels for kokkos-kernels)

#ifndef KOKKOS_KERNELS_RATTLE_H
#define KOKKOS_KERNELS_RATTLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// 1. CSR SpMV (f64): y[r] = y[r] * beta + alpha * sum_{p in row_map[r]..row_map[r+1]} values[p] * x[entries[p]]
// Preconditions:
//   row_map_len == y_len + 1
//   entries_len == values_len
//   forall r < y_len: row_map[r] <= row_map[r + 1] <= values_len
//   forall p < entries_len: entries[p] < x_len
//   y does not alias inputs.
// ============================================================================
void kk_rattle_spmv_csr_f64_base(const uint32_t* row_map_ptr, size_t row_map_len,
                                 const uint32_t* entries_ptr, size_t entries_len,
                                 const double* values_ptr, size_t values_len,
                                 double alpha,
                                 const double* x_ptr, size_t x_len,
                                 double beta,
                                 double* y_ptr, size_t y_len);

void kk_rattle_spmv_csr_f64_opt(const uint32_t* row_map_ptr, size_t row_map_len,
                                const uint32_t* entries_ptr, size_t entries_len,
                                const double* values_ptr, size_t values_len,
                                double alpha,
                                const double* x_ptr, size_t x_len,
                                double beta,
                                double* y_ptr, size_t y_len);

// ============================================================================
// 2. Batched 8x8 f64 GEMM: C = alpha * A * B + beta * C (row-major contiguous batches)
// Preconditions:
//   a_len == b_len == c_len, c_len % 64 == 0, c does not alias a or b.
// ============================================================================
void kk_rattle_batched_gemm_8x8_f64_base(double alpha,
                                         const double* a_ptr, size_t a_len,
                                         const double* b_ptr, size_t b_len,
                                         double beta,
                                         double* c_ptr, size_t c_len);

void kk_rattle_batched_gemm_8x8_f64_opt(double alpha,
                                        const double* a_ptr, size_t a_len,
                                        const double* b_ptr, size_t b_len,
                                        double beta,
                                        double* c_ptr, size_t c_len);

// ============================================================================
// 3. BLAS1 f64 dot product: sum_{i=0..n-1} x[i] * y[i]
// Preconditions: x_len == y_len.
// ============================================================================
double kk_rattle_blas_dot_f64_base(const double* x_ptr, size_t x_len,
                                   const double* y_ptr, size_t y_len);

double kk_rattle_blas_dot_f64_opt(const double* x_ptr, size_t x_len,
                                  const double* y_ptr, size_t y_len);

// ============================================================================
// 4. BLAS1 f64 axpby: y[i] = alpha * x[i] + beta * y[i] (NaN-safe when beta == 0)
// Preconditions: x_len == y_len, y does not alias x.
// ============================================================================
void kk_rattle_blas_axpby_f64_base(double alpha,
                                   const double* x_ptr, size_t x_len,
                                   double beta,
                                   double* y_ptr, size_t y_len);

void kk_rattle_blas_axpby_f64_opt(double alpha,
                                  const double* x_ptr, size_t x_len,
                                  double beta,
                                  double* y_ptr, size_t y_len);

#ifdef __cplusplus
}
#endif

#endif  // KOKKOS_KERNELS_RATTLE_H
