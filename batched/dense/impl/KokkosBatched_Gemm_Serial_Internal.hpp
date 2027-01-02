// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBATCHED_GEMM_SERIAL_INTERNAL_HPP
#define KOKKOSBATCHED_GEMM_SERIAL_INTERNAL_HPP

/// \author Kyungjoo Kim (kyukim@sandia.gov)

#include "KokkosBatched_Util.hpp"

#include "KokkosBlas1_set_impl.hpp"
#include "KokkosBlas1_serial_scal_impl.hpp"

#include "KokkosBatched_InnerGemmFixC_Serial_Impl.hpp"

namespace KokkosBatched {
namespace Impl {

///
/// Serial Internal Impl
/// ====================

template <typename ArgAlgo>
struct SerialGemmInternal {
  template <typename OpA, typename OpB, typename ScalarType, typename ValueType>
  KOKKOS_INLINE_FUNCTION static int invoke(OpA opA, OpB opB, const int m, const int n, const int k,
                                           const ScalarType alpha, const ValueType *KOKKOS_RESTRICT A, const int as0,
                                           const int as1, const ValueType *KOKKOS_RESTRICT B, const int bs0,
                                           const int bs1, const ScalarType beta,
                                           /**/ ValueType *KOKKOS_RESTRICT C, const int cs0, const int cs1);
};

template <>
template <typename OpA, typename OpB, typename ScalarType, typename ValueType>
KOKKOS_INLINE_FUNCTION int SerialGemmInternal<Algo::Gemm::Unblocked>::invoke(
    OpA opA, OpB opB, const int m, const int n, const int k, const ScalarType alpha, const ValueType *KOKKOS_RESTRICT A,
    const int as0, const int as1, const ValueType *KOKKOS_RESTRICT B, const int bs0, const int bs1,
    const ScalarType beta,
    /**/ ValueType *KOKKOS_RESTRICT C, const int cs0, const int cs1) {
  // C = beta C + alpha A B
  // C (m x n), A(m x k), B(k x n)

  const ScalarType one(1.0), zero(0.0);

  if (beta == zero)
    KokkosBlas::Impl::SerialSetInternal::invoke(m, n, zero, C, cs0, cs1);
  else if (beta != one)
    KokkosBlas::Impl::SerialScaleInternal::invoke(m, n, beta, C, cs0, cs1);

  if (alpha != zero) {
    if (m <= 0 || n <= 0 || k <= 0) return 0;

    if (cs1 == 1 && bs1 == 1) {
      // Row-major contiguous inner dimension (e.g., host default LayoutRight).
      // Keeps C tiles in registers across p = 0..k-1 while preserving exact p accumulation order.
      if constexpr (!is_vector<ValueType>::value) {
#if defined(__AVX512F__)
        constexpr int kRowTile = (sizeof(ValueType) <= 8) ? 4 : 2;
        constexpr int kColTile = (sizeof(ValueType) <= 8) ? 8 : 4;
#elif defined(__AVX2__)
        constexpr int kRowTile = 2;
        constexpr int kColTile = (sizeof(ValueType) <= 8) ? 8 : 4;
#else
        constexpr int kRowTile = 2;
        constexpr int kColTile = 4;
#endif
        int i = 0;
        if (n >= kColTile) {
          for (; i + kRowTile <= m; i += kRowTile) {
            ValueType *KOKKOS_RESTRICT ci[kRowTile];
            const ValueType *KOKKOS_RESTRICT ai[kRowTile];
            for (int r = 0; r < kRowTile; ++r) {
              ci[r] = C + (i + r) * cs0;
              ai[r] = A + (i + r) * as0;
            }
            int j = 0;
            for (; j + kColTile <= n; j += kColTile) {
              ValueType acc[kRowTile][kColTile];
              for (int r = 0; r < kRowTile; ++r)
                for (int jj = 0; jj < kColTile; ++jj) acc[r][jj] = ci[r][j + jj];
              for (int p = 0; p < k; ++p) {
                ValueType tA[kRowTile];
                for (int r = 0; r < kRowTile; ++r) tA[r] = ValueType(alpha * opA(ai[r][p * as1]));
                const ValueType *KOKKOS_RESTRICT pB = B + p * bs0 + j;
                for (int jj = 0; jj < kColTile; ++jj) {
                  const ValueType bv = opB(pB[jj]);
                  for (int r = 0; r < kRowTile; ++r) acc[r][jj] += tA[r] * bv;
                }
              }
              for (int r = 0; r < kRowTile; ++r)
                for (int jj = 0; jj < kColTile; ++jj) ci[r][j + jj] = acc[r][jj];
            }
            if (j < n) {
              for (int p = 0; p < k; ++p) {
                ValueType tA[kRowTile];
                for (int r = 0; r < kRowTile; ++r) tA[r] = ValueType(alpha * opA(ai[r][p * as1]));
                const ValueType *KOKKOS_RESTRICT pB = B + p * bs0;
                for (int jj = j; jj < n; ++jj) {
                  const ValueType bv = opB(pB[jj]);
                  for (int r = 0; r < kRowTile; ++r) ci[r][jj] += tA[r] * bv;
                }
              }
            }
          }
        }
        for (; i < m; ++i) {
          ValueType *KOKKOS_RESTRICT ci       = C + i * cs0;
          const ValueType *KOKKOS_RESTRICT ai = A + i * as0;
          for (int p = 0; p < k; ++p) {
            const ValueType tA(alpha * opA(ai[p * as1]));
            const ValueType *KOKKOS_RESTRICT pB = B + p * bs0;
            for (int j = 0; j < n; ++j) ci[j] += tA * opB(pB[j]);
          }
        }
      } else {
        for (int i = 0; i < m; ++i) {
          ValueType *KOKKOS_RESTRICT ci       = C + i * cs0;
          const ValueType *KOKKOS_RESTRICT ai = A + i * as0;
          for (int p = 0; p < k; ++p) {
            const ValueType tA(alpha * opA(ai[p * as1]));
            const ValueType *KOKKOS_RESTRICT pB = B + p * bs0;
            for (int j = 0; j < n; ++j) ci[j] += tA * opB(pB[j]);
          }
        }
      }
    } else if (cs0 == 1 && as0 == 1) {
      // Column-major contiguous inner dimension (e.g., LayoutLeft).
      if constexpr (!is_vector<ValueType>::value) {
#if defined(__AVX512F__)
        constexpr int kColTile = (sizeof(ValueType) <= 8) ? 4 : 2;
        constexpr int kRowTile = (sizeof(ValueType) <= 8) ? 8 : 4;
#elif defined(__AVX2__)
        constexpr int kColTile = 2;
        constexpr int kRowTile = (sizeof(ValueType) <= 8) ? 8 : 4;
#else
        constexpr int kColTile = 2;
        constexpr int kRowTile = 4;
#endif
        int j = 0;
        if (m >= kRowTile) {
          for (; j + kColTile <= n; j += kColTile) {
            ValueType *KOKKOS_RESTRICT cj[kColTile];
            const ValueType *KOKKOS_RESTRICT bj[kColTile];
            for (int c = 0; c < kColTile; ++c) {
              cj[c] = C + (j + c) * cs1;
              bj[c] = B + (j + c) * bs1;
            }
            int i = 0;
            for (; i + kRowTile <= m; i += kRowTile) {
              ValueType acc[kColTile][kRowTile];
              for (int c = 0; c < kColTile; ++c)
                for (int ii = 0; ii < kRowTile; ++ii) acc[c][ii] = cj[c][i + ii];
              for (int p = 0; p < k; ++p) {
                ValueType bv[kColTile];
                for (int c = 0; c < kColTile; ++c) bv[c] = opB(bj[c][p * bs0]);
                const ValueType *KOKKOS_RESTRICT pA = A + p * as1 + i;
                for (int ii = 0; ii < kRowTile; ++ii) {
                  const ValueType tA(alpha * opA(pA[ii]));
                  for (int c = 0; c < kColTile; ++c) acc[c][ii] += tA * bv[c];
                }
              }
              for (int c = 0; c < kColTile; ++c)
                for (int ii = 0; ii < kRowTile; ++ii) cj[c][i + ii] = acc[c][ii];
            }
            if (i < m) {
              for (int p = 0; p < k; ++p) {
                ValueType bv[kColTile];
                for (int c = 0; c < kColTile; ++c) bv[c] = opB(bj[c][p * bs0]);
                const ValueType *KOKKOS_RESTRICT pA = A + p * as1;
                for (int ii = i; ii < m; ++ii) {
                  const ValueType tA(alpha * opA(pA[ii]));
                  for (int c = 0; c < kColTile; ++c) cj[c][ii] += tA * bv[c];
                }
              }
            }
          }
        }
        for (; j < n; ++j) {
          ValueType *KOKKOS_RESTRICT cj       = C + j * cs1;
          const ValueType *KOKKOS_RESTRICT bj = B + j * bs1;
          for (int p = 0; p < k; ++p) {
            const ValueType *KOKKOS_RESTRICT pA = A + p * as1;
            const ValueType bv                  = opB(bj[p * bs0]);
            for (int i = 0; i < m; ++i) cj[i] += ValueType(alpha * opA(pA[i])) * bv;
          }
        }
      } else {
        for (int j = 0; j < n; ++j) {
          ValueType *KOKKOS_RESTRICT cj       = C + j * cs1;
          const ValueType *KOKKOS_RESTRICT bj = B + j * bs1;
          for (int p = 0; p < k; ++p) {
            const ValueType *KOKKOS_RESTRICT pA = A + p * as1;
            const ValueType bv                  = opB(bj[p * bs0]);
            for (int i = 0; i < m; ++i) cj[i] += ValueType(alpha * opA(pA[i])) * bv;
          }
        }
      }
    } else if (cs0 < cs1) {
      // Strided column-major-like fallback
      for (int j = 0; j < n; ++j) {
        ValueType *KOKKOS_RESTRICT cj       = C + j * cs1;
        const ValueType *KOKKOS_RESTRICT bj = B + j * bs1;
        for (int p = 0; p < k; ++p) {
          const ValueType *KOKKOS_RESTRICT pA = A + p * as1;
          const ValueType bv                  = opB(bj[p * bs0]);
          for (int i = 0; i < m; ++i) cj[i * cs0] += ValueType(alpha * opA(pA[i * as0])) * bv;
        }
      }
    } else {
      // Strided row-major-like fallback
      for (int i = 0; i < m; ++i) {
        ValueType *KOKKOS_RESTRICT ci       = C + i * cs0;
        const ValueType *KOKKOS_RESTRICT ai = A + i * as0;
        for (int p = 0; p < k; ++p) {
          const ValueType tA(alpha * opA(ai[p * as1]));
          const ValueType *KOKKOS_RESTRICT pB = B + p * bs0;
          for (int j = 0; j < n; ++j) ci[j * cs1] += tA * opB(pB[j * bs1]);
        }
      }
    }
  }
  return 0;
}

template <>
template <typename OpA, typename OpB, typename ScalarType, typename ValueType>
KOKKOS_INLINE_FUNCTION int SerialGemmInternal<Algo::Gemm::Blocked>::invoke(
    OpA opA, OpB opB, const int m, const int n, const int k, const ScalarType alpha, const ValueType *KOKKOS_RESTRICT A,
    const int as0, const int as1, const ValueType *KOKKOS_RESTRICT B, const int bs0, const int bs1,
    const ScalarType beta,
    /**/ ValueType *KOKKOS_RESTRICT C, const int cs0, const int cs1) {
  // C = beta C + alpha A B
  // C (m x n), A(m x k), B(k x n)

  const ScalarType one(1.0), zero(0.0);

  if (beta == zero)
    KokkosBlas::Impl::SerialSetInternal::invoke(m, n, zero, C, cs0, cs1);
  else if (beta != one)
    KokkosBlas::Impl::SerialScaleInternal::invoke(m, n, beta, C, cs0, cs1);

  if (alpha != zero) {
    if (m <= 0 || n <= 0 || k <= 0) return 0;
    const ValueType alpha_value(alpha);

    auto host_or_device = [&](auto tag) {
      constexpr int mb = Algo::Gemm::Blocked::Impl::mb<decltype(tag)>();
      constexpr int nb = Algo::Gemm::Blocked::Impl::mb<decltype(tag)>();
      InnerGemmFixC<mb, nb> inner(as0, as1, bs0, bs1, cs0, cs1);
      auto gemm = [&](const int ib, const int jb, const int pb, const ValueType *KOKKOS_RESTRICT AA,
                      const ValueType *KOKKOS_RESTRICT BB,
                      /**/ ValueType *KOKKOS_RESTRICT CC) {
        for (int i = 0; i < ib; i += mb)
          for (int j = 0; j < jb; j += nb)
            inner.serial_invoke(opA, opB, alpha_value, AA + i * as0, BB + j * bs1, (i + mb) > ib ? (ib - i) : mb,
                                (j + nb) > jb ? (jb - j) : nb, pb, CC + i * cs0 + j * cs1);
      };

      const bool is_small = true;  //(m*n*k <= 64*64*64);
      if (is_small) {
        gemm(m, n, k, A, B, C);
      } else {
        // // cache blocking
        // const int
        //   nc = nb*10, kc = mb*4, mc = mb*4;

        // for (int jj=0;jj<n;jj+=nc) {
        //   const int tj = n-jj, jb = (tj < nc ? tj : nc);
        //   for (int pp=0;pp<k;pp+=kc) {
        //     const int tp = k-pp, pb = (tp < kc ? tp : kc);
        //     //const int pb = k, pp = 0;
        //     for (int ii=0;ii<m;ii+=mc) {
        //       const int ti = m-ii, ib = (ti < mc ? ti : mc);

        //       const ValueType *KOKKOS_RESTRICT AA = A+ii*as0+pp*as1;
        //       const ValueType *KOKKOS_RESTRICT BB = B+pp*bs0+jj*bs1;
        //       /**/  ValueType *KOKKOS_RESTRICT CC = C+ii*cs0+jj*cs1;

        //       gemm(ib, jb, pb, AA, BB, CC);
        //     } // for ii
        //   } // for pp
        // } // for jj
      }
    };

    KOKKOS_IF_ON_HOST((host_or_device(Algo::Gemm::Blocked::Impl::Host{});))
    KOKKOS_IF_ON_DEVICE((host_or_device(Algo::Gemm::Blocked::Impl::Device{});))
  }

  return 0;
}

}  // namespace Impl

template <typename ArgAlgo>
struct [[deprecated("Use KokkosBatched::SerialGemm instead")]] SerialGemmInternal {
  template <typename ScalarType, typename ValueType>
  KOKKOS_INLINE_FUNCTION static int invoke(const int m, const int n, const int k, const ScalarType alpha,
                                           const ValueType *KOKKOS_RESTRICT A, const int as0, const int as1,
                                           const ValueType *KOKKOS_RESTRICT B, const int bs0, const int bs1,
                                           const ScalarType beta,
                                           /**/ ValueType *KOKKOS_RESTRICT C, const int cs0, const int cs1) {
    return Impl::SerialGemmInternal<ArgAlgo>::invoke(KokkosBlas::Impl::OpID(), KokkosBlas::Impl::OpID(), m, n, k, alpha,
                                                     A, as0, as1, B, bs0, bs1, beta, C, cs0, cs1);
  }
};

}  // namespace KokkosBatched

#endif
