// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBATCHED_GETRF_SERIAL_INTERNAL_HPP_
#define KOKKOSBATCHED_GETRF_SERIAL_INTERNAL_HPP_

#include <KokkosBatched_Util.hpp>
#include <KokkosBlas1_scal.hpp>
#include <KokkosBatched_Trsm_Decl.hpp>
#include <KokkosBatched_Gemm_Decl.hpp>
#include <KokkosBatched_Iamax.hpp>
#include <KokkosBatched_Laswp.hpp>

namespace KokkosBatched {
namespace Impl {

struct Stack {
 private:
  constexpr static int STACK_SIZE = 48;

  // (state, m_start, n_start, piv_start, m_size, n_size, piv_size)
  int m_stack[7][STACK_SIZE];
  int m_top;

 public:
  KOKKOS_FUNCTION
  Stack() : m_top(-1) {}  // Initialize top to -1, indicating the stack is empty

  KOKKOS_INLINE_FUNCTION
  void push(int values[]) {
#ifndef NDEBUG
    if (m_top >= STACK_SIZE - 1) {
      Kokkos::printf("Stack overflow: Cannot push, the stack is full.\n");
      return;
    }
#endif
    ++m_top;
    for (int i = 0; i < 7; i++) {
      // Increment top and add value
      m_stack[i][m_top] = values[i];
    }
  }

  KOKKOS_INLINE_FUNCTION
  void pop(int values[]) {
#ifndef NDEBUG
    if (m_top < 0) {
      // Check if the stack is empty
      Kokkos::printf("Stack underflow: Cannot pop, the stack is empty.");
      return;
    }
#endif
    for (int i = 0; i < 7; i++) {
      // Return the top value and decrement top
      values[i] = m_stack[i][m_top];
    }
    m_top--;
  }

  KOKKOS_INLINE_FUNCTION
  bool isEmpty() const { return m_top == -1; }
};

// Host only implementation with recursive algorithm
template <typename AlgoType>
struct SerialGetrfInternalHost {
  template <typename ValueType, typename IntType>
  KOKKOS_INLINE_FUNCTION static int invoke_raw(const int m, const int n, ValueType *KOKKOS_RESTRICT A, const int as0,
                                               const int as1, IntType *KOKKOS_RESTRICT ipiv, const int ps0);

  template <typename AViewType, typename PivViewType>
  KOKKOS_INLINE_FUNCTION static int invoke(const AViewType &A, const PivViewType &ipiv);
};

template <>
template <typename ValueType, typename IntType>
KOKKOS_INLINE_FUNCTION int SerialGetrfInternalHost<Algo::Getrf::Unblocked>::invoke_raw(
    const int m, const int n, ValueType *KOKKOS_RESTRICT A, const int as0, const int as1,
    IntType *KOKKOS_RESTRICT ipiv, const int ps0) {
  // Quick return if possible
  if (m <= 0 || n <= 0) return 0;

  const ValueType zero(0.0);
  const ValueType one(1.0);
  const ValueType minus_one(-1.0);
  const int k = (m < n ? m : n);

  // Direct iterative unblocked base case for small panels avoids deep recursion
  // and submatrix dispatch overhead while preserving exact pivot order and
  // p = 0..k-1 update sequence.
  constexpr int kPanelBaseCase = 8;
  if (k <= kPanelBaseCase) {
    int info = 0;
    for (int p = 0; p < k; ++p) {
      const int i_rel = SerialIamaxInternal::invoke(m - p, A + p * as0 + p * as1, as0);
      const int piv   = p + i_rel;
      ipiv[p * ps0]   = static_cast<IntType>(piv);

      if (A[piv * as0 + p * as1] == zero) {
        if (info == 0) info = p + 1;
        continue;
      }

      // Apply row interchange across all n columns of the current panel
      if (piv != p) {
        ValueType *KOKKOS_RESTRICT row_p   = A + p * as0;
        ValueType *KOKKOS_RESTRICT row_piv = A + piv * as0;
        if (as1 == 1) {
          for (int j = 0; j < n; ++j) {
            const ValueType tmp = row_p[j];
            row_p[j]            = row_piv[j];
            row_piv[j]          = tmp;
          }
        } else {
          for (int j = 0; j < n; ++j) {
            const ValueType tmp = row_p[j * as1];
            row_p[j * as1]      = row_piv[j * as1];
            row_piv[j * as1]    = tmp;
          }
        }
      }

      const int iend = m - p - 1;
      const int jend = n - p - 1;
      if (iend > 0) {
        const ValueType alpha         = one / A[p * as0 + p * as1];
        ValueType *KOKKOS_RESTRICT a21 = A + (p + 1) * as0 + p * as1;
        KokkosBlas::Impl::SerialScaleInternal::invoke(iend, alpha, a21, as0);

        if (jend > 0) {
          const ValueType *KOKKOS_RESTRICT a12 = A + p * as0 + (p + 1) * as1;
          ValueType *KOKKOS_RESTRICT A22       = A + (p + 1) * as0 + (p + 1) * as1;
          if (as1 == 1) {
            for (int r = 0; r < iend; ++r) {
              const ValueType lr               = a21[r * as0];
              ValueType *KOKKOS_RESTRICT row_r = A22 + r * as0;
              for (int c = 0; c < jend; ++c) row_r[c] -= lr * a12[c];
            }
          } else if (as0 == 1) {
            for (int c = 0; c < jend; ++c) {
              const ValueType uc               = a12[c * as1];
              ValueType *KOKKOS_RESTRICT col_c = A22 + c * as1;
              for (int r = 0; r < iend; ++r) col_c[r] -= a21[r] * uc;
            }
          } else if (as0 < as1) {
            for (int c = 0; c < jend; ++c) {
              const ValueType uc               = a12[c * as1];
              ValueType *KOKKOS_RESTRICT col_c = A22 + c * as1;
              for (int r = 0; r < iend; ++r) col_c[r * as0] -= a21[r * as0] * uc;
            }
          } else {
            for (int r = 0; r < iend; ++r) {
              const ValueType lr               = a21[r * as0];
              ValueType *KOKKOS_RESTRICT row_r = A22 + r * as0;
              for (int c = 0; c < jend; ++c) row_r[c * as1] -= lr * a12[c * as1];
            }
          }
        }
      }
    }
    return info;
  }

  // Recursive binary split directly on raw pointers/strides (no subview refcounting)
  int info     = 0;
  const int n1 = k / 2;

  // Factor A0 = [A00; A10] (m x n1)
  int iinfo = invoke_raw(m, n1, A, as0, as1, ipiv, ps0);
  if (info == 0 && iinfo > 0) info = iinfo;

  // Apply interchanges to A1 = [A01; A11] (m x (n - n1))
  const int n2 = n - n1;
  const int m2 = m - n1;
  if (n2 > 0) {
    ValueType *KOKKOS_RESTRICT A01 = A + n1 * as1;
    SerialLaswpMatrixForwardInternal::invoke(n2, n1, ipiv, ps0, A01, as0, as1);

    // Solve A00 * X = A01
    SerialTrsmInternalLeftLower<Algo::Trsm::Unblocked>::invoke(true, KokkosBlas::Impl::OpID(), n1, n2, one, A, as0,
                                                               as1, A01, as0, as1);

    // Update A11 = A11 - A10 * A01
    if (m2 > 0) {
      SerialGemmInternal<Algo::Gemm::Unblocked>::invoke(KokkosBlas::Impl::OpID(), KokkosBlas::Impl::OpID(), m2, n2, n1,
                                                        minus_one, A + n1 * as0, as0, as1, A01, as0, as1, one,
                                                        A + n1 * as0 + n1 * as1, as0, as1);
    }
  }

  // Factor A11 (m2 x n2)
  if (m2 > 0 && n2 > 0) {
    IntType *KOKKOS_RESTRICT ipiv1 = ipiv + n1 * ps0;
    iinfo                          = invoke_raw(m2, n2, A + n1 * as0 + n1 * as1, as0, as1, ipiv1, ps0);
    if (info == 0 && iinfo > 0) info = iinfo + n1;

    // Apply interchanges to A10 (m2 x n1)
    const int k2 = k - n1;
    SerialLaswpMatrixForwardInternal::invoke(n1, k2, ipiv1, ps0, A + n1 * as0, as0, as1);

    // Shift pivot indices
    for (int i = 0; i < k2; ++i) ipiv1[i * ps0] += static_cast<IntType>(n1);
  }

  return info;
}

template <>
template <typename AViewType, typename PivViewType>
KOKKOS_INLINE_FUNCTION int SerialGetrfInternalHost<Algo::Getrf::Unblocked>::invoke(const AViewType &A,
                                                                                   const PivViewType &ipiv) {
  const int m = static_cast<int>(A.extent(0));
  const int n = static_cast<int>(A.extent(1));
  if (m <= 0 || n <= 0) return 0;
  return invoke_raw(m, n, A.data(), static_cast<int>(A.stride(0)), static_cast<int>(A.stride(1)), ipiv.data(),
                    static_cast<int>(ipiv.stride(0)));
}

// Device only implementation with recursive algorithm
template <typename AlgoType>
struct SerialGetrfInternalDevice {
  template <typename AViewType, typename PivViewType>
  KOKKOS_INLINE_FUNCTION static int invoke(const AViewType &A, const PivViewType &ipiv);
};

template <>
template <typename AViewType, typename PivViewType>
KOKKOS_INLINE_FUNCTION int SerialGetrfInternalDevice<Algo::Getrf::Unblocked>::invoke(const AViewType &A,
                                                                                     const PivViewType &ipiv) {
  using ScalarType = typename AViewType::non_const_value_type;

  const int m = A.extent(0), n = A.extent(1), init_piv_size = ipiv.extent(0);

  Stack stack;
  int initial[7] = {0, 0, 0, 0, m, n, init_piv_size};
  stack.push(initial);

  // Quick return if possible
  if (m <= 0 || n <= 0) return 0;

  while (!stack.isEmpty()) {
    // Firstly, make a subview based on the current state
    int current[7];
    stack.pop(current);

    int state = current[0], m_start = current[1], n_start = current[2], piv_start = current[3], m_size = current[4],
        n_size = current[5], piv_size = current[6];

    // Quick return if possible
    if (m_size <= 0 || n_size <= 0) continue;

    auto A_current = Kokkos::subview(A, Kokkos::pair<int, int>(m_start, m_start + m_size),
                                     Kokkos::pair<int, int>(n_start, n_start + n_size));

    auto ipiv_current = Kokkos::subview(ipiv, Kokkos::pair<int, int>(piv_start, piv_start + piv_size));
    auto n1           = Kokkos::min(m_size, n_size) / 2;

    // split A into two submatrices A = [A0, A1]
    auto A0    = Kokkos::subview(A_current, Kokkos::ALL, Kokkos::pair<int, int>(0, n1));
    auto A1    = Kokkos::subview(A_current, Kokkos::ALL, Kokkos::pair<int, int>(n1, n_size));
    auto ipiv0 = Kokkos::subview(ipiv_current, Kokkos::pair<int, int>(0, n1));
    auto ipiv1 = Kokkos::subview(ipiv_current, Kokkos::pair<int, int>(n1, Kokkos::min(m_size, n_size)));

    // split A into four submatrices
    // A = [[A00, A01],
    //      [A10, A11]]
    auto A00 = Kokkos::subview(A_current, Kokkos::pair<int, int>(0, n1), Kokkos::pair<int, int>(0, n1));
    auto A01 = Kokkos::subview(A_current, Kokkos::pair<int, int>(0, n1), Kokkos::pair<int, int>(n1, n_size));
    auto A10 = Kokkos::subview(A_current, Kokkos::pair<int, int>(n1, m_size), Kokkos::pair<int, int>(0, n1));
    auto A11 = Kokkos::subview(A_current, Kokkos::pair<int, int>(n1, m_size), Kokkos::pair<int, int>(n1, n_size));

    if (state == 0) {
      // start state
      if (m_size == 1) {
        ipiv_current(0) = 0;
        if (A_current(0, 0) == 0) return 1;
        continue;
      } else if (n_size == 1) {
        // Use unblocked code for one column case
        // Compute machine safe minimum
        auto col_A = Kokkos::subview(A_current, Kokkos::ALL, 0);

        int i           = SerialIamax::invoke(col_A);
        ipiv_current(0) = i;

        if (A_current(i, 0) == 0) return 1;

        // Apply the interchange
        if (i != 0) {
          Kokkos::kokkos_swap(A_current(i, 0), A_current(0, 0));
        }

        // Compute elements
        const ScalarType alpha          = 1.0 / A_current(0, 0);
        auto sub_col_A                  = Kokkos::subview(A_current, Kokkos::pair<int, int>(1, m_size), 0);
        [[maybe_unused]] auto info_scal = KokkosBlas::SerialScale::invoke(alpha, sub_col_A);
        continue;
      }

      // Push states onto the stack in reverse order of how they are executed
      // in the recursive version
      int after_second[7] = {2, m_start, n_start, piv_start, m_size, n_size, piv_size};
      int second[7]       = {0,
                             m_start + n1,
                             n_start + n1,
                             piv_start + n1,
                             m_size - n1,
                             n_size - n1,
                             static_cast<int>(Kokkos::min(m_size, n_size)) - n1};
      int after_first[7]  = {1, m_start, n_start, piv_start, m_size, n_size, piv_size};
      int first[7]        = {0, m_start, n_start, piv_start, m_size, n1, n1};

      stack.push(after_second);
      stack.push(second);
      stack.push(after_first);
      stack.push(first);

    } else if (state == 1) {
      // after first recursive call
      // Factor A0 = [[A00],
      //              [A10]]

      // Apply interchanges to A1 = [[A01],
      //                             [A11]]
      KokkosBatched::SerialLaswp<Direct::Forward>::invoke(ipiv0, A1);

      // Solve A00 * X = A01
      [[maybe_unused]] auto info_trsm =
          KokkosBatched::SerialTrsm<Side::Left, Uplo::Lower, Trans::NoTranspose, Diag::Unit,
                                    Algo::Trsm::Unblocked>::invoke(1.0, A00, A01);

      // Update A11 = A11 - A10 * A01
      [[maybe_unused]] auto info_gemm =
          KokkosBatched::SerialGemm<Trans::NoTranspose, Trans::NoTranspose, Algo::Gemm::Unblocked>::invoke(
              -1.0, A10, A01, 1.0, A11);

    } else if (state == 2) {
      // after second recursive call
      // Apply interchanges to A10
      KokkosBatched::SerialLaswp<Direct::Forward>::invoke(ipiv1, A10);

      // Pivot indices
      for (int i = n1; i < Kokkos::min(m_size, n_size); i++) {
        ipiv_current(i) += n1;
      }
    }
  }
  return 0;
}

}  // namespace Impl
}  // namespace KokkosBatched

#endif  // KOKKOSBATCHED_GETRF_SERIAL_INTERNAL_HPP_
