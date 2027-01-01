// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBLAS2_SYMV_IMPL_HPP
#define KOKKOSBLAS2_SYMV_IMPL_HPP

#include "KokkosKernels_config.h"
#include "Kokkos_Core.hpp"
#include "KokkosKernels_ExecSpaceUtils.hpp"
#include "KokkosKernels_ArithTraits.hpp"

namespace KokkosBlas {
namespace Impl {

// Tags selecting which triangle of A is referenced
struct SymvUpperTag {};
struct SymvLowerTag {};
// Same for a Hermitian matrix, entries read from the other triangle are
// conjugated and the imaginary part of the diagonal is ignored
struct HemvUpperTag {};
struct HemvLowerTag {};

template <class UploTag>
inline constexpr bool is_hemv_tag_v = std::is_same_v<UploTag, HemvUpperTag> || std::is_same_v<UploTag, HemvLowerTag>;

// Type used to accumulate the entries of y, half precision is promoted to float
template <class YViewType>
using symv_accum_t =
    std::conditional_t<std::is_same_v<typename YViewType::non_const_value_type, Kokkos::Experimental::half_t> ||
                           std::is_same_v<typename YViewType::non_const_value_type, Kokkos::Experimental::bhalf_t>,
                       float, typename YViewType::non_const_value_type>;

// Functor for a single-level parallel_for version of SYMV.
// The functor parallelizes over rows of the symmetric matrix A. The part of
// row i that is outside of the referenced triangle is read from column i.
template <class AViewType, class XViewType, class YViewType,
          int alphaPreset,  // 1 is a specific value; -1 means general
          int betaPreset>   // 0 or 1 are specific values; -1 means general
struct SingleLevelSYMV {
  using AlphaCoeffType = typename AViewType::non_const_value_type;
  using BetaCoeffType  = typename YViewType::non_const_value_type;
  using AccumScalar    = symv_accum_t<YViewType>;
  using index_type     = typename AViewType::index_type;
  using KAT_A          = KokkosKernels::ArithTraits<typename AViewType::non_const_value_type>;

  static_assert(alphaPreset == 1 || alphaPreset == -1, "Invalid alphaPreset value; valid values are 1 and -1.");
  static_assert(betaPreset == 0 || betaPreset == 1 || betaPreset == -1,
                "Invalid betaPreset value; valid values are 0, 1, and -1.");

  SingleLevelSYMV(const AlphaCoeffType& alpha, const AViewType& A, const XViewType& x, const BetaCoeffType& beta,
                  const YViewType& y)
      : m_alpha(alpha), m_A(A), m_x(x), m_beta(beta), m_y(y) {}

  KOKKOS_INLINE_FUNCTION AccumScalar scaledY(const index_type i) const {
    if constexpr (betaPreset == 0) {
      return KokkosKernels::ArithTraits<AccumScalar>::zero();
    } else if constexpr (betaPreset == 1) {
      return AccumScalar(m_y(i));
    } else {
      return m_beta * AccumScalar(m_y(i));
    }
  }

  KOKKOS_INLINE_FUNCTION AccumScalar scaledA(const index_type i, const index_type j) const {
    if constexpr (alphaPreset == 1) {
      return AccumScalar(m_A(i, j));
    } else {
      return m_alpha * AccumScalar(m_A(i, j));
    }
  }

  KOKKOS_INLINE_FUNCTION AccumScalar scaledConjA(const index_type i, const index_type j) const {
    if constexpr (alphaPreset == 1) {
      return AccumScalar(KAT_A::conj(m_A(i, j)));
    } else {
      return m_alpha * AccumScalar(KAT_A::conj(m_A(i, j)));
    }
  }

  // The diagonal of a Hermitian matrix is real, its imaginary part is assumed
  // to be zero and is not used. This is also what BLAS does.
  KOKKOS_INLINE_FUNCTION AccumScalar scaledRealDiagA(const index_type i) const {
    if constexpr (alphaPreset == 1) {
      return AccumScalar(KAT_A::real(m_A(i, i)));
    } else {
      return m_alpha * AccumScalar(KAT_A::real(m_A(i, i)));
    }
  }

  KOKKOS_INLINE_FUNCTION void operator()(const SymvUpperTag, const index_type i) const {
    AccumScalar y_i    = scaledY(i);
    const index_type N = m_A.extent(0);
    for (index_type j = 0; j < i; ++j) {
      y_i += scaledA(j, i) * m_x(j);
    }
    for (index_type j = i; j < N; ++j) {
      y_i += scaledA(i, j) * m_x(j);
    }
    m_y(i) = y_i;
  }

  KOKKOS_INLINE_FUNCTION void operator()(const SymvLowerTag, const index_type i) const {
    AccumScalar y_i    = scaledY(i);
    const index_type N = m_A.extent(0);
    for (index_type j = 0; j <= i; ++j) {
      y_i += scaledA(i, j) * m_x(j);
    }
    for (index_type j = i + 1; j < N; ++j) {
      y_i += scaledA(j, i) * m_x(j);
    }
    m_y(i) = y_i;
  }

  KOKKOS_INLINE_FUNCTION void operator()(const HemvUpperTag, const index_type i) const {
    AccumScalar y_i    = scaledY(i);
    const index_type N = m_A.extent(0);
    for (index_type j = 0; j < i; ++j) {
      y_i += scaledConjA(j, i) * m_x(j);
    }
    y_i += scaledRealDiagA(i) * m_x(i);
    for (index_type j = i + 1; j < N; ++j) {
      y_i += scaledA(i, j) * m_x(j);
    }
    m_y(i) = y_i;
  }

  KOKKOS_INLINE_FUNCTION void operator()(const HemvLowerTag, const index_type i) const {
    AccumScalar y_i    = scaledY(i);
    const index_type N = m_A.extent(0);
    for (index_type j = 0; j < i; ++j) {
      y_i += scaledA(i, j) * m_x(j);
    }
    y_i += scaledRealDiagA(i) * m_x(i);
    for (index_type j = i + 1; j < N; ++j) {
      y_i += scaledConjA(j, i) * m_x(j);
    }
    m_y(i) = y_i;
  }

 private:
  AlphaCoeffType m_alpha;
  typename AViewType::const_type m_A;
  typename XViewType::const_type m_x;
  BetaCoeffType m_beta;
  YViewType m_y;
};

// Launch the single-level functor for the given alpha and beta presets.
template <class UploTag, int alphaPreset, int betaPreset, class ExecutionSpace, class AViewType, class XViewType,
          class YViewType>
void launchSingleLevelSymv(const ExecutionSpace& space, typename AViewType::const_value_type& alpha, const AViewType& A,
                           const XViewType& x, typename YViewType::const_value_type& beta, const YViewType& y) {
  using functor_type = SingleLevelSYMV<AViewType, XViewType, YViewType, alphaPreset, betaPreset>;
  Kokkos::parallel_for(
      is_hemv_tag_v<UploTag> ? "KokkosBlas::hemv[SingleLevel]" : "KokkosBlas::symv[SingleLevel]",
      Kokkos::RangePolicy<UploTag, ExecutionSpace, typename AViewType::index_type>(space, 0, A.extent(0)),
      functor_type(alpha, A, x, beta, y));
}

// Single-level parallel version of SYMV, alpha is not zero.
template <class UploTag, class ExecutionSpace, class AViewType, class XViewType, class YViewType>
void singleLevelSymv(const ExecutionSpace& space, typename AViewType::const_value_type& alpha, const AViewType& A,
                     const XViewType& x, typename YViewType::const_value_type& beta, const YViewType& y) {
  using KAT_A = KokkosKernels::ArithTraits<typename AViewType::non_const_value_type>;
  using KAT_Y = KokkosKernels::ArithTraits<typename YViewType::non_const_value_type>;

  if (alpha == KAT_A::one()) {
    if (beta == KAT_Y::zero()) {
      launchSingleLevelSymv<UploTag, 1, 0>(space, alpha, A, x, beta, y);
    } else if (beta == KAT_Y::one()) {
      launchSingleLevelSymv<UploTag, 1, 1>(space, alpha, A, x, beta, y);
    } else {
      launchSingleLevelSymv<UploTag, 1, -1>(space, alpha, A, x, beta, y);
    }
  } else {
    if (beta == KAT_Y::zero()) {
      launchSingleLevelSymv<UploTag, -1, 0>(space, alpha, A, x, beta, y);
    } else if (beta == KAT_Y::one()) {
      launchSingleLevelSymv<UploTag, -1, 1>(space, alpha, A, x, beta, y);
    } else {
      launchSingleLevelSymv<UploTag, -1, -1>(space, alpha, A, x, beta, y);
    }
  }
}

// Functor for a two-level version of SYMV designed for GPUs: one team per row
// of A and a parallel_reduce over the columns.
template <class ExecutionSpace, class AViewType, class XViewType, class YViewType>
struct TwoLevelSYMV {
  using AlphaCoeffType = typename AViewType::non_const_value_type;
  using BetaCoeffType  = typename YViewType::non_const_value_type;
  using y_value_type   = typename YViewType::non_const_value_type;
  using AccumScalar    = symv_accum_t<YViewType>;
  using member_type    = typename Kokkos::TeamPolicy<ExecutionSpace>::member_type;
  using index_type     = typename AViewType::index_type;
  using KAT_A          = KokkosKernels::ArithTraits<typename AViewType::non_const_value_type>;

  TwoLevelSYMV(const AlphaCoeffType& alpha, const AViewType& A, const XViewType& x, const BetaCoeffType& beta,
               const YViewType& y)
      : m_alpha(alpha), m_A(A), m_x(x), m_beta(beta), m_y(y) {}

  KOKKOS_INLINE_FUNCTION void operator()(const SymvUpperTag, const member_type& team) const {
    apply<true, false>(team);
  }

  KOKKOS_INLINE_FUNCTION void operator()(const SymvLowerTag, const member_type& team) const {
    apply<false, false>(team);
  }

  KOKKOS_INLINE_FUNCTION void operator()(const HemvUpperTag, const member_type& team) const { apply<true, true>(team); }

  KOKKOS_INLINE_FUNCTION void operator()(const HemvLowerTag, const member_type& team) const {
    apply<false, true>(team);
  }

 private:
  template <bool isUpper>
  KOKKOS_INLINE_FUNCTION AccumScalar hermitianEntry(const index_type i, const index_type j) const {
    if (i == j) return AccumScalar(KAT_A::real(m_A(i, i)));
    if constexpr (isUpper) {
      return AccumScalar((i < j) ? m_A(i, j) : KAT_A::conj(m_A(j, i)));
    } else {
      return AccumScalar((j < i) ? m_A(i, j) : KAT_A::conj(m_A(j, i)));
    }
  }

  template <bool isUpper, bool isHermitian>
  KOKKOS_INLINE_FUNCTION void apply(const member_type& team) const {
    const index_type N = m_A.extent(0);
    const index_type i = team.league_rank();

    AccumScalar val = KokkosKernels::ArithTraits<AccumScalar>::zero();
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, N),
        [&](const index_type j, AccumScalar& update) {
          // (i, j) is in the referenced triangle, otherwise use (j, i)
          if constexpr (isHermitian) {
            update += hermitianEntry<isUpper>(i, j) * m_x(j);
          } else if constexpr (isUpper) {
            update += AccumScalar((i <= j) ? m_A(i, j) : m_A(j, i)) * m_x(j);
          } else {
            update += AccumScalar((j <= i) ? m_A(i, j) : m_A(j, i)) * m_x(j);
          }
        },
        val);

    Kokkos::single(Kokkos::PerTeam(team), [&]() {
      if (m_beta == KokkosKernels::ArithTraits<BetaCoeffType>::zero()) {
        m_y(i) = y_value_type(m_alpha * val);
      } else {
        m_y(i) = y_value_type(m_beta * AccumScalar(m_y(i)) + m_alpha * val);
      }
    });
  }

  AlphaCoeffType m_alpha;
  typename AViewType::const_type m_A;
  typename XViewType::const_type m_x;
  BetaCoeffType m_beta;
  YViewType m_y;
};

// Two-level parallel version of SYMV, alpha is not zero.
template <class UploTag, class ExecutionSpace, class AViewType, class XViewType, class YViewType>
void twoLevelSymv(const ExecutionSpace& space, typename AViewType::const_value_type& alpha, const AViewType& A,
                  const XViewType& x, typename YViewType::const_value_type& beta, const YViewType& y) {
  using functor_type = TwoLevelSYMV<ExecutionSpace, AViewType, XViewType, YViewType>;
  Kokkos::parallel_for(
      is_hemv_tag_v<UploTag> ? "KokkosBlas::hemv[TwoLevel]" : "KokkosBlas::symv[TwoLevel]",
      Kokkos::TeamPolicy<ExecutionSpace, typename AViewType::index_type, UploTag>(space, A.extent(0), Kokkos::AUTO),
      functor_type(alpha, A, x, beta, y));
}

// Use the single-level (Range) or two-level (Team) implementation, depending
// on whether the execution space is a CPU or a GPU. The case where alpha is
// zero is handled by KokkosBlas::symv. Hermitian must be false for real scalars.
template <class ExecutionSpace, class AViewType, class XViewType, class YViewType, bool Hermitian>
void generalSymvImpl(const ExecutionSpace& space, const char uplo[], typename AViewType::const_value_type& alpha,
                     const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta,
                     const YViewType& y) {
  static_assert(!Hermitian || KokkosKernels::ArithTraits<typename AViewType::non_const_value_type>::is_complex);
  const bool isUpper = (uplo[0] == 'U') || (uplo[0] == 'u');
  if constexpr (KokkosKernels::Impl::is_gpu_exec_space_v<ExecutionSpace>) {
    if constexpr (Hermitian) {
      if (isUpper) {
        twoLevelSymv<HemvUpperTag>(space, alpha, A, x, beta, y);
      } else {
        twoLevelSymv<HemvLowerTag>(space, alpha, A, x, beta, y);
      }
    } else {
      if (isUpper) {
        twoLevelSymv<SymvUpperTag>(space, alpha, A, x, beta, y);
      } else {
        twoLevelSymv<SymvLowerTag>(space, alpha, A, x, beta, y);
      }
    }
  } else {
    if constexpr (Hermitian) {
      if (isUpper) {
        singleLevelSymv<HemvUpperTag>(space, alpha, A, x, beta, y);
      } else {
        singleLevelSymv<HemvLowerTag>(space, alpha, A, x, beta, y);
      }
    } else {
      if (isUpper) {
        singleLevelSymv<SymvUpperTag>(space, alpha, A, x, beta, y);
      } else {
        singleLevelSymv<SymvLowerTag>(space, alpha, A, x, beta, y);
      }
    }
  }
}

}  // namespace Impl
}  // namespace KokkosBlas

#endif  // KOKKOSBLAS2_SYMV_IMPL_HPP
