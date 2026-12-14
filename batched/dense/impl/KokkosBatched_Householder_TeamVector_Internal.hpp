// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBATCHED_HOUSEHOLDER_TEAMVECTOR_INTERNAL_HPP
#define KOKKOSBATCHED_HOUSEHOLDER_TEAMVECTOR_INTERNAL_HPP

/// \author Kyungjoo Kim (kyukim@sandia.gov)

#include "KokkosBatched_Util.hpp"

namespace KokkosBatched {

///
/// TeamVector Internal Impl
/// ========================
///
/// this impl follows the flame interface of householder transformation
///
struct TeamVectorLeftHouseholderInternal {
  template <typename MemberType, typename ValueType>
  KOKKOS_INLINE_FUNCTION static int invoke(const MemberType &member, const int m_x2,
                                           /* */ ValueType *chi1,
                                           /* */ ValueType *x2, const int x2s,
                                           /* */ ValueType *tau) {
    using value_type = ValueType;
    using KAT        = KokkosKernels::ArithTraits<value_type>;
    using mag_type   = typename KAT::mag_type;
    using KAT_mag    = KokkosKernels::ArithTraits<mag_type>;

    const mag_type zero      = KAT_mag::zero();
    const mag_type one       = KAT_mag::one();
    const mag_type half      = one / (one + one);
    const mag_type minus_one = -one;

    /// compute the 2norm of x2
    mag_type norm_x2_square = zero;
    Kokkos::parallel_reduce(
        Kokkos::TeamVectorRange(member, m_x2),
        [&](const int &i, mag_type &val) {
          const auto x2_at_i = x2[i * x2s];
          val += KAT::abs(KAT::conj(x2_at_i) * x2_at_i);
        },
        norm_x2_square);

    /// if norm_x2 is zero and chi1 is real, H = diag(-1, 1, ..., 1) (u = e1, tau = 1/2) already yields the real
    /// alpha = -chi1; a non-real chi1 must go through the general formula below so that alpha is real
    const bool is_trivial = norm_x2_square == zero && Kokkos::imag(*chi1) == zero;
    member.team_barrier();
    if (is_trivial) {
      Kokkos::single(Kokkos::PerTeam(member), [&]() {
        *chi1 = -(*chi1);
        *tau  = half * KAT::one();
      });
      member.team_barrier();
      return 0;
    }

    // All threads read *chi1 here; it is only overwritten (by a single thread) after the barrier below.
    const value_type chi1_val = *chi1;

    /// compute magnitude of chi1, equal to norm2 of chi1
    const mag_type norm_chi1 = KAT::abs(chi1_val);

    /// compute 2 norm of x using norm_chi1 and norm_x2
    const mag_type norm_x = KAT_mag::sqrt(norm_x2_square + norm_chi1 * norm_chi1);

    /// compute alpha
    const mag_type alpha = (Kokkos::real(chi1_val) < zero ? one : minus_one) * norm_x;

    /// overwrite x2 with u2
    const value_type chi1_minus_alpha     = chi1_val - alpha;
    const value_type inv_chi1_minus_alpha = one / chi1_minus_alpha;
    Kokkos::parallel_for(Kokkos::TeamVectorRange(member, m_x2),
                         [&](const int &i) { x2[i * x2s] *= inv_chi1_minus_alpha; });
    member.team_barrier();

    /// compute tau
    // Note that in the complex case we have
    // multiple possible expressions for tau
    // we chose the same as LAPACK which
    // guarantees that R is real valued.
    Kokkos::single(Kokkos::PerTeam(member), [&]() {
      if constexpr (KAT::is_complex) {
        *tau = alpha / (alpha - chi1_val);
      } else {
        const mag_type chi1_minus_alpha_square = KAT::magnitude(chi1_minus_alpha) * KAT::magnitude(chi1_minus_alpha);
        *tau                                   = half + half * (norm_x2_square / chi1_minus_alpha_square);
      }

      /// overwrite chi1 with alpha
      *chi1 = alpha;
    });

    return 0;
  }
};

}  // end namespace KokkosBatched

#endif
