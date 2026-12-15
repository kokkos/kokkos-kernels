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

    // All threads read *chi1 here; it is only overwritten (by a single thread) after the barriers below.
    const value_type chi1_val = *chi1;
    const mag_type norm_chi1  = KAT::abs(chi1_val);

    /// x is divided by its largest entry magnitude before anything is squared, so that the norm neither
    /// vanishes for tiny entries nor overflows for huge entries whose norm is still representable; the scale
    /// is kept at or above sfmin so that 1/scale is finite and ratios of subnormal entries do not underflow
    mag_type max_x2 = zero;
    Kokkos::parallel_reduce(
        Kokkos::TeamVectorRange(member, m_x2),
        [&](const int &i, mag_type &val) { val = Kokkos::max(val, KAT::abs(x2[i * x2s])); },
        Kokkos::Max<mag_type>(max_x2));
    const mag_type scale     = Kokkos::max(Kokkos::max(norm_chi1, max_x2), KAT_mag::sfmin());
    const mag_type inv_scale = one / scale;

    /// compute the squared 2norm of x2 / scale
    mag_type norm_x2_square = zero;
    Kokkos::parallel_reduce(
        Kokkos::TeamVectorRange(member, m_x2),
        [&](const int &i, mag_type &val) {
          const value_type x2_at_i = x2[i * x2s] * inv_scale;
          val += Kokkos::real(KAT::conj(x2_at_i) * x2_at_i);
        },
        norm_x2_square);

    /// if x2 is zero and chi1 is real, H = diag(-1, 1, ..., 1) (u = e1, tau = 1/2) already yields the real
    /// alpha = -chi1; a non-real chi1 must go through the general formula below so that alpha is real. The
    /// tail is tested through max_x2 (-inf for an empty tail) rather than norm_x2_square, which can underflow
    /// to zero for a nonzero tail dominated by chi1; such a tail must still be overwritten with u2
    const bool is_trivial = (m_x2 == 0 || max_x2 == zero) && Kokkos::imag(chi1_val) == zero;
    member.team_barrier();
    if (is_trivial) {
      Kokkos::single(Kokkos::PerTeam(member), [&]() {
        *chi1 = -chi1_val;
        *tau  = half * KAT::one();
      });
      member.team_barrier();
      return 0;
    }

    /// the reflector is formed from the scaled x = x / scale (|entries| <= 1); u2 and tau do not depend on the
    /// scale and alpha is scaled back at the end
    const value_type chi1_s    = chi1_val * inv_scale;
    const mag_type norm_chi1_s = norm_chi1 * inv_scale;

    /// compute 2 norm of the scaled x using norm_chi1 and norm_x2; it lies in [1, sqrt(m)] unless x is subnormal
    /// and the scale was clamped at sfmin, in which case it is still at least eps
    const mag_type norm_x_s = KAT_mag::sqrt(norm_x2_square + norm_chi1_s * norm_chi1_s);

    /// compute alpha
    const mag_type alpha_s = (Kokkos::real(chi1_val) < zero ? one : minus_one) * norm_x_s;

    /// overwrite x2 with u2 = x2 / (chi1 - alpha) = (x2 / scale) / (chi1_s - alpha_s); alpha_s has the sign
    /// opposite to real(chi1_s), so |chi1_s - alpha_s| >= norm_x_s > 0 and its reciprocal is finite. Each entry is
    /// scaled before the division: the combined factor inv_scale / (chi1_s - alpha_s) can overflow for subnormal x
    const value_type chi1_minus_alpha_s     = chi1_s - alpha_s;
    const value_type inv_chi1_minus_alpha_s = KAT::one() / chi1_minus_alpha_s;
    Kokkos::parallel_for(Kokkos::TeamVectorRange(member, m_x2),
                         [&](const int &i) { x2[i * x2s] = (x2[i * x2s] * inv_scale) * inv_chi1_minus_alpha_s; });
    member.team_barrier();

    /// compute tau
    // Note that in the complex case we have
    // multiple possible expressions for tau
    // we chose the same as LAPACK which
    // guarantees that R is real valued.
    Kokkos::single(Kokkos::PerTeam(member), [&]() {
      if constexpr (KAT::is_complex) {
        *tau = alpha_s / (alpha_s - chi1_s);
      } else {
        const mag_type chi1_minus_alpha_square =
            KAT::magnitude(chi1_minus_alpha_s) * KAT::magnitude(chi1_minus_alpha_s);
        *tau = half + half * (norm_x2_square / chi1_minus_alpha_square);
      }

      /// overwrite chi1 with alpha
      *chi1 = alpha_s * scale;
    });

    return 0;
  }
};

}  // end namespace KokkosBatched

#endif
