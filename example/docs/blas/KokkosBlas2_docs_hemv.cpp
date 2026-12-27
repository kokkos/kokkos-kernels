// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <iostream>

#include <Kokkos_Core.hpp>
#include <KokkosBlas2_symv.hpp>

int main(int argc, char* argv[]) {
  Kokkos::initialize(argc, argv);
  int numErrors = 0;
  {
    using Scalar    = Kokkos::complex<double>;
    constexpr int N = 5;

    Kokkos::View<Scalar**> A("A", N, N);
    Kokkos::View<Scalar*> x("x", N);
    Kokkos::View<Scalar*> y("y", N);

    // Only fill the upper triangle of A: 2 on the diagonal and I above it, with
    // I*I = -1. The lower triangle is never referenced, its entries are -I.
    Kokkos::parallel_for(
        "fill upper triangle", N, KOKKOS_LAMBDA(const int i) {
          A(i, i) = Scalar(2.0, 0.0);
          for (int j = i + 1; j < N; ++j) A(i, j) = Scalar(0.0, 1.0);
        });
    Kokkos::deep_copy(x, Scalar(1.0, 0.0));
    Kokkos::deep_copy(y, Scalar(1.0, 0.0));

    const Scalar alpha(3.0, 0.0);
    const Scalar beta(-1.0, 0.0);

    // y = beta*y + alpha*A*x
    KokkosBlas::hemv("U", alpha, A, x, beta, y);

    // Row i of A has i entries equal to -I and N-1-i entries equal to I:
    // y(i) = -1 + 3 * (2 + (N-1-2*i)*I)
    Kokkos::parallel_reduce(
        "check y", N,
        KOKKOS_LAMBDA(const int i, int& errors) { errors += (y(i) != Scalar(5.0, 3.0 * (N - 1 - 2 * i))); }, numErrors);
    if (numErrors != 0) std::cout << "hemv: " << numErrors << " entries are incorrect" << std::endl;
  }
  Kokkos::finalize();
  return numErrors;
}
