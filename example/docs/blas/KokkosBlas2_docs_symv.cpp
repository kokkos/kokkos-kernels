// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <iostream>

#include <Kokkos_Core.hpp>
#include <KokkosBlas2_symv.hpp>

int main(int argc, char* argv[]) {
  Kokkos::initialize(argc, argv);
  int numErrors = 0;
  {
    constexpr int N = 5;

    Kokkos::View<double**> A("A", N, N);
    Kokkos::View<double*> x("x", N);
    Kokkos::View<double*> y("y", N);

    // Only fill the upper triangle of A, the lower one is never referenced
    Kokkos::parallel_for(
        "fill upper triangle", N, KOKKOS_LAMBDA(const int i) {
          for (int j = i; j < N; ++j) A(i, j) = 1.0;
        });
    Kokkos::deep_copy(x, 3.0);
    Kokkos::deep_copy(y, 1.0);

    const double alpha = 2.0;
    const double beta  = -1.0;

    // y = beta*y + alpha*A*x
    KokkosBlas::symv("U", alpha, A, x, beta, y);

    // Every entry of y should be -1 + 2 * (5 * 3) = 29
    Kokkos::parallel_reduce(
        "check y", N, KOKKOS_LAMBDA(const int i, int& errors) { errors += (y(i) != 29.0); }, numErrors);
    if (numErrors != 0) std::cout << "symv: " << numErrors << " entries are incorrect" << std::endl;
  }
  Kokkos::finalize();
  return numErrors;
}
