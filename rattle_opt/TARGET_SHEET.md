# Kokkos Kernels Target Sheet (`rattle_opt/TARGET_SHEET.md`)

## 1. Repository & Upstream Policy

- **Upstream URL:** `https://github.com/kokkos/kokkos-kernels.git`
- **Local Branch / Base Commit:** `rattle-opt` at `69e6aa36c2da633d9bd6e2b8ba4a1ffb0e449693` (`origin/develop`, Kokkos Kernels `5.3.99`, requires Kokkos `>= 5.2.2`)
- **PR Base Branch:** `develop` (default branch)
- **Root License:** `Apache-2.0 WITH LLVM-exception` (permissive; NOT copyleft). Verified in `LICENSE` (and `Copyright.txt`, noting Sandia NTESS / DE-NA0003525 notice).
- **Per-File SPDX Headers (all audited target files & included headers):**
  Every checked file begins with:
  ```cpp
  // SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
  // SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
  ```
  Verified on:
  - `sparse/impl/KokkosSparse_spmv_impl.hpp` — `Apache-2.0 WITH LLVM-exception`
  - `sparse/src/KokkosSparse_spmv.hpp` — `Apache-2.0 WITH LLVM-exception`
  - `batched/dense/impl/KokkosBatched_Gemm_Serial_Internal.hpp` — `Apache-2.0 WITH LLVM-exception`
  - `batched/dense/impl/KokkosBatched_Gemm_Serial_Impl.hpp` — `Apache-2.0 WITH LLVM-exception`
  - `batched/dense/impl/KokkosBatched_InnerGemmFixC_Serial_Impl.hpp` — `Apache-2.0 WITH LLVM-exception`
  - `blas/impl/KokkosBlas1_dot_impl.hpp` — `Apache-2.0 WITH LLVM-exception`
  - `blas/impl/KokkosBlas1_axpby_impl.hpp` — `Apache-2.0 WITH LLVM-exception`
  - `blas/impl/KokkosBlas1_serial_scal_impl.hpp` — `Apache-2.0 WITH LLVM-exception`
  - `blas/impl/KokkosBlas1_set_impl.hpp` — `Apache-2.0 WITH LLVM-exception`
  - `blas/impl/KokkosBlas_util.hpp` — `Apache-2.0 WITH LLVM-exception`
  - `common/src/KokkosKernels_InnerProductSpaceTraits.hpp` — `Apache-2.0 WITH LLVM-exception`
  Enforced upstream by `.pre-commit-config.yaml` (`insert-license` using `scripts/license_header.txt`).
- **Copyleft Check:** No copyleft dependencies in any targeted kernel path. Optional TPL flags (`KokkosKernels_ENABLE_TPL_BLAS`, `MKL`, `MAGMA`, `CBLAS`, `LAPACKE`, `ARMPL`, `ACCELERATE`, `CUBLAS`, `CUSPARSE`, etc.) all default to `OFF` for host-only serial builds. `tpls/` contains only `gtest`.
- **Formatter & Linter:**
  - `.clang-format`: `BasedOnStyle: google`, `SortIncludes: false`, `AlignConsecutiveAssignments: true`, `ColumnLimit: 120` (comment notes official tool `clang-format` 8.0.0).
  - `.clang-tidy`: `Checks: bugprone-reserved-identifier, -clang-analyzer*`, `WarningsAsErrors: '*'`.
- **Compiler Standard & Warning Gates:**
  - Inherits C++ standard (C++20 with Kokkos 5.x) and architecture flags transitively from `Kokkos::kokkos` (`DEVELOPER.md`).
  - `cmake/kokkoskernels_warnings.cmake`: `-Wall -Wextra -Wextra-semi -Wunused-parameter -Wshadow -pedantic -Wsign-compare -Wtype-limits -Wuninitialized -Wsuggest-override` (+ `-Wempty-body -Wignored-qualifiers -Wimplicit-fallthrough` on GNU, `-Wimplicit-fallthrough` on Clang), `-Werror` when `KokkosKernels_ENABLE_WARNINGS_AS_ERRORS=ON`.
- **Coding Conventions:**
  - `CamelCase` classes/structs/template parameters; `snake_case` functions/variables; `m_` prefix for functor member Views/fields; `_` prefix for `InnerGemmFixC` stride members (`_as0`, `_as1`, `_bs0`, `_bs1`, `_cs0`, `_cs1`).
  - `KOKKOS_RESTRICT` (`__restrict__`) on raw pointer inner-loop arguments; `KOKKOS_INLINE_FUNCTION` on device/host kernel methods.
  - Never include/modify `tpls/`; never rely on `KokkosBlas::Impl` in public API examples (`README.md`).
- **Work in Flight (upstream `develop`, checked 2026-12-25 via `gh pr list`):**
  - `#3466` [OPEN]: *Improving ETI and TPL layers for Level 1 BLAS* — touches `blas/impl/KokkosBlas1_{abs,nrm2,rotm,rotmg}_spec.hpp` (does not touch `dot` or `axpby` impls).
  - `#3464` [OPEN]: *Fix #3442 - avoid gemv_based_gemm on padded LayoutRight B/C* — touches `blas/src/KokkosBlas3_gemm.hpp` (does not touch `KokkosBatched::SerialGemm`).
  - Remaining recent PRs (`#3460`–`#3462`, `#3467`–`#3476`) are docs/CI dependency bumps only.

## 2. Intended Execution Environments & Build Matrix

| Target / Preset | Hot-Path Backend | Compiler / Arch | Default FP Contraction | Stack Constraints | Verification Method |
|---|---|---|---|---|---|
| Linux x86-64 GCC Release (Default / Oracle) | Pure `Kokkos::Serial` portable host kernels (no TPL BLAS/MKL) | GCC 16.2.1 (`-O3 -std=c++20 -march=znver4 -fno-fast-math`) | `-ffp-contract=fast` default; **strict `-ffp-contract=off` for oracle & Regime B parity** | Standard Linux 8 MB thread stack; keep kernel frames `< 4 KB` | **Native (run + pinned CPU-0 bench, AMD Ryzen 9 7900X3D)** |
| Linux x86-64 Clang Release | Pure `Kokkos::Serial` portable host kernels | Clang 23.1.5 (`-O3 -std=c++20 -march=znver4 -fno-fast-math`) | `-ffp-contract=on` default (audited at `-ffp-contract=off`) | Standard Linux 8 MB | **Native (run)** |
| Linux x86-64 Rattle FFI | Proved `libkokkos_kernels_rattle.so` (`-O3`, AVX2/FMA/AVX-512) | Rattle + AnTT (`x86_64-linux`, 0 axioms) | Explicit `mul_add` or separated mul+add matching Regime B/C contract | Flat stack, 0 `%rsp` spills in inner loops | **Native (run + pinned CPU-0 bench)** |
| ARM64 Linux (Emulated) | Native C++ backport (`aarch64-linux-musl`) | `zig c++` + `qemu-aarch64-static` | Default ON vs `-ffp-contract=off` | 8 MB | **Emulated (correctness & FP contraction only; no timing)** |
| Apple Silicon macOS (Linked HW) | Native C++ backport / optional Accelerate TPL | Apple Clang (when reachable) | `-ffp-contract=on` (Apple Clang default) | 8 MB main / 512 KB worker | **Not tested in Step 1** |

Host BLAS/MKL dispatch note: On default standalone builds (`KokkosKernels_ENABLE_TPL_BLAS=OFF`, `MKL=OFF`, `CBLAS=OFF`, `ACCELERATE=OFF`), **none** of the targeted kernels (`KokkosSparse::spmv`, `KokkosBatched::SerialGemm`, `KokkosBlas::dot`, `KokkosBlas::axpby`) dispatch to external BLAS/MKL; all execute the in-tree C++ implementations audited below.

## 3. Configuration Options

| Option | Default | Effect on Output | Effect on Speed / Memory | Upstream Tests |
|---|---|---|---|---|
| `KokkosKernels_ENABLE_ALL_COMPONENTS` | `ON` | Enables BLAS, Sparse, Batched, Graph, LAPACK, ODE | Build time / library size | Full suite |
| `KokkosKernels_INST_DOUBLE` | Default ETI (`ON`) | Instantiates `double` (`f64`) kernels | ETI compile time | All `double` tests |
| `KokkosKernels_INST_EXECSPACE_SERIAL` | Follows Kokkos | Selects `Kokkos::Serial` 4-lane unrolled SpMV / serial BLAS1 / host `mb=nb=4` Batched GEMM | Single-thread baseline | `Serial` unit tests |
| `KokkosKernels_ENABLE_TPL_BLAS` | `OFF` | When `ON`, dispatches BLAS1/2/3 (including `dot`/`axpby`) to external BLAS (may change reduction order) | External SIMD/threaded BLAS speed | `.github/workflows/host.yml` |
| `KokkosKernels_ENABLE_TPL_MKL` | `OFF` | When `ON`, enables MKL BLAS/Sparse and `CompactMKL` Batched GEMM | MKL speed | CI MKL preset (commented in `host.yml`) |
| `KokkosKernels_ENABLE_WARNINGS_AS_ERRORS` | `OFF` | Adds `-Werror` | None | CI strict jobs |
| FP contraction (`-ffp-contract=off`) | Compiler default (`fast` GCC / `on` Clang) | Disables implicit FMA fusing; enforces exact 0-ULP Regime B match to IEEE mul+add | Minor throughput delta vs FMA | Audited explicitly in oracle |

Default benchmark configuration for Step 1: host-only `Kokkos::Serial` equivalent, `double` (`f64`), no TPLs, compiled with `g++ -O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off`, pinned on `taskset -c 0`.

## 4. Shipped-Build Impact Truth Table

| Target Kernel / File | Executed in Default `Kokkos::Serial` (No-TPL) Build? | Bypassed When |
|---|---|---|
| `sparse/impl/KokkosSparse_spmv_impl.hpp` (`spmv_beta_no_transpose`, lines 229–299) | **YES** — 4-lane unrolled scalar CSR loop (`tmp1..tmp4`) for `Kokkos::Serial` | `OpenMP` with `row_block_offsets` + 64B-aligned `x`/`y`, GPU backends, or `cuSPARSE`/`rocSPARSE` TPL |
| `batched/dense/impl/KokkosBatched_Gemm_Serial_Internal.hpp` (`Algo::Gemm::Blocked`, lines 67–131) + `InnerGemmFixC<4,4>` (`KokkosBatched_InnerGemmFixC_Serial_Impl.hpp`, lines 575–638) | **YES** — Host uses `mb = nb = 4` (`blas/impl/KokkosBlas_util.hpp:109-115`), tiling `8x8` into four `4x4` `InnerGemmFixC` calls | `Algo::Gemm::Unblocked` or `Algo::Gemm::CompactMKL` (requires MKL batched+compact) |
| `blas/impl/KokkosBlas1_dot_impl.hpp` (`DotFunctor`, lines 22–76) + `updateDot` (`common/src/KokkosKernels_InnerProductSpaceTraits.hpp:230`) | **YES** — `accum_type = double`, sequential `sum += x[i] * y[i]` on `Kokkos::Serial` | TPL `BLAS`/`MKL`/`CBLAS` `ddot` (`dot_tpl_spec_avail`) |
| `blas/impl/KokkosBlas1_axpby_impl.hpp` (`Axpby_Functor<...,2,2>`, lines 140–146) | **YES** — `y[i] = alpha * x[i] + beta * y[i]` (with explicit `beta == 0` guard) | TPL `BLAS`/`MKL` (when specialized) |

## 5. Numerical & Cross-Backend API Contract

All three tracks operate on IEEE-754 `f64` (`double`) with deterministic inputs generated via SplitMix64 in `rattle_opt/oracle/gen_oracle.cpp`:

- **Track 1 — CSR SpMV (`f64`):** `nrows = 4096`, `ncols = 4096`, `nnz = 65536` (16 nonzeros/row, deterministic banded + scattered strictly sorted columns), `y = alpha * A * x + beta * y` with `alpha = 1.2345678901234567`, `beta = -0.7654321098765432`.
  - **Upstream reference (compatibility, Regime B at `-ffp-contract=off`):** Exact 4-lane accumulator `tmp1..tmp4` (`KokkosSparse_spmv_impl.hpp:261-294`), final `y[i] = (y[i] * beta) + alpha * (((tmp1 + tmp2) + tmp3) + tmp4)`. **0 ULP** required vs strict non-contracted Rattle model.
  - **Regime C (reassociated / FMA-optimized SIMD kernel):** Document exact `max_abs` and `max_ulp` vs both frozen upstream `ref_spmv_y.bin` and sequential/extended-precision independent sum; FMA (`-ffp-contract=on`/`fast`) or SIMD lane reordering moves from Regime B to Regime C.
- **Track 2 — Batched GEMM (`f64`):** `nbatch = 1024`, `M = 8, N = 8, K = 8`, row-major contiguous batch (`as0 = 8, as1 = 1`), `C = alpha * A * B + beta * C` with `alpha = 1.3754321098765432`, `beta = -0.4218751234567891`.
  - **Upstream reference (compatibility, Regime B at `-ffp-contract=off`):** Exact `SerialGemm<NT, NT, Algo::Gemm::Blocked>` (`mb = nb = 4`): first `C *= beta` (`SerialScaleInternal`), then four `InnerGemmFixC<4,4>` tiles with `c_rc += a_rp * b_pc` (`p = 0..7`), then `C_rc += alpha * c_rc`. **0 ULP** required for exact blocked scalar/Rattle model at `-ffp-contract=off`.
  - **Regime C (FMA / register-blocked SIMD `8x8` microkernel):** Document `max_abs` and `max_ulp` vs frozen `ref_gemm_c.bin` and high-precision (`long double` / exact) reference; note `Algo::Gemm::Unblocked` differs in rounding because it pre-multiplies `alpha * A` before accumulating into `beta * C`.
- **Track 3 — BLAS1 `dot` + `axpby` (`f64`):** `N = 65536`, `alpha = 1.6180339887498949`, `beta = -0.3819660112501051`.
  - `dot`: **Regime B (`0 ULP` at `-ffp-contract=off`)** for strict sequential `sum += x[i] * y[i]` matching `DotFunctor` on `Kokkos::Serial`; **Regime C** for multi-accumulator AVX2/AVX-512 SIMD/FMA tree reduction (report `max_abs` / `max_ulp` vs frozen `ref_dot.bin`).
  - `axpby`: **Regime B (`0 ULP` at `-ffp-contract=off`)** matching `y[i] = alpha * x[i] + beta * y[i]` (with `beta == 0` guard matching `Axpby_Functor<...,2,2>`). With explicit FMA (`fma(alpha, x[i], beta * y[i])`), **Regime C** (`≤ 1 ULP` vs separated mul+add).

Edge cases to preserve in backports: `numRows <= 0` quick return for SpMV; `m == 0 || n == 0 || ((alpha == 0 || k == 0) && beta == 1)` and `beta == 0` NaN-safe overwrite in Batched GEMM; `beta == 0` NaN-safe overwrite in `axpby`.

## 6. Stack Frame Budget

- **Hard fail:** Any function whose stack frame grows by `> 32 KB`, or any high-level wrapper exceeding `4 KB`.
- **Warn:** Any function whose stack frame grows by `> 8 KB`.
- **Audit method:** `g++ -O3 -std=c++20 -march=znver4 -fstack-usage -c` on `oracle/gen_oracle.cpp` and any later C++ backport translation unit, keeping all hot kernel inner loops flat (register-resident tiles, no VLAs or large stack arrays).

## 7. Role of Rattle on Each Target

- **x86-64 Linux:** Proved Rattle kernels (`base` and `opt`) compiled to a shared library via Bazel (`o3=True, whole_program=True`), serving as verified reference oracle and SIMD throughput ceiling via direct C/C++ FFI.
- **ARM64 / macOS / Pure-C++ builds:** Native C++ backport ships with zero Rattle dependencies; Rattle proofs cover the x86-64 Linux kernels in `rattle_opt/` only.
