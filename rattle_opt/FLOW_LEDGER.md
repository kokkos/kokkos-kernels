# Kokkos Kernels Rattlecage Flow Ledger (`rattle_opt/FLOW_LEDGER.md`)

## Session Metadata

- **Date:** 2026-12-25
- **Host CPU:** AMD Ryzen 9 7900X3D (12-core / 24-thread, AVX2 + FMA + AVX-512, 128 MiB L3)
- **OS:** Linux x86-64
- **Compilers:** GCC 16.2.1 (`g++ -O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off`), Rattle + AnTT (`/home/offlineartisan/rattle/rattle`)
- **Upstream Commit:** `69e6aa36c2da633d9bd6e2b8ba4a1ffb0e449693` (`kokkos/kokkos-kernels` `develop`, v5.3.99)
- **Branch:** `rattle-opt` (all Rattle artifacts strictly confined to `rattle_opt/`)
- **License:** `Apache-2.0 WITH LLVM-exception` (permissive; 0 copyleft dependencies)

## Stage 1: Frozen Oracle & Shipped Baselines

- **Oracle Generator:** `rattle_opt/oracle/gen_oracle.cpp` (SplitMix64 deterministic fixtures, verified 17/17 via `sha256sum -c oracle/SHA256SUMS.txt`).
- **Golden Digests (`oracle/SHA256SUMS.txt`):**
  - `ref_spmv_y.bin`: `78d341df06b09cfa91db9255541f21614066736b07a29d1177417245f14682b2` (`4096x4096`, `nnz = 65536`, 16 nnz/row: 8 banded + 8 scattered)
  - `ref_gemm_c.bin`: `f69a75a1e65a45e5901ca3a057c7e681d5b55cac2f3a0ced3e69854640227bc5` (`nbatch = 1024`, `8x8x8` row-major contiguous)
  - `ref_dot.bin`: `afeec37138f8fc28f18b1279d99a3fc4aa2429d9f1ae7873ab0c3c796f9d5918` (`N = 65536`, value `-80.851209911924002`)
  - `ref_axpby_y.bin`: `a080567acaa7e046bca3af86b0bb72b2b2074efe04965997dc67396e1e9613be` (`N = 65536`)
- **Reused `@rattle_dsp_proofs//dsp_core` Primitives (commit `2bf953f98`, 0 duplicates verified by `dup_scan.py`):**
  - `dsp_core::{add64, mul64, sub64}` (exact IEEE-754 binary64 arithmetic without `NotNan` side-conditions)
  - `dsp_core::{load_f64x4, store_f64x4}` (safe 4-lane binary64 slice load/store; local copies removed from `kk_kernels/src/lib.rt` and `kk_kernels/proofs/Lib.antt`)
  - `Rattle.dsp_core.specs.{lane_f64, clane_f64}`
  - `Rattle.dsp_core.specs.Csr.{u32_at, valid_csr}` (re-exported from `Rattle.kk_kernels.specs`)
  - `Rattle.dsp_core.specs.Dot.{dot_seq_q, dot_lane4_q}` (re-exported from `Rattle.kk_kernels.specs`)
  - `Rattle.dsp_core.specs.Lemmas.DotAlgebra.dot_4way_eq_seq_q` (re-exported from `Rattle.kk_kernels.proofs`)
  - `Rattle.dsp_core.specs.Lemmas.Canon.canon`, `Rattle.dsp_core.specs.Lemmas.SimdLanes64.{simd_op64, simd_mul64, simd_fma64}`
  - `Rattle.dsp_core.specs.Lemmas.{ErrorExamples.fir_mac_fma64_near, ErrorFloats, ErrorLinear, Estimate, Near}` (Regime C `ℝ` forward error toolkit)

## Stage 2 & 3: Proved Rattle Crate & C ABI Bridge (`//kk_kernels:kk_kernels`, `//:libkokkos_kernels_rattle.so`)

All 8 kernels (`base` + `opt` across 4 tracks) live in `//kk_kernels:kk_kernels` (`#![total]`, `proved = True`, **0 axioms**, **0 `unsafe`**, **0 duplicates**) and are exported via `//:kk_bridge` -> `build/libkokkos_kernels_rattle.so` (`o3 = True, whole_program = True`, 140 KB, 8 `kk_rattle_*` C ABI symbols).

| Kernel Pair | Architecture (`base` / `opt`) | Regime | Axioms | `unsafe` | `proved` | Planted-Bug Check | Status |
|---|---|---|---:|---:|---|---|---|
| `spmv_csr_f64_{base,opt}` | 4-way split scalar (`KokkosSparse_spmv_impl.hpp`) / 2x-unrolled `f64x4` FMA + 4-wide cleanup + FMA tail | B (base `0 ULP`) / C (opt `1.776e-15`) | 0 | 0 | `True` (`#![total]`) | Covered by `valid_csr` + exact row specs | **PASS** |
| `batched_gemm_8x8_f64_{base,opt}` | Exact `SerialGemm<NT,NT,Blocked>` / 4x8 `f64x4` FMA register-blocked microkernel (8 `%ymm` accs, 0 spills) | B (base `0 ULP`) / C (opt `1.776e-15`) | 0 | 0 | `True` (`#![total]`) | Covered by exact 8x8 elementwise spec | **PASS** |
| `blas_dot_f64_{base,opt}` | Sequential `sum += x[i]*y[i]` / 4-way `f64x4` SIMD FMA accumulators (16 doubles/iter) + `ℚ` equivalence theorem (`dot_4way_eq_seq_q`) | B (base `0 ULP`) / C (opt `rel=5.976e-15`, `err_vs_ld=1.421e-14`) | 0 | 0 | `True` (`#![total]`) | **1/1 caught RED** (`i+12 -> i+8` rejected by AnTT at `Lib.antt:813`) | **PASS** |
| `blas_axpby_f64_{base,opt}` | Scalar mul+add / 2x-unrolled `f64x4` FMA (8 doubles/iter) + NaN-safe `beta == 0` guard | B (base `0 ULP`) / C (opt `2.220e-16`) | 0 | 0 | `True` (`#![total]`) | Covered by exact lanewise `axpby_fma64` spec | **PASS** |
| `//:kk_bridge` + `//:libkokkos_kernels_rattle.so` | Tier 1 proved C ABI wrapper (`o3=True, whole_program=True`, 8 `kk_rattle_*` symbols) | Tier 1 | 0 | `#[unsafe(no_mangle)]` only | `True` (`#![total]`) | 13/13 C++ FFI parity checks PASS | **PASS** |

- **`objdump -d` Audit (`build/libkokkos_kernels_rattle.so`):**
  - **0 `ud2` instructions** across all 8 exported `kk_rattle_*` wrappers and all 8 `kk_kernels::*` kernel bodies.
  - **207 hardware FMA instructions** (`vfmadd`/`vfmsub`/`vfnmadd`: 144 in `batched_gemm_8x8_f64_opt`, 24 in `blas_axpby_f64_opt`, 15 in `blas_dot_f64_opt`, 24 in `spmv_csr_f64_opt`).
  - **565 `%ymm` vector references**, **8 defined `T kk_rattle_*` symbols**.
- **`dup_scan.py --min 2 --extra rattle_opt`:** **0 DUPLICATE** declarations (previously 5: `u32_at`, `valid_csr`, `dot_seq_q`, `dot_lane4_q`, `dot_4way_eq_seq_q`; all replaced by `dsp_core` re-exports).
- **Additional 0-Axiom `ℚ` Algebraic Linearity & Bilinearity Theorems (`kk_kernels/proofs/Lib.antt`):** `spmv_row_scale_q`, `spmv_row_add_q` (CSR SpMV exact linearity; planted bug in `spmv_row_q` caught RED by AnTT), `dot_seq_scale_l_q`, `dot_seq_add_l_q`, `dot_seq_comm_q`, `axpby_beta_zero_q`, `axpby_comm_q`.
- **Regime C `ℝ` Forward Rounding Error Bounds (`kk_kernels/proofs/Lib.antt`, `Near`/`Estimate`, 0 axioms):**
  - `axpby_elem_near`: `Near (s_a * s_x + s_b * s_y) (2 * ulp binary64 * (s_a * s_x + s_b * s_y)) (add binary64 (mul binary64 alpha x) (mul binary64 beta y)) (real alpha * real x + real beta * real y)` (proved via `Estimate.{add, mul, given, check}` + `linear`). **Planted-bug check caught RED**: cutting factor `2` to `1` (`ulp binary64 * ...`) rejected by AnTT with `NotByTheseFacts` at `kk_kernels/proofs/Lib.antt:987:22`, restored and verified GREEN.
  - `spmv_fma_step_near`: `Near (s_acc + s_a * s_x) (ulp binary64 * (s_acc + s_a * s_x)) (mul_add binary64 a x acc) (real acc + real a * real x)` (composed directly with `dsp_core`'s `fir_mac_fma64_near`).
- **0-Axiom Gate (`rg`):** **0 hits** for `axiom`, `unproved`, `proved = False`.

## Stage 5: Direct C++ FFI Parity & Pinned CPU-0 Multi-Arm Benchmarks

Measured via `taskset -c 0 ./build/test_rattle_ffi --oracle-dir oracle --rounds 25` (5 warmup + 25 timed rounds, median reported; GCC 16.2.1 `-O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off` for `shipped` baseline):

### Oracle Parity Summary

| Kernel | `rattle-base` vs Frozen `ref_*.bin` | `rattle-opt` vs Frozen `ref_*.bin` | Notes |
|---|---|---|---|
| `spmv_csr_f64` | **0.000e+00** (0 ULP, 0 bit diffs) | **1.776e-15** (`max_abs`) | FMA + 2x `f64x4` accumulation |
| `batched_gemm_8x8_f64` | **0.000e+00** (0 ULP, 0 bit diffs) | **1.776e-15** (`max_abs`) | 4x8 `f64x4` FMA microkernel |
| `blas_dot_f64` | **0.000e+00** (0 ULP, 0 bit diffs) | **rel = 5.976e-15** (`max_abs = 4.832e-13`, 34 ULP) | vs 80-bit `long double`: `opt` err `1.421e-14` (**33x more accurate** than sequential `4.690e-13`) |
| `blas_axpby_f64` | **0.000e+00** (0 ULP, 0 bit diffs) | **2.220e-16** (`max_abs`) | NaN-safe `beta == 0.0` overwrite verified PASS |

### Pinned CPU-0 Multi-Arm Timing Table (Median of 25 Rounds)

| Kernel (Workload) | Shipped C++ (GCC 16.2.1) | Rattle-Base FFI | Rattle-Opt FFI (AVX2+FMA) | `Opt / Shipped` | `Opt / Base` |
|---|---:|---:|---:|---:|---:|
| `spmv_csr_f64` (`4096x4096`, `nnz=65536`) | 0.382 ns/nnz (25.02 µs) | 0.369 ns/nnz (24.16 µs) | **0.361 ns/nnz** (23.64 µs) | **1.06x** | **1.02x** |
| `batched_gemm_8x8_f64` (`1024x 8x8x8`) | 111.60 ns/mat (**9.18 GFLOP/s**) | 148.12 ns/mat (6.91 GFLOP/s) | **32.85 ns/mat** (**31.18 GFLOP/s**) | **3.40x** | **4.51x** |
| `blas_dot_f64` (`N=65536`) | 0.586 ns/elem (38.40 µs) | 0.585 ns/elem (38.33 µs) | **0.125 ns/elem** (8.22 µs, ~128 GB/s L2) | **4.67x** | **4.67x** |
| `blas_axpby_f64` (`N=65536`) | 0.182 ns/elem (11.90 µs) | 0.201 ns/elem (13.21 µs) | **0.194 ns/elem** (12.69 µs, ~124 GB/s L2/L3) | **0.94x** | **1.04x** |

## Verification Gate

- `rattle_opt/scripts/check.sh`: **5/5 gates PASSED (`exit 0`)** covering Bazel formal proofs + tests (`--nocache_test_results`), shared library build (`syms=8, fma=207, ymm=565`), 0-axiom/0-unsafe/0-duplicate audits, `objdump -d` 0-`ud2` (17 functions), oracle SHA-256 integrity (17 files), and pinned CPU-0 C++ FFI parity & benchmark.
