#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#
# Reproducible end-to-end verification gate for kokkos-kernels Rattlecage (`rattle_opt/`).
set -euo pipefail

KRO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RATTLE_DSP="${RATTLE_DSP:-$HOME/rattle}"
CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"
ROUNDS="${ROUNDS:-25}"

echo "=== [1/5] Bazel 0-axiom formal proof, test, and shared library build ==="
cd "$KRO"
mkdir -p "$KRO/build"
if [ -f "$KRO/oracle/gen_oracle.cpp" ] && [ -f "$KRO/oracle/SHA256SUMS.txt" ]; then
  MISSING_ORACLE=0
  while read -r _ fname; do
    if [ -n "$fname" ] && [ ! -f "$KRO/oracle/$fname" ]; then
      MISSING_ORACLE=1
      break
    fi
  done < "$KRO/oracle/SHA256SUMS.txt"
  if [ "$MISSING_ORACLE" -eq 1 ]; then
    echo "Generating missing oracle fixtures from oracle/gen_oracle.cpp..."
    g++ -O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off \
        "$KRO/oracle/gen_oracle.cpp" -lm -o "$KRO/build/gen_oracle"
    "$KRO/build/gen_oracle" "$KRO/oracle"
  fi
fi
bazel test --override_module=rattle="$RATTLE_DSP/rattle" --override_module=rattle_dsp_proofs="$RATTLE_DSP/proofs" --disk_cache="$CACHE" --nocache_test_results //kk_kernels:all
bazel build --override_module=rattle="$RATTLE_DSP/rattle" --override_module=rattle_dsp_proofs="$RATTLE_DSP/proofs" --disk_cache="$CACHE" //:kk_bridge //:libkokkos_kernels_rattle.so
mkdir -p "$KRO/build"
cp -f "$KRO/bazel-bin/libkokkos_kernels_rattle.so" "$KRO/build/libkokkos_kernels_rattle.so"

echo "=== [2/5] 0-axiom, 0-unsafe (kk_kernels), and dup_scan.py audit ==="
if rg -n '^\s*axiom\b|\bunproved\b|proved\s*=\s*False' \
    "$KRO/kk_kernels" "$KRO/src" "$KRO/proofs" "$KRO/BUILD.bazel"; then
  echo "ERROR: Found axiom/unproved/proved=False!" >&2
  exit 1
fi
if rg -n '^\s*[^/]*\bunsafe\b' "$KRO/kk_kernels/src"; then
  echo "ERROR: Found unsafe code in kk_kernels!" >&2
  exit 1
fi
DUP_OUT="$(python3 "$RATTLE_DSP/docs/dsp/tools/dup_scan.py" --min 2 --extra "$KRO")"
if echo "$DUP_OUT" | grep -q "DUPLICATE"; then
  echo "$DUP_OUT" >&2
  exit 1
fi
echo "0-axiom, 0-unsafe, and 0-duplicate gates PASSED."

echo "=== [3/5] objdump -d & symbol audit on build/libkokkos_kernels_rattle.so ==="
FMA_CNT="$(objdump -d "$KRO/build/libkokkos_kernels_rattle.so" | grep -c 'vfmadd\|vfmsub\|vfnmadd' || true)"
YMM_CNT="$(objdump -d "$KRO/build/libkokkos_kernels_rattle.so" | grep -c '%ymm' || true)"
SYM_CNT="$(nm -D --defined-only "$KRO/build/libkokkos_kernels_rattle.so" | grep -c ' T kk_rattle_' || true)"
python3 - "$KRO/build/libkokkos_kernels_rattle.so" <<'PY'
import re, subprocess, sys
out = subprocess.check_output(["objdump", "-d", sys.argv[1]], text=True)
funcs = {}
cur = None
for line in out.splitlines():
    m = re.match(r"^[0-9a-f]+ <([^>]+)>:", line)
    if m:
        cur = m.group(1)
        funcs[cur] = []
    elif cur is not None:
        funcs[cur].append(line)
checked = 0
for name in sorted(k for k in funcs if k.startswith("kk_rattle_") or k.startswith("kk_kernels::")):
    ud2 = sum(1 for l in funcs[name] if "\tud2" in l or " ud2" in l)
    if ud2 != 0:
        print(f"ERROR: Found {ud2} ud2 instructions in {name}!", file=sys.stderr)
        sys.exit(1)
    checked += 1
if checked < 16:
    print(f"ERROR: Expected >= 16 kk_rattle_*/kk_kernels::* symbols, saw {checked}", file=sys.stderr)
    sys.exit(1)
print(f"0-ud2 audit PASSED across {checked} functions.")
PY
if [ "$SYM_CNT" -ne 8 ] || [ "$FMA_CNT" -lt 150 ] || [ "$YMM_CNT" -lt 400 ]; then
  echo "ERROR: Unexpected SIMD/FMA/symbol count (syms=$SYM_CNT, fma=$FMA_CNT, ymm=$YMM_CNT)" >&2
  exit 1
fi
echo "libkokkos_kernels_rattle.so SIMD audit PASSED (syms=$SYM_CNT, fma=$FMA_CNT, ymm=$YMM_CNT)."

echo "=== [4/5] Frozen oracle SHA-256 integrity check ==="
(cd "$KRO/oracle" && sha256sum -c SHA256SUMS.txt >/dev/null)
echo "Oracle SHA256SUMS (17 files) PASSED."

echo "=== [5/5] Direct C++ <-> libkokkos_kernels_rattle.so FFI parity & pinned CPU-0 benchmark ==="
g++ -O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
    -I"$KRO/include" \
    "$KRO/c_harness/test_rattle_ffi.cpp" \
    -L"$KRO/build" -Wl,-rpath,"$KRO/build" -lkokkos_kernels_rattle -lm \
    -o "$KRO/build/test_rattle_ffi"
taskset -c 0 "$KRO/build/test_rattle_ffi" --oracle-dir "$KRO/oracle" --rounds "$ROUNDS"

echo "=== ALL 5 KOKKOS-KERNELS RATTLECAGE GATES PASSED ==="
