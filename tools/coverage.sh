#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# Line and branch coverage of gtopt-lu (clang source-based, llvm-cov).
#
#   tools/coverage.sh [-B build-dir] [--no-gate] [-- extra cmake args]
#
# Configures (GTLU_COVERAGE=ON, clang), builds, runs every test, merges
# the raw profiles and prints the per-file report of src/ + include/gtlu;
# writes an HTML report to <build-dir>/coverage/html/index.html and the
# summary to <build-dir>/coverage/summary.txt.  The gate (default on):
# lines >= GTLU_COV_LINES (90) % and branches >= GTLU_COV_BRANCHES (80) %
# over src/ + include/gtlu; exit 1 below it.
#
# Environment: CXX (default clang++-22, else clang++), LLVM_PROFDATA /
# LLVM_COV (default: the ones next to the compiler's version),
# GTLU_COV_LINES, GTLU_COV_BRANCHES, JOBS.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build="${here}/build-coverage"
gate=1
extra=()
while (($#)); do
  case "$1" in
    -B) build="$2"; shift 2 ;;
    --no-gate) gate=0; shift ;;
    --) shift; extra=("$@"); break ;;
    -h|--help) sed -n '3,17p' "$0"; exit 0 ;;
    *) echo "coverage.sh: unknown argument '$1'" >&2; exit 2 ;;
  esac
done

if [[ -z "${CXX:-}" ]]; then
  if command -v clang++-22 >/dev/null; then CXX=clang++-22; else CXX=clang++; fi
fi
ver="$("${CXX}" --version | sed -n 's/.*clang version \([0-9]*\).*/\1/p' | head -1)"
pick() {  # pick <tool>: <tool>-<ver>, else <tool>
  if command -v "$1-${ver}" >/dev/null; then echo "$1-${ver}"; else echo "$1"; fi
}
LLVM_PROFDATA="${LLVM_PROFDATA:-$(pick llvm-profdata)}"
LLVM_COV="${LLVM_COV:-$(pick llvm-cov)}"
min_lines="${GTLU_COV_LINES:-90}"
min_branches="${GTLU_COV_BRANCHES:-80}"
jobs="${JOBS:-$(nproc)}"

launcher=()
if command -v ccache >/dev/null; then
  launcher=(-DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
fi
generator=()
if command -v ninja >/dev/null; then generator=(-G Ninja); fi

cmake -S "${here}" -B "${build}" "${generator[@]}" \
  -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER="${CXX}" "${launcher[@]}" \
  -DGTLU_COVERAGE=ON -DGTLU_BUILD_TESTS=ON "${extra[@]}"
cmake --build "${build}" -j "${jobs}"

out="${build}/coverage"
rm -rf "${out}"
mkdir -p "${out}/raw"
ulimit -c unlimited
LLVM_PROFILE_FILE="${out}/raw/%p-%m.profraw" \
  ctest --test-dir "${build}" --output-on-failure -j "${jobs}"
"${LLVM_PROFDATA}" merge -sparse "${out}"/raw/*.profraw -o "${out}/gtlu.profdata"

# every test executable registered with ctest carries coverage
mapfile -t exes < <(ctest --test-dir "${build}" --show-only=json-v1 \
  | python3 -c 'import json,sys
for t in json.load(sys.stdin)["tests"]:
    print(t["command"][0])' | sort -u)
objects=("${exes[0]}")
for e in "${exes[@]:1}"; do objects+=(-object "$e"); done
sources=("${here}/src" "${here}/include/gtlu")

"${LLVM_COV}" report "${objects[@]}" -instr-profile="${out}/gtlu.profdata" \
  -show-branch-summary -show-region-summary=false \
  "${sources[@]}" | tee "${out}/summary.txt"
"${LLVM_COV}" show "${objects[@]}" -instr-profile="${out}/gtlu.profdata" \
  -format=html -show-branches=count -show-line-counts-or-regions \
  -output-dir="${out}/html" "${sources[@]}" >/dev/null
"${LLVM_COV}" export "${objects[@]}" -instr-profile="${out}/gtlu.profdata" \
  -summary-only "${sources[@]}" >"${out}/summary.json"
echo "HTML report: ${out}/html/index.html"

python3 - "${out}/summary.json" "${min_lines}" "${min_branches}" "${gate}" <<'PY'
import json
import sys

path, min_lines, min_branches, gate = sys.argv[1:]
totals = json.load(open(path, encoding="utf-8"))["data"][0]["totals"]
lines = totals["lines"]["percent"]
branches = totals["branches"]["percent"]
ok = lines >= float(min_lines) and branches >= float(min_branches)
print(
    f"gtopt-lu coverage: lines {lines:.2f} % (gate {min_lines}), "
    f"branches {branches:.2f} % (gate {min_branches}): "
    + ("OK" if ok else "BELOW THE GATE")
)
sys.exit(0 if ok or gate == "0" else 1)
PY
