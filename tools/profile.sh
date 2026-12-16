#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# profile.sh: where does gtlu spend its time?  perf profile, flame graph,
# and the top symbols of factor / refactor / solve on one matrix.
#
#   tools/profile.sh [-B build-dir] [--mtx PATH | --grid K] [--op OP]
#                    [--loop N] [--config NAME] [--callgrind] [--out DIR]
#
# Builds gtlu_bench with GTLU_PROFILE (Release -O3 -g, frame pointers,
# asserts off) unless -B points at a build that has it, then for each OP
# (factor | refactor | solve; default: all three) runs
#   gtlu_bench --loop N --op OP ...
# under `perf record -g --call-graph fp` and writes
#   <out>/<op>.perf.data, <op>.report.txt (top 40 self + children),
#   <op>.svg (flame graph, when FlameGraph is installed).
# --callgrind adds an instruction-exact valgrind --tool=callgrind profile
# (slow: use a small --loop).
#
# A matrix the static order cannot factor (an LP basis, say) needs
# --config threshold_btf_md.
# FlameGraph: $FLAMEGRAPH_DIR, else ~/.local/opt/FlameGraph
#   git clone https://github.com/brendangregg/FlameGraph ~/.local/opt/FlameGraph
# Output: $GTLU_PROFILE_RESULTS (default ~/tmp/gtlu-profile)/<date>-<sha>/;
# profiles are results: they never go into the tree.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build="${here}/build-profile"
input=(--grid 200)
ops=(factor refactor solve)
loop=200
config=""
callgrind=0
out=""
while (($#)); do
  case "$1" in
    -B) build="$2"; shift 2 ;;
    --mtx) input=(--mtx "$2"); shift 2 ;;
    --grid) input=(--grid "$2"); shift 2 ;;
    --op) ops=("$2"); shift 2 ;;
    --loop) loop="$2"; shift 2 ;;
    --config) config="$2"; shift 2 ;;
    --callgrind) callgrind=1; shift ;;
    --out) out="$2"; shift 2 ;;
    -h|--help) sed -n '3,25p' "$0"; exit 0 ;;
    *) echo "profile.sh: unknown argument '$1'" >&2; exit 2 ;;
  esac
done

command -v perf >/dev/null || { echo "profile.sh: perf not found" >&2; exit 2; }

if [[ ! -x "${build}/bench/gtlu_bench" ]]; then
  launcher=()
  command -v ccache >/dev/null && launcher=(-DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
  cmake -S "${here}" -B "${build}" -G Ninja -DGTLU_PROFILE=ON \
    -DGTLU_BUILD_TESTS=OFF "${launcher[@]}"
  cmake --build "${build}" --target gtlu_bench -j "$(nproc)"
fi
bench="${build}/bench/gtlu_bench"

sha="$(git -C "${here}" rev-parse --short=12 HEAD 2>/dev/null || echo nogit)"
if ! git -C "${here}" diff --quiet HEAD 2>/dev/null; then sha="${sha}-dirty"; fi
out="${out:-${GTLU_PROFILE_RESULTS:-$HOME/tmp/gtlu-profile}/$(date +%F)-${sha}}"
mkdir -p "${out}"
fg="${FLAMEGRAPH_DIR:-$HOME/.local/opt/FlameGraph}"

extra=()
[[ -n "${config}" ]] && extra=(--config "${config}")

ulimit -c unlimited
for op in "${ops[@]}"; do
  echo "profile.sh: ${op} x ${loop} on ${input[*]}"
  if ! perf record -q -g --call-graph fp -o "${out}/${op}.perf.data" -- \
    "${bench}" "${input[@]}" --loop "${loop}" --op "${op}" "${extra[@]}" \
    >"${out}/${op}.log" 2>&1; then
    echo "profile.sh: ${op} failed:" >&2
    tail -5 "${out}/${op}.log" >&2
    exit 1
  fi
  # symbol lines only, demangled names cut at the argument list
  top() {
    perf report -i "${out}/${op}.perf.data" --stdio --sort symbol "$@" \
      2>/dev/null | grep -E '^ +[0-9]' | sed -E 's/\(anonymous namespace\)/{anon}/g; s/\(.*$//; s/ +$//' \
      | head -40 || true
  }
  {
    echo "== self (>= 0.5 %)"
    top --no-children --percent-limit 0.5
    echo "== gtlu, self + children (>= 2 %)"
    top --children --percent-limit 2 | grep 'gtlu::' || true
  } >"${out}/${op}.report.txt"
  sed -n '1,16p' "${out}/${op}.report.txt"
  if [[ -x "${fg}/flamegraph.pl" ]]; then
    perf script -i "${out}/${op}.perf.data" 2>/dev/null \
      | "${fg}/stackcollapse-perf.pl" \
      | "${fg}/flamegraph.pl" --title "gtlu ${op} (${input[*]})" \
      >"${out}/${op}.svg"
  fi
  if (( callgrind )) && command -v valgrind >/dev/null; then
    valgrind --tool=callgrind --callgrind-out-file="${out}/${op}.callgrind" \
      "${bench}" "${input[@]}" --loop "${loop}" --op "${op}" "${extra[@]}" \
      >/dev/null 2>&1
    callgrind_annotate "${out}/${op}.callgrind" 2>/dev/null | head -40 \
      >"${out}/${op}.callgrind.txt"
  fi
done
echo "profile.sh: results in ${out}"
