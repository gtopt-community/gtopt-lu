#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# bench_literature.sh: gtlu vs KLU vs HiGHS HFactor on the literature
# corpus (reference numbers; docs: test/data/literature/README.md).
#
#   tools/literature/bench_literature.sh [--suite T0|T1|T2] [--reps N]
#                                        [--cpu C] [--out DIR]
#
# Builds tools/literature/ref_bench.cpp (Release -O3 -g, frame pointers)
# against this checkout's gtlu, the system KLU (libsuitesparse-dev) and
# the HiGHS of $HIGHS_PREFIX (default ~/opt/highs-dump-scratch, any HiGHS
# >= 1.16 install with its headers), then runs it pinned to one core
# (taskset -c C, default 2) over the square matrices of the suite:
# T0 = test/data/literature/index.json, T1 / T2 add
# test/data/literature/index_fetch.json (paths through
# GTLU_LITERATURE_DIR, default ~/data/fuentes, and GTLU_WORKLOAD_DIR,
# default ~/data/fuentes/gtlu_workloads; missing files are skipped).
# Sequences contribute their first and last matrix.
#
# The A/B acceptance runs of docs/benchmarks.md use gtlu_bench through
# tools/bench_run.sh; this corpus plugs into them with
#   GTLU_BENCH_INDEX=test/data/literature/index_fetch.json \
#     tools/bench_run.sh --suite T1
# (index schema version 1, the same loader).  KLU and HFactor are only
# linked into ref_bench, never into gtlu.  Results are private: they go
# to $GTLU_BENCH_RESULTS (default ~/tmp/gtlu-bench-results)/literature-
# <date>-<sha>/, never into the tree.

set -euo pipefail
ulimit -c unlimited

root=$(git -C "$(dirname "$0")/../.." rev-parse --show-toplevel)
suite=T0
reps=5
cpu=2
out=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --suite) suite=$2; shift 2 ;;
    --reps) reps=$2; shift 2 ;;
    --cpu) cpu=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    -h|--help) sed -n '3,28p' "$0"; exit 0 ;;
    *) echo "bench_literature: unknown argument $1" >&2; exit 2 ;;
  esac
done

export GTLU_LITERATURE_DIR=${GTLU_LITERATURE_DIR:-$HOME/data/fuentes}
export GTLU_WORKLOAD_DIR=${GTLU_WORKLOAD_DIR:-$HOME/data/fuentes/gtlu_workloads}
highs=${HIGHS_PREFIX:-$HOME/opt/highs-dump-scratch}
work=${GTLU_BENCH_WORK:-${TMPDIR:-$HOME/tmp}/gtlu-bench-literature}
sha=$(git -C "$root" rev-parse --short=12 HEAD)
out=${out:-${GTLU_BENCH_RESULTS:-$HOME/tmp/gtlu-bench-results}/literature-$(date +%F)-$sha}
mkdir -p "$work" "$out"

# gtlu (this checkout) + nlohmann_json through its own CMake, then the tool
cxx=${CXX:-$(command -v g++-15 || command -v g++)}
launcher=()
command -v ccache >/dev/null && launcher=(-DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
cmake -S "$root" -B "$work/gtlu" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$cxx" "${launcher[@]}" \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -g -fno-omit-frame-pointer -DNDEBUG" \
  -DGTLU_BUILD_TESTS=ON -DGTLU_INSTALL=OFF >"$work/configure.log" 2>&1
cmake --build "$work/gtlu" --target gtlu gtlu_tests -j "$(nproc)" >"$work/build.log" 2>&1
json_inc=$(sed -n 's/^\(CPM_PACKAGE_\)\{0,1\}nlohmann_json_SOURCE_DIR:[A-Z]*=//p' \
  "$work/gtlu/CMakeCache.txt" | head -1)
if [[ -z "$json_inc" ]]; then
  json_inc=$(find "${CPM_SOURCE_CACHE:-$HOME/.cache/CPM}" -path '*nlohmann_json*/include' -maxdepth 4 | head -1)
fi
"$cxx" -std=c++26 -O3 -g -fno-omit-frame-pointer -DNDEBUG \
  -I"$root/include" -isystem "$json_inc/include" -isystem "$json_inc" \
  -isystem /usr/include/suitesparse -isystem "$highs/include/highs" \
  "$root/tools/literature/ref_bench.cpp" -o "$work/ref_bench" \
  "$work/gtlu/libgtlu.a" -lklu -L"$highs/lib" -lhighs \
  -Wl,-rpath,"$highs/lib" -lpthread

# the matrix list of the suite (square files only; ref_bench skips others)
list=$out/matrices.txt
python3 -I - "$root/test/data/literature" "$suite" >"$list" <<'EOF'
import json, os, sys
from pathlib import Path
base, suite = Path(sys.argv[1]), sys.argv[2]
rank = {"T0": 0, "T1": 1, "T2": 2}
files = [base / "index.json"]
if rank[suite] >= 1:
    files.append(base / "index_fetch.json")
def expand(p):
    p = os.path.expandvars(p)
    return p if os.path.isabs(p) else str(base / p)
for f in files:
    if not f.exists():
        continue
    for e in json.loads(f.read_text(encoding="utf-8"))["matrices"]:
        if rank.get(e.get("tier", "T0"), 9) > rank[suite]:
            continue
        paths = [e["path"]] + e.get("sequence", [])[-1:]
        for p in paths:
            q = expand(p)
            if os.path.exists(q):
                print(q)
EOF
{
  echo "date:     $(date -Is)"
  echo "host:     $(hostname)"
  echo "cpu:      $(lscpu 2>/dev/null | sed -n 's/^Model name: *//p')"
  echo "pinned:   $cpu"
  echo "load:     $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "compiler: $($cxx --version | head -1)"
  echo "suite:    $suite, reps $reps, $(wc -l <"$list") matrices"
  echo "gtlu:     $sha"
} >"$out/meta.txt"
taskset -c "$cpu" "$work/ref_bench" --reps "$reps" --list "$list" \
  --json "$out/ref_bench.json" >"$out/ref_bench.txt"
echo "bench_literature: $(wc -l <"$out/ref_bench.txt") lines in $out"
