#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# bench_run.sh: A/B benchmark of two gtopt-lu revisions (docs/benchmarks.md).
#
#   tools/bench_run.sh [--base REF] [--cand REF|WORKTREE] [--suite T0|T1|T2]
#                      [--rounds N] [--reps N] [--cpu LIST] [--backend LIST]
#                      [--harness REF] [--out DIR] [--no-perf]
#                      [-- extra gtlu_bench arguments]
#
# Both revisions are exported (git archive; WORKTREE = the tracked and
# untracked-but-not-ignored files of this checkout) and built with ONE
# harness: bench/ of --harness (default: the candidate) as a standalone
# project with GTLU_SOURCE_DIR = the revision, Release -O3 -g, frame
# pointers, ccache.  The runs are interleaved, ABAB in odd rounds and BABA
# in even ones, pinned with taskset, each under `perf stat` when perf is
# there.  Stability and perturbation records are deterministic: round 1
# runs them, later rounds measure speed only.  Then tools/bench_compare.py
# compares the pooled samples; its exit code is this script's.
#
# Results are private: they go to $GTLU_BENCH_RESULTS (default
# ~/tmp/gtlu-bench-results)/<date>-<cand sha>/, never into the tree.
# Builds go to $GTLU_BENCH_WORK (default ${TMPDIR:-~/tmp}/gtlu-bench).  An A/A run (--base X --cand X)
# must report "no change"; its spread is the noise floor of the host.

set -euo pipefail

root=$(git -C "$(dirname "$0")/.." rev-parse --show-toplevel)
base_ref=origin/master
cand_ref=WORKTREE
harness_ref=""
suite=T0
rounds=10
reps=5
cpu=2
backend=builtin
out=""
use_perf=1
extra=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) base_ref=$2; shift 2 ;;
    --cand) cand_ref=$2; shift 2 ;;
    --harness) harness_ref=$2; shift 2 ;;
    --suite) suite=$2; shift 2 ;;
    --rounds) rounds=$2; shift 2 ;;
    --reps) reps=$2; shift 2 ;;
    --cpu) cpu=$2; shift 2 ;;
    --backend) backend=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    --no-perf) use_perf=0; shift ;;
    --) shift; extra=("$@"); break ;;
    -h|--help) sed -n '3,25p' "$0"; exit 0 ;;
    *) echo "bench_run: unknown argument $1" >&2; exit 2 ;;
  esac
done
harness_ref=${harness_ref:-$cand_ref}
if (( rounds < 1 )); then
  echo "bench_run: --rounds must be >= 1" >&2
  exit 2
fi

if [[ -n "${GTLU_BENCH_WORK:-}" ]]; then
  work=$GTLU_BENCH_WORK
else
  work=${TMPDIR:-$HOME/tmp}/gtlu-bench
fi
mkdir -p "$work"

# rev_id REF: a stable id (the SHA, or worktree-<hash of the diff>)
rev_id() {
  if [[ "$1" == WORKTREE ]]; then
    local h
    h=$( (git -C "$root" rev-parse HEAD; git -C "$root" diff HEAD;
          git -C "$root" ls-files -o --exclude-standard -z \
            | xargs -0 -r cat) | sha256sum | cut -c1-12)
    echo "worktree-$h"
  else
    git -C "$root" rev-parse --short=12 "$1^{commit}"
  fi
}

# export REF DIR
export_rev() {
  local ref=$1 dir=$2
  [[ -f "$dir/CMakeLists.txt" ]] && return 0
  mkdir -p "$dir"
  if [[ "$ref" == WORKTREE ]]; then
    (cd "$root" && git ls-files -co --exclude-standard -z \
      | tar --null -T - -cf -) | tar -xf - -C "$dir"
  else
    git -C "$root" archive "$ref" | tar -xf - -C "$dir"
  fi
}

compiler=${CXX:-$(command -v g++-15 || command -v g++)}
launcher=()
command -v ccache >/dev/null && launcher=(-DCMAKE_CXX_COMPILER_LAUNCHER=ccache)

harness_id=$(rev_id "$harness_ref")
harness_src=$work/src-$harness_id
export_rev "$harness_ref" "$harness_src"

# build ID: the gtlu_bench of revision ID with the harness
build() {
  local src=$work/src-$1 dir=$work/build-$1-h$harness_id
  cmake -S "$harness_src/bench" -B "$dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$compiler" \
    "${launcher[@]}" -DGTLU_SOURCE_DIR="$src" \
    -DCPM_SOURCE_CACHE="${CPM_SOURCE_CACHE:-$work/cpm}" >"$dir.configure.log" 2>&1 \
    || { cat "$dir.configure.log" >&2; return 1; }
  cmake --build "$dir" --target gtlu_bench -j "$(nproc)" >"$dir.build.log" 2>&1 \
    || { tail -40 "$dir.build.log" >&2; return 1; }
  echo "$dir/gtlu_bench"
}

base_id=$(rev_id "$base_ref")
cand_id=$(rev_id "$cand_ref")
export_rev "$base_ref" "$work/src-$base_id"
export_rev "$cand_ref" "$work/src-$cand_id"
bin_a=$(build "$base_id")
bin_b=$(build "$cand_id")

out=${out:-${GTLU_BENCH_RESULTS:-$HOME/tmp/gtlu-bench-results}/$(date +%F)-$cand_id}
mkdir -p "$out/A" "$out/B" "$out/perf"
{
  echo "date:     $(date -Is)"
  echo "host:     $(hostname)"
  echo "kernel:   $(uname -r)"
  echo "cpu:      $(lscpu 2>/dev/null | sed -n 's/^Model name: *//p')"
  echo "pinned:   $cpu"
  echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a)"
  echo "compiler: $($compiler --version | head -1)"
  echo "base:     $base_ref ($base_id)"
  echo "cand:     $cand_ref ($cand_id)"
  echo "harness:  $harness_ref ($harness_id)"
  echo "suite:    $suite, rounds $rounds x reps $reps, backend $backend"
  echo "extra:    ${extra[*]:-}"
} >"$out/meta.txt"

perf_ok=0
if (( use_perf )) && command -v perf >/dev/null \
  && perf stat -e instructions -x, true >/dev/null 2>&1; then
  perf_ok=1
fi

# run SIDE ROUND
run() {
  local side=$1 r=$2 bin label
  if [[ $side == A ]]; then bin=$bin_a; label=$base_id; else bin=$bin_b; label=$cand_id; fi
  local args=(--suite "$suite" --backend "$backend" --reps "$reps"
              --label "$label" --json "$out/$side/r$r.json")
  if (( r > 1 )); then
    args+=(--no-stability --no-perturbation)
  fi
  local cmd=(taskset -c "$cpu" "$bin" "${args[@]}" "${extra[@]}")
  if (( perf_ok )); then
    cmd=(perf stat -x "," -e "instructions,cycles,task-clock"
         -o "$out/perf/$side-r$r.csv" "${cmd[@]}")
  fi
  GTLU_BENCH_INDEX=${GTLU_BENCH_INDEX:-$harness_src/bench/suites/index.json} \
    "${cmd[@]}" >"$out/$side/r$r.log" 2>&1 \
    || { echo "bench_run: $side round $r failed (see $out/$side/r$r.log)" >&2; return 1; }
}

ulimit -c unlimited
for (( r = 1; r <= rounds; ++r )); do
  if (( r % 2 == 1 )); then run A "$r"; run B "$r"; else run B "$r"; run A "$r"; fi
  echo "bench_run: round $r/$rounds done"
done

set +e
python3 "$root/tools/bench_compare.py" --base "$out/A" --cand "$out/B" \
  --json "$out/compare.json" | tee "$out/compare.txt"
rc=${PIPESTATUS[0]}
echo "bench_run: results in $out"
exit "$rc"
