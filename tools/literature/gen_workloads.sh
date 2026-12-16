#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# gen_workloads.sh: the matrices HiGHS factors on the public LP / MIP
# instances of tools/literature/catalog.py (simplex INVERT bases + column
# replacements, IPX normal equations + basis preconditioners, HiPO
# augmented / normal systems, PDLP -> crossover bases, MIP node LPs).
#
#   tools/literature/gen_workloads.sh [--tier T0|T1|T2] [--jobs N]
#                                     [--only NAME]
#
# Needs a HiGHS built with the linear-system dump hook (a private
# experiment branch of the HiGHS fork: util/HighsLuDump.h, env
# HIGHS_LU_DUMP_DIR) installed at $HIGHS_DUMP_PREFIX (default
# ~/opt/highs-dump-scratch), and the fetched sources
# (tools/literature/fetch_corpus.py --tier T2).
#
# Output: T0 into test/data/literature/workloads (bundled: the LPs are
# SuiteSparse LPnetlib, CC-BY 4.0); T1 / T2 into $GTLU_WORKLOAD_DIR
# (default ~/data/fuentes/gtlu_workloads), never into the tree.  Runs
# and dumps go to $GTLU_WORKLOAD_WORK (default
# ${TMPDIR:-~/tmp}/gtlu-workloads).

set -euo pipefail
ulimit -c unlimited

root=$(git -C "$(dirname "$0")/../.." rev-parse --show-toplevel)
tier=T1
jobs=4
only=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tier) tier=$2; shift 2 ;;
    --jobs) jobs=$2; shift 2 ;;
    --only) only=$2; shift 2 ;;
    -h|--help) sed -n '3,22p' "$0"; exit 0 ;;
    *) echo "gen_workloads: unknown argument $1" >&2; exit 2 ;;
  esac
done

prefix=${HIGHS_DUMP_PREFIX:-$HOME/opt/highs-dump-scratch}
fetch=${GTLU_LITERATURE_FETCH_DIR:-$HOME/data/fuentes}
out_ext=${GTLU_WORKLOAD_DIR:-$HOME/data/fuentes/gtlu_workloads}
if [[ -n "${GTLU_WORKLOAD_WORK:-}" ]]; then
  work=$GTLU_WORKLOAD_WORK
else
  work=${TMPDIR:-$HOME/tmp}/gtlu-workloads
fi
mkdir -p "$work" "$out_ext"
out_t0=$root/test/data/literature/workloads

# the driver (reference tool, links HiGHS only)
drv=$work/highs_workload
if [[ ! -x "$drv" || "$root/tools/literature/highs_workload.cpp" -nt "$drv" ]]; then
  "${CXX:-g++-15}" -std=c++20 -O2 -Wall -Wextra \
    -I"$prefix/include/highs" "$root/tools/literature/highs_workload.cpp" \
    -L"$prefix/lib" -lhighs -Wl,-rpath,"$prefix/lib" -o "$drv"
fi

# name source-path tier modes... (one line per instance)
plan=$work/plan.txt
python3 -I - "$root/tools/literature" "$fetch" "$tier" >"$plan" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1])
import catalog
fetch, tier = sys.argv[2], sys.argv[3]
rank = {"T0": 0, "T1": 1, "T2": 2}
modes = {
    "T0": "simplex ipx hipo_as pdlp_crossover",
    "T1": "simplex ipx hipo_as hipo_ne pdlp_crossover",
    "T2": "simplex hipo_as pdlp_crossover",
}
for name, t in catalog.LPNETLIB:
    if rank[t] <= rank[tier]:
        path = f"{fetch}/suitesparse/LPnetlib/{name}/{name}"
        print(f"{name} {path} {t} lp_netlib suitesparse {modes[t]}")
if rank[tier] >= 1:
    for name, use in catalog.MIPLIB:
        path = f"{fetch}/miplib2017/{name}/{name}.mps"
        if use == "mip_nodes":
            print(f"miplib_{name} {path} T1 miplib miplib2017 mip simplex")
        elif rank[tier] >= 2:
            print(f"miplib_{name} {path} T2 miplib miplib2017 {modes['T2']}")
if rank[tier] >= 2:
    for name, _url in catalog.MITTELMANN:
        path = f"{fetch}/mittelmann_lp/{name}/{name}.mps"
        print(f"mittelmann_{name} {path} T2 lp_mittelmann mittelmann {modes['T2']}")
EOF

run_one() {
  local name=$1 model=$2 t=$3 family=$4 source=$5 mode=$6
  local run=$work/$name/$mode
  local dest=$out_ext pfx='${GTLU_WORKLOAD_DIR}'
  if [[ $t == T0 ]]; then dest=$out_t0; pfx=workloads; fi
  rm -rf "$run"
  mkdir -p "$run/dump"
  local node_limit=300
  HIGHS_LU_DUMP_DIR=$run/dump HIGHS_LU_DUMP_MAX=${HIGHS_LU_DUMP_MAX:-4000} \
    "$drv" "$mode" "$model" "$run" "$node_limit" >"$run/driver.log" 2>&1 \
    || echo "gen_workloads: $name $mode driver rc=$? (see $run/driver.log)" >&2
  local extra=()
  if [[ $mode == pdlp_crossover && -d "$model" ]]; then
    extra=(--model-a "$model/$(basename "$model").mtx")
  fi
  python3 -I "$root/tools/literature/workload_to_index.py" "$run/dump" "$dest" \
    "$name/$mode" --mode "$mode" --tier "$t" --family "$family" \
    --source "$source" --prefix "$pfx" --run-dir "$run" \
    --records "$run/records.json" "${extra[@]}" >"$run/convert.log" 2>&1 \
    || echo "gen_workloads: $name $mode convert failed (see $run/convert.log)" >&2
  echo "done $name $mode"
}
export -f run_one
export work out_ext out_t0 drv root

while read -r name model t family source modes; do
  [[ -n "$only" && "$name" != "$only" ]] && continue
  for mode in $modes; do
    printf '%s\n' "$name $model $t $family $source $mode"
  done
done <"$plan" | xargs -P "$jobs" -L 1 bash -c 'run_one "$@"' _

# all records of this tier -> one file per destination
python3 -I - "$work" "$out_t0" "$out_ext" <<'EOF'
import json, sys
from pathlib import Path
work, t0, ext = map(Path, sys.argv[1:4])
recs = {"T0": [], "ext": []}
for f in sorted(work.glob("*/*/records.json")):
    for r in json.loads(f.read_text(encoding="utf-8")):
        recs["T0" if r["tier"] == "T0" and not r["path"].startswith("$") else "ext"].append(r)
t0.mkdir(parents=True, exist_ok=True)
(t0 / "records.json").write_text(json.dumps(recs["T0"], indent=1) + "\n", encoding="utf-8")
(ext / "records.json").write_text(json.dumps(recs["ext"], indent=1) + "\n", encoding="utf-8")
print(f"records: T0 {len(recs['T0'])}, fetched tiers {len(recs['ext'])}")
EOF
