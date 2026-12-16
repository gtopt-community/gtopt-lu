#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# gen_cuopt_workloads.sh: the crossover basis matrices NVIDIA cuOpt
# factors on the public LPs of tools/literature/catalog.py, after PDLP
# (--method 1) and after its barrier (--method 3).
#
#   tools/literature/gen_cuopt_workloads.sh [--tier T1|T2] [--jobs N]
#
# Needs a cuOpt build whose crossover writes its factorizations
# (CUOPT_XO_DUMP_DIR / CUOPT_XO_DUMP_AT: B = A(:, basic_list) of cuOpt's
# own LP, Matrix Market, plus its LU permutations): $CUOPT_LIB (the
# patched libcuopt_mathopt.so) next to the libraries of $CUOPT_PREFIX.
# The script copies cuopt_cli and the libraries into a private prefix
# (the shared install is never touched), with every prototype knob of
# that build set to the release code path (CUOPT_XO_FIX_RATIO=0,
# REPAIR=0, SPARSE=0, ADAPTIVE=0).  cuOpt's dual simplex and its barrier
# (cuDSS) systems are not dumped by that build: the equivalent workloads
# are the HiGHS ones of gen_workloads.sh.
#
# MPS input comes from tools/literature/highs_workload (mode write_mps),
# output goes to $GTLU_WORKLOAD_DIR/cuopt (never into the tree) with
# records.json for build_corpus.py.

set -euo pipefail
ulimit -c unlimited

root=$(git -C "$(dirname "$0")/../.." rev-parse --show-toplevel)
tier=T1
jobs=2
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tier) tier=$2; shift 2 ;;
    --jobs) jobs=$2; shift 2 ;;
    -h|--help) sed -n '3,24p' "$0"; exit 0 ;;
    *) echo "gen_cuopt_workloads: unknown argument $1" >&2; exit 2 ;;
  esac
done

cuopt_src=${CUOPT_SRC:-${TMPDIR:-$HOME/tmp}/cuopt-src}
cuopt_prefix=${CUOPT_PREFIX:-$cuopt_src/install}
cuopt_lib=${CUOPT_LIB:-$cuopt_src/libcuopt_mathopt.so.patched}
highs_prefix=${HIGHS_DUMP_PREFIX:-$HOME/opt/highs-dump-scratch}
fetch=${GTLU_LITERATURE_FETCH_DIR:-$HOME/data/fuentes}
out=${GTLU_WORKLOAD_DIR:-$HOME/data/fuentes/gtlu_workloads}/cuopt
work=${GTLU_CUOPT_WORK:-${TMPDIR:-$HOME/tmp}/gtlu-cuopt}
mkdir -p "$work/bin" "$work/lib" "$out"

# private copy of cuOpt with the dumping library
if [[ ! -x "$work/bin/cuopt_cli" ]]; then
  cp -p "$cuopt_prefix/bin/cuopt_cli" "$work/bin/"
  cp -p "$cuopt_prefix"/lib/*.so* "$work/lib/"
  cp -p "$cuopt_lib" "$work/lib/libcuopt_mathopt.so"
fi
if ! grep -q CUOPT_XO_DUMP_DIR "$work/lib/libcuopt_mathopt.so"; then
  echo "gen_cuopt_workloads: $cuopt_lib has no crossover dump hook" >&2
  exit 1
fi
drv=$work/highs_workload
if [[ ! -x "$drv" || "$root/tools/literature/highs_workload.cpp" -nt "$drv" ]]; then
  "${CXX:-g++-15}" -std=c++20 -O2 -I"$highs_prefix/include/highs" \
    "$root/tools/literature/highs_workload.cpp" -L"$highs_prefix/lib" \
    -lhighs -Wl,-rpath,"$highs_prefix/lib" -o "$drv"
fi

plan=$work/plan.txt
python3 -I - "$root/tools/literature" "$fetch" "$tier" >"$plan" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1])
import catalog
fetch, tier = sys.argv[2], sys.argv[3]
rank = {"T0": 0, "T1": 1, "T2": 2}
for name, t in catalog.LPNETLIB:
    if 1 <= rank[t] <= rank[tier]:
        print(f"{name} {fetch}/suitesparse/LPnetlib/{name}/{name} {t} lp_netlib suitesparse")
if rank[tier] >= 2:
    for name, _url in catalog.MITTELMANN:
        print(f"mittelmann_{name} {fetch}/mittelmann_lp/{name}/{name}.mps T2 lp_mittelmann mittelmann")
EOF

run_one() {
  local name=$1 model=$2 t=$3 family=$4 source=$5 method=$6
  local tag=pdlp
  [[ $method == 3 ]] && tag=barrier
  local run=$work/runs/$name/$tag
  rm -rf "$run"
  mkdir -p "$run/dump"
  "$drv" write_mps "$model" "$run" >"$run/mps.log" 2>&1
  CUOPT_XO_DUMP_DIR=$run/dump \
    CUOPT_XO_DUMP_AT=${CUOPT_XO_DUMP_AT:-1,2,3,5,10,20,50,100,200,500} \
    CUOPT_XO_FACTLOG=1 CUOPT_XO_FIX_RATIO=0 CUOPT_XO_REPAIR=0 \
    CUOPT_XO_SPARSE=0 CUOPT_XO_ADAPTIVE=0 \
    "$work/bin/cuopt_cli" "$run/model.mps" --method "$method" \
    --crossover 1 --num-cpu-threads 4 --log-to-console 1 >"$run/cuopt.log" 2>&1 \
    || echo "gen_cuopt_workloads: $name $tag rc=$?" >&2
  python3 -I - "$run" "$out" "$name/$tag" "$t" "$family" "$source" <<'EOF'
import json, re, shutil, sys
from pathlib import Path
run, out, name, tier, family, source = sys.argv[1:7]
run, out = Path(run), Path(out)
dumps = sorted(
    (run / "dump").glob("B_*.mtx"), key=lambda p: int(p.stem.split("_")[1])
)
recs = []
if dumps:
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    for f in dumps:
        shutil.copyfile(f, d / f.name)
        perm = f.with_suffix(".perm")
        if perm.exists():
            shutil.copyfile(perm, d / perm.name)
    log = (run / "cuopt.log").read_text(encoding="utf-8", errors="replace")
    nfact = len(re.findall(r"XO_FACT k=", log))
    pfx = "${GTLU_WORKLOAD_DIR}/cuopt/" + name
    recs.append({
        "name": f"cuopt/{name}/crossover_seq",
        "path": f"{pfx}/{dumps[0].name}",
        "sequence": [f"{pfx}/{p.name}" for p in dumps[1:]],
        "tier": tier,
        "family": family,
        "kind": "lp_basis_seq",
        "variant": "scaled",
        "tags": ["crossover_basis", "cuopt"],
        "solver": "cuopt",
        "workload": "crossover after " + name.rsplit("/", 1)[1],
        "source": source,
        "crossover_factorizations": nfact,
        "note": "cuOpt's own LP (presolved, slack columns appended); "
                "B_k.perm holds cuOpt's LU row / column order",
    })
(run / "records.json").write_text(json.dumps(recs, indent=1) + "\n", encoding="utf-8")
print(f"done {name}: {len(dumps)} bases")
EOF
}
export -f run_one
export work out drv

while read -r name model t family source; do
  for method in 1 3; do
    printf '%s\n' "$name $model $t $family $source $method"
  done
done <"$plan" | xargs -P "$jobs" -L 1 bash -c 'run_one "$@"' _

python3 -I - "$work" "$out" <<'EOF'
import json, sys
from pathlib import Path
work, out = Path(sys.argv[1]), Path(sys.argv[2])
recs = []
for f in sorted(work.glob("runs/*/*/records.json")):
    recs += json.loads(f.read_text(encoding="utf-8"))
(out / "records.json").write_text(json.dumps(recs, indent=1) + "\n", encoding="utf-8")
print(f"cuopt records: {len(recs)}")
EOF
