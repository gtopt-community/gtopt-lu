#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run gtlu_compare over matrix indexes and basis paths.

Every (matrix, implementation, order) runs in its own process, pinned to
one core (taskset), single-threaded libraries (OMP / MKL / OpenBLAS = 1).
Runs are interleaved: `--rounds R` passes over the implementations of a
matrix, each pass in a different order (rotated), `--reps` repetitions
per process; the report pools the repetitions of all rounds.  Results go
to OUT/raw/*.json (one record per process) and OUT/manifest.json; they
are private (never commit them).

    compare_run.py lu --bin BUILD/gtlu_compare --out DIR \\
        --index real:/path/real/index.json --tiers T0,T1 --cores 36,37

Indexes (`--index NAME:FILE[:BASE]`, repeatable): the real-case bundle,
the staging corpus, the literature corpus (paths may hold
${GTLU_LITERATURE_DIR}); BASE defaults to the index's directory.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# kind -> report family; None: not a factorisation target (skipped)
FAMILY_OF_KIND = {
    "jacobian_ac": "ac_jacobian",
    "dae_newton": "dae",
    "b_ptdf": "dc_b",
    "dc_b": "dc_b",
    "lp_basis": "lp_basis",
    "lp_basis_presolved": "lp_basis",
    "lp_basis_seq": "lp_basis",
    "kkt_normal": "kkt_spd",
    "normal_eq": "kkt_spd",
    "kkt_augmented": "kkt_indef",
    "kkt": "kkt_indef",
    "ptdf": None,
}
FAMILY_OF_LIT = {
    "circuit": "lit_circuit",
    "chemical_process": "lit_chemical",
    "cfd_pivoting": "lit_cfd",
    "hard_pivoting": "lit_hard",
    "economic": "lit_economic",
    "power_opf": "lit_power",
    "kkt_saddle": "kkt_indef",
    "spd_structural": "spd",
    "lp_basis_harwell": "lp_basis",
}
SPD_FAMILIES = {"dc_b", "kkt_spd", "spd"}
SYM_FAMILIES = SPD_FAMILIES | {"kkt_indef"}

GENERAL_IMPLS = [
    "gtlu",
    "gtlu_static",
    "klu",
    "umfpack",
    "superlu",
    "eigen",
    "eigen_natural",
    "mumps",
    "pardiso",
    "hfactor",
    "basiclu",
    "coin",
]
SYM_IMPLS = ["cholmod", "hipo", "mumps_sym", "pardiso_sym", "gtlu_chol", "gtlu_ldlt"]


def matrix_entries(spec: str, tiers: set[str]) -> list[dict]:
    """The entries of one index, with absolute paths and a family."""
    parts = spec.split(":")
    name, file = parts[0], Path(parts[1]).expanduser()
    base = Path(parts[2]).expanduser() if len(parts) > 2 else file.parent
    lit_dir = os.environ.get(
        "GTLU_LITERATURE_DIR", str(Path("~/data/fuentes").expanduser())
    )
    data = json.loads(file.read_text(encoding="utf-8"))
    out = []
    for e in data["matrices"]:
        if e.get("kept") is False or e.get("tier") not in tiers:
            continue
        kind = e.get("kind", "")
        if kind == "literature":
            fam = FAMILY_OF_LIT.get(e.get("family", ""))
        else:
            fam = FAMILY_OF_KIND.get(kind)
        if e.get("family") == "lp_basis_harwell":
            fam = "lp_basis"
        if fam is None:
            continue
        path = e["path"].replace("${GTLU_LITERATURE_DIR}", lit_dir)
        p = Path(path)
        if not p.is_absolute():
            p = base / p
        mname = e.get("name") or p.stem
        if fam == "dc_b" and "Bbus" in mname:
            continue  # the grounded Laplacian is singular by construction
        out.append(
            {
                "key": f"{name}/{mname}",
                "path": str(p),
                "family": fam,
                "kind": kind,
                "tier": e.get("tier"),
                "variant": e.get("variant"),
                "tags": e.get("tags"),
                "spd": fam in SPD_FAMILIES,
            }
        )
    return out


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def run_one(cmd: list[str], core: int, out: Path) -> None:
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    full = ["taskset", "-c", str(core), *cmd, "--json", str(out)]
    # core dumps on (project rule); no time limit on compute
    res = subprocess.run(
        ["bash", "-c", 'ulimit -c unlimited; exec "$@"', "run", *full],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not out.exists():
        rec = {
            "status": "crashed",
            "returncode": res.returncode,
            "stderr": res.stderr[-2000:],
            "cmd": full,
        }
        out.write_text(json.dumps(rec, indent=1), encoding="utf-8")


def lu_jobs(args, entries: list[dict]) -> list[tuple[list[str], Path]]:
    bins = dict(b.split("=", 1) for b in args.impl_bin) if args.impl_bin else {}
    impls = args.impls.split(",") if args.impls else GENERAL_IMPLS + SYM_IMPLS
    orders = args.orders.split(",")
    jobs = []
    for e in entries:
        mdir = args.out / "raw" / safe(e["key"])
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "_matrix.json").write_text(json.dumps(e, indent=1), encoding="utf-8")
        sym = e["family"] in SYM_FAMILIES
        cand = [i for i in impls if sym or i not in SYM_IMPLS]
        for r in range(args.rounds):
            k = r % max(1, len(cand))
            rotated = cand[k:] + cand[:k]
            if r % 2 == 1:
                rotated.reverse()
            for impl in rotated:
                for order in orders:
                    cmd = [
                        bins.get(impl, args.bin),
                        "lu",
                        "--impl",
                        impl,
                        "--matrix",
                        e["path"],
                        "--order",
                        order,
                        "--reps",
                        str(args.reps),
                        "--warmup",
                        str(args.warmup),
                    ]
                    if e["spd"]:
                        cmd.append("--spd")
                    out = (
                        args.out / "raw" / safe(e["key"]) / f"{impl}-{order}-r{r}.json"
                    )
                    jobs.append((cmd, out))
    return jobs


def basis_jobs(args) -> list[tuple[list[str], Path]]:
    bins = dict(b.split("=", 1) for b in args.impl_bin) if args.impl_bin else {}
    impls = args.impls.split(",")
    jobs = []
    for pf in args.paths:
        p = Path(pf)
        for r in range(args.rounds):
            order = impls if r % 2 == 0 else list(reversed(impls))
            for impl in order:
                cmd = [
                    bins.get(impl, args.bin),
                    "basis",
                    "--impl",
                    impl,
                    "--path",
                    str(p),
                    "--limit",
                    str(args.limit),
                    "--rhs",
                    str(args.rhs),
                    "--check",
                    str(args.check),
                ]
                out = (
                    args.out
                    / "raw"
                    / safe(p.parent.name + "_" + p.stem)
                    / f"{impl}-r{r}.json"
                )
                jobs.append((cmd, out))
    return jobs


def execute(args, jobs: list[tuple[list[str], Path]]) -> None:
    cores = [int(c) for c in args.cores.split(",")]
    todo = [(c, o) for c, o in jobs if args.force or not o.exists()]
    print(f"{len(jobs)} runs, {len(todo)} to do, cores {cores}", flush=True)
    for _, o in todo:
        o.parent.mkdir(parents=True, exist_ok=True)
    free = list(cores)
    done = 0
    with cf.ThreadPoolExecutor(max_workers=len(cores)) as pool:
        pending: dict[cf.Future, int] = {}
        it = iter(todo)
        while True:
            while free:
                try:
                    cmd, out = next(it)
                except StopIteration:
                    break
                core = free.pop()
                pending[pool.submit(run_one, cmd, core, out)] = core
            if not pending:
                break
            fin, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for f in fin:
                free.append(pending.pop(f))
                f.result()
                done += 1
                if done % 200 == 0:
                    print(f"  {done}/{len(todo)}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["lu", "basis"])
    ap.add_argument("--bin", required=True, help="default gtlu_compare")
    ap.add_argument(
        "--impl-bin",
        action="append",
        help="IMPL=BIN: another gtlu_compare build for one implementation",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--index", action="append", default=[])
    ap.add_argument("--tiers", default="T0,T1")
    ap.add_argument("--families", default="")
    ap.add_argument("--match", default="", help="regex on the matrix key")
    ap.add_argument("--impls", default="")
    ap.add_argument("--orders", default="own,gtlu")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--cores", default="39")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--paths", nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--rhs", type=int, default=1)
    ap.add_argument("--check", type=int, default=50)
    ap.add_argument("--list", action="store_true", help="print the jobs only")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "lu":
        tiers = set(args.tiers.split(","))
        entries = [e for spec in args.index for e in matrix_entries(spec, tiers)]
        if args.families:
            fams = set(args.families.split(","))
            entries = [e for e in entries if e["family"] in fams]
        if args.match:
            entries = [e for e in entries if re.search(args.match, e["key"])]
        man = args.out / "manifest.json"
        old = json.loads(man.read_text(encoding="utf-8")) if man.exists() else {}
        old.update({e["key"]: e for e in entries})
        man.write_text(json.dumps(old, indent=1), encoding="utf-8")
        jobs = lu_jobs(args, entries)
    else:
        jobs = basis_jobs(args)
    if args.list:
        for cmd, out in jobs:
            print(" ".join(cmd), "->", out)
        return 0
    execute(args, jobs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
