#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run gtlu_eig_bench over an eigen index.json and write a JSON report.

Index entries: {"name", "tier", "kind": "eig" | "geig", "shifts": [[re, im]],
"nev", "abscissa"?, "j"?, "e"?}.  "j" / "e" are Matrix Market files
(relative to the index); without them "name" is a built-in case.

With --suite (default bench/suites/index.json when it exists, the
feat/quality-tooling index) the entries {"task": "eig" | "geig",
"branch": "feat/eigen", "structured": {"name", "n", "pencil"?}} run
through gtlu_eig_bench --structured (the bench prints a skip line when it
was built without that branch's bench/support).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_line(line: str) -> dict[str, object]:
    out: dict[str, object] = {}
    for tok in line.split()[1:]:
        key, _, val = tok.partition("=")
        try:
            out[key] = int(val)
        except ValueError:
            try:
                out[key] = float(val)
            except ValueError:
                out[key] = val
    return out


def run_case(binary: Path, root: Path, case: dict, args) -> dict:
    cmd = [str(binary), "--nev", str(case.get("nev", 6))]
    if "j" in case:
        cmd += ["--j", str(root / case["j"])]
        if case.get("kind") == "geig" and "e" in case:
            cmd += ["--e", str(root / case["e"])]
    else:
        cmd += ["--case", case["name"]]
    for re_, im_ in case.get("shifts", []):
        cmd += ["--shift", f"{re_},{im_}"]
    if "abscissa" in case:
        cmd += ["--abscissa", str(case["abscissa"])]
    cmd += ["--strategy", args.strategy, "--reps", str(args.reps)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    rec: dict[str, object] = {
        "name": case["name"],
        "tier": case.get("tier", ""),
        "kind": case.get("kind", "eig"),
        "returncode": proc.returncode,
        "results": [],
        "modes": [],
    }
    for line in proc.stdout.splitlines():
        if line.startswith("case "):
            rec["case"] = parse_line(line)
        elif line.startswith("result "):
            rec["results"].append(parse_line(line))
        elif line.startswith("mode "):
            rec["modes"].append(parse_line(line))
    if proc.returncode != 0:
        rec["stderr"] = proc.stderr + proc.stdout
    return rec


def run_task(binary: Path, entry: dict, args) -> dict:
    st = entry["structured"]
    cmd = [
        str(binary),
        "--structured",
        st["name"],
        "--n",
        str(st.get("n", 8)),
        "--task",
        entry["task"],
        "--nev",
        str(args.nev),
    ]
    if "pencil" in st:
        cmd += ["--pencil", st["pencil"]]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    rec: dict[str, object] = {
        "name": entry["name"],
        "tier": entry.get("tier", ""),
        "kind": entry["task"],
        "returncode": proc.returncode,
        "results": [
            parse_line(line)
            for line in proc.stdout.splitlines()
            if line.startswith("result ")
        ],
        "skipped": any(line.startswith("skip ") for line in proc.stdout.splitlines()),
    }
    if proc.returncode != 0:
        rec["stderr"] = proc.stderr + proc.stdout
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--index", type=Path, default=Path("bench/eig/index.json"))
    ap.add_argument("--tier", action="append", default=[])
    ap.add_argument("--strategy", default="both")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--suite", type=Path, default=Path("bench/suites/index.json"))
    ap.add_argument("--nev", type=int, default=6)
    args = ap.parse_args()
    args.bench = args.bench.resolve()
    index = json.loads(args.index.read_text(encoding="utf-8"))
    report = []
    for case in index["cases"]:
        if args.tier and case.get("tier") not in args.tier:
            continue
        rec = run_case(args.bench, args.index.parent, case, args)
        report.append(rec)
        for r in rec["results"]:
            print(
                f"{rec['name']:12} {r.get('what')!s:8} {r.get('strategy', '-')!s:13}"
                f" shift={r.get('shift_re', '')},{r.get('shift_im', '')}"
                f" fact/eig={r.get('fact_per_eig', '-')} t={r.get('time_s')}s"
                f" res={r.get('max_residual')} dim={r.get('dim')}"
                f" fill={r.get('fill_nnz')} mem={r.get('memory_bytes')}"
            )
    if args.suite.is_file():
        suite = json.loads(args.suite.read_text(encoding="utf-8"))
        for entry in suite.get("matrices", []):
            if entry.get("task") not in ("eig", "geig"):
                continue
            if entry.get("branch", "feat/eigen") != "feat/eigen":
                continue
            if args.tier and entry.get("tier") not in args.tier:
                continue
            rec = run_task(args.bench, entry, args)
            report.append(rec)
            for r in rec["results"]:
                print(
                    f"{rec['name']:40} found={r.get('found')}"
                    f" err={r.get('max_err')} res={r.get('max_residual')}"
                    f" {r.get('status')}"
                )
    text = json.dumps({"cases": report}, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if all(r["returncode"] == 0 for r in report) else 1


if __name__ == "__main__":
    sys.exit(main())
