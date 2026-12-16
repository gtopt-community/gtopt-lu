#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run gtlu_band_bench over the banded index and collect the results.

The index (bench/banded_index.json) lists matrices with
``"structure": "banded"``: real ones by a path relative to
``$GTLU_MATRICES_DIR`` (the private real-case bundle) and synthetic ones
by a generator (family, n, seed).  Each entry is run through
``gtlu_band_bench`` (one process per matrix); its ``key=value`` records
are parsed and written as JSON (``--json``) with a summary table on
stdout.  ``--crossover`` runs the crossover sweep instead and stores its
table.

Results are private (the bench spec): write them under
``~/tmp/gtlu-bench-results/``, never into the repository.

    tools/band_bench.py --bench build/gtlu_band_bench --suite T1
    tools/band_bench.py --bench build/gtlu_band_bench --suite all \\
        --json ~/tmp/gtlu-bench-results/band.json
    tools/band_bench.py --bench build/gtlu_band_bench --crossover --n 20000
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INDEX = ROOT / "bench" / "banded_index.json"


def parse_record(line: str) -> tuple[str, dict[str, Any]]:
    """``kind key=value ...`` -> (kind, {key: value}); numbers converted."""
    parts = shlex.split(line)
    if not parts:
        return "", {}
    kind = parts[0]
    rec: dict[str, Any] = {}
    for part in parts[1:]:
        key, _, value = part.partition("=")
        rec[key] = _number(value)
    return kind, rec


def _number(value: str) -> Any:
    for conv in (int, float):
        try:
            return conv(value)
        except ValueError:
            pass
    return value


def select(entries: list[dict[str, Any]], suite: str) -> list[dict[str, Any]]:
    """The entries of a tier (T1, T2) or all of them."""
    if suite == "all":
        return entries
    return [e for e in entries if e.get("tier") == suite]


def command(
    bench: Path, entry: dict[str, Any], matrices_dir: Path | None, reps: int
) -> list[str] | None:
    """The gtlu_band_bench command line of one index entry (None: skip)."""
    cmd = [str(bench), "--name", entry["name"], "--reps", str(reps)]
    if "mtx" in entry:
        if matrices_dir is None:
            return None
        path = matrices_dir / entry["mtx"]
        if not path.is_file():
            return None
        return [*cmd, "--mtx", str(path)]
    gen = entry["generator"]
    return [
        *cmd,
        "--family",
        str(gen["family"]),
        "--n",
        str(gen["n"]),
        "--seed",
        str(gen.get("seed", 1)),
    ]


def run_entry(
    bench: Path, entry: dict[str, Any], matrices_dir: Path | None, reps: int
) -> dict[str, Any]:
    """Run one entry; the parsed matrix record and its arms."""
    out: dict[str, Any] = {
        "name": entry["name"],
        "tier": entry.get("tier"),
        "family": entry.get("family"),
        "kind": entry.get("kind"),
        "structure": entry.get("structure"),
    }
    cmd = command(bench, entry, matrices_dir, reps)
    if cmd is None:
        out["skipped"] = "matrix file not available (GTLU_MATRICES_DIR)"
        return out
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out["returncode"] = proc.returncode
    arms: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        kind, rec = parse_record(line)
        if kind == "matrix":
            out["matrix"] = rec
        elif kind == "arm":
            arms.append(rec)
    out["arms"] = arms
    if proc.returncode != 0:
        out["stderr"] = proc.stderr.strip()
    expected = (entry.get("kl"), entry.get("ku"))
    if "matrix" in out and expected != (None, None):
        got = (out["matrix"].get("kl_band"), out["matrix"].get("ku_band"))
        out["band_as_expected"] = got == expected
    return out


def summary(results: list[dict[str, Any]]) -> str:
    """A fixed-width table: band before / after, and per engine time + verdict."""
    rows = []
    header = (
        f"{'matrix':<30} {'n':>7} {'band0':>13} {'band_rcm':>9} "
        f"{'brd':>3} {'band':>9} {'auto':>15} "
        f"{'t_band':>9} {'t_sp_rcm':>9} {'t_sp_md':>9} verdicts"
    )
    rows.append(header)
    for res in results:
        if "skipped" in res:
            rows.append(f"{res['name']:<30} skipped: {res['skipped']}")
            continue
        m = res.get("matrix", {})
        arms = {a.get("engine", "").split("[")[0]: a for a in res.get("arms", [])}

        def ms(engine: str, arm_map: dict[str, dict[str, Any]] = arms) -> str:
            arm = arm_map.get(engine)
            if not arm or not arm.get("ok"):
                return "-"
            return f"{arm.get('factor_ms', 0.0):.3f}"

        verdicts = ",".join(
            f"{a.get('engine', '?')}:{a.get('verdict', '?')}"
            for a in res.get("arms", [])
        )
        rows.append(
            f"{res['name']:<30} {m.get('n', 0):>7} "
            f"{m.get('kl0', '?')}/{m.get('ku0', '?'):<7} "
            f"{m.get('kl_rcm', '?')}/{m.get('ku_rcm', '?'):<5} "
            f"{m.get('border', 0):>3} "
            f"{m.get('kl_band', '?')}/{m.get('ku_band', '?'):<5} "
            f"{m.get('auto_engine', '?'):>15} "
            f"{ms('band'):>9} {ms('sparse_rcm'):>9} {ms('sparse_md'):>9} {verdicts}"
        )
    return "\n".join(rows)


TIME_COLUMNS = ("band", "band_np", "sp_rcm", "sp_rcm_rf", "sp_md", "sp_md_rf")
ENGINE_OF = {
    "band": "band",
    "band_np": "band_nopiv",
    "sp_rcm": "sparse_rcm",
    "sp_md": "sparse_md",
}


def parse_crossover(text: str) -> list[dict[str, str]]:
    """The rows of one ``--crossover`` table (header line = the keys)."""
    lines = [ln for ln in text.splitlines() if ln and ln[0] != "#"]
    if not lines:
        return []
    keys = lines[0].split()
    return [dict(zip(keys, ln.split(), strict=False)) for ln in lines[1:]]


def merge_rounds(rounds: list[list[dict[str, str]]]) -> list[dict[str, Any]]:
    """Median of each time column per (kind, w, rho) over the rounds; a
    cell failed in any round (-1) stays -1.  Winners recomputed."""
    out: list[dict[str, Any]] = []
    for rows in zip(*rounds, strict=True):
        first = rows[0]
        row: dict[str, Any] = {
            "kind": first["kind"],
            "w": int(first["w"]),
            "rho": float(first["rho"]),
            "density": float(first["density"]),
            "rounds": len(rows),
        }
        for col in TIME_COLUMNS:
            vals = [float(r[col]) for r in rows]
            row[col] = -1.0 if min(vals) < 0.0 else statistics.median(vals)
            row[col + "_iqr"] = _iqr(vals)
        for key, cols in (
            ("win_factor", ("band", "band_np", "sp_rcm", "sp_md")),
            ("win_refact", ("band", "band_np", "sp_rcm_rf", "sp_md_rf")),
        ):
            ok = [(row[c], c) for c in cols if row[c] >= 0.0]
            row[key] = ENGINE_OF[min(ok)[1].removesuffix("_rf")] if ok else "none"
        out.append(row)
    return out


SPD_COLUMNS = ("band_ch", "band_lu", "sp_rcm", "chol_amd", "chol_rcm")
SPD_ENGINE_OF = {
    "band_ch": "band_cholesky",
    "band_lu": "band_lu",
    "sp_rcm": "sparse_rcm",
    "chol_amd": "chol_amd",
    "chol_rcm": "chol_rcm",
}


def merge_rounds_spd(rounds: list[list[dict[str, str]]]) -> list[dict[str, Any]]:
    """``--crossover-spd``: median per (w, rho) over the rounds; -1 (failed
    in a round) and -2 (engine not in the build) are kept; winner
    recomputed."""
    out: list[dict[str, Any]] = []
    for rows in zip(*rounds, strict=True):
        first = rows[0]
        row: dict[str, Any] = {
            "w": int(first["w"]),
            "rho": float(first["rho"]),
            "density": float(first["density"]),
            "rounds": len(rows),
        }
        for col in SPD_COLUMNS:
            vals = [float(r[col]) for r in rows]
            row[col] = min(vals) if min(vals) < 0.0 else statistics.median(vals)
            row[col + "_iqr"] = _iqr(vals)
        ok = [(row[c], c) for c in SPD_COLUMNS if row[c] >= 0.0]
        row["win"] = SPD_ENGINE_OF[min(ok)[1]] if ok else "none"
        out.append(row)
    return out


def print_spd(table: list[dict[str, Any]]) -> None:
    """The merged ``--crossover-spd`` table."""
    print(
        f"{'w':>4} {'rho':>5} {'density':>7} "
        + " ".join(f"{c:>9}" for c in SPD_COLUMNS)
        + f" {'iqr_bch':>8} {'iqr_best':>8} {'win':>14}"
    )
    for row in table:
        rivals = [row[c] for c in SPD_COLUMNS[1:] if row[c] >= 0.0]
        best_iqr = (
            row[
                SPD_COLUMNS[1 + [row[c] for c in SPD_COLUMNS[1:]].index(min(rivals))]
                + "_iqr"
            ]
            if rivals
            else 0.0
        )
        print(
            f"{row['w']:>4} {row['rho']:>5.2f} {row['density']:>7.3f} "
            + " ".join(f"{row[c]:>9.3f}" for c in SPD_COLUMNS)
            + f" {row['band_ch_iqr']:>8.3f} {best_iqr:>8.3f} {row['win']:>14}"
        )


def _iqr(vals: list[float]) -> float:
    if len(vals) < 4:
        return 0.0
    q = statistics.quantiles(vals, n=4)
    return q[2] - q[0]


def crossover(args: argparse.Namespace) -> int:
    """Run the crossover sweep ``--rounds`` times and print the medians."""
    cmd = [
        str(args.bench),
        "--crossover-spd" if args.spd else "--crossover",
        "--n",
        str(args.n),
        "--reps",
        str(args.reps),
    ]
    if args.cpu is not None:
        cmd = ["taskset", "-c", str(args.cpu), *cmd]
    rounds = []
    for r in range(args.rounds):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            return proc.returncode
        rounds.append(parse_crossover(proc.stdout))
        print(f"# round {r + 1}/{args.rounds} done", file=sys.stderr, flush=True)
    if args.spd:
        spd_table = merge_rounds_spd(rounds)
        print_spd(spd_table)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(
                json.dumps({"crossover_spd": spd_table, "rounds": rounds}, indent=2)
                + "\n"
            )
        return 0
    table = merge_rounds(rounds)
    cols = ("band", "band_np", "sp_rcm", "sp_rcm_rf", "sp_md", "sp_md_rf")
    print(
        f"{'kind':>10} {'w':>4} {'rho':>5} {'density':>7} "
        + " ".join(f"{c:>9}" for c in cols)
        + f" {'iqr_band':>8} {'iqr_rcm':>8} {'win_factor':>11} {'win_refact':>11}"
    )
    for row in table:
        print(
            f"{row['kind']:>10} {row['w']:>4} {row['rho']:>5.2f} "
            f"{row['density']:>7.3f} "
            + " ".join(f"{row[c]:>9.3f}" for c in cols)
            + f" {row['band_iqr']:>8.3f} {row['sp_rcm_iqr']:>8.3f}"
            f" {row['win_factor']:>11} {row['win_refact']:>11}"
        )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps({"crossover": table, "rounds": rounds}, indent=2) + "\n"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--bench", required=True, type=Path, help="gtlu_band_bench")
    ap.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ap.add_argument("--suite", default="T1", choices=["T1", "T2", "all"])
    ap.add_argument(
        "--matrices-dir",
        type=Path,
        default=Path(os.environ["GTLU_MATRICES_DIR"])
        if os.environ.get("GTLU_MATRICES_DIR")
        else None,
    )
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--json", type=Path, help="write the results here")
    ap.add_argument("--crossover", action="store_true")
    ap.add_argument("--n", type=int, default=20000, help="crossover n")
    ap.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="crossover: full sweeps run one after the other (the engines "
        "of a cell interleave across rounds); the table is the median of "
        "the per-round values",
    )
    ap.add_argument("--cpu", type=int, help="pin the bench to this core (taskset -c)")
    ap.add_argument(
        "--spd",
        action="store_true",
        help="crossover: the SPD sweep (--crossover-spd: band Cholesky vs "
        "band LU vs sparse LU in RCM order vs sparse Cholesky)",
    )
    args = ap.parse_args(argv)

    if args.crossover:
        return crossover(args)

    index = json.loads(args.index.read_text())
    entries = select(index["matrices"], args.suite)
    results = [run_entry(args.bench, e, args.matrices_dir, args.reps) for e in entries]
    print(summary(results))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"results": results}, indent=2) + "\n")
    failed = [r["name"] for r in results if r.get("returncode", 0) != 0]
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
