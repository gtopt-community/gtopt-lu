#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare gtlu_bench JSON runs, base vs candidate (docs/benchmarks.md).

Speed: per (matrix, backend, op) the ratio of the pooled medians,
candidate over base; the geometric mean over all of them with a 95 %
bootstrap confidence interval (instructions primary, time secondary).
Stability: verdict transitions record by record, 10x worse error
metrics, FAIL and perturbation counts.

Acceptance (exit 1 when it fails):
- stability: no PASS -> WARN / FAIL and no WARN -> FAIL transition, no
  10x worse omega_ref / fwd_err / growth / bound ratio, FAIL count and
  perturbation count not up (--perturbation-change allows the latter);
- allocations after the first factor that were 0 stay 0;
- no (matrix, op) slower by more than 5 % beyond its base IQR;
- with --require-improvement: primary geomean < 0.98 and CI upper < 1.
Verdict line: "improvement", "regression" or "no change".
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

OPS = ("analyze", "factor", "refactor", "solve", "solve_transpose", "refined_solve")
EPS = 2.220446049250313e-16
FLOOR = 1e3 * EPS
RANK = {"PASS": 0, "WARN": 1, "FAIL": 2}
# error metrics checked for 10x growth, with their floor
WORSE = {
    "omega_ref": FLOOR,
    "omega0": FLOOR,
    "fwd_err": FLOOR,
    "growth": 1.0,
    "ratio": 1e-3,
    "skeel_ratio": 1e-3,
    "omega": FLOOR,
}


def load_runs(paths: list[str]) -> list[dict[str, Any]]:
    """The JSON documents of `paths` (files, or directories of *.json)."""
    docs = []
    for p in paths:
        path = Path(p)
        files = sorted(path.glob("*.json")) if path.is_dir() else [path]
        for f in files:
            with f.open(encoding="utf-8") as fh:
                doc = json.load(fh)
            if doc.get("schema") == "gtlu-bench/1":
                docs.append(doc)
    return docs


def median(v: list[float]) -> float:
    """The median (NaN for none)."""
    s = sorted(v)
    n = len(s)
    if n == 0:
        return math.nan
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def iqr(v: list[float]) -> float:
    """The interquartile range (0 below four samples)."""
    s = sorted(v)
    if len(s) < 4:
        return 0.0
    return s[(3 * len(s)) // 4] - s[len(s) // 4]


def speed_samples(
    docs: list[dict[str, Any]],
) -> dict[tuple[str, str, str, str], list[float]]:
    """(matrix, backend, op, metric) -> pooled samples over the runs."""
    out: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for doc in docs:
        for r in doc.get("results", []):
            sp = r.get("speed") or {}
            for op in OPS:
                rec = sp.get(op)
                if not isinstance(rec, dict):
                    continue
                for metric in ("seconds", "instructions"):
                    m = rec.get(metric)
                    if isinstance(m, dict) and m.get("samples"):
                        key = (r["matrix"], r["backend"], op, metric)
                        out[key].extend(float(x) for x in m["samples"] if x is not None)
    return out


def walk_records(r: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every verdict-carrying record of one result, by a stable id."""
    out: dict[str, dict[str, Any]] = {"matrix": {"verdict": r.get("verdict", "PASS")}}
    for s in r.get("stability") or []:
        sid = f"stability/{s.get('options')}"
        out[sid] = s
        for e in s.get("rhs") or []:
            out[f"{sid}/rhs/{e.get('rhs')}/{'T' if e.get('transpose') else 'N'}"] = e
    p = r.get("perturbation") or {}
    for c in p.get("noise") or []:
        key = ":".join(
            str(c.get(k)) for k in ("eps_a", "eps_b", "kind", "transpose", "refine")
        )
        out[f"noise/{key}"] = c
    for k, c in enumerate(p.get("drift") or []):
        out[f"drift/{k}"] = c
    if p.get("multi_rhs"):
        out["multi_rhs"] = p["multi_rhs"]
    for c in p.get("special_rhs") or []:
        out[f"special/{c.get('rhs')}/{c.get('transpose')}"] = c
    for lsq in p.get("lsq") or []:
        for c in lsq.get("checks") or []:
            out[f"lsq/{lsq.get('route')}/{c.get('name')}"] = c
    return out


def results_by_key(docs: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """(matrix, backend) -> the first run's result (stability is deterministic)."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for doc in docs:
        for r in doc.get("results", []):
            out.setdefault((r["matrix"], r["backend"]), r)
    return out


def geomean(v: list[float]) -> float:
    """The geometric mean (NaN for none)."""
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else math.nan


def bootstrap_ci(v: list[float], reps: int, seed: int) -> tuple[float, float]:
    """95 % percentile CI of the geometric mean, resampling the ratios."""
    if len(v) < 2:
        g = geomean(v)
        return g, g
    rng = random.Random(seed)
    logs = [math.log(x) for x in v]
    n = len(logs)
    means = sorted(
        math.exp(sum(rng.choice(logs) for _ in range(n)) / n) for _ in range(reps)
    )
    return means[int(0.025 * reps)], means[min(reps - 1, int(0.975 * reps))]


def compare_speed(  # pylint: disable=too-many-locals
    base, cand, args
) -> tuple[dict[str, Any], list[str]]:
    """Per-metric summary and the per-(matrix, op) regressions."""
    bs = speed_samples(base)
    cs = speed_samples(cand)
    summary: dict[str, Any] = {}
    failures: list[str] = []
    for metric in ("instructions", "seconds"):
        ratios = []
        worst = 0.0
        for key, bv in sorted(bs.items()):
            if key[3] != metric or key not in cs:
                continue
            mb, mc = median(bv), median(cs[key])
            if not (mb > 0 and mc > 0):
                continue
            ratio = mc / mb
            ratios.append(ratio)
            worst = max(worst, abs(ratio - 1.0))
            spread = iqr(bv) / mb
            if ratio > 1.0 + args.slower + spread and metric == args.primary:
                failures.append(
                    f"slower: {key[0]} [{key[1]}] {key[2]} {metric} "
                    f"x{ratio:.3f} (base IQR {100 * spread:.1f} %)"
                )
        if ratios:
            lo, hi = bootstrap_ci(ratios, args.bootstrap, args.seed)
            summary[metric] = {
                "geomean": geomean(ratios),
                "ci95": [lo, hi],
                "n": len(ratios),
                "max_abs_dev": worst,
            }
    return summary, failures


def compare_stability(  # pylint: disable=too-many-locals
    base, cand, args
) -> tuple[list[str], dict[str, Any]]:
    """Stability transitions and count changes (acceptance failures)."""
    rb = results_by_key(base)
    rc = results_by_key(cand)
    failures: list[str] = []
    counts = {"fail_base": 0, "fail_cand": 0, "pert_base": 0, "pert_cand": 0}
    for key in sorted(rb.keys() & rc.keys()):
        a = walk_records(rb[key])
        b = walk_records(rc[key])
        for rid in sorted(a.keys() & b.keys()):
            va = a[rid].get("verdict", "PASS")
            vb = b[rid].get("verdict", "PASS")
            if RANK.get(vb, 2) > RANK.get(va, 2):
                failures.append(
                    f"stability: {key[0]} [{key[1]}] {rid}: {va} -> {vb} "
                    f"({b[rid].get('threshold', '')})"
                )
            for metric, floor in WORSE.items():
                xa, xb = a[rid].get(metric), b[rid].get(metric)
                if (
                    isinstance(xa, (int, float))
                    and isinstance(xb, (int, float))
                    and xb > 10.0 * max(xa, floor)
                ):
                    failures.append(
                        f"10x worse: {key[0]} [{key[1]}] {rid} {metric} {xa:.3g} -> {xb:.3g}"
                    )
            if va == "FAIL":
                counts["fail_base"] += 1
            if vb == "FAIL":
                counts["fail_cand"] += 1
            pa, pb = a[rid].get("perturbations"), b[rid].get("perturbations")
            counts["pert_base"] += pa if isinstance(pa, int) else 0
            counts["pert_cand"] += pb if isinstance(pb, int) else 0
        sa = (rb[key].get("speed") or {}).get("allocations_after_first_factor")
        sc = (rc[key].get("speed") or {}).get("allocations_after_first_factor")
        if sa == 0 and isinstance(sc, int) and sc > 0:
            failures.append(f"allocations: {key[0]} [{key[1]}] 0 -> {sc}")
    if counts["fail_cand"] > counts["fail_base"]:
        failures.append(
            f"FAIL count up: {counts['fail_base']} -> {counts['fail_cand']}"
        )
    if counts["pert_cand"] > counts["pert_base"] and not args.perturbation_change:
        failures.append(
            f"perturbation count up: {counts['pert_base']} -> {counts['pert_cand']} "
            "(--perturbation-change if intended)"
        )
    missing = sorted(rb.keys() - rc.keys())
    for key in missing:
        failures.append(f"missing in candidate: {key[0]} [{key[1]}]")
    return failures, counts


def variant_gap(docs) -> dict[str, dict[str, int]]:
    """Verdict counts per variant (raw vs scaled)."""
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in results_by_key(docs).values():
        out[r.get("variant", "raw")][r.get("verdict", "PASS")] += 1
    return {k: dict(v) for k, v in out.items()}


def main(argv: list[str] | None = None) -> int:  # pylint: disable=too-many-locals
    """Compare, print, return the exit code."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument(
        "--base", nargs="+", required=True, help="base JSON runs (files or dirs)"
    )
    ap.add_argument("--cand", nargs="+", required=True, help="candidate JSON runs")
    ap.add_argument(
        "--primary", choices=("instructions", "seconds"), default="instructions"
    )
    ap.add_argument("--slower", type=float, default=0.05, help="per-matrix tolerance")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--require-improvement", action="store_true")
    ap.add_argument("--perturbation-change", action="store_true")
    ap.add_argument("--json", help="write the comparison as JSON here")
    args = ap.parse_args(argv)
    base = load_runs(args.base)
    cand = load_runs(args.cand)
    if not base or not cand:
        print("bench_compare: no gtlu-bench/1 documents", file=sys.stderr)
        return 2
    speed, slow = compare_speed(base, cand, args)
    stab, counts = compare_stability(base, cand, args)
    primary = speed.get(args.primary) or speed.get("seconds") or {}
    g = primary.get("geomean", math.nan)
    lo, hi = primary.get("ci95", [math.nan, math.nan])
    improved = g < 0.98 and hi < 1.0
    regressed = bool(slow) or (g > 1.02 and lo > 1.0)
    verdict = (
        "regression"
        if regressed or stab
        else ("improvement" if improved else "no change")
    )
    for metric, s in speed.items():
        print(
            f"{metric:>12}: geomean x{s['geomean']:.4f}  95% CI "
            f"[{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}]  max |r-1| "
            f"{100 * s['max_abs_dev']:.2f} %  ({s['n']} matrix-ops)"
        )
    print(
        f"stability: FAIL {counts['fail_base']} -> {counts['fail_cand']}, "
        f"perturbed {counts['pert_base']} -> {counts['pert_cand']}"
    )
    print(f"variants (candidate): {variant_gap(cand)}")
    for line in stab + slow:
        print("  " + line)
    print(f"verdict: {verdict}")
    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {
                    "verdict": verdict,
                    "speed": speed,
                    "stability": stab,
                    "slower": slow,
                    "counts": counts,
                },
                indent=1,
            ),
            encoding="utf-8",
        )
    failed = bool(stab or slow) or (args.require_improvement and not improved)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
