#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Summarise compare_run.py results: geometric-mean ratios against gtlu.

    compare_report.py lu DIR [--baseline gtlu] [--md OUT.md] [--json OUT.json]
    compare_report.py basis DIR [--baseline gtlu_basislu] [--md OUT.md]

Per family and order mode, for every implementation: the geometric mean
over the matrices both solved of impl / baseline for user-space
instructions (primary) and wall time of each phase, nnz(L+U) and the
process peak-RSS growth, with a 95 % bootstrap interval; counts of
failures, singular flags and accuracy classes (spec thresholds, c = 1e3:
PASS berr <= 1e3 eps, FAIL berr > 1e-8 or non-finite, else WARN).  A
ratio < 1 means the implementation needs less than gtlu.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

EPS = 2.220446049250313e-16
PASS_BERR = 1e3 * EPS
FAIL_BERR = 1e-8
PHASES = ["analyze", "factor", "refactor", "solve", "solve_t"]


def load(dirpath: Path) -> list[dict]:
    recs = []
    for f in sorted((dirpath / "raw").glob("*/*.json")):
        if f.name.startswith("_"):
            continue
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        r["_dir"] = f.parent.name
        r["_file"] = f.name
        recs.append(r)
    return recs


def pooled(records: list[dict]) -> dict:
    """Merge the rounds of one (matrix, impl, order)."""
    ok = [r for r in records if r.get("status") == "ok"]
    first = records[0]
    if not ok:
        bad = next(
            (r for r in records if r.get("status") not in ("ok", "skipped")), first
        )
        return {"status": bad.get("status"), "message": bad.get("message", "")}
    m: dict = {"status": "ok"}
    for ph in PHASES:
        ins, wal = [], []
        for r in ok:
            p = r.get("phases", {}).get(ph)
            if p:
                ins += [v for v in p["instr_all"] if v >= 0]
                wal += p["wall_all_s"]
        if wal:
            m[ph] = {
                "instr": statistics.median(ins) if ins else None,
                "wall": statistics.median(wal),
            }
    r0 = ok[0]
    m["fill"] = r0.get("fill")
    m["rss"] = max(r.get("rss_peak_delta_kib", 0) for r in ok)
    m["singular"] = any(r.get("singular_flag") for r in ok)
    acc = r0.get("accuracy", {}).get("factor", {}) or {}
    berrs = [(acc.get(k) or {}).get("berr") for k in ("random", "ones", "random_t")]
    berrs = [b for b in berrs if b is not None]
    m["berr"] = max(berrs) if berrs else None
    m["fwd"] = (acc.get("random") or {}).get("fwd")
    racc = r0.get("accuracy", {}).get("refactor", {}) or {}
    m["berr_refactor"] = (racc.get("random") or {}).get("berr")
    m["stats"] = r0.get("stats", {})
    m["n"] = r0.get("n")
    m["nnz"] = r0.get("nnz")
    return m


def acc_class(b) -> str:
    if b is None or not math.isfinite(b):
        return "FAIL"
    if b <= PASS_BERR:
        return "PASS"
    return "FAIL" if b > FAIL_BERR else "WARN"


def gmean_ci(ratios: list[float], seed: int = 1) -> tuple[float, float, float]:
    logs = [math.log(r) for r in ratios if r > 0 and math.isfinite(r)]
    if not logs:
        return (math.nan, math.nan, math.nan)
    g = math.exp(sum(logs) / len(logs))
    if len(logs) < 3:
        return (g, math.nan, math.nan)
    rng = random.Random(seed)
    boots = []
    for _ in range(1000):
        s = [logs[rng.randrange(len(logs))] for _ in logs]
        boots.append(sum(s) / len(s))
    boots.sort()
    return (g, math.exp(boots[25]), math.exp(boots[974]))


def fmt(g: tuple[float, float, float]) -> str:
    v, lo, hi = g
    if math.isnan(v):
        return "-"
    if math.isnan(lo):
        return f"{v:.2f}"
    return f"{v:.2f} [{lo:.2f}, {hi:.2f}]"


def report_lu(args) -> int:
    d = Path(args.dir)
    groups: dict = defaultdict(list)
    for r in load(d):
        if r.get("status") == "skipped":
            continue
        impl = r.get("impl") or r["_file"].split("-")[0]
        order = r.get("order") or r["_file"].split("-")[1]
        groups[(r["_dir"], impl, order)].append(r)
    res: dict = {}
    for (mdir, impl, order), recs in groups.items():
        res[(mdir, impl, order)] = pooled(recs)
    fam_of = {}
    for mdir in {k[0] for k in res}:
        mf = d / "raw" / mdir / "_matrix.json"
        e = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
        fam_of[mdir] = e.get("family", "?")
    base = args.baseline
    out_rows = []
    lines = [
        "# gtlu vs other sparse factorisations",
        "",
        (
            f"Baseline: `{base}` (same order mode).  Ratios = impl / {base}, "
            "geometric mean over the matrices both solved [95 % bootstrap].  "
            "instr = user-space instructions (perf_event_open), wall = "
            "seconds, both per call; fill = nnz(L+U) (entries); mem = peak-RSS "
            "growth of the process (KiB).  < 1: the implementation needs less "
            "than gtlu.  Accuracy of the plain solve (no refinement), max "
            "componentwise backward error over x = random, ones and A^T: "
            f"PASS <= {PASS_BERR:.1e}, FAIL > {FAIL_BERR:.0e} or failed."
        ),
        "",
    ]
    fams = sorted({fam_of[k[0]] for k in res})
    impls = sorted({k[1] for k in res})
    for order in ("own", "gtlu"):
        for fam in fams:
            mats = sorted({k[0] for k in res if fam_of[k[0]] == fam})
            if not any((m, base, order) in res for m in mats):
                continue
            lines += [
                f"## {fam} — order: {order} ({len(mats)} matrices)",
                "",
                (
                    "| impl | solved | fail | sing | PASS/WARN/FAIL | an+fact instr "
                    "| factor instr | refactor instr | solve instr | solve^T instr "
                    "| factor wall | fill | mem |"
                ),
                "|---|---:|---:|---:|---|---|---|---|---|---|---|---|---|",
            ]
            for impl in impls:
                rows = [(m, res.get((m, impl, order))) for m in mats]
                rows = [(m, r) for m, r in rows if r is not None]
                if not rows:
                    continue
                okr = [(m, r) for m, r in rows if r["status"] == "ok"]
                fail = len(rows) - len(okr)
                sing = sum(1 for _, r in okr if r.get("singular"))
                cls = defaultdict(int)
                for _, r in rows:
                    cls[
                        acc_class(r.get("berr")) if r["status"] == "ok" else "FAIL"
                    ] += 1
                ratios = defaultdict(list)
                for m, r in okr:
                    b = res.get((m, base, order))
                    if not b or b.get("status") != "ok":
                        continue
                    for ph in PHASES:
                        if ph in r and ph in b:
                            ri, bi = r[ph]["instr"], b[ph]["instr"]
                            if ri and bi:
                                ratios[ph].append(ri / bi)
                            if r[ph]["wall"] > 0 and b[ph]["wall"] > 0:
                                ratios[ph + "_wall"].append(
                                    r[ph]["wall"] / b[ph]["wall"]
                                )
                    if all(p in r and p in b for p in ("analyze", "factor")):
                        ri = (r["analyze"]["instr"] or 0) + (r["factor"]["instr"] or 0)
                        bi = (b["analyze"]["instr"] or 0) + (b["factor"]["instr"] or 0)
                        if ri > 0 and bi > 0:
                            ratios["anfac"].append(ri / bi)
                    if (
                        r.get("fill")
                        and b.get("fill")
                        and r["fill"] > 0
                        and b["fill"] > 0
                    ):
                        ratios["fill"].append(r["fill"] / b["fill"])
                    if r.get("rss") and b.get("rss") and r["rss"] > 0 and b["rss"] > 0:
                        ratios["mem"].append(r["rss"] / b["rss"])
                g = {k: gmean_ci(v) for k, v in ratios.items()}
                lines.append(
                    f"| {impl} | {len(okr)} | {fail} | {sing} | "
                    f"{cls['PASS']}/{cls['WARN']}/{cls['FAIL']} | "
                    + " | ".join(
                        fmt(g.get(k, (math.nan,) * 3))
                        for k in (
                            "anfac",
                            "factor",
                            "refactor",
                            "solve",
                            "solve_t",
                            "factor_wall",
                            "fill",
                            "mem",
                        )
                    )
                    + " |"
                )
                out_rows.append(
                    {
                        "family": fam,
                        "order": order,
                        "impl": impl,
                        "solved": len(okr),
                        "failed": fail,
                        "singular": sing,
                        "accuracy": dict(cls),
                        "gmean": {k: v[0] for k, v in g.items()},
                        "n_ratios": {k: len(v) for k, v in ratios.items()},
                    }
                )
            lines.append("")
    # per-matrix losses of the baseline (where the best other is far cheaper)
    lines += ["## Matrices where gtlu loses most (factor instr, own order)", ""]
    lines += [
        (
            "| matrix | family | n | nnz | gtlu factor instr | best | best instr "
            "| ratio | gtlu fill | best fill |"
        ),
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    losses = []
    for m in {k[0] for k in res}:
        b = res.get((m, base, "own"))
        if not b or b.get("status") != "ok" or "factor" not in b:
            continue
        cands = [
            (r["factor"]["instr"], impl, r)
            for (mm, impl, order), r in res.items()
            if mm == m
            and impl != base
            and order == "own"
            and r.get("status") == "ok"
            and "factor" in r
            and r["factor"]["instr"]
        ]
        if cands and b["factor"]["instr"]:
            _, bimpl, br = min(cands, key=lambda c: c[0])
            best = (bimpl, br)
            losses.append(
                (best[1]["factor"]["instr"] / b["factor"]["instr"], m, best, b)
            )
    losses.sort()
    for ratio, m, (impl, r), b in losses[: args.top]:
        lines.append(
            f"| {m} | {fam_of[m]} | {b.get('n')} | {b.get('nnz')} | "
            f"{b['factor']['instr']:.3g} | {impl} | {r['factor']['instr']:.3g} | "
            f"{ratio:.2f} | {b.get('fill')} | {r.get('fill')} |"
        )
    lines.append("")
    text = "\n".join(lines)
    if args.md:
        Path(args.md).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    if args.json:
        Path(args.json).write_text(json.dumps(out_rows, indent=1), encoding="utf-8")
    return 0


def report_basis(args) -> int:
    d = Path(args.dir)
    groups: dict = defaultdict(list)
    for r in load(d):
        groups[(r["_dir"], r.get("impl") or r["_file"].split("-")[0])].append(r)
    res = {}
    for (p, impl), recs in groups.items():
        ok = [r for r in recs if r.get("status") == "ok"]
        if not ok:
            res[(p, impl)] = {
                "status": recs[0].get("status"),
                "message": recs[0].get("message"),
            }
            continue
        ps = ok[0]["per_step"]
        tot = statistics.median(r["per_step"]["step_total"]["instr"] for r in ok)
        res[(p, impl)] = {
            "status": "ok",
            "m": ok[0]["m"],
            "steps": ok[0]["steps"],
            "total": tot,
            "wall": statistics.median(
                r["per_step"]["step_total"]["wall_s"] for r in ok
            ),
            "phases": {k: v["instr"] for k, v in ps.items()},
            "fill": ok[0].get("fill_initial"),
            "acc": ok[0].get("accuracy", {}),
            "refactors": ok[0].get("refactors"),
            "refused": ok[0].get("refused_updates"),
        }
    base = args.baseline
    impls = sorted({k[1] for k in res})
    lines = [
        "# Simplex basis paths: per-step cost vs " + base,
        "",
        (
            "Per step: BTRAN e_p + FTRAN a_q + 1 extra FTRAN/BTRAN pair + update "
            "+ amortised refactor (limit 100).  Ratios impl / baseline of "
            "instructions per step (geometric mean over paths with steps > 0, "
            "95 % bootstrap); build = the initial factor (instructions); fill = "
            "nnz(L+U) of the initial factor.  Accuracy: max berr of FTRAN/BTRAN "
            "every 50 steps and at the end."
        ),
        "",
        (
            "| impl | paths ok | fail | step total | btran | ftran | extra | update "
            "| refactor | build | fill | step wall | acc PASS/WARN/FAIL |"
        ),
        "|---|---:|---:|---|---|---|---|---|---|---|---|---|---|",
    ]
    for impl in impls:
        rows = [(p, r) for (p, i), r in res.items() if i == impl]
        okr = [(p, r) for p, r in rows if r["status"] == "ok" and r["steps"] > 0]
        ratios = defaultdict(list)
        cls = defaultdict(int)
        for p, r in okr:
            b = res.get((p, base))
            a = r["acc"]
            cls[acc_class(max(a.get("berr_ftran", 0), a.get("berr_btran", 0)))] += 1
            if not b or b["status"] != "ok":
                continue
            ratios["total"].append(r["total"] / b["total"])
            ratios["wall"].append(r["wall"] / b["wall"] if b["wall"] > 0 else math.nan)
            for k in ("btran", "ftran", "extra", "update", "refactor", "build"):
                rv, bv = r["phases"].get(k, 0), b["phases"].get(k, 0)
                if rv > 0 and bv > 0:
                    ratios[k].append(rv / bv)
            if r["fill"] and b["fill"]:
                ratios["fill"].append(r["fill"] / b["fill"])
        g = {k: gmean_ci([x for x in v if math.isfinite(x)]) for k, v in ratios.items()}
        nfail = sum(1 for _, r in rows if r["status"] != "ok")
        lines.append(
            f"| {impl} | {len(okr)} | {nfail} | "
            + " | ".join(
                fmt(g.get(k, (math.nan,) * 3))
                for k in (
                    "total",
                    "btran",
                    "ftran",
                    "extra",
                    "update",
                    "refactor",
                    "build",
                    "fill",
                    "wall",
                )
            )
            + f" | {cls['PASS']}/{cls['WARN']}/{cls['FAIL']} |"
        )
    text = "\n".join(lines) + "\n"
    if args.md:
        Path(args.md).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["lu", "basis"])
    ap.add_argument("dir")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--md", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()
    if args.mode == "lu":
        args.baseline = args.baseline or "gtlu"
        return report_lu(args)
    args.baseline = args.baseline or "gtlu_basislu"
    return report_basis(args)


if __name__ == "__main__":
    sys.exit(main())
