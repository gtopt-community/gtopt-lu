#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Turn a HiGHS linear-system dump (HIGHS_LU_DUMP_DIR, see
tools/literature/README.md) into corpus matrices and index entries.

    python3 -I tools/literature/workload_to_index.py DUMP OUT NAME
        --mode simplex|ipx|hipo_as|hipo_ne|pdlp_crossover|mip
        --tier T0|T1|T2 --family F --source S [--max-inverts 12]
        [--prefix PREFIX] [--records OUT/records.json]

Writes into OUT/<NAME>/:
  simplex / mip / crossover:
    B_<k>.mtx, B_<k>_raw.mtx   basis matrix at INVERT k, HiGHS' scaled and
                                unscaled (B_raw = R^-1 B C_B^-1, slack
                                column e_i in both)
    B_<k>_pre_fix.mtx          the singular basis before a rank-deficiency
                                repair, when HiGHS made one
    replay_<k>.json            the column replacements after INVERT k
                                (entering column of [A I], leaving
                                position), the basis and the matrix file,
                                for Forrest-Tomlin replay
    A_<id>.mtx, A_<id>_raw.mtx  the LP matrix the bases index into
  ipx:   ipx_normal_<it>.mtx (AI W AI^T), ipx_basis_<it>.mtx (B of the
         basis preconditioner)
  hipo:  hipo_<as|ne>_<it>.mtx as HiPO factors it, plus _reg with the
         static regularisation on the diagonal (quasi-definite)
and prints (or appends to --records) the index entries, schema version 1
of test/data/real.  PREFIX (default "${GTLU_WORKLOAD_DIR}") is prepended
to the paths of the entries.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp


def mmwrite(path: Path, a, symmetric: bool = False) -> None:
    a = sp.coo_matrix(a)
    if symmetric:
        a = sp.tril(a).tocoo()
    scipy.io.mmwrite(
        str(path),
        a,
        symmetry="symmetric" if symmetric else "general",
        precision=17,
    )


def read_vectors(path: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    tag = None
    vals: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and not parts[0][0].isdigit() and parts[0][0] != "-":
            if tag is not None:
                out[tag] = np.array(vals)
            tag, vals = parts[0], []
        else:
            vals.append(float(parts[0]))
    if tag is not None:
        out[tag] = np.array(vals)
    return out


def parse_events(dump: Path) -> list[list[str]]:
    """The event lines; the first INVERT of a solve happens before HEkk
    logs its S line (initialiseForSolve), so an I (and its R) directly
    followed by an S is moved after it."""
    f = dump / "events.txt"
    if not f.exists():
        return []
    with f.open(encoding="utf-8") as fh:
        ev = [line.split() for line in fh if line.strip()]
    out: list[list[str]] = []
    pending: list[list[str]] = []
    for e in ev:
        if e[0] in ("I", "R") and (e[0] == "I" or pending):
            if e[0] == "I" and pending:
                out.extend(pending)
                pending = []
            pending.append(e)
            continue
        if e[0] == "S":
            out.append(e)
            out.extend(pending)
        else:
            out.extend(pending)
            out.append(e)
        pending = []
    out.extend(pending)
    return out


def pick(seq: list, k: int) -> list:
    """At most k items: first, last, evenly spaced between."""
    if len(seq) <= k:
        return list(seq)
    idx = sorted({round(i * (len(seq) - 1) / (k - 1)) for i in range(k)})
    return [seq[i] for i in idx]


class LpMatrices:
    """The simplex LP matrices of a dump (scaled as HEkk holds them)."""

    def __init__(self, dump: Path):
        self.dump = dump
        self.cache: dict[int, tuple] = {}

    def get(self, aid: int):
        if aid not in self.cache:
            a = sp.csc_matrix(scipy.io.mmread(str(self.dump / f"A_{aid}.mtx")))
            m, n = a.shape
            sf = self.dump / f"A_{aid}_scale.txt"
            if sf.exists():
                v = read_vectors(sf)
                r, c = v["row"], v["col"]
            else:
                r, c = np.ones(m), np.ones(n)
            self.cache[aid] = (a, r, c)
        return self.cache[aid]

    def basis(self, aid: int, idx: list[int]):
        """(B scaled, B raw) for basic indices of [A I]."""
        a, r, c = self.get(aid)
        m = a.shape[0]
        ext = sp.hstack([a, sp.identity(m, format="csc")], format="csc")
        bs = ext[:, idx]
        cs = np.concatenate([c, 1.0 / r])[idx]
        braw = sp.diags(1.0 / r) @ bs @ sp.diags(1.0 / cs)
        return sp.csc_matrix(bs), sp.csc_matrix(braw)


def entry(name, path, tier, family, kind, variant, tags, extra=None):
    e = {
        "name": name,
        "path": path,
        "tier": tier,
        "family": family,
        "kind": kind,
        "variant": variant,
        "tags": tags,
    }
    if extra:
        e.update(extra)
    return e


def simplex_like(args, dump: Path, out: Path, prefix: str) -> list[dict]:
    ev = parse_events(dump)
    lps = LpMatrices(dump)
    segments = []  # dict(aid, basis, start, updates, pre_fix, kind)
    aid = -1
    basis: list[int] | None = None
    cur = None
    solve_no = -1
    for e in ev:
        t = e[0]
        if t == "S":
            solve_no = int(e[1])
            new_aid = int(e[3])
            if new_aid != aid:
                basis = None
            aid = new_aid
            cur = None
            if basis is not None and args.mode == "mip":
                # warm start from the current factor (no INVERT yet)
                cur = {
                    "aid": aid,
                    "basis": list(basis),
                    "updates": [],
                    "start": "warm_start",
                    "solve": solve_no,
                }
                segments.append(cur)
        elif t == "I":
            m = int(e[2])
            basis = [int(x) for x in e[3 : 3 + m]]
            cur = {
                "aid": aid,
                "basis": list(basis),
                "updates": [],
                "start": "invert",
                "solve": solve_no,
            }
            segments.append(cur)
        elif t == "R":
            # the basis after INVERT, in HFactor's pivot order (the
            # positions of the U events); rank_deficiency > 0: with the
            # singular columns replaced by slacks
            if cur is not None and basis is not None:
                rank_def = int(e[2])
                if rank_def > 0:
                    cur["pre_fix"] = cur["basis"]
                    cur["rank_deficiency"] = rank_def
                basis = [int(x) for x in e[3:]]
                cur["basis"] = list(basis)
        elif t == "U" and basis is not None:
            vin, rout = int(e[1]), int(e[2])
            basis[rout] = vin
            if cur is not None:
                cur["updates"].append([vin, rout])
    # crossover basis written by highs_workload (unscaled LP indices)
    if not segments:
        return []
    inverts = [s for s in segments if s["start"] == "invert"]
    warm = [s for s in segments if s["start"] == "warm_start" and s["updates"]]
    chosen = pick(inverts, args.max_inverts)
    if args.mode == "mip":
        chosen = pick(inverts, max(2, args.max_inverts // 3)) + pick(
            warm, args.max_inverts
        )
    d = out / args.name
    d.mkdir(parents=True, exist_ok=True)
    written_a: set[int] = set()
    recs = []
    seq_s, seq_r = [], []
    # the raw variant: everywhere but in the T0 bundle's non-simplex modes
    raw = not (args.tier == "T0" and args.mode != "simplex")
    for k, s in enumerate(chosen):
        a, r, c = lps.get(s["aid"])
        if s["aid"] not in written_a:
            mmwrite(d / f"A_{s['aid']}.mtx", a)
            if raw:
                mmwrite(
                    d / f"A_{s['aid']}_raw.mtx",
                    sp.diags(1.0 / r) @ a @ sp.diags(1.0 / c),
                )
            written_a.add(s["aid"])
        bs, br = lps.basis(s["aid"], s["basis"])
        mmwrite(d / f"B_{k}.mtx", bs)
        if raw:
            mmwrite(d / f"B_{k}_raw.mtx", br)
        seq_s.append(f"{prefix}/{args.name}/B_{k}.mtx")
        seq_r.append(f"{prefix}/{args.name}/B_{k}_raw.mtx")
        rep = {
            "version": 1,
            "matrix": f"A_{s['aid']}.mtx",
            "m": int(a.shape[0]),
            "n": int(a.shape[1]),
            "start": s["start"],
            "solve": s["solve"],
            "basis": s["basis"],
            "updates": s["updates"],
            "note": "basis[i] = column of [A I] at position i (j >= n: "
            "slack e_(j-n)); update [j, p]: column j enters at position p",
        }
        if raw:
            rep["matrix_raw"] = f"A_{s['aid']}_raw.mtx"
        (d / f"replay_{k}.json").write_text(json.dumps(rep) + "\n", encoding="utf-8")
        if "pre_fix" in s:
            bp, _ = lps.basis(s["aid"], s["pre_fix"])
            mmwrite(d / f"B_{k}_pre_fix.mtx", bp)
            recs.append(
                entry(
                    f"{args.name}/B_{k}_pre_fix",
                    f"{prefix}/{args.name}/B_{k}_pre_fix.mtx",
                    args.tier,
                    args.family,
                    "lp_basis",
                    "scaled",
                    ["structurally_singular", f"{args.source}_rank_fix"],
                    {"expect": "singular"},
                )
            )
    if not seq_s:
        return recs
    nupd = sum(len(s["updates"]) for s in chosen)
    base_extra = {
        "solver": "highs",
        "workload": args.mode,
        "source": args.source,
        "updates": [
            f"{prefix}/{args.name}/replay_{k}.json" for k in range(len(chosen))
        ],
        "num_inverts_total": len(inverts),
        "num_updates_kept": nupd,
    }
    tags = {
        "pdlp_crossover": ["crossover_cleanup"],
        "ipx": ["ipx_crossover_cleanup"],
        "mip": ["mip_node_sequence"],
    }.get(args.mode, ["simplex_sequence"]) + (["mip_warm_start"] if warm else [])
    recs.append(
        entry(
            f"{args.name}/basis_seq",
            seq_s[0],
            args.tier,
            args.family,
            "lp_basis_seq",
            "scaled",
            tags,
            dict(base_extra, sequence=seq_s[1:]),
        )
    )
    if args.tier == "T0" and args.mode != "simplex":
        return recs
    recs.append(
        entry(
            f"{args.name}/basis_seq_raw",
            seq_r[0],
            "T2" if args.tier != "T0" else "T0",
            args.family,
            "lp_basis_seq",
            "raw",
            tags,
            dict(base_extra, sequence=seq_r[1:]),
        )
    )
    return recs


def crossover_basis(args, dump: Path, out: Path, prefix: str, model_a) -> list[dict]:
    """The crossover basis on the unscaled LP (from crossover_basis.txt)."""
    bf = Path(args.run_dir) / "crossover_basis.txt"
    if not bf.exists() or model_a is None:
        return []
    vals = [int(x) for x in bf.read_text(encoding="utf-8").split()]
    idx = vals[1:]
    m, _ = model_a.shape
    if len(idx) != m:
        return []
    ext = sp.hstack([model_a, sp.identity(m, format="csc")], format="csc")
    b = sp.csc_matrix(ext[:, idx])
    d = out / args.name
    d.mkdir(parents=True, exist_ok=True)
    mmwrite(d / "crossover_B_raw.mtx", b)
    return [
        entry(
            f"{args.name}/crossover_basis_raw",
            f"{prefix}/{args.name}/crossover_B_raw.mtx",
            args.tier,
            args.family,
            "lp_basis",
            "raw",
            ["crossover_basis"],
            {"solver": "highs", "workload": "pdlp_crossover", "source": args.source},
        )
    ]


def ipx(args, dump: Path, out: Path, prefix: str) -> list[dict]:
    ev = parse_events(dump)
    ai = None
    diag = []
    bases = []
    for e in ev:
        if e[0] == "XA":
            ai = sp.csc_matrix(scipy.io.mmread(str(dump / f"ipxA_{e[1]}.mtx")))
        elif e[0] == "XW":
            diag.append((int(e[1]), int(e[2])))
        elif e[0] == "XB":
            m = int(e[3])
            bases.append((int(e[1]), int(e[2]), [int(x) for x in e[4 : 4 + m]]))
    if ai is None:
        return []
    d = out / args.name
    d.mkdir(parents=True, exist_ok=True)
    recs = []
    phases = ["early", "middle", "late"]
    for ph, (it, k) in zip(phases, pick(diag, 3)):
        w = read_vectors(dump / f"ipxW_{k}.txt")["W"]
        nrm = sp.csc_matrix(ai @ sp.diags(w) @ ai.T)
        mmwrite(d / f"ipx_normal_{it}.mtx", nrm, symmetric=True)
        wr = float(w.max() / w.min())
        recs.append(
            entry(
                f"{args.name}/ipx_normal_{ph}",
                f"{prefix}/{args.name}/ipx_normal_{it}.mtx",
                args.tier,
                args.family,
                "normal_eq",
                "scaled",
                ["spd"] + (["ill_conditioned"] if wr > 1e12 else []),
                {
                    "solver": "highs_ipx",
                    "ipm_iteration": it,
                    "diag_range": wr,
                    "source": args.source,
                },
            )
        )
    for ph, (it, _k, idx) in zip(phases, pick(bases, 3)):
        b = sp.csc_matrix(ai[:, idx])
        mmwrite(d / f"ipx_basis_{it}.mtx", b)
        recs.append(
            entry(
                f"{args.name}/ipx_basis_{ph}",
                f"{prefix}/{args.name}/ipx_basis_{it}.mtx",
                args.tier,
                args.family,
                "lp_basis",
                "scaled",
                ["ipm_preconditioner_basis"],
                {"solver": "highs_ipx", "ipm_iteration": it, "source": args.source},
            )
        )
    return recs


def hipo(args, dump: Path, out: Path, prefix: str) -> list[dict]:
    ev = [e for e in parse_events(dump) if e[0] == "H"]
    d = out / args.name
    d.mkdir(parents=True, exist_ok=True)
    recs = []
    for ph, (i, e) in zip(["early", "middle", "late"], pick(list(enumerate(ev)), 3)):
        k, kind, n = int(e[1]), e[2].lower(), int(e[3])
        rp, rd = float(e[5]), float(e[6])
        k_mat = sp.csc_matrix(scipy.io.mmread(str(dump / f"hipo_{k}.mtx")))
        if args.tier != "T0":
            mmwrite(d / f"hipo_{kind}_{i}.mtx", k_mat, symmetric=True)
        diag = k_mat.diagonal()
        if kind == "as":
            # (1,1) block: the first n_x entries hold -theta^-1 (< 0)
            nx = int(np.sum(diag < 0)) if np.any(diag < 0) else n
            reg = np.concatenate([np.full(nx, -rp), np.full(n - nx, rd)])
        else:
            reg = np.full(n, rd)
        k_reg = sp.csc_matrix(k_mat + sp.diags(reg))
        mmwrite(d / f"hipo_{kind}_{i}_reg.mtx", k_reg, symmetric=True)
        neg = diag[diag < 0]
        rng = float(np.abs(neg).max() / np.abs(neg).min()) if neg.size else None
        tags = ["kkt_quasi_definite" if kind == "as" else "spd"]
        if rng is not None and rng > 1e12:
            tags.append("ill_conditioned")
        variants = [("regularised", f"hipo_{kind}_{i}_reg")]
        if args.tier != "T0":
            variants.insert(0, ("scaled", f"hipo_{kind}_{i}"))
        for variant, fname in variants:
            recs.append(
                entry(
                    f"{args.name}/{fname}_{ph}",
                    f"{prefix}/{args.name}/{fname}.mtx",
                    args.tier,
                    args.family,
                    "kkt" if kind == "as" else "normal_eq",
                    "scaled",
                    tags + (["regularised"] if variant == "regularised" else []),
                    {
                        "solver": "highs_hipo",
                        "factorise_index": i,
                        "reg_primal": rp,
                        "reg_dual": rd,
                        "theta_inv_range": rng,
                        "source": args.source,
                    },
                )
            )
    return recs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("dump")
    ap.add_argument("out")
    ap.add_argument("name")
    ap.add_argument("--mode", required=True)
    ap.add_argument("--tier", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--max-inverts", type=int, default=12)
    ap.add_argument("--prefix", default="${GTLU_WORKLOAD_DIR}")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--model-a", default=None, help="unscaled A (.mtx)")
    ap.add_argument("--records", default=None)
    args = ap.parse_args()
    dump, out = Path(args.dump), Path(args.out)
    args.run_dir = args.run_dir or args.dump
    slim = args.tier == "T0"  # the bundle budget: no duplicate variants
    if args.mode in ("simplex", "mip", "pdlp_crossover") or (
        args.mode == "ipx" and not slim
    ):
        recs = simplex_like(args, dump, out, args.prefix)
    else:
        recs = []
    if args.mode == "ipx":
        recs += ipx(args, dump, out, args.prefix)
    if args.mode in ("hipo_as", "hipo_ne"):
        recs += hipo(args, dump, out, args.prefix)
    if args.mode == "pdlp_crossover" and args.model_a:
        a = sp.csc_matrix(scipy.io.mmread(args.model_a))
        recs += crossover_basis(args, dump, out, args.prefix, a)
    if args.records:
        p = Path(args.records)
        old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        old = [r for r in old if not r["name"].startswith(args.name + "/")]
        p.write_text(json.dumps(old + recs, indent=1) + "\n", encoding="utf-8")
    else:
        json.dump(recs, sys.stdout, indent=1)
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
