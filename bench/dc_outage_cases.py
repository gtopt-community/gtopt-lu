#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Write the DC branch-outage cases of gtlu_mrhs_bench / the LODF tests.

Per case, into OUT/<name>/:

- ``B.mtx``: the reduced DC susceptance matrix (one reference bus per
  island dropped, the max-degree bus), symmetric, per unit;
- ``branches.mtx``: an m x 3 Matrix Market array, one row per branch
  corridor (parallel circuits merged): reduced index of the from bus,
  of the to bus (-1 = a reference bus), susceptance b (p.u.).

Sources:

- a gtopt-lu network bundle dir (``--bundle``: ``*_stage001_Bbus_pu.mtx``
  + ``*_stage001_buses.json``): branches are the off-diagonal entries of
  Bbus, b = -Bbus_ij;
- a MATPOWER case (``--matpower``): b = 1 / (x * tap) of the in-service
  branches (MATPOWER makeBdc, phase shifts ignored).

The data stay private (never committed); this script is the recipe.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp
import scipy.sparse.csgraph as csg


def reduce_and_write(name: str, bbus: sp.spmatrix, keep: np.ndarray, out: Path) -> None:
    nb = bbus.shape[0]
    bb = sp.coo_matrix(bbus)
    newidx = -np.ones(nb, dtype=np.int64)
    newidx[keep] = np.arange(len(keep))
    rows = []
    for i, j, v in zip(bb.row, bb.col, bb.data):
        if i < j and v != 0.0:
            rows.append((newidx[i], newidx[j], -v))
    bred = sp.csc_matrix(bbus)[keep][:, keep]
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    scipy.io.mmwrite(
        str(d / "B.mtx"),
        sp.coo_matrix(bred),
        symmetry="symmetric",
        comment=f"gtlu DC reduced B of {name}, p.u.",
    )
    arr = np.array(
        [(f, t, b) for f, t, b in rows if not (f < 0 and t < 0)], dtype=float
    )
    scipy.io.mmwrite(
        str(d / "branches.mtx"),
        arr,
        comment=f"gtlu DC branch corridors of {name}: from to b (-1 = reference)",
    )
    print(f"{name}: n={bred.shape[0]} nnz={bred.nnz} branches={len(arr)}")


def from_bundle(path: Path, out: Path, name: str) -> None:
    bfile = next(path.glob("*_stage001_Bbus_pu.mtx"))
    buses = json.loads(next(path.glob("*_stage001_buses.json")).read_text())
    bbus = sp.csc_matrix(scipy.io.mmread(str(bfile)))
    reduce_and_write(name, bbus, np.array(buses["reduced_keep_index"]), out)


def mp_matrix(text: str, key: str) -> np.ndarray:
    m = re.search(rf"mpc\.{key}\s*=\s*\[(.*?)\];", text, re.DOTALL)
    assert m is not None
    rows = []
    for line in m.group(1).splitlines():
        line = line.split("%")[0].strip().rstrip(";").strip()
        if line:
            rows.append([float(x) for x in line.split()])
    return np.array(rows)


def from_matpower(path: Path, out: Path, name: str) -> None:
    text = path.read_text()
    bus = mp_matrix(text, "bus")
    br = mp_matrix(text, "branch")
    ids = {int(b): k for k, b in enumerate(bus[:, 0])}
    nb = len(ids)
    br = br[br[:, 10] > 0]
    f = np.array([ids[int(x)] for x in br[:, 0]])
    t = np.array([ids[int(x)] for x in br[:, 1]])
    tap = np.where(br[:, 8] == 0.0, 1.0, br[:, 8])
    b = 1.0 / (br[:, 3] * tap)
    a = sp.csc_matrix(
        (
            np.r_[np.ones(len(f)), -np.ones(len(f))],
            (np.r_[np.arange(len(f)), np.arange(len(f))], np.r_[f, t]),
        ),
        shape=(len(f), nb),
    )
    bbus = (a.T @ sp.diags(b) @ a).tocsc()
    bbus.sum_duplicates()
    ncomp, labels = csg.connected_components(abs(bbus) > 0, directed=False)
    deg = np.diff(sp.csr_matrix(bbus).indptr)
    drop = [
        max(np.flatnonzero(labels == c), key=lambda i: deg[i]) for c in range(ncomp)
    ]
    keep = np.array([i for i in range(nb) if i not in set(drop)])
    reduce_and_write(name, bbus, keep, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--bundle",
        nargs=2,
        action="append",
        default=[],
        metavar=("NAME", "NETWORK_DIR"),
    )
    ap.add_argument(
        "--matpower", nargs=2, action="append", default=[], metavar=("NAME", "CASE_M")
    )
    args = ap.parse_args()
    for name, p in args.bundle:
        from_bundle(Path(p), args.out, name)
    for name, p in args.matpower:
        from_matpower(Path(p), args.out, name)


if __name__ == "__main__":
    main()
