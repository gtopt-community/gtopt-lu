#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Build the complex benchmark cases of gtlu_bench_complex from MATPOWER
case files (link, not embed: the cases are generated on the user's
machine and never committed).

For every MATPOWER case given (``.m``, MATPOWER 2 format) it writes, in
complex Matrix Market (``complex symmetric`` when Y = Yᵀ, else
``complex general``):

``<case>/ybus.mtx``
    the bus admittance matrix Y = G + jB (π branches, off-nominal taps,
    the case's own phase shifters, bus shunts); complex symmetric unless
    the case has phase-shifting transformers.
``<case>/ybus_ps.mtx``
    the same with a phase shift of 5 degrees on every transformer without
    one (a non-symmetric Y), when the case has transformers.
``<case>/yomega_hNN.mtx``
    Y(h) = G + jhB_L + 1/(jh X) at harmonic orders h (series r + jhx,
    charging jhb/2, capacitive shunts jhB, reactive shunts 1/(jhX), loads
    as conductances, generators as x'' = 0.2 p.u. to ground): a sequence
    on one fixed pattern (refactors).
``<case>/pencil_bNN.mtx``
    J − σE of the linearised classical-machine DAE on the DC network,
    σ = −0.1 + jβ along the imaginary axis (a shift-invert eigensolver's
    systems; the pattern is fixed, a sequence).  Unknowns: rotor angles δ,
    speeds ω (states), bus angles θ (algebraic): δ' = ω_s ω, M ω' = −D ω −
    b_g (δ − θ_bus(g)), 0 = Σ_g b_g (δ_g − θ_bus(g)) e_bus(g) − B θ.

``grid_kK/rx0.mtx``, ``grid_kK/rx0p3.mtx`` (``--grid K``)
    the admittance matrix of a K x K grid network (branches 1/(r + jx),
    x = 0.05 + 0.01 (e mod 9), r = R/X · x, shunts j0.02, a generator
    admittance R/X − j10 at node 0), lossless (R/X = 0: purely imaginary,
    the real 2n form has a zero diagonal and the plain static order fails
    there) and lossy (R/X = 0.3); tier T0 for K <= 40, T1 for K <= 120,
    else T2.

and ``index.json`` (the gtlu_bench index format, docs: README, "Complex
cases"), every entry with ``"scalar": "complex"``.

Usage::

    tools/make_complex_cases.py OUT_DIR case14.m case118.m ... \\
        [--tier case118=T0 --tier case2383wp=T1 ...]

Needs numpy and scipy (scipy.io.mmwrite writes the Matrix Market files).
The MATPOWER cases are BSD-3-Clause (MATPOWER) / public IEEE data; cite
R. D. Zimmerman, C. E. Murillo-Sanchez and R. J. Thomas, "MATPOWER:
Steady-State Operations, Planning and Analysis Tools for Power Systems
Research and Education", IEEE Trans. Power Systems 26(1), 12-19, 2011.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp

HARMONICS = (0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0, 23.0, 25.0)
BETAS = tuple(0.5 * k for k in range(1, 27))  # rad/s, 0.08 .. 2.1 Hz


def _matrix(text: str, name: str) -> np.ndarray:
    """The numeric rows of ``mpc.<name> = [ ... ];``."""
    m = re.search(r"mpc\." + name + r"\s*=\s*\[(.*?)\];", text, re.DOTALL)
    if m is None:
        return np.zeros((0, 0))
    rows = []
    for line in m.group(1).splitlines():
        line = line.split("%", 1)[0].strip().rstrip(";").strip()
        if line:
            rows.append([float(v) for v in line.replace(";", " ").split()])
    width = max(len(r) for r in rows)
    return np.array([r + [0.0] * (width - len(r)) for r in rows])


def read_case(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    base = re.search(r"mpc\.baseMVA\s*=\s*([0-9.eE+-]+)", text)
    case = {
        "name": path.stem,
        "base": float(base.group(1)) if base else 100.0,
        "bus": _matrix(text, "bus"),
        "gen": _matrix(text, "gen"),
        "branch": _matrix(text, "branch"),
    }
    case["index"] = {int(b): k for k, b in enumerate(case["bus"][:, 0])}
    return case


def _branches(case: dict):
    for row in case["branch"]:
        if len(row) > 10 and row[10] == 0:
            continue  # out of service
        yield row


def ybus(case: dict, extra_shift_deg: float = 0.0, h: float | None = None):
    """Y (h = None) or Y(h) as a scipy CSC matrix."""
    n = len(case["bus"])
    idx = case["index"]
    rows, cols, vals = [], [], []

    def add(r, c, v):
        rows.append(r)
        cols.append(c)
        vals.append(v)

    hh = 1.0 if h is None else h
    for row in _branches(case):
        f, t = idx[int(row[0])], idx[int(row[1])]
        r, x, b = row[2], row[3], row[4]
        tap = row[8] if row[8] != 0.0 else 1.0
        shift = row[9]
        if extra_shift_deg and row[8] != 0.0 and shift == 0.0:
            shift = extra_shift_deg
        z = complex(r, hh * x)
        if z == 0:
            z = complex(0.0, 1e-6)
        ys = 1.0 / z
        half_b = 0.5j * hh * b
        tt = tap * complex(math.cos(math.radians(shift)), math.sin(math.radians(shift)))
        add(f, f, (ys + half_b) / (tap * tap))
        add(t, t, ys + half_b)
        add(f, t, -ys / tt.conjugate())
        add(t, f, -ys / tt)
    base = case["base"]
    for k, bus in enumerate(case["bus"]):
        gs, bs = bus[4] / base, bus[5] / base
        if h is None:
            add(k, k, complex(gs, bs))
        else:
            # capacitive shunts scale with h, reactors with 1/h; the
            # loads as conductances at nominal voltage
            bsh = bs * h if bs > 0 else bs / h
            add(k, k, complex(gs + max(bus[2], 0.0) / base, bsh))
    if h is not None:
        for g in case["gen"]:
            if len(g) > 7 and g[7] <= 0:
                continue
            add(idx[int(g[0])], idx[int(g[0])], 1.0 / complex(0.0, 0.2 * h))
    return sp.csc_matrix((np.array(vals, complex), (rows, cols)), shape=(n, n))


def pencil(case: dict, beta: float, alpha: float = -0.1):
    """J − σE of the classical-machine DAE on the DC network."""
    nb = len(case["bus"])
    idx = case["index"]
    gens = [g for g in case["gen"] if not (len(g) > 7 and g[7] <= 0)]
    ng = len(gens)
    n = 2 * ng + nb
    omega_s = 2.0 * math.pi * 50.0
    j = sp.lil_matrix((n, n))
    e = sp.lil_matrix((n, n))
    for k, row in enumerate(_branches(case)):
        del k
        f, t = idx[int(row[0])], idx[int(row[1])]
        x = row[3] if row[3] != 0.0 else 1e-4
        tap = row[8] if row[8] != 0.0 else 1.0
        bij = 1.0 / (x * tap)
        th = 2 * ng
        j[th + f, th + f] -= bij
        j[th + t, th + t] -= bij
        j[th + f, th + t] += bij
        j[th + t, th + f] += bij
    for k, g in enumerate(gens):
        bus = idx[int(g[0])]
        mbase = g[6] if len(g) > 6 and g[6] > 0 else 100.0
        h_inertia = 4.0 * mbase / 100.0  # H = 4 s on the machine base
        m = 2.0 * h_inertia / omega_s
        d = 0.02 * m * omega_s
        bg = mbase / 100.0 / 0.3  # x'd = 0.3 p.u. on the machine base
        dk, wk, th = k, ng + k, 2 * ng + bus
        j[dk, wk] = omega_s
        e[dk, dk] = 1.0
        j[wk, wk] = -d
        j[wk, dk] = -bg
        j[wk, th] = bg
        e[wk, wk] = m
        j[th, dk] += bg
        j[th, th] -= bg
    sigma = complex(alpha, beta)
    shape = (abs(j) + abs(e)).tocsc()
    a = (j.tocsc().astype(complex) - sigma * e.tocsc()).tocsc()
    return _on_pattern(a, shape)


def _on_pattern(a, shape):
    """`a` on the CSC pattern of `shape`, exact zeros kept as entries (a
    sequence of matrices shares one pattern)."""
    shape = shape.tocsc()
    shape.sort_indices()
    cols = np.repeat(np.arange(shape.shape[1]), np.diff(shape.indptr))
    vals = np.asarray(a.tocsr()[shape.indices, cols]).ravel().astype(complex)
    return sp.csc_matrix(
        (vals, shape.indices.copy(), shape.indptr.copy()), shape=shape.shape
    )


def grid(k: int, rx: float):
    """The K x K grid admittance matrix (module docstring)."""
    rows, cols, vals = [], [], []

    def add(r, c, v):
        rows.append(r)
        cols.append(c)
        vals.append(v)

    e = 0
    for r in range(k):
        for c in range(k):
            i = r * k + c
            add(i, i, 0.02j)
            for nb in (i + 1 if c + 1 < k else -1, i + k if r + 1 < k else -1):
                if nb < 0:
                    continue
                x = 0.05 + 0.01 * (e % 9)
                e += 1
                y = 1.0 / complex(rx * x, x)
                add(i, i, y)
                add(nb, nb, y)
                add(i, nb, -y)
                add(nb, i, -y)
    add(0, 0, complex(rx, -10.0))
    return sp.csc_matrix((vals, (rows, cols)), shape=(k * k, k * k))


def write(path: Path, m) -> str:
    m = m.tocsc()
    symmetric = (m - m.T).count_nonzero() == 0
    scipy.io.mmwrite(
        str(path),
        m.tocoo(),
        field="complex",
        symmetry="symmetric" if symmetric else "general",
    )
    return "symmetric" if symmetric else "general"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("cases", nargs="*", type=Path)
    ap.add_argument(
        "--grid", action="append", type=int, default=[], help="K x K grid networks"
    )
    ap.add_argument(
        "--tier", action="append", default=[], help="case=T0|T1|T2 (default T1)"
    )
    args = ap.parse_args(argv)
    tiers = dict(t.split("=", 1) for t in args.tier)
    args.out.mkdir(parents=True, exist_ok=True)
    entries = []
    for path in args.cases:
        case = read_case(path)
        name = case["name"]
        tier = tiers.get(name, "T1")
        d = args.out / name
        d.mkdir(exist_ok=True)

        def entry(stem, family, kind, sym, seq=None, tier=tier, name=name, extra=None):
            e = {
                "name": f"{name}/{stem}",
                "path": f"{name}/{stem}.mtx",
                "scalar": "complex",
                "symmetry": sym,
                "tier": tier,
                "family": family,
                "kind": kind,
                "variant": "raw",
                "tags": [],
            }
            if seq:
                e["sequence"] = seq
            if extra:
                e.update(extra)
            entries.append(e)

        y = ybus(case)
        entry("ybus", "ybus", "ybus", write(d / "ybus.mtx", y))
        has_tx = any(r[8] != 0.0 for r in _branches(case))
        if has_tx:
            yps = ybus(case, extra_shift_deg=5.0)
            entry("ybus_ps", "ybus_phase_shift", "ybus", write(d / "ybus_ps.mtx", yps))
        ys = [ybus(case, h=h) for h in HARMONICS]
        shape = sum(abs(m) for m in ys)
        paths = []
        for h, m in zip(HARMONICS, ys):
            stem = f"yomega_h{h:04.1f}".replace(".", "p")
            write(d / f"{stem}.mtx", _on_pattern(m, shape))
            paths.append(f"{name}/{stem}.mtx")
        entry(
            Path(paths[0]).stem,
            "harmonic_sweep",
            "yomega",
            "general",
            seq=paths[1:],
            extra={"harmonics": list(HARMONICS)},
        )
        entries[-1]["path"] = paths[0]
        paths = []
        for beta in BETAS:
            stem = f"pencil_b{beta:05.2f}".replace(".", "p")
            write(d / f"{stem}.mtx", pencil(case, beta))
            paths.append(f"{name}/{stem}.mtx")
        entry(
            Path(paths[0]).stem,
            "descriptor_pencil",
            "pencil",
            "general",
            seq=paths[1:],
            extra={"sigma_real": -0.1, "betas": list(BETAS)},
        )
        entries[-1]["path"] = paths[0]
        print(f"{name}: n = {y.shape[0]}, nnz(Y) = {y.nnz}", file=sys.stderr)
    for k in args.grid:
        name = f"grid_k{k}"
        d = args.out / name
        d.mkdir(exist_ok=True)
        tier = "T0" if k <= 40 else "T1" if k <= 120 else "T2"
        for rx, stem, family in (
            (0.0, "rx0", "grid_lossless"),
            (0.3, "rx0p3", "grid_lossy"),
        ):
            entries.append(
                {
                    "name": f"{name}/{stem}",
                    "path": f"{name}/{stem}.mtx",
                    "scalar": "complex",
                    "symmetry": write(d / f"{stem}.mtx", grid(k, rx)),
                    "tier": tier,
                    "family": family,
                    "kind": "ybus",
                    "variant": "raw",
                    "tags": ["lossless"] if rx == 0.0 else [],
                    "r_over_x": rx,
                }
            )
        print(f"{name}: n = {k * k}", file=sys.stderr)
    index = {
        "version": 1,
        "description": (
            "Complex cases (tools/make_complex_cases.py) from MATPOWER case "
            "files: Ybus, Ybus with phase shifters, harmonic sweeps Y(h), "
            "shifted descriptor pencils J - sigma E."
        ),
        "matrices": entries,
    }
    with (args.out / "index.json").open("w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
