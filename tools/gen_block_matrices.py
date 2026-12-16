#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Block-structured matrices from public power-system data for gtlu_block_bench.

* three-phase bus admittance matrices Y_abc (real form, 6 x 6 blocks per
  bus) of the IEEE 13 / 34 / 123-node test feeders, read from their
  OpenDSS scripts (IEEE PES Distribution System Analysis Subcommittee
  test feeders; W. H. Kersting, "Radial distribution test feeders",
  IEEE PES Winter Meeting 2001; OpenDSS copies in the EPRI / dss-extensions
  electricdss-tst repository, Distrib/IEEETestCases);
* polar-form AC power-flow Jacobians (2 x 2 blocks per bus) of MATPOWER
  cases (R. D. Zimmerman, C. E. Murillo-Sanchez and R. J. Thomas,
  "MATPOWER", IEEE Trans. Power Syst. 26(1), 2011; the ACTIVSg synthetic
  grids of A. B. Birchfield et al., IEEE Trans. Power Syst. 32(4), 2017),
  at the solved voltages stored in the case, every non-slack bus a PQ bus.

The matrices are Matrix Market coordinate files with a "% block_size b"
comment; the index entries go to ``<out>/index.json`` (written with the
json module).  Models: OpenDSS lines from their line codes (or inline
r / x matrices, switches as r1 / x1), shunt capacitance split to both
ends; transformers and regulators as series impedances referred to
winding 1 (turns ratios are not modelled: the matrix is a test matrix,
not a power-flow model); loads and capacitors as constant admittances at
their rated kV; the source bus stiff; a phase a bus lacks gets a unit
diagonal.

Usage: gen_block_matrices.py --feeders DIR --matpower DIR --out DIR
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

UNITS_TO_MILES = {
    "mi": 1.0,
    "kft": 1000.0 / 5280.0,
    "ft": 1.0 / 5280.0,
    "km": 0.621371,
    "m": 0.000621371,
    "none": 1.0,
}


def _tokens(text: str) -> list[list[str]]:
    """OpenDSS commands (with '~' continuations), comments dropped."""
    cmds: list[str] = []
    for raw in text.splitlines():
        line = raw.split("!")[0].split("//")[0].strip()
        if not line:
            continue
        if line.startswith("~") and cmds:
            cmds[-1] += " " + line[1:]
        else:
            cmds.append(line)
    out = []
    for c in cmds:
        c = re.sub(r"\s*=\s*", "=", c)
        # keep (...), [...] and "..." groups as one token
        toks = re.findall(
            r'[^\s=]+=\([^)]*\)|[^\s=]+=\[[^\]]*\]|[^\s=]+="[^"]*"|[^\s=]+=\'[^\']*\'|[^\s]+=[^\s]+|[^\s]+',
            c,
        )
        out.append(toks)
    return out


def _kv(toks: list[str]) -> dict[str, str]:
    """key=value pairs; a repeated key (wdg=2 bus=...) is stored as key2."""
    d: dict[str, str] = {}
    for t in toks:
        if "=" in t:
            k, v = t.split("=", 1)
            k = k.lower()
            if k in d:
                k += "2"
            d[k] = v.strip("()[]\"'")
    return d


def _num(v: str) -> float:
    """A number, or OpenDSS in-line RPN such as '8 1000 /'."""
    parts = v.split()
    if len(parts) == 1:
        return float(parts[0])
    stack: list[float] = []
    for p in parts:
        if p in "+-*/" and len(stack) >= 2:
            y, x = stack.pop(), stack.pop()
            stack.append({"+": x + y, "-": x - y, "*": x * y, "/": x / y}[p])
        else:
            stack.append(float(p))
    return stack[-1]


def _matrix(spec: str, n: int) -> np.ndarray:
    """OpenDSS lower-triangular 'a | b c | d e f' to a full n x n."""
    rows = [r.split() for r in spec.replace(",", " ").split("|")]
    m = np.zeros((n, n))
    for i, r in enumerate(rows[:n]):
        for j, v in enumerate(r[: i + 1]):
            m[i, j] = m[j, i] = float(v)
    return m


def _bus(spec: str, nph: int) -> tuple[str, list[int]]:
    parts = spec.lower().split(".")
    name = parts[0]
    ph = [int(p) - 1 for p in parts[1:] if p.isdigit() and 1 <= int(p) <= 3]
    if not ph:
        ph = list(range(nph))
    return name, ph


class Feeder:
    def __init__(self) -> None:
        self.bus: dict[str, int] = {}
        self.phases: dict[int, set[int]] = {}
        self.y: dict[tuple[int, int], np.ndarray] = {}

    def idx(self, name: str) -> int:
        if name not in self.bus:
            self.bus[name] = len(self.bus)
            self.phases[self.bus[name]] = set()
        return self.bus[name]

    def blk(self, i: int, j: int) -> np.ndarray:
        if (i, j) not in self.y:
            self.y[(i, j)] = np.zeros((3, 3), dtype=complex)
        return self.y[(i, j)]

    def series(
        self,
        a: str,
        pa: list[int],
        b: str,
        pb: list[int],
        z: np.ndarray,
        bsh: np.ndarray | None,
    ) -> None:
        i, j = self.idx(a), self.idx(b)
        ys = np.linalg.inv(z)
        self.phases[i].update(pa)
        self.phases[j].update(pb)
        for r in range(len(pa)):
            for c in range(len(pa)):
                sh = 0.5j * bsh[r, c] if bsh is not None else 0.0
                self.blk(i, i)[pa[r], pa[c]] += ys[r, c] + sh
                self.blk(j, j)[pb[r], pb[c]] += ys[r, c] + sh
                self.blk(i, j)[pa[r], pb[c]] -= ys[r, c]
                self.blk(j, i)[pb[r], pa[c]] -= ys[r, c]

    def shunt(self, a: str, ph: list[int], y: complex) -> None:
        i = self.idx(a)
        self.phases[i].update(ph)
        for p in ph:
            self.blk(i, i)[p, p] += y

    def real_form(self) -> tuple[int, list[tuple[int, int, float]]]:
        nb = len(self.bus)
        for i in range(nb):
            self.blk(i, i)
        ent = []
        for (i, j), y in sorted(self.y.items()):
            for r in range(3):
                for c in range(3):
                    g, b = y[r, c].real, y[r, c].imag
                    if i == j and r == c and r not in self.phases[i]:
                        g = 1.0
                    ent += [
                        (6 * i + r, 6 * j + c, g),
                        (6 * i + r, 6 * j + 3 + c, -b),
                        (6 * i + 3 + r, 6 * j + c, b),
                        (6 * i + 3 + r, 6 * j + 3 + c, g),
                    ]
        return 6 * nb, ent


def read_feeder(master: Path) -> Feeder:
    cmds: list[list[str]] = []

    def load(path: Path) -> None:
        for t in _tokens(path.read_text(errors="replace")):
            if t[0].lower() == "redirect" and len(t) > 1:
                p = path.parent / t[1]
                if not p.is_file():
                    p = path.parent.parent / t[1]
                load(p)
            else:
                cmds.append(t)

    load(master)
    codes: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    xfmr_like: dict[str, dict[str, str]] = {}
    f = Feeder()
    for t in cmds:
        if t[0].lower() != "new" or len(t) < 2:
            continue
        head = t[1]
        if "=" in head:
            head = head.split("=", 1)[1]
        kind, _, name = head.partition(".")
        kind = kind.lower()
        d = _kv(t[2:])
        if kind == "circuit":
            bname, ph = _bus(d.get("bus1", "sourcebus"), 3)
            f.shunt(bname, ph, 1.0 / complex(0.001, 0.01))
        elif kind == "linecode":
            n = int(d.get("nphases", "3"))
            units = UNITS_TO_MILES.get(d.get("units", "none").lower(), 1.0)
            r = (
                _matrix(d.get("rmatrix", "0"), n)
                if "rmatrix" in d
                else np.eye(n) * float(d.get("r1", "0.01"))
            )
            x = (
                _matrix(d.get("xmatrix", "0"), n)
                if "xmatrix" in d
                else np.eye(n) * float(d.get("x1", "0.01"))
            )
            cm = (
                _matrix(d.get("cmatrix", "0"), n)
                if "cmatrix" in d
                else np.zeros((n, n))
            )
            # per unit length -> per mile; c in nF -> b = 2 pi 60 c (S)
            codes[name.lower()] = (
                (r + 1j * x) / units,
                2 * math.pi * 60 * cm * 1e-9 / units,
                1.0,
            )
        elif kind == "line":
            nph = int(d.get("phases", "3"))
            a, pa = _bus(d.get("bus1", ""), nph)
            b, pb = _bus(d.get("bus2", ""), nph)
            n = len(pa)
            length = float(d.get("length", "1"))
            miles = length * UNITS_TO_MILES.get(d.get("units", "none").lower(), 1.0)
            if (
                d.get("switch", "n").lower().startswith(("y", "t"))
                or "linecode" not in d
            ):
                r1 = float(d.get("r1", "1e-4"))
                x1 = float(d.get("x1", "1e-4"))
                z = np.eye(n) * complex(max(r1, 1e-4), max(x1, 1e-4))
                f.series(a, pa, b, pb, z, None)
                continue
            zc, bc, _ = codes[d["linecode"].lower()]
            sel = list(range(n)) if zc.shape[0] == n else pa
            z = zc[np.ix_(sel, sel)] * miles
            bsh = bc[np.ix_(sel, sel)] * miles
            f.series(a, pa, b, pb, z, bsh)
        elif kind == "transformer":
            if "like" in d and d["like"].lower() in xfmr_like:
                base = dict(xfmr_like[d["like"].lower()])
                base.update(d)
                d = base
            xfmr_like[name.lower()] = d
            nph = int(d.get("phases", "3"))
            buses = (
                re.split(r"[\s,]+", d["buses"].strip())
                if "buses" in d
                else [d.get("bus", ""), d.get("bus2", "")]
            )
            buses = [x for x in buses if x]
            if len(buses) < 2:
                continue
            a, pa = _bus(buses[0], nph)
            b, pb = _bus(buses[1], nph)
            kvs = [
                float(v)
                for v in re.split(r"[\s,]+", d.get("kvs", d.get("kv", "4.16")).strip())
                if v
            ]
            kvas = [
                float(v)
                for v in re.split(
                    r"[\s,]+", d.get("kvas", d.get("kva", "1000")).strip()
                )
                if v
            ]
            pct_r = _num(d["%r"]) * 2 if "%r" in d else _num(d.get("%loadloss", "0.5"))
            pct_x = _num(d.get("xhl", "1"))
            zb = kvs[0] ** 2 / (kvas[0] / 1000.0)
            z = (
                np.eye(len(pa))
                * complex(max(pct_r, 1e-3), max(pct_x, 1e-3))
                / 100.0
                * zb
            )
            f.series(a, pa, b, pb, z, None)
        elif kind in ("load", "capacitor"):
            nph = int(d.get("phases", "3"))
            a, pa = _bus(d.get("bus1", ""), nph)
            kv = _num(d.get("kv") or "4.16")
            v_ln2 = (kv * 1e3) ** 2 / (3.0 if nph >= 3 else 1.0)
            if kind == "load":
                s = (
                    complex(float(d.get("kw", "0")), float(d.get("kvar", "0")))
                    * 1e3
                    / max(len(pa), 1)
                )
                y = s.conjugate() / v_ln2
            else:
                y = complex(
                    0.0, float(d.get("kvar", "0")) * 1e3 / max(len(pa), 1) / v_ln2
                )
            f.shunt(a, pa, y)
    return f


def read_matpower(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    text = path.read_text()

    def block(name: str) -> np.ndarray:
        m = re.search(r"mpc\." + name + r"\s*=\s*\[(.*?)\];", text, re.DOTALL)
        if m is None:
            raise ValueError(f"{path}: no mpc.{name}")
        rows = []
        for line in m.group(1).splitlines():
            line = line.split("%")[0].strip().rstrip(";")
            if line:
                rows.append([float(v) for v in line.replace(";", " ").split()])
        width = max(len(r) for r in rows)
        return np.array([r + [0.0] * (width - len(r)) for r in rows])

    base = float(re.search(r"mpc\.baseMVA\s*=\s*([\d.]+)", text).group(1))  # type: ignore[union-attr]
    return block("bus"), block("branch"), base


def polar_jacobian(
    bus: np.ndarray, branch: np.ndarray, base: float
) -> tuple[int, list[tuple[int, int, float]]]:
    ids = {int(b): k for k, b in enumerate(bus[:, 0])}
    n = len(ids)
    y: dict[tuple[int, int], complex] = {}

    def add(i: int, j: int, v: complex) -> None:
        y[(i, j)] = y.get((i, j), 0.0) + v

    for br in branch:
        if br.shape[0] > 10 and br[10] == 0:
            continue
        f, t = ids[int(br[0])], ids[int(br[1])]
        ys = 1.0 / complex(br[2], br[3]) if (br[2] or br[3]) else 1e6
        bc = br[4]
        tap = br[8] if br[8] else 1.0
        tap_c = tap * complex(
            math.cos(math.radians(br[9])), math.sin(math.radians(br[9]))
        )
        add(f, f, (ys + 0.5j * bc) / (tap * tap))
        add(t, t, ys + 0.5j * bc)
        add(f, t, -ys / tap_c.conjugate())
        add(t, f, -ys / tap_c)
    for k, b in enumerate(bus):
        add(k, k, complex(b[4], b[5]) / base)
    vm = bus[:, 7]
    va = np.radians(bus[:, 8])
    slack = next(k for k, b in enumerate(bus) if int(b[1]) == 3)
    p = np.zeros(n)
    q = np.zeros(n)
    for (i, k), v in y.items():
        t = va[i] - va[k]
        p[i] += vm[i] * vm[k] * (v.real * math.cos(t) + v.imag * math.sin(t))
        q[i] += vm[i] * vm[k] * (v.real * math.sin(t) - v.imag * math.cos(t))
    pos = {}
    for k in range(n):
        if k != slack:
            pos[k] = len(pos)
    ent = []
    for (i, k), v in y.items():
        if i == slack or k == slack:
            continue
        r, c = 2 * pos[i], 2 * pos[k]
        g, bb = v.real, v.imag
        vi = vm[i]
        if i != k:
            t = va[i] - va[k]
            vk = vm[k]
            ent += [
                (r, c, vi * vk * (g * math.sin(t) - bb * math.cos(t))),
                (r, c + 1, vi * (g * math.cos(t) + bb * math.sin(t))),
                (r + 1, c, -vi * vk * (g * math.cos(t) + bb * math.sin(t))),
                (r + 1, c + 1, vi * (g * math.sin(t) - bb * math.cos(t))),
            ]
        else:
            ent += [
                (r, c, -q[i] - bb * vi * vi),
                (r, c + 1, p[i] / vi + g * vi),
                (r + 1, c, p[i] - g * vi * vi),
                (r + 1, c + 1, q[i] / vi - bb * vi),
            ]
    return 2 * (n - 1), ent


def write_mtx(
    path: Path, n: int, ent: list[tuple[int, int, float]], b: int, note: str
) -> int:
    acc: dict[tuple[int, int], float] = {}
    for i, j, v in ent:
        acc[(i, j)] = acc.get((i, j), 0.0) + v
    with path.open("w") as fh:
        fh.write("%%MatrixMarket matrix coordinate real general\n")
        fh.write(f"% {note}\n% block_size {b}\n")
        fh.write(f"{n} {n} {len(acc)}\n")
        for (i, j), v in sorted(acc.items(), key=lambda e: (e[0][1], e[0][0])):
            fh.write(f"{i + 1} {j + 1} {float(v)!r}\n")
    return len(acc)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--feeders",
        type=Path,
        required=True,
        help="OpenDSS IEEETestCases dir (34Bus/, 123Bus/, 13Bus/)",
    )
    ap.add_argument(
        "--matpower",
        type=Path,
        required=True,
        help="dir with case118.m, case300.m, ...",
    )
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    index = []
    feeders = {
        "ieee13": ("13Bus", "IEEE13Nodeckt.dss", "T1"),
        "ieee34": ("34Bus", "ieee34Mod1.dss", "T2"),
        "ieee123": ("123Bus", "IEEE123Master.dss", "T2"),
    }
    for name, (sub, master, tier) in feeders.items():
        path = a.feeders / sub / master
        if not path.is_file():
            print(f"skip {name}: {path} missing")
            continue
        f = read_feeder(path)
        n, ent = f.real_form()
        nnz = write_mtx(
            a.out / f"{name}_yabc.mtx",
            n,
            ent,
            6,
            f"Y_abc real form of the {name} test feeder ({len(f.bus)} buses)",
        )
        index.append(
            {
                "name": f"{name}_yabc",
                "file": f"{name}_yabc.mtx",
                "tier": tier,
                "family": "feeder_3ph",
                "kind": "literature",
                "block_size": 6,
            }
        )
        print(f"{name}: buses {len(f.bus)} n {n} nnz {nnz}")
    cases = {
        "case118": "T1",
        "case300": "T2",
        "case_ACTIVSg2000": "T2",
        "case_ACTIVSg10k": "T2",
    }
    for name, tier in cases.items():
        path = a.matpower / f"{name}.m"
        if not path.is_file():
            print(f"skip {name}: {path} missing")
            continue
        n, ent = polar_jacobian(*read_matpower(path))
        nnz = write_mtx(
            a.out / f"{name}_polar_jac.mtx",
            n,
            ent,
            2,
            f"polar AC Jacobian of MATPOWER {name}, all non-slack buses PQ",
        )
        index.append(
            {
                "name": f"{name}_polar_jac",
                "file": f"{name}_polar_jac.mtx",
                "tier": tier,
                "family": "acpf_polar",
                "kind": "jacobian_ac",
                "block_size": 2,
            }
        )
        print(f"{name}: n {n} nnz {nnz}")
    (a.out / "index.json").write_text(json.dumps({"matrices": index}, indent=2) + "\n")


if __name__ == "__main__":
    main()
