# SPDX-License-Identifier: MIT OR Apache-2.0
"""A time-series column of a CSV file as a Matrix Market vector.

The input of the gtlu_bench ``signal_file`` entries (docs/benchmarks.md):
a ringdown record, e.g. the rotor-speed difference of the Kundur two-area
case, from which the bench builds the square Hankel matrix::

    python3 tools/signal_to_mtx.py --csv powerfactory_k2a.csv \\
        --column G1.speed --minus G3.speed --t0 1.2 --dt 0.05 \\
        --out kundur_k2a_dw13.mtx

Samples are taken at t0, t0 + dt, ... (the nearest record at or after
each time), the mean is removed (the Hankel of a ringdown is about its
oscillation, not its offset).
"""

from __future__ import annotations

import argparse
import bisect
import csv
import sys
from pathlib import Path


def resample(
    times: list[float], values: list[float], t0: float, dt: float
) -> list[float]:
    """Values at t0 + k dt (the first record at or after each time)."""
    out = []
    t = t0
    while True:
        k = bisect.bisect_left(times, t - 1e-12)
        if k >= len(times):
            return out
        out.append(values[k])
        t += dt


def read_series(path: Path, column: str, minus: str) -> tuple[list[float], list[float]]:
    """(t, column - minus) of a CSV with a header row and a ``t`` column."""
    times, values = [], []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v = float(row[column])
            if minus:
                v -= float(row[minus])
            times.append(float(row["t"]))
            values.append(v)
    return times, values


def write_mtx(path: Path, y: list[float], comment: str) -> None:
    """A dense Matrix Market column vector."""
    lines = [
        "%%MatrixMarket matrix array real general",
        f"% {comment}",
        f"{len(y)} 1",
    ]
    lines += [repr(v) for v in y]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--column", required=True)
    ap.add_argument("--minus", default="")
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--dt", type=float, required=True)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    if args.dt <= 0:
        print("signal_to_mtx: --dt must be positive", file=sys.stderr)
        return 2
    times, values = read_series(args.csv, args.column, args.minus)
    y = resample(times, values, args.t0, args.dt)
    if len(y) < 3:
        print("signal_to_mtx: fewer than 3 samples", file=sys.stderr)
        return 2
    mean = sum(y) / len(y)
    y = [v - mean for v in y]
    what = args.column + (f" - {args.minus}" if args.minus else "")
    write_mtx(args.out, y, f"{what} from t = {args.t0} s every {args.dt} s")
    print(f"{args.out}: {len(y)} samples")
    return 0


if __name__ == "__main__":
    sys.exit(main())
