# SPDX-License-Identifier: MIT OR Apache-2.0
"""Tests of tools/signal_to_mtx.py."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "signal_to_mtx", Path(__file__).with_name("signal_to_mtx.py")
)
assert _SPEC is not None and _SPEC.loader is not None
signal_to_mtx = importlib.util.module_from_spec(_SPEC)
sys.modules["signal_to_mtx"] = signal_to_mtx
_SPEC.loader.exec_module(signal_to_mtx)


def _csv(tmp_path: Path) -> Path:
    p = tmp_path / "ts.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "a", "b"])
        for k in range(21):
            w.writerow([k * 0.01, 2.0 * k, float(k)])
    return p


def test_resample_and_difference(tmp_path):
    out = tmp_path / "y.mtx"
    rc = signal_to_mtx.main(
        [
            "--csv",
            str(_csv(tmp_path)),
            "--column",
            "a",
            "--minus",
            "b",
            "--t0",
            "0.05",
            "--dt",
            "0.05",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "%%MatrixMarket matrix array real general"
    assert lines[2] == "4 1"
    y = [float(v) for v in lines[3:]]
    # a - b = k at k = 5, 10, 15, 20, mean 12.5 removed
    assert y == [-7.5, -2.5, 2.5, 7.5]


def test_errors(tmp_path):
    p = _csv(tmp_path)
    out = str(tmp_path / "y.mtx")
    base = ["--csv", str(p), "--column", "a", "--out", out]
    assert signal_to_mtx.main([*base, "--dt", "0"]) == 2
    assert signal_to_mtx.main([*base, "--dt", "1.0"]) == 2
