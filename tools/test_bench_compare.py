# SPDX-License-Identifier: MIT OR Apache-2.0
"""Tests of tools/bench_compare.py on synthetic gtlu-bench/1 documents."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "bench_compare", Path(__file__).with_name("bench_compare.py")
)
assert _SPEC is not None and _SPEC.loader is not None
bench_compare = importlib.util.module_from_spec(_SPEC)
sys.modules["bench_compare"] = bench_compare
_SPEC.loader.exec_module(bench_compare)


def _doc(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    scale=1.0, verdict="PASS", omega=1e-16, allocs=0, perts=0, noise=1.0
):
    def rec(v):
        return {
            "median": v,
            "iqr": 0.0,
            "samples": [v * (1 + 1e-4 * k) for k in range(5)],
        }

    results = []
    for k in range(6):
        base = 1000.0 * (k + 1)
        results.append(
            {
                "matrix": f"m{k}",
                "backend": "builtin",
                "variant": "raw",
                "verdict": verdict if k == 0 else "PASS",
                "speed": {
                    "allocations_after_first_factor": allocs if k == 0 else 0,
                    **{
                        op: {
                            "seconds": rec(base * scale * 1e-9),
                            "instructions": rec(base * scale),
                        }
                        for op in ("factor", "refactor", "solve")
                    },
                },
                "stability": [
                    {
                        "options": "default",
                        "verdict": verdict if k == 0 else "PASS",
                        "perturbations": perts if k == 0 else 0,
                        "growth": 2.0,
                        "rhs": [
                            {
                                "rhs": "ones",
                                "transpose": False,
                                "omega_ref": omega,
                                "fwd_err": 1e-15,
                                "verdict": "PASS",
                            }
                        ],
                    }
                ],
                "perturbation": {
                    "noise": [
                        {
                            "eps_a": 0,
                            "eps_b": 1e-8,
                            "kind": "componentwise",
                            "transpose": False,
                            "refine": True,
                            "ratio": noise,
                            "verdict": "PASS",
                        }
                    ],
                },
            }
        )
    return {"schema": "gtlu-bench/1", "results": results}


def _run(tmp_path, base, cand, *extra):
    pb = tmp_path / "base.json"
    pc = tmp_path / "cand.json"
    pb.write_text(json.dumps(base), encoding="utf-8")
    pc.write_text(json.dumps(cand), encoding="utf-8")
    return bench_compare.main(
        ["--base", str(pb), "--cand", str(pc), "--bootstrap", "200", *extra]
    )


def test_identical_is_no_change(tmp_path, capsys):
    """An A/A comparison reports no change."""
    assert _run(tmp_path, _doc(), _doc()) == 0
    assert "verdict: no change" in capsys.readouterr().out


def test_faster_is_improvement(tmp_path, capsys):
    """20 % fewer instructions everywhere is an improvement."""
    assert _run(tmp_path, _doc(), _doc(scale=0.8), "--require-improvement") == 0
    assert "verdict: improvement" in capsys.readouterr().out


def test_require_improvement_fails_without_one(tmp_path):
    """--require-improvement needs a significant gain."""
    assert _run(tmp_path, _doc(), _doc(), "--require-improvement") == 1


def test_slower_is_regression(tmp_path, capsys):
    """20 % slower is a regression and fails."""
    assert _run(tmp_path, _doc(), _doc(scale=1.2)) == 1
    out = capsys.readouterr().out
    assert "slower:" in out
    assert "verdict: regression" in out


def test_verdict_transition_fails(tmp_path, capsys):
    """PASS -> WARN is a stability transition."""
    assert _run(tmp_path, _doc(), _doc(verdict="WARN")) == 1
    assert "PASS -> WARN" in capsys.readouterr().out


def test_ten_times_worse_fails(tmp_path, capsys):
    """10x worse omega_ref fails, below the floor it does not."""
    assert _run(tmp_path, _doc(omega=1e-14), _doc(omega=1e-11)) == 1
    assert "10x worse" in capsys.readouterr().out
    # below the c*eps floor nothing counts
    assert _run(tmp_path, _doc(omega=1e-18), _doc(omega=1e-16)) == 0


def test_noise_ratio_tracked(tmp_path, capsys):
    """The observed / bound ratio of a noise case is tracked."""
    assert _run(tmp_path, _doc(noise=0.5), _doc(noise=8.0)) == 1
    assert "noise/" in capsys.readouterr().out


def test_allocations_fail(tmp_path, capsys):
    """Zero allocations must stay zero."""
    assert _run(tmp_path, _doc(), _doc(allocs=3)) == 1
    assert "allocations" in capsys.readouterr().out


def test_perturbation_count(tmp_path):
    """More perturbed pivots fail unless declared."""
    assert _run(tmp_path, _doc(), _doc(perts=2)) == 1
    assert _run(tmp_path, _doc(), _doc(perts=2), "--perturbation-change") == 0


def test_missing_matrix_fails(tmp_path, capsys):
    """A matrix missing from the candidate fails."""
    cand = _doc()
    cand["results"].pop()
    assert _run(tmp_path, _doc(), cand) == 1
    assert "missing in candidate" in capsys.readouterr().out


def test_directories_and_json_out(tmp_path):
    """Directories of runs pool; --json writes the verdict."""
    for side in ("a", "b"):
        d = tmp_path / side
        d.mkdir()
        for k in range(2):
            (d / f"r{k}.json").write_text(json.dumps(_doc()), encoding="utf-8")
    out = tmp_path / "cmp.json"
    rc = bench_compare.main(
        [
            "--base",
            str(tmp_path / "a"),
            "--cand",
            str(tmp_path / "b"),
            "--json",
            str(out),
            "--bootstrap",
            "100",
        ]
    )
    assert rc == 0
    assert json.loads(out.read_text(encoding="utf-8"))["verdict"] == "no change"


def test_no_documents(tmp_path):
    """No gtlu-bench/1 document is a usage error."""
    (tmp_path / "x.json").write_text("{}", encoding="utf-8")
    assert (
        bench_compare.main(
            ["--base", str(tmp_path / "x.json"), "--cand", str(tmp_path / "x.json")]
        )
        == 2
    )


def test_helpers():
    """The statistics helpers."""
    assert bench_compare.median([3.0, 1.0, 2.0]) == 2.0
    assert bench_compare.median([1.0, 2.0]) == 1.5
    assert bench_compare.iqr([1.0, 2.0]) == 0.0
    lo, hi = bench_compare.bootstrap_ci([1.0], 10, 1)
    assert lo == hi == 1.0
    d = copy.deepcopy(_doc())
    assert "stability/default/rhs/ones/N" in bench_compare.walk_records(d["results"][0])
