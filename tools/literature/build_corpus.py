#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Assemble the literature corpus indexes from the fetched matrices, their
fingerprints and the HiGHS workload records.

    python3 -I tools/literature/build_corpus.py --fingerprints FP.json
        [--real-fingerprints FPR.json] [--fetch-dir ~/data/fuentes]
        [--workload-dir ~/data/fuentes/gtlu_workloads]

Writes
  test/data/literature/matrices/<group>__<name>.mtx  T0 SuiteSparse
                                files, copied unchanged (their metadata
                                header kept, as the collection asks)
  test/data/literature/index.json        T0: bundled, relative paths
  test/data/literature/index_fetch.json  T1 + T2: ${GTLU_LITERATURE_DIR}
                                (= the fetch dir) and ${GTLU_WORKLOAD_DIR}
                                paths, "fetch": true
  test/data/literature/coverage.json     dedup decisions + coverage
Both indexes use schema version 1 of the real-case bundle (name, path,
tier, family, kind, variant, tags, sequence, ...) plus "public",
"fetch", "source", "licence", "ss_id" and "fingerprint".
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import catalog
import fingerprint as fpmod

ROOT = HERE.parent.parent
DATA = ROOT / "test" / "data" / "literature"
TIER_RANK = {"T0": 0, "T1": 1, "T2": 2}
FP_KEEP = (
    "n",
    "nnz",
    "pattern_symmetry",
    "numeric_symmetric",
    "zero_diagonal",
    "structural_rank",
    "btf_blocks",
    "btf_largest",
    "diag_dominant_rows",
    "dense_columns",
    "dense_rows",
    "value_range",
    "kappa1_est",
    "growth_gepp",
    "fill_ratio",
)


def ss_ids(fetch: Path) -> dict[str, int]:
    """group/name -> SuiteSparse id (row order of ssstats.csv)."""
    p = fetch / "suitesparse_stats" / "ssstats.csv"
    if not p.exists():
        return {}
    with p.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))[2:]
    return {f"{r[0]}/{r[1]}": i + 1 for i, r in enumerate(rows)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--fingerprints", required=True)
    ap.add_argument("--real-fingerprints", default=None)
    ap.add_argument("--fetch-dir", default=str(Path.home() / "data" / "fuentes"))
    ap.add_argument(
        "--workload-dir",
        default=str(Path.home() / "data" / "fuentes" / "gtlu_workloads"),
    )
    args = ap.parse_args()
    fetch = Path(args.fetch_dir).expanduser()
    wdir = Path(args.workload_dir).expanduser()
    fps = {
        Path(r["file"]).stem: r
        for r in json.loads(Path(args.fingerprints).read_text(encoding="utf-8"))
        if "error" not in r
    }
    real = []
    if args.real_fingerprints:
        real = [
            r
            for r in json.loads(
                Path(args.real_fingerprints).read_text(encoding="utf-8")
            )
            if "error" not in r and r.get("n")
        ]
    ids = ss_ids(fetch)
    src = catalog.SOURCES["suitesparse"]

    # ---- dedup: in catalogue order, against the kept ones and the real
    # bundle (the gallery is dense / synthetic: different by construction,
    # checked by family in the coverage table)
    kept: list[tuple[str, dict]] = []
    decisions = []
    t0: list[dict] = []
    ext: list[dict] = []
    (DATA / "matrices").mkdir(parents=True, exist_ok=True)
    for stale in (DATA / "matrices").glob("*.mtx"):
        stale.unlink()
    for gn, family, tier, why in catalog.SUITESPARSE:
        group, name = gn.split("/")
        fp = fps.get(name)
        if fp is None:
            decisions.append({"matrix": gn, "kept": False, "why": "no fingerprint"})
            continue
        dup = next(
            (k for k, f in kept if fpmod.near_duplicate(fp, f)),
            None,
        )
        dup_real = next(
            (
                Path(r["file"]).parent.name + "/" + Path(r["file"]).stem
                for r in real
                if fpmod.near_duplicate(fp, r)
            ),
            None,
        )
        if dup or dup_real:
            decisions.append(
                {
                    "matrix": gn,
                    "kept": False,
                    "why": f"near duplicate of {dup or dup_real}",
                }
            )
            continue
        kept.append((gn, fp))
        decisions.append({"matrix": gn, "kept": True, "tier": tier, "why": why})
        e = {
            "name": f"ss/{group}/{name}",
            "tier": tier,
            "family": family,
            "kind": "literature",
            "variant": "raw",
            "tags": fp.get("tags", []),
            "source": "suitesparse",
            "licence": src["licence"],
            "public": True,
            "ss_id": ids.get(gn),
            "why": why,
            "fingerprint": {k: fp.get(k) for k in FP_KEEP},
        }
        if tier == "T0":
            dst = DATA / "matrices" / f"{group}__{name}.mtx"
            shutil.copyfile(fp["file"], dst)
            e["path"] = f"matrices/{group}__{name}.mtx"
            e["fetch"] = False
            t0.append(e)
        else:
            e["path"] = (
                f"${{GTLU_LITERATURE_DIR}}/suitesparse/{group}/{name}/{name}/{name}.mtx"
            )
            e["fetch"] = True
            ext.append(e)

    # ---- workloads (records written by gen_workloads.sh)
    for rec_file, bucket, public_default in (
        (DATA / "workloads" / "records.json", t0, True),
        (wdir / "records.json", ext, None),
        (wdir / "cuopt" / "records.json", ext, None),
    ):
        if not rec_file.exists():
            continue
        for r in json.loads(rec_file.read_text(encoding="utf-8")):
            s = r.get("source", "suitesparse")
            if r.get("tier") == "T0" and bucket is ext:
                continue  # T0 records are bundled from workloads/
            r["public"] = (
                public_default
                if public_default is not None
                else bool(catalog.SOURCES[s]["bundle"])
            )
            r["fetch"] = bucket is ext
            r["licence"] = catalog.SOURCES[s]["licence"]
            bucket.append(r)

    def write(path: Path, entries: list[dict], desc: str) -> None:
        doc = {"version": 1, "description": desc, "matrices": entries}
        path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")

    write(
        DATA / "index.json",
        t0,
        "gtopt-lu literature corpus, T0 (bundled): SuiteSparse Matrix "
        "Collection matrices and HiGHS workloads on SuiteSparse LPnetlib "
        "LPs, CC-BY 4.0 (NOTICE).  Paths relative to this file.",
    )
    write(
        DATA / "index_fetch.json",
        ext,
        "gtopt-lu literature corpus, T1 + T2 (fetch-only): "
        "GTLU_LITERATURE_DIR = the fetch dir of "
        "tools/literature/fetch_corpus.py, GTLU_WORKLOAD_DIR = the output "
        "of tools/literature/gen_workloads.sh.",
    )
    # ---- coverage: family x kind x tier x tags
    cov: dict[str, dict] = {}
    for e in t0 + ext:
        c = cov.setdefault(
            e["family"], {"kinds": set(), "tiers": set(), "tags": set(), "count": 0}
        )
        c["kinds"].add(e["kind"])
        c["tiers"].add(e["tier"])
        c["tags"].update(e.get("tags", []))
        c["count"] += 1
    (DATA / "coverage.json").write_text(
        json.dumps(
            {
                "decisions": decisions,
                "coverage": {
                    f: {k: sorted(v) if isinstance(v, set) else v for k, v in c.items()}
                    for f, c in sorted(cov.items())
                },
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"T0 {len(t0)} entries, fetch {len(ext)} entries")
    print(f"dropped {sum(1 for d in decisions if not d['kept'])} near duplicates")
    return 0


if __name__ == "__main__":
    sys.exit(main())
