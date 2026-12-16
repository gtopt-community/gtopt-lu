#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Download the literature corpus of gtopt-lu (link, not embed).

    python3 -I tools/literature/fetch_corpus.py [--tier T1] [--dest DIR]
        [--only lp|matrices|mip|mittelmann] [--print-manifest]
        [--write-manifest]

Every archive listed in catalog.py up to --tier (T0 < T1 < T2) is
downloaded into DEST/<source cache>/archives (DEST default
$GTLU_LITERATURE_FETCH_DIR, else ~/data/fuentes), checked against the
SHA-256 pinned in manifest.json (an unpinned archive is accepted with a
warning; --write-manifest pins the hashes of the run)
and extracted into DEST/<source cache>/<group>/<name>/.  Each cache gets
a SOURCES.txt (URL, licence, citation).

The archives are untrusted data: tar members are extracted with the
'data' filter (no absolute paths, links or devices), nothing inside them
is executed, and the script is meant to run as `python3 -I`.
"""

from __future__ import annotations

import argparse
import bz2
import gzip
import hashlib
import json
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import catalog

TIERS = {"T0": 0, "T1": 1, "T2": 2}
USER_AGENT = "gtopt-lu-corpus-fetch/1"


def manifest_path() -> Path:
    return HERE / "manifest.json"


def load_manifest() -> dict:
    p = manifest_path()
    if p.exists():
        with p.open(encoding="utf-8") as f:
            return json.load(f)
    return {"version": 1, "items": {}}


def items(tier: str, only: str | None) -> list[dict]:
    """Every downloadable item up to `tier`."""
    out = []
    lim = TIERS[tier]
    if only in (None, "matrices"):
        for gn, family, t, why in catalog.SUITESPARSE:
            if TIERS[t] <= lim:
                group, name = gn.split("/")
                out.append(
                    {
                        "key": gn,
                        "source": "suitesparse",
                        "url": catalog.suitesparse_url(gn),
                        "subdir": f"{group}/{name}",
                        "family": family,
                        "tier": t,
                        "why": why,
                    }
                )
    if only in (None, "lp"):
        for name, t in catalog.LPNETLIB:
            if TIERS[t] <= lim:
                gn = f"LPnetlib/{name}"
                out.append(
                    {
                        "key": gn,
                        "source": "suitesparse",
                        "url": catalog.suitesparse_url(gn),
                        "subdir": gn,
                        "family": "lp_netlib",
                        "tier": t,
                    }
                )
    if only in (None, "mip") and lim >= TIERS["T1"]:
        for name, use in catalog.MIPLIB:
            out.append(
                {
                    "key": f"miplib/{name}",
                    "source": "miplib2017",
                    "url": catalog.MIPLIB_URL.format(name=name),
                    "subdir": name,
                    "family": "miplib",
                    "tier": "T1" if use == "mip_nodes" else "T2",
                }
            )
    if only in (None, "mittelmann") and lim >= TIERS["T2"]:
        for name, url in catalog.MITTELMANN:
            out.append(
                {
                    "key": f"mittelmann/{name}",
                    "source": "mittelmann",
                    "url": url,
                    "subdir": name,
                    "family": "lp_mittelmann",
                    "tier": "T2",
                }
            )
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)


def extract(archive: Path, out: Path) -> None:
    """Untrusted archive -> out/ (tar with the data filter, or one
    decompressed file)."""
    out.mkdir(parents=True, exist_ok=True)
    name = archive.name
    if name.endswith(".tar.gz"):
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(out, filter="data")
        return
    opener = gzip.open if name.endswith(".gz") else bz2.open
    # archives are stored as <subdir>__<file>: the MPS is named <subdir>
    stem = out.name + ".mps"
    with opener(archive, "rb") as src, (out / stem).open("wb") as dst:
        shutil.copyfileobj(src, dst)


def write_sources(cache: Path, source: str, done: list[dict]) -> None:
    s = catalog.SOURCES[source]
    lines = [
        f"{s['title']}",
        f"URL: {s['url']}",
        f"Licence / terms: {s['licence']}",
        f"Cite: {s['cite']}",
        "Fetched by gtopt-lu tools/literature/fetch_corpus.py",
        "",
        "archive  url  sha256",
    ]
    lines += [f"{d['archive']}  {d['url']}  {d['sha256']}" for d in done]
    # keep what other tools wrote into the same SOURCES.txt
    marker = "# --- gtopt-lu literature corpus ---"
    path = cache / "SOURCES.txt"
    head = ""
    if path.exists():
        head = path.read_text(encoding="utf-8").split(marker, 1)[0]
        if head and not head.endswith("\n\n"):
            head = head.rstrip("\n") + "\n\n"
    path.write_text(head + marker + "\n" + "\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--tier", default="T1", choices=sorted(TIERS))
    ap.add_argument(
        "--dest",
        default=os.environ.get(
            "GTLU_LITERATURE_FETCH_DIR", str(Path.home() / "data" / "fuentes")
        ),
    )
    ap.add_argument("--only", choices=["lp", "matrices", "mip", "mittelmann"])
    ap.add_argument("--print-manifest", action="store_true")
    ap.add_argument(
        "--write-manifest",
        action="store_true",
        help="pin the hashes of this run into manifest.json",
    )
    args = ap.parse_args()

    dest = Path(args.dest).expanduser()
    manifest = load_manifest()
    pinned = manifest["items"]
    done: dict[str, list[dict]] = {}
    failures = 0
    for it in items(args.tier, args.only):
        src = catalog.SOURCES[it["source"]]
        cache = dest / src["cache"]
        arch_dir = cache / "archives"
        arch_dir.mkdir(parents=True, exist_ok=True)
        archive = arch_dir / (
            it["subdir"].replace("/", "__") + "__" + it["url"].rsplit("/", 1)[1]
        )
        if not archive.exists():
            try:
                download(it["url"], archive)
            except OSError as e:
                print(f"FAIL {it['key']}: {e}", file=sys.stderr)
                failures += 1
                continue
        digest = sha256(archive)
        want = pinned.get(it["key"], {}).get("sha256")
        if want and want != digest:
            print(
                f"FAIL {it['key']}: sha256 {digest} != pinned {want}",
                file=sys.stderr,
            )
            failures += 1
            continue
        if not want:
            print(
                f"warning: {it['key']} not pinned (sha256 {digest})",
                file=sys.stderr,
            )
        out = cache / it["subdir"]
        if not out.exists():
            extract(archive, out)
        pinned[it["key"]] = {
            "url": it["url"],
            "sha256": digest,
            "source": it["source"],
            "licence": src["licence"],
            "bundle": bool(src["bundle"]) and it["tier"] == "T0",
            "tier": it["tier"],
            "family": it["family"],
            "bytes": archive.stat().st_size,
        }
        done.setdefault(it["source"], []).append(
            {"archive": archive.name, "url": it["url"], "sha256": digest}
        )
    for source, lst in done.items():
        write_sources(dest / catalog.SOURCES[source]["cache"], source, lst)
    if args.write_manifest:
        with manifest_path().open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=1, sort_keys=True)
            f.write("\n")
    if args.print_manifest:
        json.dump(manifest, sys.stdout, indent=1, sort_keys=True)
        sys.stdout.write("\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
