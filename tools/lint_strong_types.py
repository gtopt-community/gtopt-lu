#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Strict-index and cast hygiene of gtopt-lu (a port of gtopt's
``tools/lint_strong_types.py``, rules adapted to gtlu's own types).

gtlu's strict index types (``<gtlu/strict_index.hpp>``,
``<gtlu/index_vector.hpp>``) are ``Idx<Tag>`` and its aliases ``LuRow``,
``LuCol``, ``CscSlot``, ``EntryOrd``, ``RawIdx``; ``Count<Tag>``;
``MaybeIdx<Tag>``; ``IndexVector<D, T>`` and ``ISpan``.  They never
decay to an integer: ``value_of()`` / ``pos()`` / ``size()`` are the ways
out, a brace construction from an exact ``Index`` or the checked
``narrow_idx`` / ``narrow_count`` / ``narrow_index`` are the ways in.

Rules (each with a fix hint):

  strong-static-cast   ``static_cast<Idx<..>|Count<..>|MaybeIdx<..>|LuRow|..>``
                       (an explicit constructor reached through a cast)
  strong-size-ctor     ``Strong{static_cast<Index>(x.size())}``: unchecked
                       narrowing, use ``narrow_idx`` / ``narrow_count``
  strong-pos-cast      ``static_cast<size_t>(x.value_of())``: use
                       ``x.pos()`` (Idx) / ``x.size()`` (Count)
  strong-retag         ``StrongA{b.value_of()}``: re-labels an index of
                       one domain as another (allow-list it with a reason)
  strong-step          ``Strong{x.value_of() +/- 1}``: use ``x.next()`` or
                       ``x + Count<Tag>{1}``
  raw-loop-strong      ``for (int|Index|size_t X = 0; ...)`` whose body
                       builds a strong index from ``X``: iterate
                       ``indices()`` / ``enumerate()`` / ``Idx`` itself
  misplaced-widening   ``static_cast<size_t>(int_expr +/- N)``: the add is
                       done in the narrow type first
  redundant-size-cast  ``static_cast<size_t>(c.size())``
  c-style-cast         ``(int) x``, ``(double*) p`` ... (``(void)expr`` is
                       the discard idiom and allowed)
  reinterpret-cast /   only with an entry in tools/cast_allowlist.txt
  const-cast           (``path: pattern  # reason``)

The sanctioned helpers (strict_index.hpp, index_vector.hpp) are exempt
from the strong-* rules: they are where the conversions live.

Exit status 0 = clean, 1 = violations (listed on stderr).

Usage: tools/lint_strong_types.py [--root DIR] [FILE ...]
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

SEARCH_PATHS = ("src", "include/gtlu", "bench", "test")
EXTS = (".cpp", ".hpp", ".h")

# the files that define the conversions
SANCTIONED = frozenset(
    {
        "include/gtlu/strict_index.hpp",
        "include/gtlu/index_vector.hpp",
    }
)

ALLOWLIST = "tools/cast_allowlist.txt"

# Idx<..>, Count<..>, MaybeIdx<..> and the domain aliases of sparse_lu.hpp
STRONG_RX = (
    r"(?:(?:gtlu::)?(?:Idx|Count|MaybeIdx)\s*<[^<>]*>"
    r"|\b(?:LuRow|LuCol|CscSlot|EntryOrd|RawIdx)\b)"
)

# ─── comment / string stripping ────────────────────────────────────────────

_TOKEN_RX = re.compile(
    r"""//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'""",
    re.DOTALL,
)


def strip_comments(src: str) -> str:
    """Blank out comments and string / char literals, keeping the line
    structure (and so the line numbers) intact."""

    def repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith(("//", "/*")):
            return "".join(c if c == "\n" else " " for c in tok)
        quote = tok[0]
        return quote + " " * (len(tok) - 2) + quote

    return _TOKEN_RX.sub(repl, src)


@dataclass
class Hit:
    rel: str
    line: int
    text: str

    def __str__(self) -> str:
        return f"{self.rel}:{self.line}: {self.text.strip()}"


@dataclass
class Source:
    rel: str
    raw: list[str]
    clean: list[str]

    @property
    def sanctioned(self) -> bool:
        return self.rel in SANCTIONED


@dataclass
class Rule:
    name: str
    why: str
    fix: str
    scan: Callable[[Source, Allow], Iterable[int]]
    hits: list[Hit] = field(default_factory=list)


# ─── allow-list ────────────────────────────────────────────────────────────


@dataclass
class Allow:
    """``path: pattern  # reason`` entries; a line of `path` whose code
    contains `pattern` is allowed.  An entry without a reason is an error."""

    entries: list[tuple[str, str]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> Allow:
        allow = cls()
        if not path.exists():
            return allow
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            body, sep, reason = text.partition("#")
            where, colon, pattern = body.partition(":")
            if not sep or not reason.strip() or not colon or not pattern.strip():
                allow.errors.append(
                    f"{ALLOWLIST}:{n}: needs 'path: pattern  # reason': {text}"
                )
                continue
            allow.entries.append((where.strip(), pattern.strip()))
        return allow

    def allows(self, rel: str, code: str) -> bool:
        return any(rel == p and pat in code for p, pat in self.entries)


def _nolint(src: Source, n: int) -> bool:
    return "NOLINT" in src.raw[n - 1]


# ─── rules ─────────────────────────────────────────────────────────────────

_STRONG_CAST = re.compile(rf"static_cast<\s*{STRONG_RX}\s*>")
_SIZE_CTOR = re.compile(
    rf"{STRONG_RX}\s*(?:\w+\s*)?[{{(]\s*"
    r"static_cast<\s*(?:gtlu::)?Index\s*>\s*\([^;]*?\.\s*size\s*\("
)
_POS_CAST = re.compile(
    r"static_cast<\s*(?:std::)?size_t\s*>\(\s*[\w.\->\[\]]*\.value_of\(\)\s*\)"
)
_RETAG = re.compile(
    rf"{STRONG_RX}\s*(?:\w+\s*)?\{{\s*[\w.\->\[\]()]*\.value_of\(\)\s*\}}"
)
_STEP = re.compile(
    rf"{STRONG_RX}\s*(?:\w+\s*)?\{{\s*[\w.\->\[\]()]*\.value_of\(\)\s*[+-]\s*1\s*\}}"
)
_WIDEN = re.compile(r"static_cast<\s*(?:std::)?size_t\s*>\([^()]*[+-]\s*[0-9]+\s*\)")
_SIZE_CAST = re.compile(
    r"static_cast<\s*(?:std::)?size_t\s*>\(\s*[\w.\->\[\]]*\.size\(\)\s*\)"
)
_C_CAST = re.compile(
    r"(?<![\w>\])+\-])\(\s*(?:const\s+)?"
    r"(?:unsigned\s+|signed\s+)?"
    r"(?:int|long|short|char|float|double|bool|size_t|std::size_t|Index"
    r"|std::u?int(?:8|16|32|64)_t|u?int(?:8|16|32|64)_t|std::ptrdiff_t)"
    r"(?:\s+long)?\s*[*&]*\s*\)\s*(?=[\w(\-!~*&])"
)
_REINTERPRET = re.compile(r"\breinterpret_cast\s*<")
_CONST_CAST = re.compile(r"\bconst_cast\s*<")
_FOR_RAW = re.compile(
    r"\bfor\s*\(\s*(?:const\s+)?(?:int|Index|gtlu::Index|size_t|std::size_t"
    r"|std::ptrdiff_t|long)\s+([A-Za-z_]\w*)\s*=\s*[^;]*;"
)


def _line_scan(rx: re.Pattern[str], strong_only: bool):
    def scan(src: Source, allow: Allow) -> Iterable[int]:
        if strong_only and src.sanctioned:
            return
        for n, line in enumerate(src.clean, 1):
            if (
                rx.search(line)
                and not _nolint(src, n)
                and not allow.allows(src.rel, line)
            ):
                yield n

    return scan


def _allow_required(rx: re.Pattern[str]):
    def scan(src: Source, allow: Allow) -> Iterable[int]:
        for n, line in enumerate(src.clean, 1):
            if rx.search(line) and not allow.allows(src.rel, line):
                yield n

    return scan


def _raw_loop_scan(src: Source, allow: Allow) -> Iterable[int]:
    """A raw counted loop whose body (up to its closing brace) builds a
    strong index from the counter."""
    if src.sanctioned:
        return
    lines = src.clean
    seen: set[int] = set()
    for n, line in enumerate(lines, 1):
        m = _FOR_RAW.search(line)
        if not m:
            continue
        var = re.escape(m.group(1))
        build = re.compile(
            rf"{STRONG_RX}\s*(?:\w+\s*)?\{{\s*{var}\s*\}}"
            rf"|narrow_(?:idx|count)\s*<[^<>]*>\(\s*{var}\s*\)"
        )
        depth = 0
        opened = False
        for k in range(n, min(len(lines), n + 200) + 1):
            body = lines[k - 1]
            text = body[m.end() :] if k == n else body
            if (
                build.search(text)
                and k not in seen
                and not _nolint(src, k)
                and not allow.allows(src.rel, body)
            ):
                seen.add(k)
                yield k
            depth += text.count("{") - text.count("}")
            opened = opened or "{" in text
            if opened and depth <= 0:
                break
            if not opened and k > n and ";" in text:
                break  # a single-statement body


RULES: list[Rule] = [
    Rule(
        "strong-static-cast",
        "a static_cast to a strict index type reaches its explicit "
        "constructor from any integer, size_t and long included (silent "
        "narrowing)",
        "Idx<Tag>{index} from an exact Index, narrow_idx<Tag>(size)",
        _line_scan(_STRONG_CAST, strong_only=True),
    ),
    Rule(
        "strong-size-ctor",
        "Strong{static_cast<Index>(c.size())} narrows a size unchecked",
        "narrow_idx<Tag>(c.size()) / narrow_count<Tag>(c.size()), or "
        "IndexVector::size()",
        _line_scan(_SIZE_CTOR, strong_only=True),
    ),
    Rule(
        "strong-pos-cast",
        "static_cast<size_t>(x.value_of()) skips the debug check of the "
        "sanctioned accessor",
        "x.pos() (Idx) / x.size() (Count)",
        _line_scan(_POS_CAST, strong_only=True),
    ),
    Rule(
        "strong-retag",
        "StrongA{b.value_of()} re-labels an index of one domain as another",
        "keep the domain, or add the line to tools/cast_allowlist.txt with "
        "the reason the two domains coincide",
        _line_scan(_RETAG, strong_only=True),
    ),
    Rule(
        "strong-step",
        "Strong{x.value_of() +/- 1} steps outside the type",
        "x.next(), x + Count<Tag>{1}, or a Count difference",
        _line_scan(_STEP, strong_only=True),
    ),
    Rule(
        "raw-loop-strong",
        "a raw int / size_t loop counter rebuilt into a strong index "
        "defeats the domain tag",
        "for (const auto i : v.indices()), v.enumerate(), or an Idx loop "
        "variable (for (auto i = Idx<Tag>{}; i < n; ++i))",
        _raw_loop_scan,
    ),
    Rule(
        "misplaced-widening",
        "static_cast<size_t>(int_expr +/- N) adds in the narrow type, then "
        "widens: the cast does not prevent the overflow",
        "cast first, add second: static_cast<std::size_t>(i) + 1",
        _line_scan(_WIDEN, strong_only=False),
    ),
    Rule(
        "redundant-size-cast",
        "size() already returns size_t",
        "drop the cast",
        _line_scan(_SIZE_CAST, strong_only=False),
    ),
    Rule(
        "c-style-cast",
        "a C-style cast picks static / const / reinterpret silently",
        "static_cast<T>(x) (or std::bit_cast); (void)expr stays the discard idiom",
        _line_scan(_C_CAST, strong_only=False),
    ),
    Rule(
        "reinterpret-cast",
        "reinterpret_cast needs a reviewed reason",
        f"avoid it (std::bit_cast, std::span<std::byte>), or add "
        f"'path: pattern  # reason' to {ALLOWLIST}",
        _allow_required(_REINTERPRET),
    ),
    Rule(
        "const-cast",
        "const_cast needs a reviewed reason",
        f"avoid it, or add 'path: pattern  # reason' to {ALLOWLIST}",
        _allow_required(_CONST_CAST),
    ),
]


# ─── driver ────────────────────────────────────────────────────────────────


def iter_files(root: Path) -> list[Path]:
    out: list[Path] = []
    for sp in SEARCH_PATHS:
        base = root / sp
        if base.exists():
            out += [p for p in base.rglob("*") if p.is_file() and p.suffix in EXTS]
    return sorted(out)


def load(root: Path, path: Path) -> Source:
    raw = path.read_text(encoding="utf-8")
    rel = path.resolve().relative_to(root.resolve()).as_posix()
    return Source(rel, raw.split("\n"), strip_comments(raw).split("\n"))


def lint(root: Path, files: list[Path] | None = None) -> tuple[list[Rule], list[str]]:
    """Run every rule; returns the rules (with hits) and allow-list errors."""
    allow = Allow.load(root / ALLOWLIST)
    rules = [Rule(r.name, r.why, r.fix, r.scan) for r in RULES]
    for path in files if files is not None else iter_files(root):
        src = load(root, path)
        for rule in rules:
            rule.hits += [
                Hit(src.rel, n, src.raw[n - 1]) for n in rule.scan(src, allow)
            ]
    return rules, allow.errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("files", nargs="*", type=Path)
    args = ap.parse_args(argv)
    files = [f.resolve() for f in args.files] or None
    rules, errors = lint(args.root, files)
    failed = bool(errors)
    for e in errors:
        print(e, file=sys.stderr)
    for rule in rules:
        if not rule.hits:
            continue
        failed = True
        print(f"[{rule.name}] {rule.why}", file=sys.stderr)
        for h in rule.hits:
            print(f"  {h}", file=sys.stderr)
        print(f"  fix: {rule.fix}\n", file=sys.stderr)
    if failed:
        print("lint_strong_types.py: violations above", file=sys.stderr)
        return 1
    print("lint_strong_types.py: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
