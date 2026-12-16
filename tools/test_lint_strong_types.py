# SPDX-License-Identifier: MIT OR Apache-2.0
"""Tests of tools/lint_strong_types.py: every rule fires on its
anti-pattern and stays quiet on the sanctioned form.

    python -m pytest tools/test_lint_strong_types.py -q
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "lint_strong_types", Path(__file__).with_name("lint_strong_types.py")
)
assert _SPEC is not None and _SPEC.loader is not None
lint_mod = importlib.util.module_from_spec(_SPEC)
sys.modules["lint_strong_types"] = lint_mod
_SPEC.loader.exec_module(lint_mod)


def run(tmp_path: Path, code: str, rel: str = "src/x.cpp", allow: str = ""):
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")
    if allow:
        (tmp_path / "tools").mkdir(exist_ok=True)
        (tmp_path / lint_mod.ALLOWLIST).write_text(allow, encoding="utf-8")
    rules, errors = lint_mod.lint(tmp_path)
    return {r.name: [h.line for h in r.hits] for r in rules if r.hits}, errors


@pytest.mark.parametrize(
    ("rule", "bad", "good"),
    [
        (
            "strong-static-cast",
            "auto r = static_cast<LuRow>(k);",
            "auto r = LuRow {k};",
        ),
        (
            "strong-static-cast",
            "auto c = static_cast<Count<RawTag>>(n);",
            "auto c = narrow_count<RawTag>(n);",
        ),
        (
            "strong-size-ctor",
            "auto c = Count<RawTag> {static_cast<Index>(v.size())};",
            "auto c = narrow_count<RawTag>(v.size());",
        ),
        (
            "strong-pos-cast",
            "a[static_cast<std::size_t>(r.value_of())] = 0;",
            "a[r.pos()] = 0;",
        ),
        (
            "strong-retag",
            "const LuCol c {r.value_of()};",
            "const LuCol c {col};",
        ),
        (
            "strong-step",
            "const LuRow n {r.value_of() + 1};",
            "const LuRow n = r.next();",
        ),
        (
            "misplaced-widening",
            "auto s = static_cast<std::size_t>(n + 1);",
            "auto s = static_cast<std::size_t>(n) + 1;",
        ),
        (
            "redundant-size-cast",
            "auto s = static_cast<size_t>(v.size());",
            "auto s = v.size();",
        ),
        (
            "c-style-cast",
            "double d = (double) n;",
            "double d = static_cast<double>(n);",
        ),
        ("c-style-cast", "auto p = (int*)q;", "(void)f(x);"),
        (
            "reinterpret-cast",
            "auto p = reinterpret_cast<char*>(q);",
            "auto p = std::bit_cast<std::uint64_t>(d);",
        ),
        ("const-cast", "auto& m = const_cast<T&>(c);", "const auto& m = c;"),
    ],
)
def test_rule_fires_and_clears(tmp_path: Path, rule: str, bad: str, good: str):
    hits, _ = run(tmp_path, f"void f() {{\n  {bad}\n}}\n")
    assert hits.get(rule) == [2], hits
    hits, _ = run(tmp_path, f"void f() {{\n  {good}\n}}\n")
    assert rule not in hits, hits


def test_raw_loop_rebuilding_a_strong_index(tmp_path: Path):
    code = (
        "void f(Index n) {\n"
        "  for (Index i = 0; i < n; ++i) {\n"
        "    use(i);\n"
        "    use(LuRow {i});\n"
        "  }\n"
        "  for (const auto r : rows.indices()) {\n"
        "    use(r);\n"
        "  }\n"
        "  for (std::size_t k = 0; k < m; ++k)\n"
        "    use(narrow_idx<RawTag>(k));\n"
        "}\n"
    )
    hits, _ = run(tmp_path, code)
    assert hits.get("raw-loop-strong") == [4, 10]


def test_raw_loop_without_strong_use_is_fine(tmp_path: Path):
    code = "void f() {\n  for (int i = 0; i < 3; ++i) {\n    a[i] = i;\n  }\n}\n"
    hits, _ = run(tmp_path, code)
    assert "raw-loop-strong" not in hits


def test_comments_and_strings_are_ignored(tmp_path: Path):
    code = (
        "// auto r = static_cast<LuRow>(k);\n"
        "/* (double) x and const_cast<int&>(y) */\n"
        'const char* s = "reinterpret_cast<int*>(p) (int) x";\n'
    )
    hits, _ = run(tmp_path, code)
    assert hits == {}


def test_operator_and_declarations_are_not_c_casts(tmp_path: Path):
    code = (
        "Idx operator++(int) noexcept;\n"
        "void g(int);\n"
        "auto h = std::function<void(int)> {};\n"
        "(void)f();\n"
        "if (x) (void)y;\n"
    )
    hits, _ = run(tmp_path, code)
    assert "c-style-cast" not in hits, hits


def test_sanctioned_headers_are_exempt_from_strong_rules(tmp_path: Path):
    code = "auto r = static_cast<Idx<Tag>>(k);\n"
    hits, _ = run(tmp_path, code, rel="include/gtlu/strict_index.hpp")
    assert hits == {}
    hits, _ = run(tmp_path, code, rel="include/gtlu/other.hpp")
    assert hits.get("strong-static-cast") == [1]


def test_nolint_silences_a_strong_rule(tmp_path: Path):
    hits, _ = run(tmp_path, "const LuCol c {r.value_of()};  // NOLINT\n")
    assert hits == {}


def test_allowlist_needs_a_reason(tmp_path: Path):
    code = "auto p = reinterpret_cast<char*>(q);\n"
    hits, errors = run(
        tmp_path, code, allow="src/x.cpp: reinterpret_cast<char*>  # byte view\n"
    )
    assert hits == {} and errors == []
    hits, errors = run(tmp_path, code, allow="src/x.cpp: reinterpret_cast<char*>\n")
    assert hits.get("reinterpret-cast") == [1]
    assert len(errors) == 1 and "reason" in errors[0]


def test_nolint_does_not_silence_reinterpret_cast(tmp_path: Path):
    hits, _ = run(tmp_path, "auto p = reinterpret_cast<char*>(q);  // NOLINT\n")
    assert hits.get("reinterpret-cast") == [1]


def test_main_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "ok.cpp").write_text("int f() { return 1; }\n")
    assert lint_mod.main(["--root", str(tmp_path)]) == 0
    bad = tmp_path / "src" / "bad.cpp"
    bad.write_text("double d = (double) n;\n")
    assert lint_mod.main(["--root", str(tmp_path)]) == 1
    assert "c-style-cast" in capsys.readouterr().err
    assert lint_mod.main(["--root", str(tmp_path), str(tmp_path / "src/ok.cpp")]) == 0


def test_the_tree_is_clean():
    root = Path(__file__).resolve().parent.parent
    rules, errors = lint_mod.lint(root)
    assert errors == []
    assert {r.name: [str(h) for h in r.hits] for r in rules if r.hits} == {}
