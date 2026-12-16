#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# tools/run_cppcheck.sh -- cppcheck as an extra C++ static analyser
# (complements clang-tidy / clang-analyzer and the sanitizers).  A port
# of gtopt's tools/run_cppcheck.sh; the CI runs it with --all --tests.
#
# Usage:
#   tools/run_cppcheck.sh [-p DB] [-j N] [opts] [file.cpp ...]  given files,
#                                       else *.cpp changed against HEAD
#   tools/run_cppcheck.sh [-p DB] [-j N] [opts] --base REF  files changed
#                                       since merge-base(REF, HEAD)
#   tools/run_cppcheck.sh [-p DB] [-j N] [opts] --all  every library TU
#                                       (src/, bench/)
#   tools/run_cppcheck.sh --configure [DIR]  create the compile DB
# Options:
#   --tests             with --all: also test/*.cpp
#   --fail-on LIST      severities that make the exit status 1
#                       [error,warning]; "none" = advisory, always rc 0
#   --exhaustive        --check-level=exhaustive (slower, more paths)
#   --report FILE       also write the findings (one per line) to FILE
#
# Compile DB: the same configure-only, non-unity DB as tools/run_tidy.sh
# (-p <dir|compile_commands.json>, else $GTLU_CPPCHECK_DB, else
# $GTLU_TIDY_DB, else ./build-tidy; created on first use with
# `run_tidy.sh --configure`).  A filtered copy is handed to cppcheck via
# --project: only the selected TUs, and only the project's own -I paths.
# The -isystem paths (doctest, Eigen) are dropped, so cppcheck neither
# parses nor reports on them; the standard library is modelled by
# cppcheck's std.cfg, never parsed.  Headers of include/gtlu are
# analysed through the TUs that include them.
#
# Checks: --enable=warning,performance,portability (error is always on).
# Deliberately NOT enabled (check-level decisions):
#   style          ~thousands of stylistic findings that overlap with the
#                  clang-tidy set (readability-*, modernize-*, misc-const-
#                  correctness) and .clang-format; no new bug class.
#   information    missingInclude* (third-party headers are dropped on
#                  purpose) and checker-limit notes.
#   unusedFunction needs whole-program analysis with -j 1 and reports
#                  every API entry point used only by tests / plugins.
# --std: c++26 when the cppcheck build accepts it (>= 2.16), else c++20.
#
# Exit status: cppcheck itself runs without --error-exitcode; the
# findings are parsed (template "{file}:{line}:{column}: {severity}:
# {message} [{id}]") and the status is 1 only when a finding of a
# --fail-on severity remains (error,warning by default; performance and
# portability are advisory).  2 = setup error.  A count per id is printed.
#
# Libraries: posix, and tools/cppcheck/doctest.cfg (the doctest macros;
# cppcheck ships no doctest.cfg and the doctest headers are dropped).
#
# Suppressions: tools/cppcheck.supp (one id[:file[:line]] per line, each
# with a one-line reason) and inline `// cppcheck-suppress id` comments
# (--inline-suppr).  No blanket (id-only, all-files) suppressions there
# unless the id is a parser limitation documented in that file.
#
# Cache: --cppcheck-build-dir=${GTLU_CPPCHECK_BUILD_DIR:-
# ${TMPDIR:-/tmp}/cppcheck-$USER/<hash of checkout>}: unchanged TUs are
# not re-analysed.  GTLU_CPPCHECK_NO_CACHE=1 disables it.
#
# Tool: $CPPCHECK, else `cppcheck` on PATH (needs >= 2.13 for
# --check-level; newer releases parse more C++23/26).
set -euo pipefail

repo_root=$(git rev-parse --show-toplevel)
db="${GTLU_CPPCHECK_DB:-${GTLU_TIDY_DB:-}}"
jobs=$(nproc)
mode=changed
base=""
tests=0
fail_on="error,warning"
check_level=normal
report=""
files=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -p) db="$2"; shift 2 ;;
    -j) jobs="$2"; shift 2 ;;
    -j*) jobs="${1#-j}"; shift ;;
    --all) mode=all; shift ;;
    --tests) tests=1; shift ;;
    --base) mode=base; base="$2"; shift 2 ;;
    --fail-on) fail_on="$2"; shift 2 ;;
    --exhaustive) check_level=exhaustive; shift ;;
    --report) report="$2"; shift 2 ;;
    --configure)
      shift
      exec bash "$repo_root/tools/run_tidy.sh" --configure "$@" ;;
    -h|--help) sed -n '3,58p' "$0"; exit 0 ;;
    *) files+=("$(realpath -m "$1")"); shift ;;
  esac
done

cppcheck_bin="${CPPCHECK:-$(command -v cppcheck || true)}"
if [[ -z "$cppcheck_bin" ]]; then
  echo "run_cppcheck: cppcheck not found (apt install cppcheck, or set" \
       "CPPCHECK)" >&2
  exit 2
fi
version=$("$cppcheck_bin" --version | awk '{print $2}')

# Default DB: ./build-tidy (shared with run_tidy.sh), created on first use.
if [[ -z "$db" ]]; then
  db="${repo_root}/build-tidy"
  if [[ ! -f "$db/compile_commands.json" ]]; then
    echo "run_cppcheck: creating the compile DB in $db (first use)"
    bash "$repo_root/tools/run_tidy.sh" --configure "$db"
  fi
fi
[[ -f "$db" ]] && db=$(dirname "$db")
if [[ ! -f "$db/compile_commands.json" ]]; then
  echo "run_cppcheck: no compile_commands.json in '$db'" \
       "(use -p, or create one with: $0 --configure)" >&2
  exit 2
fi

changed_cpp() {
  git -C "$repo_root" diff --name-only --diff-filter=d "$1" \
    | grep -E '\.(cpp|hpp)$' | sed "s|^|${repo_root}/|" || true
}
if [[ "$mode" == base ]]; then
  mapfile -t files < <(changed_cpp \
    "$(git -C "$repo_root" merge-base "$base" HEAD)")
elif [[ "$mode" == changed && ${#files[@]} -eq 0 ]]; then
  mapfile -t files < <(changed_cpp HEAD)
fi

work=$(mktemp -d "${TMPDIR:-/tmp}/run_cppcheck.XXXXXX")
trap 'rm -rf "$work"' EXIT

# Filtered compile DB: selected TUs; -D / -I (project) / -std only.
filter_py=$(cat <<'EOF'
import json, os, shlex, sys
root, db_json, out_json, mode, tests, *want = sys.argv[1:]
root = os.path.realpath(root)
with open(db_json, encoding="utf-8") as fh:
    db = json.load(fh)

def path_of(e):
    return os.path.realpath(os.path.join(e.get("directory", ""), e["file"]))

def project_rel(f):
    rel = os.path.relpath(f, root)
    if rel.startswith(("..", "build", "cpm_modules", "_deps")):
        return None
    return rel

lib_dirs = ("src/", "bench/")
by_path = {path_of(e): e for e in db}
selected = []
if mode == "all":
    for f in sorted(by_path):
        rel = project_rel(f)
        if rel is None or not rel.endswith(".cpp"):
            continue
        if rel.startswith(lib_dirs) or (tests == "1"
                                        and rel.startswith("test/")):
            selected.append(f)
else:
    by_name = {}
    for f in by_path:
        by_name.setdefault(os.path.basename(f), []).append(f)
    for w in want:
        if w.endswith(".hpp"):
            stem = os.path.basename(w)[: -len(".hpp")]
            for name in (f"{stem}.cpp", f"test_{stem}.cpp"):
                selected += [f for f in by_name.get(name, [])
                             if project_rel(f) is not None]
            continue
        f = os.path.realpath(w)
        if f in by_path:
            selected.append(f)
        else:
            print(f"run_cppcheck: not in the compile DB, skipped: "
                  f"{os.path.relpath(f, root)}", file=sys.stderr)
selected = list(dict.fromkeys(selected))

def keep_args(e):
    args = e.get("arguments") or shlex.split(e["command"])
    out = [args[0]]
    i = 1
    while i < len(args):
        a = args[i]
        if a in ("-I", "-D", "-U"):
            nxt = args[i + 1]
            if a != "-I" or project_rel(os.path.realpath(
                    os.path.join(e.get("directory", ""), nxt))) is not None:
                out += [a, nxt]
            i += 2
            continue
        if a.startswith(("-D", "-U")) or a.startswith("-std="):
            out.append(a)
        elif a.startswith("-I"):
            p = os.path.realpath(os.path.join(e.get("directory", ""), a[2:]))
            if project_rel(p) is not None:
                out.append(a)
        elif a == "-isystem":
            i += 1  # third-party: dropped on purpose
        i += 1
    return out + ["-c", path_of(e)]

entries = [{"directory": by_path[f].get("directory", root),
            "file": f, "arguments": keep_args(by_path[f])} for f in selected]
with open(out_json, "w", encoding="utf-8") as fh:
    json.dump(entries, fh, indent=1)
print(len(entries))
EOF
)
n=$(python3 -c "$filter_py" "$repo_root" "$db/compile_commands.json" \
  "$work/compile_commands.json" "$mode" "$tests" "${files[@]}")
if [[ "$n" == 0 ]]; then
  echo "run_cppcheck: no .cpp files to check"
  exit 0
fi

std=c++26
if ! echo 'int main() { return 0; }' > "$work/probe.cpp" \
   || ! "$cppcheck_bin" -q --std=c++26 "$work/probe.cpp" > /dev/null 2>&1; then
  std=c++20
fi

cache_args=()
if [[ "${GTLU_CPPCHECK_NO_CACHE:-0}" != 1 ]]; then
  # the checkout, the doctest library and the suppressions: cppcheck's
  # build dir does not notice a changed --library / --suppressions-list
  key=$( { printf '%s' "$repo_root"; cat "$repo_root/tools/cppcheck/doctest.cfg" \
      "$repo_root/tools/cppcheck.supp"; } | sha1sum | cut -c1-8)
  cache_dir="${GTLU_CPPCHECK_BUILD_DIR:-${TMPDIR:-/tmp}/cppcheck-${USER:-user}/${key}}"
  mkdir -p "$cache_dir"
  cache_args=(--cppcheck-build-dir="$cache_dir")
fi

supp="$repo_root/tools/cppcheck.supp"
echo "run_cppcheck: cppcheck $version, $n TU(s), --std=$std," \
     "-j $jobs, check-level $check_level, DB $db"

out="$work/findings.txt"
t0=$(date +%s)
rc=0
"$cppcheck_bin" \
  --project="$work/compile_commands.json" \
  --enable=warning,performance,portability \
  --std="$std" --library=posix \
  --library="$repo_root/tools/cppcheck/doctest.cfg" \
  --check-level="$check_level" \
  --inline-suppr --suppressions-list="$supp" \
  --template='{file}:{line}:{column}: {severity}: {message} [{id}]' \
  --quiet -j "$jobs" "${cache_args[@]}" \
  2> "$out" || rc=$?
dt=$(( $(date +%s) - t0 ))

# Keep only finding lines (drop the code excerpts some ids print).
grep -E '^[^ ]+:[0-9]+:[0-9]+: [a-z]+: .* \[[A-Za-z0-9_]+\]$' "$out" \
  | sed "s|^${repo_root}/||" | sort -u > "$work/hits.txt" || true
cat "$work/hits.txt"
[[ -n "$report" ]] && cp "$work/hits.txt" "$report"
if [[ $rc -ne 0 ]]; then
  echo "run_cppcheck: cppcheck exited with $rc" >&2
  grep -vE '^[^ ]+:[0-9]+:[0-9]+: ' "$out" | head -20 >&2 || true
  exit 2
fi

total=$(wc -l < "$work/hits.txt")
echo "run_cppcheck: ${total} finding(s) in ${dt} s"
if [[ "$total" -gt 0 ]]; then
  echo "run_cppcheck: by id:"
  sed -E 's/.*: ([a-z]+): .* \[([A-Za-z0-9_]+)\]$/\1 \2/' "$work/hits.txt" \
    | sort | uniq -c | sort -rn | sed 's/^/  /'
fi
[[ "$fail_on" == none ]] && exit 0
fail_re="$(echo "$fail_on" | tr ',' '|')"
if grep -qE ": (${fail_re}): " "$work/hits.txt"; then
  echo "run_cppcheck: FAIL (findings of severity ${fail_on})"
  exit 1
fi
exit 0
