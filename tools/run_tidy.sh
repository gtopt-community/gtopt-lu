#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# tools/run_tidy.sh -- clang-tidy over gtopt-lu's .cpp files (tests and
# bench included), warnings as errors, with the ctcache result cache.
# A slim port of gtopt's tools/run_tidy.sh.
#
# Usage:
#   tools/run_tidy.sh [-p DB] [-j N] [file.cpp ...]   changed / given files
#   tools/run_tidy.sh [-p DB] [-j N] --base REF       files changed since
#                                                     merge-base(REF, HEAD)
#   tools/run_tidy.sh [-p DB] [-j N] --all            every project TU
#   tools/run_tidy.sh --configure [DIR]               (re)create the DB
#   --no-analyzer (any mode): skip the clang-analyzer-* checks
#
# With no files: the *.cpp changed against HEAD, plus <stem>.cpp and
# test_<stem>.cpp for every changed <stem>.hpp (headers are analysed
# through the TUs that include them, never on their own; their findings
# are reported: -header-filter is the checkout).  Exit status
# non-zero on any warning (-warnings-as-errors='*'); 2 = setup error.
#
# Compile DB: -p <dir|compile_commands.json>, else $GTLU_TIDY_DB, else
# ./build-tidy, created on first use: configure only (nothing is built),
# tests + bench on, the Eigen backend on when Eigen 3 is found (so
# src/sparse_lu_eigen.cpp is analysed with its real code).  Extra cmake
# arguments: $GTLU_TIDY_CMAKE_ARGS.  A file missing from the DB is
# reported, never silently skipped.
#
# Result cache: ctcache (bash tools/install_ctcache.sh), looked up at
# $CTCACHE_WRAPPER, $CTCACHE_HOME/clang-tidy, ~/.local/opt/ctcache,
# ~/opt/ctcache.  Only clean TUs are cached.  Cache dir $CTCACHE_DIR,
# default ${XDG_CACHE_HOME:-~/.cache}/ctcache; the checkout and DB paths
# are stripped from the hash, so one cache serves every worktree.
# GTLU_TIDY_NO_CACHE=1 disables it, GTLU_TIDY_REQUIRE_CACHE=1 makes a
# missing ctcache an error (CI).
#
# Tool: $CLANG_TIDY / $RUN_CLANG_TIDY, else the newest clang-tidy-N /
# run-clang-tidy-N pair (the project runs clang-tidy-23); --configure
# uses the matching clang++-N (override with $CXX).
set -euo pipefail

repo_root=$(git rev-parse --show-toplevel)
db="${GTLU_TIDY_DB:-}"
jobs=$(nproc)
mode=changed
base=""
configure_dir=""
analyzer="${GTLU_TIDY_ANALYZER:-1}"
files=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -p) db="$2"; shift 2 ;;
    -j) jobs="$2"; shift 2 ;;
    -j*) jobs="${1#-j}"; shift ;;
    --all) mode=all; shift ;;
    --no-analyzer) analyzer=0; shift ;;
    --base) mode=base; base="$2"; shift 2 ;;
    --configure)
      mode=configure
      if [[ $# -gt 1 && "$2" != -* ]]; then
        configure_dir="$2"; shift
      fi
      shift ;;
    -h|--help) sed -n '3,38p' "$0"; exit 0 ;;
    *) files+=("$(realpath -m "$1")"); shift ;;
  esac
done

is_ctcache_wrapper() {
  [[ -f "$1" ]] && head -c 512 "$1" | grep -q 'clang-tidy cache wrapper'
}

tidy_bin="${CLANG_TIDY:-}"
runner="${RUN_CLANG_TIDY:-}"
tidy_ver=""
for v in -23 -22 -21 -20 ""; do
  [[ -n "$tidy_bin" && -n "$runner" ]] && break
  command -v "clang-tidy$v" > /dev/null || continue
  command -v "run-clang-tidy$v" > /dev/null || continue
  is_ctcache_wrapper "$(command -v "clang-tidy$v")" && continue
  [[ -z "$tidy_bin" ]] && tidy_bin=$(command -v "clang-tidy$v")
  [[ -z "$runner" ]] && runner=$(command -v "run-clang-tidy$v")
  tidy_ver="$v"
done

configure_db() {
  local dir="$1" cxx="${CXX:-}" c
  local -a generator=() eigen=()
  if [[ -z "$cxx" ]]; then
    for c in "clang++$tidy_ver" clang++; do
      if command -v "$c" > /dev/null; then
        cxx=$(command -v "$c")
        break
      fi
    done
  fi
  if [[ -z "$cxx" ]]; then
    echo "run_tidy: no clang++ found (set CXX)" >&2
    exit 2
  fi
  command -v ninja > /dev/null && generator=(-G Ninja)
  for c in /usr/include/eigen3 /usr/local/include/eigen3; do
    [[ -f "$c/Eigen/SparseLU" ]] && eigen=(-DGTLU_EIGEN=ON) && break
  done
  # shellcheck disable=SC2086  # GTLU_TIDY_CMAKE_ARGS is a word list
  cmake -S "$repo_root" -B "$dir" "${generator[@]}" \
    -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER="$cxx" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DGTLU_BUILD_TESTS=ON -DGTLU_BUILD_BENCH=ON "${eigen[@]}" \
    ${GTLU_TIDY_CMAKE_ARGS:-} > /dev/null
  echo "run_tidy: tidy DB at $dir/compile_commands.json ($cxx)"
}

if [[ "$mode" == configure ]]; then
  configure_db "${configure_dir:-${repo_root}/build-tidy}"
  exit 0
fi

if [[ -z "$tidy_bin" || -z "$runner" ]]; then
  echo "run_tidy: clang-tidy / run-clang-tidy not found" >&2
  exit 2
fi

auto_db=0
if [[ -z "$db" ]]; then
  db="${repo_root}/build-tidy"
  auto_db=1
  if [[ ! -f "$db/compile_commands.json" ]]; then
    echo "run_tidy: creating the tidy DB in $db (first use)"
    configure_db "$db"
  fi
fi
[[ -f "$db" ]] && db=$(dirname "$db")
if [[ ! -f "$db/compile_commands.json" ]]; then
  echo "run_tidy: no compile_commands.json in '$db'" \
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

resolve_py=$(cat <<'EOF'
import json, os, sys
root, db_json, mode, *want = sys.argv[1:]
root = os.path.realpath(root)
with open(db_json, encoding="utf-8") as fh:
    entries = {
        os.path.realpath(os.path.join(e.get("directory", ""), e["file"]))
        for e in json.load(fh)
    }
def ours(f):
    rel = os.path.relpath(f, root)
    return not rel.startswith(("..", "build", "cpm_modules", "_deps"))
if mode == "all":
    for f in sorted(entries):
        if ours(f):
            print(f)
    sys.exit(0)
by_name = {}
for f in entries:
    by_name.setdefault(os.path.basename(f), []).append(f)
seen = set()
for w in want:
    if w.endswith(".hpp"):
        stem = os.path.basename(w)[: -len(".hpp")]
        for name in (f"{stem}.cpp", f"test_{stem}.cpp"):
            for f in by_name.get(name, []):
                if f not in seen and ours(f):
                    seen.add(f)
                    print(f)
        continue
    f = os.path.realpath(w)
    if f in entries:
        if f not in seen:
            seen.add(f)
            print(f)
        continue
    print(f"run_tidy: not in the compile DB, skipped: "
          f"{os.path.relpath(f, root)}", file=sys.stderr)
EOF
)
resolve() {
  python3 -c "$resolve_py" "$repo_root" "$db/compile_commands.json" "$mode" \
    "${requested[@]}"
}
requested=("${files[@]}")
missing_log=$(mktemp)
mapfile -t files < <(resolve 2> "$missing_log")
if [[ -s "$missing_log" && $auto_db == 1 ]]; then
  echo "run_tidy: refreshing the tidy DB (files not in it)"
  configure_db "$db"
  mapfile -t files < <(resolve)
else
  cat "$missing_log" >&2
fi
rm -f "$missing_log"
if [[ ${#files[@]} -eq 0 ]]; then
  echo "run_tidy: no .cpp files to check"
  exit 0
fi
echo "run_tidy: ${#files[@]} file(s), $(basename "$tidy_bin"), DB $db"

binary="$tidy_bin"
if [[ "${GTLU_TIDY_NO_CACHE:-0}" != 1 ]]; then
  wrapper="${CTCACHE_WRAPPER:-}"
  if [[ -z "$wrapper" ]]; then
    for w in ${CTCACHE_HOME:+"$CTCACHE_HOME/clang-tidy"} \
             "$HOME/.local/opt/ctcache/clang-tidy" \
             "$HOME/opt/ctcache/clang-tidy"; do
      if [[ -x "$w" ]] && is_ctcache_wrapper "$w"; then
        wrapper="$w"
        break
      fi
    done
  fi
  if [[ -z "$wrapper" ]]; then
    echo "run_tidy: ctcache not found -- running uncached" \
         "(bash tools/install_ctcache.sh)" >&2
    [[ "${GTLU_TIDY_REQUIRE_CACHE:-0}" == 1 ]] && exit 2
  else
    export CTCACHE_CLANG_TIDY="$tidy_bin"
    export CTCACHE_DIR="${CTCACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/ctcache}"
    export CTCACHE_KEEP_COMMENTS=1
    export CTCACHE_STRIP="${CTCACHE_STRIP:-$(realpath "$db"):${repo_root}}"
    export CTCACHE_STRIP_SRC="${CTCACHE_STRIP_SRC:-1}"
    binary="$wrapper"
    echo "run_tidy: ctcache $wrapper (cache $CTCACHE_DIR)"
  fi
fi

# run-clang-tidy takes the files as regexes; anchor each absolute path
# ($ in the sed script is the regex anchor, not an expansion)
# shellcheck disable=SC2016
regex=$(printf '%s\n' "${files[@]}" \
  | sed 's/[.[\*^$()+?{|]/\\&/g; s/^/^/; s/$/$/' | paste -sd'|' -)

extra=()
if [[ "$analyzer" == 0 ]]; then
  extra=(-checks=-clang-analyzer-*)
  echo "run_tidy: clang-analyzer-* checks skipped (--no-analyzer)"
fi

rc=0
"$runner" -p "$db" -j "$jobs" -quiet -clang-tidy-binary "$binary" \
  -header-filter="^${repo_root}/(include|src|test|bench)/" \
  -warnings-as-errors='*' "${extra[@]}" "$regex" || rc=$?
exit "$rc"
