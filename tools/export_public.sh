#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# Build the public export tree of gtopt-lu from a commit of this
# repository: every tracked file of COMMIT except the git glob pathspecs
# of tools/public_exclude.txt (read from the same COMMIT, so an export is
# reproducible from the commit alone).
#
# Usage:
#   tools/export_public.sh [COMMIT] OUTDIR     # COMMIT defaults to HEAD
#
# OUTDIR must not exist or be empty.  The tree is written as plain files
# (no .git); copy it over a clone of the public repository, e.g.
#   git -C PUBLIC rm -rq . && cp -a OUTDIR/. PUBLIC/ && git -C PUBLIC add -A

set -euo pipefail

if (( $# == 1 )); then
  commit=HEAD out=$1
elif (( $# == 2 )); then
  commit=$1 out=$2
else
  sed -n '3,15p' "$0" >&2
  exit 2
fi

root=$(git -C "$(dirname "$0")/.." rev-parse --show-toplevel)
sha=$(git -C "$root" rev-parse --verify "${commit}^{commit}")

if [[ -e "$out" ]] && [[ -n "$(ls -A "$out")" ]]; then
  echo "export_public: $out exists and is not empty" >&2
  exit 2
fi
mkdir -p "$out"

specs=()
while IFS= read -r line; do
  line=${line%%#*}
  line=${line%"${line##*[![:space:]]}"}
  [[ -z "$line" ]] && continue
  specs+=(":(exclude,glob)$line")
done < <(git -C "$root" show "$sha:tools/public_exclude.txt")

git -C "$root" archive --format=tar "$sha" -- . "${specs[@]}" | tar -x -C "$out"
echo "export_public: $(find "$out" -type f | wc -l) files of ${sha:0:12} in $out"
