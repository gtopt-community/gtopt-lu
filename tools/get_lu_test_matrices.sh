#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# Download the SuiteSparse Matrix Collection power-network matrices used by
# the optional test `sparse LU builtin: SuiteSparse power matrices`
# (test/source/test_sparse_lu_builtin.cpp).
#
# Link, not embed: the matrices are never committed to gtopt-lu.  This script
# fetches them from https://sparse.tamu.edu (Matrix Market format), checks
# a pinned SHA-256 per archive, extracts each archive into its own
# directory and writes SOURCES.txt (URL, license, citation).
#
#   Davis, T. A. and Hu, Y. (2011).  The University of Florida Sparse
#   Matrix Collection.  ACM Transactions on Mathematical Software 38(1),
#   1:1-1:25.  https://doi.org/10.1145/2049662.2049663
#   License of the collection: CC-BY 4.0.
#
# Usage:
#   tools/get_lu_test_matrices.sh            # into $GTLU_TEST_MATRICES_DIR,
#                                            #   else ~/data/fuentes/suitesparse
#   GTLU_TEST_MATRICES_DIR=/path tools/get_lu_test_matrices.sh
#   tools/get_lu_test_matrices.sh --print-hashes   # after a first download:
#                                            #   print the lines to pin below
#
# Then run the test with the same variable exported:
#   export GTLU_TEST_MATRICES_DIR=~/data/fuentes/suitesparse
#   ./build/test/gtlu_tests -tc='sparse LU builtin: SuiteSparse*'
#
# Total download: well under 10 MB (the smallest TSOPF matrices plus the
# ten HB/bcspwr patterns).

set -euo pipefail

dest="${GTLU_TEST_MATRICES_DIR:-${HOME}/data/fuentes/suitesparse}"
base_url="https://sparse.tamu.edu/MM"

print_hashes=0
for arg in "$@"; do
  case "${arg}" in
    --print-hashes) print_hashes=1 ;;
    -h | --help)
      sed -n '2,30p' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: ${arg}" >&2
      exit 2
      ;;
  esac
done

# group/name  sha256
# TODO(integrator): the hashes are not pinned yet.  On the first download
# run `tools/get_lu_test_matrices.sh --print-hashes` and paste its output
# here; until then each archive is accepted with a warning.
matrices=(
  "TSOPF/TSOPF_FS_b9_c1 TODO"
  "TSOPF/TSOPF_RS_b9_c6 TODO"
  "TSOPF/TSOPF_FS_b9_c6 TODO"
  "HB/bcspwr01 TODO"
  "HB/bcspwr02 TODO"
  "HB/bcspwr03 TODO"
  "HB/bcspwr04 TODO"
  "HB/bcspwr05 TODO"
  "HB/bcspwr06 TODO"
  "HB/bcspwr07 TODO"
  "HB/bcspwr08 TODO"
  "HB/bcspwr09 TODO"
  "HB/bcspwr10 TODO"
)

archive_dir="${dest}/archives"

if [[ "${print_hashes}" -eq 1 ]]; then
  for entry in "${matrices[@]}"; do
    gn="${entry%% *}"
    file="${archive_dir}/${gn##*/}.tar.gz"
    if [[ -f "${file}" ]]; then
      printf '  "%s %s"\n' "${gn}" "$(sha256sum "${file}" | cut -d' ' -f1)"
    else
      echo "missing ${file}" >&2
    fi
  done
  exit 0
fi

command -v curl > /dev/null || {
  echo "curl is required" >&2
  exit 1
}
command -v sha256sum > /dev/null || {
  echo "sha256sum is required" >&2
  exit 1
}

mkdir -p "${archive_dir}"

# Refuse archive members with an absolute path or a '..' component.
check_members() {
  local archive="$1" member
  while IFS= read -r member; do
    case "${member}" in
      /* | ../* | */../* | */.. | ..)
        echo "unsafe path in ${archive}: ${member}" >&2
        return 1
        ;;
    esac
  done < <(tar -tzf "${archive}")
}

for entry in "${matrices[@]}"; do
  gn="${entry%% *}"
  want="${entry##* }"
  name="${gn##*/}"
  file="${archive_dir}/${name}.tar.gz"
  if [[ ! -f "${file}" ]]; then
    echo "downloading ${gn}"
    curl -fsSL --retry 3 -o "${file}.part" "${base_url}/${gn}.tar.gz"
    mv "${file}.part" "${file}"
  fi
  got="$(sha256sum "${file}" | cut -d' ' -f1)"
  if [[ "${want}" == "TODO" ]]; then
    echo "warning: ${gn}: SHA-256 not pinned yet (${got})" >&2
  elif [[ "${got}" != "${want}" ]]; then
    echo "SHA-256 mismatch for ${gn}: ${got} != ${want}" >&2
    rm -f "${file}"
    exit 1
  fi
  check_members "${file}"
  out="${dest}/${name}"
  rm -rf "${out}.tmp"
  mkdir -p "${out}.tmp"
  tar -xzf "${file}" -C "${out}.tmp" --no-same-owner --no-same-permissions
  rm -rf "${out}"
  mv "${out}.tmp" "${out}"
done

cat > "${dest}/SOURCES.txt" << EOF
SuiteSparse Matrix Collection (formerly the University of Florida Sparse
Matrix Collection), Matrix Market format.
URL: ${base_url}/<group>/<name>.tar.gz  (https://sparse.tamu.edu)
License: CC-BY 4.0
Citation: T. A. Davis and Y. Hu, "The University of Florida Sparse Matrix
  Collection", ACM Transactions on Mathematical Software 38(1), 2011,
  1:1-1:25, https://doi.org/10.1145/2049662.2049663
Fetched by gtopt-lu tools/get_lu_test_matrices.sh on $(date -u +%Y-%m-%d).
Matrices: $(for e in "${matrices[@]}"; do printf '%s ' "${e%% *}"; done)
EOF

echo "export GTLU_TEST_MATRICES_DIR=${dest}"
