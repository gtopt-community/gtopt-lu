# gtlu_compare: gtlu against other sparse factorisations

A local measuring tool.  It factors the same matrices with gtlu and with
other sparse LU / LDLᵀ / Cholesky / simplex-basis factorisations and
records, per matrix and implementation: analyse, factor, refactor (same
pattern, new values) and solve / transpose solve, each as user-space
instructions (`perf_event_open`) and wall time; nnz(L+U); peak memory
(process RSS growth and the library's own report); componentwise
backward error and forward error of the plain solve; failures and
singular flags.  Simplex factorisations also replay basis paths: BTRAN,
FTRAN, the extra pricing solves and the update, per step.

It is opt-in and never part of the gtlu library:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -g -fno-omit-frame-pointer -DNDEBUG" \
  -DGTLU_BENCH_COMPARE=ON -Dhighs_DIR=$HOME/opt/highs-1.16.1-dse.3/lib/cmake/highs
cmake --build build --target gtlu_compare
# or standalone, against another gtopt-lu tree (a branch under test):
cmake -S bench/compare -B build-cmp -DGTLU_SOURCE_DIR=/path/to/gtopt-lu ...
```

## Licence boundary

- gtopt-lu is `MIT OR Apache-2.0`.  The library (`gtopt-lu::gtlu`)
  never links, includes or loads any of the libraries below; only the
  `gtlu_compare` executable of this directory does, and only when
  configured with `-DGTLU_BENCH_COMPARE=ON` (default OFF).
- Each external library is optional: CMake looks for it
  (`find_package`, `pkg-config`, `find_library`) and compiles its adapter
  only when it is found; a missing one is listed as skipped.
- The adapters call the libraries' public APIs only (installed headers,
  documented entry points).  No code of those libraries is copied here.
- GPL / LGPL / copyleft libraries (UMFPACK, CHOLMOD Supernodal and KLU
  from SuiteSparse, GLPK; MUMPS is CeCILL-C, CoinUtils EPL-2.0, MKL under
  Intel's licence) are linked only into the local `gtlu_compare`
  executable, which is built on the measuring host and **never
  distributed** (no package, no release artifact, no container).
- Results (timings, reports) are private and stay out of the repository.

| adapter | library | licence | used as |
|---|---|---|---|
| `gtlu`, `gtlu_static` | gtopt-lu builtin LU | MIT OR Apache-2.0 | threshold pivoting (btf_md); static order + fallback |
| `gtlu_amd` | gtopt-lu builtin LU (trees with `Ordering::btf_amd`) | MIT OR Apache-2.0 | threshold pivoting, AMD inside the BTF blocks |
| `gtlu_chol`, `gtlu_ldlt` | gtopt-lu `gtlu::chol` (when the tree has it) | MIT OR Apache-2.0 | L Lᵀ, L D Lᵀ |
| `gtlu_basislu`, `gtlu_refactor` | gtopt-lu `BasisLu` (when present); builtin LU per basis | MIT OR Apache-2.0 | simplex paths |
| `klu`, `umfpack`, `cholmod` | SuiteSparse | LGPL-2.1+, GPL-2.0+ | general LU, SPD Cholesky |
| `superlu` | SuperLU (serial) | BSD-3-Clause | general LU |
| `eigen`, `eigen_natural` | Eigen SparseLU | MPL-2.0 | general LU |
| `mumps`, `mumps_sym` | MUMPS, sequential | CeCILL-C | LU, LDLᵀ |
| `pardiso`, `pardiso_sym` | Intel MKL PARDISO, sequential MKL | Intel Simplified Software License | LU, LDLᵀ |
| `hfactor` | HiGHS HFactor (simplex LU) | MIT | general LU, simplex paths |
| `basiclu` | HiGHS basiclu (IPX's LU) | MIT | general LU, simplex paths |
| `hipo` | HiGHS HiPO FactorHighs (C API) | MIT | LDLᵀ (interior point) |
| `coin` | CoinUtils CoinFactorization (CLP) | EPL-2.0 | general LU, simplex paths |
| `glpk` | GLPK basis factorisation | GPL-3.0+ | general LU |
| `soplex` | SoPlex SLUFactor | Apache-2.0 | general LU |

## Method

Follows the benchmark specification of gtopt-lu (Release `-O3 -g
-fno-omit-frame-pointer`, asserts off; one core per process with
`taskset`; instructions first, wall time second; medians and IQR).

- One implementation per process, single-threaded (`OMP_NUM_THREADS`,
  `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` = 1, sequential MKL and
  MUMPS).  `tools/compare_run.py` interleaves the implementations of a
  matrix over `--rounds` passes in rotated orders.
- `--order own`: each library with its default ordering.  `--order
  gtlu`: the matrix is permuted first with gtlu's own pre-order (maximum
  transversal, BTF, minimum degree inside the blocks; rows = matched
  rows) and every library that accepts an outside order factors it in
  that order (KLU `klu_analyze_given` without BTF, UMFPACK
  `ORDERING_NONE` + fixed Q, SuperLU `NATURAL`, Eigen `NaturalOrdering`,
  MUMPS `ICNTL(7) = 1`, PARDISO `iparm[4] = 1`, CHOLMOD / HiPO / gtlu
  chol natural).
- Refactor = the library's cheapest same-pattern route: KLU
  `klu_refactor`, SuperLU `SamePattern_SameRowPerm`, gtlu `refactor`
  (same pivots); the others factor again on the kept symbolic analysis.
- Accuracy without refinement: UMFPACK `IRSTEP = 0`, MUMPS `ICNTL(10) =
  0`, PARDISO `iparm[7] = 0` (PARDISO still refines twice after perturbed
  pivots; reported).
- fill: nnz(L+U) with the pivots counted once, as each library reports
  it (supernodal codes include their padding; HiPO reports its stored
  factor entries; GLPK none).

`tools/compare_report.py` turns the records into per-family tables of
geometric-mean ratios against gtlu with 95 % bootstrap intervals.
