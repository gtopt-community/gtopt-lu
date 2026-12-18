# Changelog

All notable changes to gtopt-lu are documented here.  The project
follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- `BasisLu::ftran` / `btran` (SparseVec and dense overloads) returned
  without solving, and without any sign, when the vector's size was not
  m: the caller got its right-hand side back as the "solution".  A
  simplex code that keeps its work vectors at the old length after rows
  are deleted (HiGHS after cut rows are removed, storage moved in with
  `SparseVec::adopt`) then used wrong FTRAN / BTRAN results.  Now a
  vector longer than m whose entries all lie below m is solved on its
  first m positions (its storage and size stay;
  `BasisLuStats::oversized_solves`); any other size is refused, the
  vector left unchanged, `BasisLuStats::size_mismatches` counted,
  `BasisLu::last_solve_ok()` false, and debug builds assert
  (`BasisLuOptions::assert_size_mismatch`).  `update` with a vector of
  the wrong size is counted the same way (status `invalid`, as before).

### Added

- `Numeric::solve_sparse` / `Numeric::solve_sparse_transpose` (builtin
  scalar factors): sparse-right-hand-side solves taking the list `nz` of
  positions that may be nonzero and returning the nonzero positions of
  the solution.  Right-hand sides with at most `n / 8` listed entries
  run reach searches on the transposed L / U graphs (FTRAN) or row
  graphs (BTRAN), then sweep only the reached rows in ascending /
  descending index order: every nonzero entry is bit for bit identical
  to `solve` / `solve_transpose` (exact zeros are +0.0).  NaN / Inf
  checks read only the listed input entries and the solution support.
  Workspaces are allocated with the numeric object; the transposed
  L / U graphs of the reach searches are built by the first sparse
  solve after each factor / refactor (callers that only solve dense
  right-hand sides never pay for them);
  external backends return `Status::unavailable`.  Feature macro
  `GTLU_HAS_SPARSE_SOLVE`.
- `NumericStats`: appended `hyper_solves`, `hyper_reach_nodes`,
  `hyper_dense_fallbacks` and `skipped_refinements` (existing fields
  keep their offsets).
- `BasisLu::ftran` / `btran` take a `SolveHint`: the caller's expected
  output density (replaces the running averages) and/or a density
  stream (one running average per kind of solve, up to
  `max_density_streams`).  A simplex interleaves sparse entering-column
  FTRANs with dense DSE ones; one shared average mispredicted both.
  Default `{}`: the shared average of before.

### Changed

- `BasisLu` dense sweeps (FTRAN L / U, BTRAN U^T / L^T): a zero entry of
  the work vector is skipped without a store; the listed axpy writes
  the position unconditionally and advances the list count on a new
  nonzero (no data-dependent branch) when the list has room for the
  whole column; the gathers by row index are prefetched 16 entries
  ahead.  Results bit for bit unchanged (same operations, same order);
  about 7 % fewer cycles in the dense FTRAN U sweep on a 35,627-row
  unit-commitment LP relaxation (HiGHS dual simplex, same path).
- `BasisLu::refactor` runs the triangular (singleton) phase of a fresh
  factor first and reuses the old pivot order only for the kernel (no
  Markowitz search; a slot keeps its old row when that one passes the
  threshold test, else the active row of fewest entries that does).
  The old refactor eliminated the whole basis in the old order (no
  triangular phase) and cost 3-4x a fresh factor on simplex bases;
  the triangular-first one costs 0.8-1.0x.  The old behaviour stays
  available with `BasisLuOptions::refactor_triangular = false`.
- `BasisLu` FTRAN, dense U sweep: one packed entry per pivot with a U
  column (row, slot, column start / length, pivot) read in one stream,
  instead of four row- and slot-indexed arrays per pivot; the U columns
  are laid out (and compacted) in pivot order.  Same arithmetic, bit for
  bit; about 20 % less time in the dense FTRAN of large radial-network
  bases (memory bound).
- `BasisLu::factor`: the singleton phase writes the U rows directly
  (about 15 % fewer instructions per factor on bases with many
  logicals).
- Iterative refinement measures the backward error of Arioli, Demmel
  and Duff (`Options::refine_berr`, `BerrMode::arioli_demmel_duff`,
  default): a row whose componentwise denominator (|A||x| + |b|)_i is
  below 1000·n·eps·(||A_i||·||x|| + |b_i|) is measured against
  ||A_i||·||x||.  The componentwise ratio reads 1 on a row with b_i = 0
  whose entries meet only components of x that vanish but come out as
  roundoff, and asked for a correction on every solve (gtopt-dynamics
  Kundur after a threshold re-pivot: berr 1.0 reported, 346 refinement
  steps).  `BerrMode::componentwise` keeps the measure of before;
  `backward_error` is unchanged.
- On-demand iterative refinement (`Options::refine_max_iter > 0`):
  - `Numeric::solve_sparse(values, nz, rhs, out_nz)` /
    `solve_sparse_transpose(values, ...)`: the componentwise backward
    error (Oettli–Prager) is accumulated exactly, bit for bit as
    `residual_berr`, on only the rows touched by `nz` and the nonzero
    columns / rows of `x` (every other row has `r_i = den_i = 0`).  No
    O(n) or O(nnz) matvec is run unless a correction is actually needed
    (`berr > refine_tol`), and the solution support is maintained
    incrementally.
  - `Numeric::solve(values, rhs)` / `solve_transpose(values, rhs)`: for
    `n <= 64` on a healthy builtin scalar factor (growth in [0, 10],
    `last_pivot_ratio >= 1e-6`, no perturbed pivots), reading all rows
    once skips the refinement loop when `berr <= refine_tol / 4`.  For
    `n > 64` the exact full residual decides, as before; solves that
    need no correction are counted in `skipped_refinements`.
- `Numeric::solve` / `solve_transpose` on unscaled threshold factors no
  longer multiply by the unit row / column scales (bit for bit the same
  result).

## [0.2.0] - 2026-12-16

### Changed

- Default `Options::ordering` is now `btf_amd` (was `btf_md`).  On 792
  real matrices (KKT systems excluded) both fail on exactly the same
  matrices, and `btf_amd` analyzes and factors 1.2-2.3x faster for
  0.1-5 % more fill.  Stable first, then fastest.  `btf_md` stays
  selectable for one analysis serving many refactors.

- `Numeric::condest` runs through `gtlu::condest` with the Hager–Higham
  estimator: the same result bit for bit; a failing solve now gives +Inf
  instead of a partial estimate.

- `BasisLu` Markowitz search: a row whose entries all fail the threshold
  test is parked (out of the count buckets) instead of being scanned
  again at every pivot; parked rows return only when the search finds
  nothing else.  On a 99k-row LP basis the factor needs a third of the
  instructions.  `BasisLuOptions::park_rejected_rows` (default on)
  switches it off.
- `BasisLu` dense sweeps go over work lists (the pivots with a nonempty
  U column, U row or L row, kept through the Forrest–Tomlin updates) and
  finish the trivial pivots from the index list; the dense BTRAN of L is
  row-oriented.
- `BasisLu` work storage (B, kernel, L, U, the eta file) is sized with
  headroom (`BasisLuOptions::storage_headroom`, default 1.25; 1 sizes it
  exactly) and written once, so the refactors of a simplex run reuse
  touched memory: the page faults of a 300-step replay go from 1.1k-7k
  to under 50 (none after the first factor on the CEN path).
- `BasisLu` factor resets only the state it reads before writing: the
  pivot maps, U and kernel line starts are sized, not cleared; the
  per-row resets and column counts share one pass; B and L by row are
  filled from each row's end (no cursor array); the eta-column marks,
  parked rows, solve stamps and update workspace are cleared where they
  were set.  Same factors bit for bit; about 1-2 % fewer instructions
  and 3-9 % less wall time per factor.
- `BasisLu` solves run a cancellation test: an update x_i <- x_i - a · t
  whose result has |x_i| <= c · eps · |x_i before|
  (`BasisLuOptions::roundoff_drop` = c, default 1e3; 0 keeps only the
  absolute `drop_tolerance`) left only the rounding error of two nearly
  equal terms, and x_i becomes 0: roundoff fill a simplex code would
  carry into PRICE.  BTRAN e_p results are 8 % sparser on the PLP 2y
  path and 5 % on the 99k-row LP, at the same solve cost (instructions
  -0.9 % to +0.8 % per step).  The bench prints the |x| < 1e-12 entries
  per step, and `--cycles` counts cycles per phase instead of
  instructions.  An earlier floor relative to max |x| of the result
  (never released) dropped entries that were small by the data: on the
  basis of HiGHS's `Factor-zero-col-pivot-tolerance` unit test (matrix
  range 1e13) it zeroed an exact -2^-12 next to -2.4e9, and HiGHS
  stopped on excessive primal values.  The test's solves are now a unit
  test against an exact rational solve.
- `SparseVec::adopt(Storage&&)` / `release()`: a simplex code hands its
  own work-vector buffers (index, array, count) in and takes them back
  by move, O(1), instead of copying them per solve; `IndexVector::
  release()` gives a vector's storage up.
- `BasisLuStats` work estimates for a simplex code's refactor clock (as
  HiGHS's synthetic ticks), in one unit of about 7 instructions:
  `factor_work` (last factor), `last_solve_work` (last SparseVec solve),
  `solve_work_since_factor` (solves and updates since the factor) and
  `solve_work`.  The weights are fitted to the instruction counts of 145
  replayed simplex paths (the literature corpus and the gtopt bench
  paths): a factor has a fixed part and per-row, per-entry (B, L, U),
  per-kernel-row, elimination and Markowitz terms; a solve a fixed
  part, search nodes, sweep visits, multiply-adds, dense stages and
  result entries; an update its spike, eta entries, U edits and
  compaction.  Per unit, factors take 6.0 to 7.7 instructions and solves
  4.8 to 11, so the factor / solve work ratio is within 0.59 to 1.40 of
  the instruction ratio (geometric spread 1.14; with the first, entry-count
  units it was 0.18 to 1.88, spread 1.66: the per-row and per-entry costs
  of sparse factors and the fixed cost of sparse solves were missing).
- `BasisLu::update(slot, alpha, scale)` (Forrest–Tomlin): the entering
  column is `scale` times the column of the last `ftran(v, true)` and
  `alpha` its pivot as the caller has it; the saved spike is scaled on
  use, so a rescaled column, or one the caller solved in its own vector,
  needs no second FTRAN.

- `MultiSolveOptions::executor` is a `gtlu::LaneExecutor` (the
  function-pointer lane runner of `<gtlu/multi_rhs.hpp>`); `gtlu::Executor`
  is the parallel factor's abstract executor (`<gtlu/executor.hpp>`).
  Both branches had named theirs `gtlu::Executor`.
- `ComplexNumeric` applies the roundoff pivot floor, the `growth` status
  of threshold pivoting and `threshold_retry_partial` like `Numeric`;
  `threshold_row_test`, `condition_ice` and `max_threads` are real-only,
  and a `Symbolic` analysed for the block path refuses complex values
  (`unavailable`).

### Fixed

- `BasisLu` kernel compaction: a compacted row or column gets its
  length + 4, which can exceed the old end of the storage when lines
  were full; the arrays are now sized for it first (heap overflow seen
  in `refactor` of large fill-heavy kernels).
- `gtlu_svd_lapack_check` with MKL as the system LAPACK: its three
  libraries are linked `--no-as-needed`, so `--as-needed` linkers
  (lld in particular) no longer drop `mkl_sequential` / `mkl_core`
  (the check died with `undefined symbol: mkl_lapack_zhesvxx`).  Other
  LAPACKs link through `LAPACK::LAPACK`.

- Builtin pivot tests: a roundoff floor of 1e3 · eps (2.2e-13) times the
  magnitude the pivot was computed from now applies whatever
  `pivot_tolerance` and `pivot_mode` are.  Before, `pivot_tolerance = 0`
  accepted a pivot left by cancellation and factored the rest of the
  matrix on multipliers of ~1e16: on a numerically singular KKT system
  (n = 68,564) the factor ran for ~90 s before an exact zero, where it now
  fails with `tiny_pivot` in 6 ms.  The default tolerance
  (1e-12) is above the floor: default factors are unchanged.

- `btf_md`: the minimum-degree queue is an indexed binary heap in flat
  arrays instead of a `std::set` of (degree, node).  Same order (fill
  identical on 1,313 real matrices); the analysis is 1.66x faster, with
  no allocation per degree update.

- `btf_md`: the explicit-graph minimum degree is cubic on blocks that
  fill in (n = 5,000 rotation matrix: 166 s; n = 20,000: more than
  18 min).  A per-block work budget of 8 · (edges + nodes) · log2(nodes)
  clique merges bounds it.  Past the budget the nodes left go to
  `amd_graph_order` on the current elimination graph.  Now 0.6 s and
  2.6 s; the order is unchanged on blocks that stay within the budget
  (all of the T0/T1 matrices).

- `chol`: a roundoff floor of 1e3 · eps on every pivot test (L L^T,
  L D L^T static, Bunch–Kaufman and rook 1x1 / 2x2), whatever
  `pivot_tolerance` is.  The magnitude is the largest partial sum of
  the pivot (L L^T: a_kk); a 2x2 block uses max(|a c|, b²).  At
  `pivot_tolerance = 0` a cancellation pivot is no longer taken.

- Threshold pivoting: a pivot that passes against its own column but
  fails against entries of U grown by compounded multipliers is reported
  as `growth`, not `tiny_pivot`.

- `LuShiftSolver`: a threshold factor that fails numerically is retried
  once with u = 1 (the real 2n form of a circulant met a tiny pivot with
  u = 0.1 on an explicit-zero pattern, 0.19 away from the spectrum).

- Benchmark references never answer wrong: the Cauchy reference uses the
  explicit inverse in quad and refuses past its precision, the Cauchy
  LDU refuses an ill-conditioned right-hand side (it returned errors of
  4e16 on clustered nodes), and Levinson / block Levinson / Trench
  refuse a breakdown or a recursion that loses its digits.  GKO (Cauchy-
  like and Toeplitz) checks its answer a posteriori (backward error,
  Hager–Higham κ₁ through GKO solves, one refinement step) and refuses
  instead of returning garbage (it returned an error of 1.0 on a
  triangular Toeplitz of κ 2e17).

- A solve never returns ok with a non-finite solution: a NaN or Inf in
  the right-hand side is `Status::invalid_value` (entry named, rhs left
  as given), an overflowing solution is `Status::failed`.
- Singular input is never a silent ok: `analyze` refuses a structurally
  singular pattern on every backend (structural rank, unmatched rows and
  columns, MC21 matching); a perturbed factor refuses a right-hand side
  outside the range of A; the Eigen backend reports a pivot of rounding
  size (`tiny_pivot`, with the column) instead of accepting it.

### Added

- `Ordering::btf_amd`: the BTF blocks in approximate minimum-degree
  order (quotient graph, supervariables, aggressive absorption, dense
  rows / columns last), written from Amestoy, Davis and Duff (1996).
  On the convection-diffusion grids of `gtlu_bench` the analysis is
  10-36x faster than `btf_md` (37 ms vs 1.3 s at n = 40,000) with
  3-10 % less fill; on nearly triangular LP bases the analysis is
  1.3-1.5x faster and the fill up to 22 % larger (the exact degrees of
  `btf_md` win there).  The default since this release (see Changed).
- `gtlu::amd_order(pattern)`: the same approximate minimum-degree order
  on A + A^T, as a symmetric permutation for static-order callers that
  order their own matrices (AC Jacobians, DAE Newton matrices).
- `Options::threshold_row_test`: threshold pivoting judges the pivot
  against the largest entry of its own row of A (row-scale invariant)
  instead of its column, so rows graded over many decades no longer
  fail with `tiny_pivot`.  Off by default.
- `gtlu::ScaledNumeric` (<gtlu/scaled_numeric.hpp>): the LU of
  S = D_r A D_c with caller column weights (D_c = 1/w: error weights,
  characteristic scales, per-unit bases) and the row equilibration of
  A D_c, every scale a power of two (exact).  Solves A and A^T,
  refinement and condest in the scaled units; any backend; nothing
  allocated after the first factor.
- `gtlu::fgmres` (<gtlu/fgmres.hpp>): restarted, right-preconditioned
  flexible GMRES (Saad 1993), with any preconditioner or with a frozen
  `Numeric` (the LU of an older matrix): converges where the simplified
  Newton on the stale LU diverges.  Workspace reused, no allocation
  while n and `restart` stay the same.
- `gtlu::SigmaMinEstimator` (<gtlu/sigma_min.hpp>): σ_min by inverse
  iteration on A^-1 A^-T with the LU, σ_max by power iteration in CSC,
  the singular vector of σ_min and its largest component; optionally of
  a principal block A_KK reached through the factors of the whole
  matrix (rows outside K scaled identity rows, checked).  A cheap
  repeatable distance-to-singularity monitor; the Lanczos estimators
  are the tool for tight values.
- `gtlu::ComplexReal2nLu` (<gtlu/complex_real2n.hpp>): a complex
  sparse system solved as its interleaved real 2n form, each equation
  turned by the phase of its diagonal (conj(a_ii)/|a_ii|), so the static
  order pivots on |a_ii| (a lossless admittance matrix fails without
  it); static on the amd node order, 2x2 block pivots or threshold;
  A x = b and A^H x = b.  The native complex LU (`ComplexNumeric`,
  below) is the other route.
- Condition number estimators, `<gtlu/condition.hpp>`, on the existing
  factors only (`solve` / `solve_transpose`, no explicit inverse):
  - `condest(lu, values, CondOptions)`: normwise κ1 / κ∞ (Hager–Higham
    or the Higham–Tisseur block 1-norm estimator, block size t = 1..16
    (t = 1 is Hager–Higham),
    default t = 2), κ2 (Golub–Kahan–Lanczos bidiagonalisation on A and
    on A^-1, a cheap lower bound), Skeel's cond(A) / cond(A, x), the
    mixed and componentwise condition numbers of A x = b; every result
    carries the estimate, `rcond`, a reliability flag and its cost in
    solves.  `equilibrate` reports κ of gtlu's power-of-two scaled R A C.
  - `rcond(lu, values, opts)` (LAPACK convention: 0 = singular to
    working precision) and `forward_error_bound(lu, values, x, b)`:
    componentwise backward error × mixed / componentwise condition
    (first-order bounds) and the residual bound with rounding.
  - `estimate_norm1(n, apply, NormEstimateOptions)`: the 1-norm
    estimate of any operator given only by its products (A^-1 through
    any factorisation, (R A C)^-1 through the unscaled factors, a Schur
    complement), with estimate, reliability flag, cost and status; the
    one operator-form estimator of gtlu (it replaces the
    `estimate_norm1(n, apply, apply_transpose)` of the recovered work,
    which never shipped).  Its Hager–Higham path is gtlu 0.1.0's
    estimator bit for bit.
  - `ConditionOperator` / `CscConditionOperator` / `ScaledConditionOperator`:
    the small interface through which another factorisation (Cholesky,
    QR, banded, block) reuses every estimator.
  - `incremental_condition`: Bischof's incremental condition estimation
    of a triangular factor, O(nnz); `Options::condition_ice` (default
    off) puts ICE(U), ICE(L) and a κ2 hint into `NumericStats` after every
    builtin factor / refactor (`last_ice_kappa_u`, `last_ice_kappa_l`,
    `last_kappa_hint`).
- `gtlu_bench --cond T0|T1|T2 [files.mtx]`: accuracy (estimate / exact
  reference, `kappa1_ref` / `kappa2_ref`) and cost (in solves) of every
  estimator over the gallery, the estimator-fooling matrices and real
  matrices.

- KKT route: `chol::kkt_pivot_signs` (from the block sizes),
  `chol::kkt_pivot_signs_from_diagonal` and `chol::kkt_options` (L D L^T,
  AMD, declared signs, dynamic regularisation, refinement).  Symmetric
  KKT systems go to `chol`, never to the unsymmetric LU (README, "KKT
  systems: the route").
- `chol`: `regularization` (dynamic, static_shift) also with
  Bunch–Kaufman / rook, as the answer to a numerically singular matrix.
  A numerically singular 2x2 block falls back to a regularised 1x1.
  `NumericStats` reports the regularised count, the largest
  perturbation and the inertia.

- Sparse symmetric factorisations, `<gtlu/sparse_chol.hpp>`, namespace
  `gtlu::chol`: `analyze` on one triangle, `Symbolic` (ordering, etree,
  column counts, pattern of L, supernodes) shared by threads, per-thread
  `Numeric` with `factor`, `refactor`, `solve`, refined `solve`,
  `condest`; `multiply`, `backward_error`, `triangle_of`, `amd_order`.
  - Cholesky L L^T for SPD matrices; `Status::not_positive_definite`
    (appended to `gtlu::Status`) with the failing column.
  - L D L^T with static pivots and dynamic / static-shift
    regularisation for quasi-definite KKT systems, and with
    Bunch–Kaufman or rook 1x1 / 2x2 pivoting and delayed pivots for
    indefinite matrices; inertia, 2x2 / delayed / regularised counts,
    growth and max|L| in `NumericStats`.
  - Approximate minimum degree ordering (quotient graph, supervariables,
    aggressive absorption, dense rows) followed by an etree postorder.
- Tests: dense SPD exactness, not-PD detection, ill-conditioning sweeps,
  noise families, inertia against dense eigenvalues, KKT / QP /
  Helmholtz / shifted matrices, LU cross-checks, threads; real-matrix
  tests opt-in with `GTLU_REAL_MATRICES_DIR`.
- `gtlu_chol_bench` and `bench/suites/chol_index.json` (`kind`,
  `factor`, expected `inertia`).

- Banded matrices (`<gtlu/band.hpp>`): `BandLU<T>` (partial pivoting or
  none) and `BandCholesky<T>` for `double` and `std::complex<double>`,
  with transpose solves, Hager-Higham condition estimate, Oettli-Prager
  backward error and a growth check; no allocation after `create`.
- Band orderings: reverse Cuthill-McKee (George-Liu pseudo-peripheral
  start) and Sloan; `band_profile` reports bandwidth and profile before
  and after.
- Band router `analyze_band` / `BandNumeric`: shared immutable analysis,
  engines `band_lu`, `band_cholesky`, `sparse_ordered`, `sparse`, a
  bordered band (dense Schur complement for a few high-degree
  unknowns), routing `off` / `automatic` / `always`.
- `gtlu_band_bench` (crossover sweep, Matrix Market and generated
  families), `bench/banded_index.json` (`"structure": "banded"`),
  `tools/band_bench.py`; `gtlu_band_alloc_test` (no allocation after
  the first factor).

- `gtlu::MultiSolver` (`<gtlu/multi_rhs.hpp>`): k right-hand sides with
  `A` or `A^T` in blocks (dense, refined, sparse right-hand sides,
  selected entries of `A^-1 B`, selected entries of `A^-1`), bitwise
  equal to k single solves, 1.3–2.5x fewer instructions for k >= 16;
  optional threads over blocks (`max_threads`, `LaneExecutor`); no
  allocation after the first call.
- `gtlu::LowRankUpdate` (`<gtlu/low_rank.hpp>`): Woodbury solves with
  `A + U V^T` (rank <= 8) on the factors of `A`, `singular` with the
  capacitance condition estimate, one refinement step with backward
  error, `condest()`; `Numeric::prepare_update`,
  `MultiSolver::prepare_update[_into]`.
- DC helpers: `prepare_branch_outage[_into]` (rank-1 branch outages,
  islanding = `singular`), `lodf()`, `ptdf()`.
- `Numeric::factor_generation()`, `Numeric::handle()`, and
  `detail::builtin_factor_view` (read-only view of the builtin factors).
- `gtlu_mrhs_bench` (k-RHS, PTDF, N-1 modes; `perf_event_open`
  instruction counts), `bench/dc_outage_cases.py`, and the
  `gtlu_alloc_tests` executable (steady-state allocation count).

- Parallel factor inside one factorisation (builtin backend):
  `Options::max_threads` (default 1, serial) and
  `Options::parallel_min_work` (cutoff, default 2e5 multiply-adds).
  The static-order factor and the refactor after a threshold factor run
  on the elimination DAG: independent subtrees per thread, then the
  top rows pipelined row by row.  Bit-identical results for any thread
  count; failures report the smallest failing row as in the serial
  factor.
- `gtlu::Executor` (`<gtlu/executor.hpp>`), `gtlu::ThreadPool` (jthread
  pool, the caller helps), `gtlu::shared_thread_pool()`,
  `Numeric::set_executor` / `executor()`.
- `NumericStats::last_threads`, `parallel_factors`,
  `last_parallel_work`, `last_parallel_critical`.
- `gtlu_par_bench` (thread scaling, factor and refactor, optional KLU
  reference with `-DGTLU_BENCH_KLU=ON`).

- `gtlu::BasisLu` (`<gtlu/basis_lu.hpp>`), the basis factorisation of a
  simplex method:
  - `factor(B)` / `factor(A, basic)` for B = columns of [A | I]: a
    triangular phase (column then row singletons, threshold-checked),
    then a Markowitz kernel with threshold partial pivoting and a
    limited search (Markowitz 1957, Suhl–Suhl 1990, Zlatev 1980);
  - `refactor`, which reuses the current pivot sequence (update moves
    included) and falls back to `factor` when a pivot fails the
    threshold test;
  - `ftran` / `btran` on `gtlu::SparseVec` (index + dense array, in
    place, no allocation in the steady state): per triangular stage a
    Gilbert–Peierls depth-first reach (cost proportional to the flops)
    or the dense sweep, chosen by the input density and a running
    prediction of the output density (Hall–McKinnon 2005), with a bail
    out to the dense sweep when the reach grows; dense `std::span`
    overloads;
  - `update(x, slot)`: the Forrest–Tomlin update (1972), a row eta on U
    and the pivot moved to the end, checked against the FTRAN pivot
    (det B' = alpha_p det B; `UpdateStatus::unstable` leaves the factors
    unchanged), with `update_limit` (default 100) and a fill limit
    answered by `refactor_needed`; the product form as a baseline
    (`UpdateMethod::product_form`);
  - singular bases: `Status::singular` with `deficient_slots()` /
    `deficient_rows()`, or `replace_singular` (the unpivoted slots
    become logicals);
  - `BasisLuStats`: kernel size, pivot ratio, growth, update error,
    hypersparse / dense stage counts, reach and cancellation counters.
- `gtlu_simplex_bench`: replays basis paths (between two bases of one LP,
  or exchange / random paths on [A | I]) with BTRAN(e_p), FTRAN(a_q),
  extra solves and the basis change per step; methods `ft`, `ft_dense`,
  `ft_hyper`, `ft_reuse`, `pf`, `refactor` and `gtlu` (the builtin LU,
  analyze + factor every step); accuracy (componentwise backward and
  forward error) off the clock, instructions per stage with `--instr`
  (perf_event_open), the path dumped for an external reference replay
  with `--dump-path`.
- `docs/simplex-integration.md`: the HFactor and cuOpt interfaces, and
  the adapter shape for the HiGHS-dse and cuOpt forks.
- `BasisLuOptions::drop_in_solves` (default on): values at
  `drop_tolerance` are zeroed inside the triangular stages of the
  solves, so roundoff (about 1e-17) no longer spreads fill through
  later stages (Koberstein 2005, zero tolerances).
- `BasisLuOptions::hyper_budget` (default 0.5): a hypersparse search
  stops once its work (nodes plus edges examined) passes this fraction
  of the stage's dense sweep length; the dense sweep then runs.
- `BasisLuStats`: dense stages and flops per stage, and the work-list
  lengths (`work_u_cols`, `work_u_rows`, `work_l_rows`).
- `gtlu_simplex_bench`: `--path` replays a dumped path (no path search,
  so A/B runs and profiles see the same bases); `--replay replay_K.json`
  replays a recorded INVERT basis and its entering / leaving pairs of the
  literature corpus, `--index INDEX.json [--filter] [--tier] [--variant]
  [--pick K]` selects them from an index (entries of kind
  `lp_basis_seq`; nlohmann_json, bench only); `--hyper-density`,
  `--hyper-budget`, `--solve-modes`, `--no-drop-in-solves`,
  `--methods none`; factor time apart from the update time.

- `gtlu::dense_svd` (`<gtlu/dense_svd.hpp>`): dense SVD by one-sided
  Jacobi (Hestenes; Demmel–Veselić relative stopping test, de Rijk
  sorting, Drmač–Veselić QR preconditioning), singular values and optionally U and V; `kappa2`, `rank`
  (tolerance max(m, n) eps σ_max) and the minimum-norm least-squares
  `solve`.  The ground truth of κ2, numerical rank and the
  pseudo-inverse in the tests and the bench.
- `gtlu::largest_singular_value`, `smallest_singular_value`,
  `kappa2_estimate` (`<gtlu/partial_svd.hpp>`): Golub–Kahan–Lanczos
  bidiagonalisation with full reorthogonalisation; σ_min through a
  `LinearMap` applying an inverse (`LuInverseMap` on a `Numeric` now;
  QR / Cholesky factors or the Gram inverse when they land);
  `singular` only on an exactly zero pivot, otherwise
  `ill_conditioned` with `kappa2_lower_bound` ≈ 1/τ; τ is the
  `pivot_tolerance` argument, default 1e-13.
- `gtlu_svd_ref` (with `GTLU_BUILD_BENCH`): `ref` adds `kappa2_ref` /
  `rank_ref` to the entries of a suite index (cached in the results
  dir); `study` prints the SVD-referenced tables (condest against κ1 /
  κ2, accuracy against a controlled κ for LU, normal equations, QR and
  the augmented system, rank detection, pseudo-inverse, perturbation
  bounds under noise).  `bench/suites/svd.json`: the prescribed-spectrum
  family (kind `svd`).
- Tests: `test_dense_svd.cpp`, `test_partial_svd.cpp`,
  `test_svd_study.cpp` (the studies as regression checks); optional
  `gtlu_svd_lapack_check` against the system LAPACK's `dgesvd`
  (`GTLU_SVD_LAPACK_CHECK`, only when LAPACK is found; never linked
  into gtlu).

- Block path of the builtin LU: `Options::block_size` (uniform b, 2 to
  64) or `Options::block_partition` (variable blocks), with
  `block_cond_limit`.  Quotient-graph analysis, dense b x b kernels
  (fixed-size for b = 2, 3, 4, 6, 8), partial pivoting inside the
  diagonal blocks, fallback to the scalar threshold LU on a singular /
  ill-conditioned block; `NumericStats::block_fallbacks`,
  `last_block_fallback`, `last_block_fallback_block`,
  `last_block_cond`.
- `<gtlu/block_sparse.hpp>`: `BlockPattern` (BSR), `expand`,
  `analyze` on a block pattern, `detect_block_size`,
  `quotient_pattern`, `block_fill_order`, `uniform_partition`.
- `<gtlu/block_tridiagonal.hpp>`: `is_block_tridiagonal`,
  `BlockTridiagonal` (block Thomas, block cyclic reduction with
  threads), `SparseBlockTridiagonal`, stability statistics and the
  fallback to the general sparse LU.
- Tests for 3-phase feeders (IEEE 13 Y_abc, synthetic radial feeders),
  polar AC Jacobians, DAE Jacobians with variable blocks, block-angular
  LP bases, block-tridiagonal families and the noise families.
- `gtlu_block_bench` and `tools/gen_block_matrices.py` (IEEE 13/34/123
  OpenDSS feeders, MATPOWER polar Jacobians, `index.json`).

- `Options::threshold_retry_partial` (default true): a threshold factor
  with u < 1 that fails with `tiny_pivot` or `growth` is retried once
  with u = 1 (`NumericStats::last_threshold_retry` / `threshold_retries`).
  On a shifted circulant's real 2n form, a ring order at u = 0.1 grows U
  by 1e15; at u = 1 the growth is 1.2.

- Complex LU: `gtlu::ComplexNumeric` (`<gtlu/sparse_lu_complex.hpp>`)
  factors `std::complex<double>` values on the builtin `Symbolic`
  shared with `Numeric` (static order with the modulus pivot test,
  threshold partial pivoting, threshold fallback, 2x2 block pivots,
  phase-preserving static-pivot perturbation, equilibration, growth
  statistics) and solves with A, A^T and A^H, with refinement by the
  componentwise backward error and a complex Hager–Higham condition
  estimate; complex `multiply` / `backward_error` with a `SolveOp`;
  `NumericFor<T>`; `supports_complex(Backend)`.  Builtin backend only:
  other backends are refused with `unavailable`.  The real path is
  unchanged (identical code and instruction counts).
- `bench/complex`: `gtlu_bench_complex` (index entries with `"scalar":
  "real" | "complex"`, complex Matrix Market read / write, native
  complex vs the real 2n form) and `gtlu_grid_complex` (grid networks,
  lossless and lossy); `tools/make_complex_cases.py` (Ybus, phase
  shifters, Y(h) sweeps, shifted pencils from MATPOWER cases; grid
  networks).

- Eigenvalues, `<gtlu/eigs.hpp>`: `eigs_shift_invert` (shift-invert
  Krylov–Schur, Stewart 2001, purified for a singular `E`, Meerbergen &
  Spence 1997), `lanczos_shift_invert` (thick-restart Lanczos, Wu &
  Simon 2000, M inner product), `spectral_abscissa` (rightmost
  eigenvalue / minimum damping ratio along `Re σ = a`), the
  `ShiftSolver` / `RealShiftSolver` interfaces with the builtin-LU
  implementations `LuShiftSolver` (complex shifts on the interleaved
  real 2n x 2n form, static order with 2x2 block pivots or threshold
  pivoting, refactor along a shift sweep) and `LuRealShiftSolver`, and
  sparse helpers (`SparseMatrix`, `sparse_from_triplets`, ...).
- Dense reference eigensolvers, `<gtlu/dense_eig.hpp>`: symmetric
  tridiagonal QR and cyclic Jacobi, balancing + Hessenberg + Francis
  double-shift QR, eigenvectors, eigenvalue condition numbers, complex
  Schur form with reordering (Golub & Van Loan).
- Tests: Kundur two-area (Example 12.6) and WSCC 9-bus pencils from the
  published data, Wilkinson W+21 / W-21, Grcar, Jordan-like and
  prescribed spectra, Bauer–Fike bounds, network Laplacian / DC B /
  JᵀJ spectra.
- `spectral_abscissa` certifies its coverage (`certified`, `gaps`,
  `real_gaps`): a real-axis pass with real shifts (n x n factor) and an
  adaptive nev (up to `nev_max`); it never reports a covered region in
  which it missed an eigenvalue.
- `ShiftSolverOptions::complex_form`: complex shifts on gtlu's complex
  LU (`ComplexNumeric`) when the build has `<gtlu/sparse_lu_complex.hpp>`
  (default), else on the real 2n form; `native_complex_available()`.
- `gtlu_eig_bench --structured` runs the eig / geig tasks of the
  feat/quality-tooling suite index when its `bench/support` is present;
  `--complex-form native|real2n`.
- `gtlu_eig_bench` and `tools/eig_bench.py` (index `bench/eig/index.json`,
  `"kind": "eig" | "geig"`, shifts, `nev`, `abscissa`; tiers T1
  literature, T2 large).

- Rectangular patterns: `RectPattern`, `RectPatternBuilder`,
  `transpose`, `colamd_order` (own implementation from the COLAMD
  paper), `column_etree`, `tree_postorder` (`<gtlu/rect_pattern.hpp>`).
- Sparse QR (`<gtlu/sparse_qr.hpp>`): `analyze_qr` / `QrSymbolic` /
  `QrNumeric` for any m x n; left-looking Householder (Q kept) and
  row-wise Givens (Q-less) kernels; least squares (m >= n) and
  minimum-norm solutions (m < n, QR of A^T); corrected seminormal
  equations with an accuracy report; heuristic rank detection with a
  `report` / `basic` policy (dead rows merged by Givens); condest(R);
  Gilbert–Ng–Peyton row counts of R; `QrStats`.
- Rectangular LU (`<gtlu/rect_lu.hpp>`): `analyze_rect_lu` /
  `RectLuNumeric`, P_r A P_c = L [U1 U2] with column rejection:
  numerical rank, basis selection (with a priority order), sparse
  null-space basis, Peters–Wilkinson least squares.
- Tests: structure against brute force, A P = Q R, the kernels against
  each other and a dense Jacobi SVD, Läuchli, rank-deficient and wide
  systems, the five least-squares routes against κ(A), the
  Karlson–Waldén backward error, Wedin's bound on the LU noise grid,
  threads sharing one QR Symbolic; opt-in real network graphs and LP
  matrices (`GTLU_REAL_MATRICES_DIR`).
- Least-squares routes named after their backend: `qr`, `csne`,
  `normal_lu`, `augmented_lu`, `peters_wilkinson`.  The augmented system
  uses Björck's α scaling ([αI A; A^T 0], α ≈ σ_min / √2 estimated by
  power steps on a first factorization), which keeps it working past
  κ(A) = 1e7 (Läuchli to 3e10).
- QR rank: dead columns get no Householder reflection, and the dead rows
  of R are merged (Heath) before the rank is read, dead rows included, so
  a later merge can revive a row; this fixes an order-dependent rank
  (ieee_24b_tep [A]^T read 103 instead of 104 under another column
  order).  `QrStats::dropped_norm`.  `QrNumeric::rank()` is documented
  as an estimate; rank decisions should use `RectLuNumeric::rank()`.
- `ColamdOptions::supercolumns` (default off): indistinguishable columns
  merged into supercolumns and eliminated together.
- `gtlu_bench_lsq` reports `colamd_s` / `colamd_frac`, the ordering share
  of the QR analyze + factor.
- `gtlu_bench_lsq` and `bench/suites/lsq_index.json` (tiers T0–T2,
  tall and wide cases, rank-correctness as FAIL).

- `structural_rank(Pattern)`: the maximum-matching rank with the
  unmatched rows and columns (MC21 with the cheap-assignment lookahead:
  O(nnz) on the usual cases, the same as the BTF transversal).
- Quality tooling: `GTLU_SANITIZER` (ASan, UBSan, TSan) with concurrency
  tests, `GTLU_COVERAGE` + `tools/coverage.sh` (gate lines >= 90 %,
  branches >= 80 %), `GTLU_PROFILE` + `tools/profile.sh`,
  `tools/run_tidy.sh`, `tools/run_cppcheck.sh`,
  `tools/lint_strong_types.py`.
- Benchmark suite (`docs/benchmarks.md`): `gtlu_bench --suite
  T0|T1|T2 --json` with speed, stability and perturbation metrics; the
  matrix index `bench/suites/index.json`; families shared with the
  tests (`bench/support/`): noisy-input transforms, RHS and A+b noise
  against the perturbation bounds, least squares, a singular family,
  random sparse families with a property test, the Higham gallery,
  Vandermonde (Björck–Pereyra), Cauchy (structured LDU), Toeplitz,
  Pascal, Hadamard, Kronecker products.
- Structured families with exact references (`bench/support/
  structured.hpp`): Toeplitz / Hankel (row flip) / circulant (DFT
  spectrum, κ and x at any n; transposed-line impedances, rings) /
  Toeplitz-plus-Hankel (DCT, Neumann), signal Hankel (damped modes,
  double pole, a recorded ringdown via `tools/signal_to_mtx.py`), moment
  Hankel against Chebyshev moments, Cauchy-like and Loewner with the GKO
  solver (also for Toeplitz through the DFT), confluent and
  near-confluent Vandermonde with the Björck–Elfving solver.  Index
  entries with `task` hand generators and references to other solver
  branches (svd, eig, geig, cond, cholesky, complex-lu).
- Toeplitz variants (`structured:toeplitz`): scalar Yule–Walker of an
  AR(p) with near-unit roots (Levinson–Durbin), indefinite Toeplitz with
  a singular leading minor (`levinson_breakdown`), Grcar, upwind
  convection–diffusion (exact eigenvalues), triangular Toeplitz (lower /
  upper, banded / full; exact series inverse), deconvolution, the
  Trench–Zohar non-symmetric Levinson; block Toeplitz: multichannel
  Yule–Walker of a VAR(p) with block Levinson (Whittle–Wiggins–
  Robinson), BTTB / BCCB (exact 2-D DFT spectrum), and the all-at-once
  BDF-1 / BDF-2 system of gtopt-dynamics Newton matrices (`spacetime`
  index source, `$GTLU_REAL_DIR`) with block forward substitution and
  the block α-circulant preconditioner.  Yule–Walker fitted to the CEN PLP
  inflow record (`inflow` index source, `$GTOPT_CASES_DIR`): scalar
  PAR(p) per plant and the VAR(p) of the 10 largest, never stored.  New `task`s: `lsq`
  (Tikhonov), `fgmres` (α-circulant), more `cholesky` / `eig`.
- `tools/bench_compare.py` (bootstrap CI, stability transitions, the
  acceptance rule) and `tools/bench_run.sh` (interleaved A/B runs).
- CI (of the development repository): g++-15 and clang-22 builds, the
  tests, the T0 benchmark gate, sanitizers, coverage and tooling lints.

- Literature corpus (`test/data/literature`, `tools/literature`):
  curated families of public sparse matrices (SuiteSparse Matrix
  Collection, LPnetlib, MIPLIB 2017, Mittelmann LP set) with the papers
  that use them, fingerprints (structural rank, BTF blocks, GEPP growth,
  1-norm condition estimate) and near-duplicate removal.  Tier T0 is
  bundled (CC BY 4.0, `NOTICE`); T1 / T2 come through a pinned fetch
  manifest (`tools/literature/fetch_corpus.py`).
- Solver workloads on those LPs: HiGHS simplex basis sequences (every
  INVERT + the column replacements between them), IPX normal equations,
  HiPO augmented / normal-equation KKT systems, PDLP + crossover bases,
  MIPLIB node-LP warm-start sequences, and cuOpt crossover bases
  (`gen_workloads.sh`, `gen_cuopt_workloads.sh`), index schema 1.
- T0 tests (`literature corpus T0: ...`): factor, refined solve,
  solve_transpose and refactor on every bundled matrix, and the simplex
  basis-update replay.
- `tools/literature/bench_literature.sh`: gtlu vs KLU vs HiGHS HFactor
  reference numbers (KLU and HFactor are linked only into the tool).

## [0.1.0] - 2026-12-14

First release as a library of its own, extracted from
gtopt (`include/gtopt/sparse_lu*.hpp`, `source/sparse_lu*.cpp`), where
it was the sparse LU layer of the AC power flow, the AC check and the
PTDF / LODF computation.

### Added

- Namespace `gtlu`, headers under `<gtlu/...>`, CMake package
  `gtopt-lu` with the target `gtopt-lu::gtlu` (install + export,
  `find_package(gtopt-lu)` or CPM / `add_subdirectory`).
- `gtlu::set_external_backend_probe`: the hook through which a host
  supplies the backend tables it loads itself (gtopt's KLU and SuperLU
  plugins); the plugin loader stays in the host.
- A small benchmark, `gtlu_bench` (`-DGTLU_BUILD_BENCH=ON`).

### Changed

- Licence: **MIT OR Apache-2.0** (was AGPL-3.0-or-later OR the gtopt
  commercial licence inside gtopt).
- The strict index types (`Index`, `Idx`, `MaybeIdx`, `Count`,
  `IndexVector`, `ISpan`) are carried under `gtlu`: the library has no
  gtopt header and no logging dependency.
- `available_backends()` returns the list by value (an external backend
  may be registered after the first call).
- The Eigen backend is opt-in with `-DGTLU_EIGEN=ON`.

### Numerical core (as in gtopt 1.4.1)

- builtin LU: static-order up-looking factorisation with relative /
  absolute pivot tests, threshold partial pivoting (Gilbert–Peierls)
  with natural / BTF / BTF + minimum-degree column orders, the
  static-order threshold fallback, 2x2 block pivots on declared pairs,
  static-pivot perturbation, power-of-two equilibration, element-growth
  check and statistics;
- `refactor` on the pivot sequence of the last factor, `solve` and
  `solve_transpose`, iterative refinement (Oettli–Prager backward
  error), Hager–Higham 1-norm condition estimate;
- `SymbolicCache` (one shared analysis per pattern), `PatternBuilder`
  (assembly-order scatter map).
