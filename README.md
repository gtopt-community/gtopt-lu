# gtopt-lu

A sparse LU factorisation library for square, non-symmetric systems
`A x = b` in C++26, with sparse symmetric factorisations (Cholesky
L L^T and L D L^T, `gtlu::chol`) alongside: analyse a sparsity pattern once, factor and refactor
its values many times, solve with `A` or `A^T`.  It is the numerical core
of the sparse linear algebra of [gtopt](https://github.com/gtopt-community/gtopt)
(AC power flow Newton Jacobians, PTDF / LODF, LP basis matrices) and is
meant for any code that refactors the same pattern repeatedly.

- **builtin LU** (always there): static-order up-looking factorisation
  with a row-scale-invariant relative pivot test; threshold partial
  pivoting (Gilbert–Peierls) with natural, block-triangular (BTF) or
  BTF + minimum-degree column orders; optional fallback from the static
  order to threshold pivoting; 2x2 block pivots on declared pairs;
  static-pivot perturbation (Li & Demmel); power-of-two equilibration;
  element-growth check and statistics.
- **block path** (`Options::block_size` = 2..64, or a variable
  `block_partition`): symbolic analysis on the quotient (block) graph
  (BTF + minimum degree on blocks), up-looking block LU with dense b x b
  kernels (fixed-size instances for b = 2, 3, 4, 6, 8), partial
  pivoting inside each diagonal block; a singular or ill-conditioned
  pivot block (`block_cond_limit`) or excessive growth falls back to the
  scalar threshold LU on the block order, counted in `NumericStats`.
  BSR input (`<gtlu/block_sparse.hpp>`: `BlockPattern`, `expand`,
  `detect_block_size`, `quotient_pattern`, `block_fill_order`).
- **block-tridiagonal solvers** (`<gtlu/block_tridiagonal.hpp>`): block
  Thomas with dominance / growth / conditioning monitoring, odd-even
  block cyclic reduction on a thread pool, a sparse-block Thomas
  (builtin sparse LU per diagonal block, sparse Schur updates), all
  falling back to the general sparse LU when the recurrence is unstable.
- **complex systems** (`<gtlu/sparse_lu_complex.hpp>`):
  `gtlu::ComplexNumeric` factors `std::complex<double>` values on the
  same builtin `Symbolic` as `Numeric`, with the same pivot strategies
  (modulus pivot test), and solves with `A`, `A^T` and `A^H`.
- **solves**: `solve`, `solve_transpose`, sparse-right-hand-side
  `solve_sparse` / `solve_sparse_transpose` (reach on the builtin
  factors, bit-for-bit nonzeros), iterative refinement judged by the
  componentwise backward error (Oettli–Prager) — evaluated on the
  touched rows only for sparse right-hand sides.
- **condition estimation** (`<gtlu/condition.hpp>`, on the factors only):
  normwise κ1 / κ∞ (Hager–Higham, Higham–Tisseur block), κ2 (Lanczos),
  Skeel, mixed and componentwise condition numbers, `rcond`,
  forward error bounds, and Bischof's incremental estimate of the
  triangular factors in the factor statistics.
- **singular values** (`<gtlu/dense_svd.hpp>`, `<gtlu/partial_svd.hpp>`):
  a dense one-sided Jacobi SVD (high relative accuracy) for n up to a
  few thousand, and κ2 / σ_max / σ_min of large sparse matrices by
  Lanczos bidiagonalisation on A and on A^-1 (through the LU); the
  ground truth of the condition-number and rank checks.
- **backend interface**: one function table (`gtlu::Symbolic::Ops`,
  `<gtlu/sparse_lu_backend.hpp>`) per backend.  Eigen's SparseLU is an
  optional compiled-in backend (`-DGTLU_EIGEN=ON`); a host may register
  tables it loads itself (gtopt loads KLU and SuperLU plugins this way)
  with `gtlu::set_external_backend_probe`.
- **threads**: a `Symbolic` is immutable and shared read-only
  (`std::shared_ptr<const Symbolic>`, `SymbolicCache`); each thread
  factors in its own `Numeric`.  No global mutable state in the kernels;
  after the first factor the builtin backend allocates nothing.
- **symmetric systems** (`<gtlu/sparse_chol.hpp>`, namespace
  `gtlu::chol`): Cholesky L L^T for SPD matrices and L D L^T for
  quasi-definite and indefinite ones, on one triangle of the pattern,
  with an approximate minimum degree order, the elimination tree, the
  inertia and Bunch–Kaufman / rook 2x2 pivoting (see below).
- **many right-hand sides** (`<gtlu/multi_rhs.hpp>`, `gtlu::MultiSolver`):
  k dense right-hand sides in blocks of 4–32 columns, one traversal of
  L and U per block, results bitwise equal to k `Numeric::solve` calls;
  sparse right-hand sides through the union reach of the block
  (Gilbert–Peierls); selected entries of `A^-1 B` (PTDF / LODF columns)
  over the backward closure of the wanted rows only; refined block
  solves; optional threads over the blocks (internal pool or a
  caller-supplied executor, `max_threads`, default 1).
- **low-rank updates** (`<gtlu/low_rank.hpp>`, `gtlu::LowRankUpdate`):
  solves with `A + U V^T` (rank <= 8) from the factors of `A` (Woodbury),
  `singular` with the capacitance condition estimate instead of garbage,
  one refinement step against `A + U V^T` with its backward error; DC
  branch outages (`prepare_branch_outage`), LODF and PTDF entries.
- **parallel factor** (opt-in, `Options::max_threads`): one static-order
  factor or threshold refactor split over threads on the elimination
  DAG; bit-identical results for any thread count (see below).
- **simplex basis factorisation** (`gtlu::BasisLu`,
  `<gtlu/basis_lu.hpp>`): the basis B of a revised simplex method
  factored by a triangular phase plus a Markowitz kernel (Suhl–Suhl),
  hypersparse FTRAN / BTRAN on sparse vectors (Gilbert–Peierls reach,
  dense/hypersparse switch by predicted density as in Hall–McKinnon), the
  Forrest–Tomlin update with a stability check and an update limit (the
  product form as a baseline), a refactor that reuses the current order,
  singular-basis reporting or repair.  Within 0.95 to 1.19 times the
  instructions per simplex step of HiGHS HFactor on replayed LP basis
  paths of 18k to 99k rows (0.88 to 1.2 times its wall time), 1.07 in
  geometric mean on recorded HiGHS
  sequences of 29 Netlib / MIPLIB / Mittelmann problems; at the update limit call `factor()`, which
  beat `refactor()` on every path.  Integration notes for HiGHS and
  cuOpt: [docs/simplex-integration.md](docs/simplex-integration.md).
- **eigenvalues** (`<gtlu/eigs.hpp>`, `<gtlu/dense_eig.hpp>`):
  shift-invert Krylov–Schur (Stewart 2001) for `J x = λ E x` with a
  singular `E` (descriptor / DAE pencils, no elimination of the algebraic
  variables), real or complex shifts (complex ones on the real 2n x 2n
  form for now); thick-restart Lanczos for symmetric `K`, SPD `M`; a
  rightmost-eigenvalue (spectral abscissa) search with shifts along
  `Re σ = a` and along the real axis that refactors one pattern and
  says whether its region is certified (no gap); dense reference solvers
  (symmetric QR / Jacobi, Hessenberg + Francis QR, complex Schur form).
  Every pair carries its true backward error
  `‖Jx − λEx‖ / ((‖J‖ + |λ|‖E‖)‖x‖)`; a shift on an eigenvalue is moved
  and reported, or refused.  The factorisation sits behind a small
  `ShiftSolver` interface (a complex LU or a Cholesky can plug in).
  Benchmark: `gtlu_eig_bench` + `tools/eig_bench.py` over
  `bench/eig/index.json` (`"kind": "eig" | "geig"`).
- **rectangular matrices** (m x n, tall or wide): sparse QR for least
  squares and minimum-norm solutions, and a rectangular LU for rank,
  basis selection and null spaces (see "Rectangular systems" below).
- no dependency beyond the C++ standard library (Eigen only when asked
  for).  Tests: doctest (fetched by CPM).

## Build

Requires CMake >= 3.25 and a C++26 compiler (GCC 15, Clang 22).

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
cmake --install build --prefix ~/opt/gtopt-lu
```

| Option | Default | Effect |
|---|---|---|
| `GTLU_BUILD_TESTS` | ON at top level | doctest suite `gtlu_tests` |
| `GTLU_BUILD_BENCH` | OFF | `gtlu_bench`, `gtlu_band_bench`, `gtlu_simplex_bench`, `gtlu_bench_complex`, `gtlu_grid_complex` |
| `GTLU_EIGEN` | OFF | compile the Eigen SparseLU backend in (needs Eigen 3) |
| `GTLU_SVD_LAPACK_CHECK` | ON | with tests and a system LAPACK: `gtlu_svd_lapack_check`, `dense_svd` against `dgesvd` (LAPACK is never linked into gtlu) |
| `GTLU_WARNINGS_AS_ERRORS` | ON at top level | `-Wall -Wextra -Wpedantic -Werror` |
| `GTLU_SANITIZER` | empty | `address`, `undefined`, `thread`, or `address,undefined` |
| `GTLU_COVERAGE` | OFF | clang source-based coverage (`tools/coverage.sh`) |
| `GTLU_PROFILE` | OFF | Release `-O3 -g -fno-omit-frame-pointer`, NDEBUG, bench on |

## Use

```cmake
find_package(gtopt-lu REQUIRED)       # or CPMAddPackage / add_subdirectory
target_link_libraries(app PRIVATE gtopt-lu::gtlu)
```

```cpp
#include <gtlu/sparse_lu.hpp>

gtlu::RawPatternBuilder pb(n);          // entries in assembly order
for (auto [i, j] : entries) pb.add(i, j);
gtlu::IndexVector<gtlu::Index> slot;    // assembly order -> CSC slot
auto pattern = pb.finish(slot);

auto sym = gtlu::analyze(gtlu::Backend::builtin, pattern, {});
if (!sym) { /* sym.error().status, .message */ }
gtlu::Numeric lu(*sym);                 // one per thread
std::vector<double> values(pattern.nnz());
// values[slot[k]] += v_k for every entry k
if (auto ok = lu.factor(values); !ok) { /* ok.error() */ }
lu.solve(rhs);                          // in place; refactor() next time
```

Sparse right-hand sides (builtin scalar factors, `n >= 64`): pass the
positions of `rhs` that may be nonzero (all other entries of `rhs` are
0) and receive the nonzero positions of the solution.  Up to `n / 8`
listed entries run a reach on L^T / U^T (FTRAN) or U / L (BTRAN) and
sweep only the reached rows (bit-for-bit the nonzero entries of
`solve`), with no `O(n)` scans:

```cpp
std::vector<gtlu::Index> nz = {2, 17, 40};  // sorted not required, unique
std::vector<double> b(n, 0.0);
b[2] = 1.0; b[17] = -0.5; b[40] = 2.0;
std::vector<gtlu::Index> out(n);
auto cnt = lu.solve_sparse(nz, b, out);         // or solve_sparse(values, nz, b, out)
if (cnt) { /* b[out[0 .. *cnt)] are the nonzeros of x */ }
```

Simplex basis (B = columns `basic` of [A | I]; FTRAN by row in, by slot
out):

```cpp
#include <gtlu/basis_lu.hpp>

gtlu::BasisLu lu;                       // BasisLuOptions: threshold, update_limit, ...
if (auto ok = lu.factor(a_view, basic); !ok) { /* singular: lu.deficient_slots() */ }
gtlu::SparseVec col(m), row(m);         // index + dense array, no allocation per solve
col.clear(); /* col.push(i, a_iq) ... */
lu.ftran(col, /*save_spike=*/true);     // B^-1 a_q
row.clear(); row.push(p, 1.0);
lu.btran(row);                          // e_p^T B^-1
switch (lu.update(col, p)) {            // slot p takes a_q
  case gtlu::UpdateStatus::ok: break;
  case gtlu::UpdateStatus::refactor_needed:   // applied; reinvert now
  case gtlu::UpdateStatus::unstable:          // not applied; reinvert the new basis
    basic[p] = q; (void)lu.factor(a_view, basic); break;
  default: break;
}
```

`gtlu::Options` selects the pivot strategy (`pivoting`, `ordering`,
`threshold_u`), the pivot test (`pivot_mode`, `pivot_tolerance`), the
growth limit, refinement, perturbation, block pivots and scaling; every
field documents its default and its validation in
`include/gtlu/sparse_lu.hpp`.

Routing, measured on 697 real matrices (LP bases, AC and DAE Jacobians,
DC B matrices, network matrices; threshold pivoting, `btf_amd`):

- unsymmetric systems: the LU, `ordering = btf_amd` (the default).
  `scaling = max` is not the default.  It changes no failure.  It cuts
  the fill of scaled LP bases by 7.8 %, but adds 7.7 % fill (and 7 %
  time) on the AC / DAE / DC matrices.  It leaves the backward error
  within 10x everywhere but 9 bases (all below 5e-14).  Use it for
  badly scaled inputs; it does not change the result of an
  already-scaled matrix.
- symmetric KKT (saddle-point) systems: not the LU.  The unsymmetric
  threshold LU fills 40-200x past the symmetric prediction there,
  scaled or not.  Use `gtlu::chol`'s quasi-definite L D L^T (the KKT
  route, `chol::kkt_options`).

### Block matrices

```cpp
#include <gtlu/block_sparse.hpp>

gtlu::Options o;
o.block_size = 6;                       // 3-phase Y_abc in real form
auto sym = gtlu::analyze(gtlu::Backend::builtin, pattern, o);
// or: gtlu::detect_block_size(pattern) picks b from {8, 6, 4, 3, 2}
```

The block path is opt-in and does not replace the scalar path.  It
generalises the 2x2 block pivots of `block_pivot_starts`: those pair
two scalar pivots inside the scalar LU, the block path eliminates whole
b x b blocks (`block_size = 2` covers a uniform pairing; the two
options are exclusive).  Block-tridiagonal systems
`tridiag(L_k, D_k, U_k)` go through `gtlu::BlockTridiagonal` (dense
blocks, Thomas or cyclic reduction) or `gtlu::SparseBlockTridiagonal`.

References: Ashcraft & Grimes (1989), Ashcraft (1995), Demmel,
Eisenstat, Gilbert, Li & Liu (1999), Demmel, Higham & Schreiber (1995),
Golub & Van Loan (4th ed., §4.5), Heller (1976), Polizzi & Sameh (2006).
The block bench is `gtlu_block_bench` (`-DGTLU_BUILD_BENCH=ON`; matrices
from `tools/gen_block_matrices.py`: IEEE 13/34/123 feeders and MATPOWER
polar Jacobians in Matrix Market form).

## Symmetric systems (`gtlu::chol`)

```cpp
#include <gtlu/sparse_chol.hpp>

// the LOWER triangle (rows >= column) of A, assembled as for the LU
auto sym = gtlu::chol::analyze(lower, {});           // L L^T, AMD order
gtlu::chol::Numeric chol(*sym);                      // one per thread
if (auto ok = chol.factor(values); !ok) {
  // ok.error().status == gtlu::Status::not_positive_definite,
  // ok.error().col = the failing column of A (caller's order)
}
chol.solve(rhs);                                     // in place
```

The API mirrors the LU: `analyze` -> an immutable `chol::SymbolicPtr`
shared by threads, a per-thread `chol::Numeric` with `factor`,
`refactor`, `solve`, the refined `solve(values, rhs)` (componentwise
backward error, `refine_max_iter`) and `condest` (Hager–Higham, forward
solves only).  `chol::Options` (validated by `analyze`):

| Field | Default | Effect |
|---|---|---|
| `factorization` | `llt` | `llt` (SPD) or `ldlt` |
| `triangle` | `lower` | the stored triangle (`upper` accepted) |
| `ordering` | `amd` | `amd` (+ etree postorder), `natural`, `given` (`permutation`) |
| `dense_alpha` | 10 | AMD: rows denser than max(16, alpha sqrt(n)) ordered last |
| `pivot_tolerance` | 0 | `llt`: d_k <= tol a_kk fails; `ldlt`: tiny pivots; a roundoff floor of 1e3 eps always applies |
| `pivoting` | `automatic` | `ldlt`: `none` (static pivots), `bunch_kaufman`, `rook` |
| `pivot_threshold` | 0.1 | Bunch–Kaufman / rook alpha |
| `allow_zero_pivots` | false | `ldlt`: zero pivots counted in n0 instead of failing |
| `regularization` | `none` | `dynamic` or `static_shift` by delta (static and symmetric pivoting) |
| `delta` | 1e-10 | relative to max\|A\| |
| `pivot_signs` | empty | expected sign per pivot (+1 H block, -1 for -D) |

Which factorisation for which matrix:

- SPD (DC B matrices, grounded Laplacians, A^T A, A D A^T): `llt`.
  A matrix that is not positive definite stops with
  `not_positive_definite` at its column; no NaN reaches the factors.
- quasi-definite KKT [H A^T; A -D], H and D positive definite: `ldlt`
  with `pivot_signs` (static pivots, `pivoting` resolves to `none`;
  Vanderbei 1995: any symmetric order works).  When H or D is only
  semidefinite, add `regularization = dynamic` (or `static_shift`) and
  refinement (`refine_max_iter` >= 1): pivots of the wrong sign or below
  delta·max|A| are replaced, counted in `NumericStats::last_regularized`.
- interior point KKT systems (an LP or QP barrier near the optimum:
  Theta spans 20 or more decades, so pivots are numerically zero): the
  KKT route below.
- general symmetric indefinite: `ldlt` alone (`pivoting` resolves to
  `rook`): 1x1 / 2x2 pivots chosen inside the candidate's supernode,
  delayed to the parent supernode when they need a partner outside it.
  `NumericStats` reports the 2x2 and delayed pivots, the growth and
  max|L| (rook: |L| <= max(1/alpha, 1/(1-alpha))).

### KKT systems: the route

Factor a symmetric KKT (saddle-point) matrix with `chol`, never with the
unsymmetric LU.  On a real IPM KKT system (augmented, n = 137,780, tol
1e-8) the threshold LU lost the symmetry and filled to 2e8 entries in L
against a symmetric prediction of 8e5, for minutes per factor.  Scaling
does not rescue it: `Scaling::max` still fills to 9.9e7 (160 s), Ruiz
to 1.6e8 (620 s).  The quasi-definite L D L^T keeps the prediction
exactly:

```cpp
auto signs = gtlu::chol::kkt_pivot_signs(n, n_primal, -1);  // [-H A^T; A D]
// or, without the block sizes: kkt_pivot_signs_from_diagonal(lower, values)
auto sym = gtlu::chol::analyze(lower, gtlu::chol::kkt_options(signs));
gtlu::chol::Numeric kkt(*sym);
kkt.factor(values);          // regularised pivots: stats().last_regularized
kkt.solve(values, rhs);      // refined against the true K
```

| KKT (n = 137,780) | factor | nnz(L) | regularised | inertia | backward error |
|---|---|---|---|---|---|
| raw, IPM tol 1e-8 | 0.10 s | 808,567 | 109,714 | (54442, 83338, 0) | 1.1e-11 |
| raw, IPM tol 1e-3 | 0.04 s | 808,567 | 43,385 | (54442, 83338, 0) | 1.4e-11 |
| scaled, IPM tol 1e-8 | 0.04 s | 808,567 | 69,656 | (54442, 83338, 0) | 4.7e-11 |
| scaled, IPM tol 1e-3 | 0.06 s | 808,567 | 31,490 | (54442, 83338, 0) | 3.5e-12 |

Bunch–Kaufman / rook (`pivoting`) are not the route for these systems.
Without a regularisation they stop at the first numerically singular
2x2 block (column 80,086 of the KKT above, in 8 ms).  With `dynamic`
regularisation the same KKT had not finished after 25 minutes: the
left-looking kernel reforms the dense root front column by column
(clear_column 54 % of the time).  Use the static route.

Every successful `ldlt` reports the inertia (n+, n-, n0) of D, which by
Sylvester's law is that of A: an interior point method's inertia test
(n+ = n, n- = m for its KKT matrix) and the eigenvalue count below sigma
of A - sigma I.

Algorithms, written from the papers (no code of CHOLMOD, LDL, AMD,
CSparse, MA57, MUMPS, PARDISO or LAPACK): approximate minimum degree
(Amestoy, Davis and Duff 1996), elimination tree and row subtrees
(Liu 1990), up-looking scalar factorisation (George and Liu 1981; Davis
2006 as a description), Bunch–Kaufman (1977) and rook pivoting (Ashcraft,
Grimes and Lewis 1998) with delayed pivots (Duff and Reid 1983).  Scalar
kernels, no supernodes and no BLAS yet: the static path does about half
the flops and memory of the LU on the same order; the pivoting path is
left-looking on a dynamic pattern.

`gtlu_chol_bench` (`-DGTLU_BUILD_BENCH=ON`) runs a suite index
(`bench/suites/chol_index.json`: `"kind": "spd" | "sym_indefinite"`,
`"factor": "chol" | "ldlt" | "lu"`, the expected inertia) with the speed
and stability metrics of the LU bench; a wrong inertia is a FAIL.

## Condition estimation

```cpp
#include <gtlu/condition.hpp>

// after lu.factor(values):
auto k1 = gtlu::condest(lu, values);                       // κ1, block t = 2
auto ki = gtlu::condest(lu, values, {.norm = gtlu::CondNorm::inf});
auto k2 = gtlu::condest(lu, values, {.norm = gtlu::CondNorm::two});
auto sk = gtlu::condest(lu, values, {.norm = gtlu::CondNorm::inf,
                                     .kind = gtlu::CondKind::skeel});
double rc = gtlu::rcond(lu, values).value_or(0.0);       // 0 = singular
auto fe = gtlu::forward_error_bound(lu, values, x, b);   // ω, cond, bounds
```

Every estimator touches A^-1 only through `solve` / `solve_transpose`.
`CondEstimate` carries the estimate, `rcond`, `reliable` (the method's
own stopping test fired, no failed solve), `lower_bound` and the cost in
solves.  Another factorisation reuses all of it by implementing
`ConditionOperator::solve` (derive from `CscConditionOperator`).

| estimator | `CondOptions` | cost (solves) | result |
|---|---|---|---|
| κ1 / κ∞, Hager–Higham [Ha84, Hi88] | `estimator = hager` | 4-11, median 5 | lower bound, within 3x unless fooled |
| κ1 / κ∞, block [HT00] (default) | `block_size = t` (2) | ~4t, median 8 for t = 2 | lower bound, within 2x, rarely fooled |
| κ2, Lanczos [GK65] | `norm = two`, `lanczos_steps` (12) | 2 per step, median 5 | lower bound, converges from below |
| Skeel cond(A), cond(A, x) [Sk79] | `kind = skeel`, `norm = inf` | as κ1 | lower bound, row-scale invariant |
| mixed, componentwise [Hi02 ch. 7, 15] | `kind = mixed / componentwise`, x, b | as κ1 | lower bound |
| `forward_error_bound` [Hi02 (7.31), De06] | | 3 estimator runs | ω · cond (first order) and the residual bound |
| ICE [Bi90] | `Options::condition_ice` | none (O(nnz(L+U)), ~1 solve of time, in the factor) | κ2 hint in `NumericStats` |

`equilibrate = true` gives κ of gtlu's power-of-two scaled R A C (how
much `Scaling::max` helps); the Skeel / mixed / componentwise numbers
are invariant under the row scaling already.  The free hints in
`NumericStats`: 1 / `last_pivot_ratio` (= max|u_kk| / min|u_kk|, a lower
bound of κ2(U), typically 10-1000x below κ2(A)), `last_growth`, and with
`condition_ice` `last_ice_kappa_u` / `last_ice_kappa_l` /
`last_kappa_hint`.  The hint sits low (real matrices: median 0.28x of
κ2, 15 % more than 10x low), so a monitor triggers the real estimate
(`condest`, block t = 2, ~8 solves) when 10 × `last_kappa_hint` exceeds
its threshold, and never alarms on the hint alone.

Accuracy and cost are measured by `gtlu_bench --cond T0|T1|T2
[files.mtx]` (`-DGTLU_BUILD_BENCH=ON`): estimate / exact per estimator
and matrix family (median, worst, share off by more than 10x), the exact
references (`kappa1_ref`, `kappa2_ref`, ...) from the inverse formed in
long double, κ2 by Jacobi SVD or in closed form; T0 a small gallery, T1
the real matrices given, T2 the estimator-fooling matrices (a
Hager–Higham counterexample, Kahan, Cline–Rew) and the full gallery
(Hilbert, Pascal, Laplacian, Vandermonde, prescribed spectra U Σ V^T,
random, row-scaled).  The block estimator (t = 2) is exact on the
median and within 2x everywhere there; Hager–Higham is exact on the
median but the counterexample family drives it 100-10^5x low.

References: [Ha84] Hager, SIAM J. Sci. Stat. Comput. 5 (1984);
[Hi88] Higham, ACM TOMS 14 (1988); [HT00] Higham & Tisseur, SIAM J.
Matrix Anal. Appl. 21 (2000); [Bi90] Bischof, SIAM J. Matrix Anal. Appl.
11 (1990); [Sk79] Skeel, J. ACM 26 (1979); [Hi02] Higham, Accuracy and
Stability of Numerical Algorithms, 2nd ed., SIAM 2002; [De06] Demmel,
Hida, Kahan, Li, Mukherjee, Riedy, ACM TOMS 32 (2006); [GK65] Golub &
Kahan, SIAM J. Numer. Anal. 2 (1965).  The code is written from these
papers, not translated from LAPACK, Eigen or SuiteSparse.

## Banded matrices

`<gtlu/band.hpp>` adds dense band kernels, band orderings and a router
that picks the engine from the band of the ordered pattern.  Everything
is written from the literature (cited in the sources): Golub & Van Loan,
*Matrix Computations*, 4th ed., §4.3 (band LU with partial pivoting,
band Cholesky); Cuthill & McKee 1969 and George & Liu, *Computer
Solution of Large Sparse Positive Definite Systems*, 1981 (reverse
Cuthill-McKee, pseudo-peripheral nodes, envelopes); Sloan 1986 in the
form of Kumfert & Pothen 1997 (profile reduction); Hager 1984 / Higham
1988 (condition estimate); Oettli & Prager 1964 (backward error).

- `BandLU<T>` (`T` = `double` or `std::complex<double>`): band LU with
  partial pivoting (the upper bandwidth of U grows to kl + ku) or
  without (`BandPivoting::none`); `solve`, `solve_transpose`,
  `condest`, `backward_error`, a growth check.  `BandCholesky<T>`:
  band Cholesky (Hermitian for complex).  Both allocate once in
  `create` and never again in `factor` / `solve`.
- `band_profile`, `rcm_order`, `sloan_order`, `band_order`,
  `permute_symmetric`: bandwidth and profile before / after an order.
- `analyze_band(pattern, BandOptions)` returns an immutable, shareable
  `BandSymbolic`; each thread factors with its own `BandNumeric`.
  Engines: `band_lu`, `band_cholesky` (`spd`), `sparse_ordered` (gtlu's
  sparse LU in the band order, fill inside the envelope, threshold
  fallback) and `sparse` (gtlu's sparse LU with its own ordering).
  `BandRouting::automatic` takes the dense band engine only for wide,
  nearly full bands (`min_band`, `max_band`, `min_density`): the
  crossover bench shows the sparse LU in the band order is as fast or
  faster elsewhere.  `off` / `always` force the choice.
- Bordered band: up to `max_border` unknowns of very high degree (a
  slack or reference column, a substation) are numbered last; the band
  block B is factored and the border is closed with a dense Schur
  complement S = E − D B⁻¹ C.  On a radial feeder Jacobian with one
  reference column this turns an RCM band of ~n into a narrow one.

```cpp
#include <gtlu/band.hpp>

auto sym = gtlu::analyze_band(pattern, {});   // shared by threads
gtlu::BandNumeric num(*sym);                  // one per thread
if (auto ok = num.factor(values); !ok) { /* ok.error() */ }
num.solve(rhs);
// (*sym)->before(), (*sym)->after(): kl, ku, profile; (*sym)->engine()
```

The router is `double` only; complex band systems use `BandLU<complex>`
/ `BandCholesky<complex>` directly.

Bench (`-DGTLU_BUILD_BENCH=ON`): `gtlu_band_bench --crossover` sweeps
random bands (width x density, dominant and indefinite) over the dense
band LU with and without pivoting, the sparse LU in the RCM order and
the sparse LU with minimum degree; `--mtx FILE` and `--family F --n N`
run one matrix.  `tools/band_bench.py` runs the index
`bench/banded_index.json` (`"structure": "banded"`, tiers T1 / T2; real
matrices relative to `$GTLU_MATRICES_DIR`) and writes JSON + a table.
Results are kept out of the repository.

## Many right-hand sides and low-rank updates

```cpp
#include <gtlu/low_rank.hpp>
#include <gtlu/multi_rhs.hpp>

gtlu::MultiSolver ms(lu);                     // after lu.factor(values)
ms.solve(b, k);                               // b: n x k, column-major
ms.solve_transpose(b, k);
ms.solve_refined(values, b, k, 0, false, berr);
ms.solve_sparse(rhs, x);                      // rhs: SparseColumns
ms.selected_entries(rhs, rows, out);          // (A^-1 rhs)[rows, :]
ms.selected_inverse_entries(cols, rows, out); // (A^-1)[rows, cols]

auto upd = lu.prepare_update(u, v, r);        // A' = A + U V^T, r <= 8
if (upd && upd->status() == gtlu::Status::ok) {
  upd->solve(b, x);                           // x = A'^-1 b
  upd->solve_transpose(b, x);
}
// DC network: B' = B - b_l a_l a_l^T, one LowRankUpdate per thread
gtlu::LowRankUpdate upd1;
gtlu::prepare_branch_outage_into(ms, outaged, upd1, {.values = values});
gtlu::lodf(ms, branches, outaged_ids, monitored_ids, table, islanded);
gtlu::ptdf(ms, branches, monitored_ids, table);
```

A `MultiSolver` reads the factors of one `Numeric` and never writes
them; it notices a refactor (`Numeric::factor_generation`).  After the
first call of each kind nothing is allocated (the
`gtlu_alloc_tests` executable counts `operator new` calls).  Threads:
`MultiSolveOptions::max_threads` (default 1) or a `LaneExecutor` of the
caller's pool; blocks are distributed over lanes, each lane with its
own workspace, so the result does not depend on the thread count.

An update reports `Status::singular` when the Skeel condition estimate
of the capacitance matrix `C = I + V^T A^-1 U` is at or below
`singular_tol` (1e-10): for a DC branch outage that is exactly the
outage of a bridge (an islanding outage).  `capacitance_rcond()`,
`capacitance_cond()` and `condest()` (Hager–Higham estimate of
`κ1(A + U V^T)`) are there for the caller's own judgement.

References: Woodbury (1950) and Hager (1989, "Updating the inverse of a
matrix") for the update; Skeel (1980) for the componentwise
singularity test; Hager (1984), Higham (1988) for the condition
estimates; Gilbert & Peierls (1988) for the sparse reach;
Alsaç, Stott & Tinney (1983) for compensation and the sparse
selected-entries idea; Amestoy et al. (2012, 2015) for blocked
multiple right-hand sides and selected entries of the inverse.

### Multi-RHS speed

Release `-O3 -g -fno-omit-frame-pointer`, g++-15, pinned to one core,
11 interleaved repetitions after 2 warm-ups, medians; the primary
metric is the instruction count (`perf_event_open`), wall time second
(the host was shared, load ~45 on 40 cores).  Speed-up of a block solve
over k single `Numeric::solve` calls (instructions / wall), auto width,
threshold pivoting with the BTF + minimum-degree order:

| matrix | n | width A/Aᵀ | k=1 A | k=16 A | k=1024 A | k=16 Aᵀ | k=1024 Aᵀ |
|---|---:|---|---|---|---|---|---|
| ieee_118b PTDF B | 117 | 16/32 | 0.78 / 0.88 | 2.09 / 2.64 | 2.10 / 2.22 | 1.53 / 1.49 | 2.05 / 1.68 |
| plp_2y B | 230 | 16/32 | 0.77 / 0.90 | 1.97 / 2.23 | 1.98 / 1.79 | 1.50 / 1.42 | 1.94 / 1.45 |
| guatemala B | 473 | 16/32 | 0.76 / 0.87 | 1.90 / 1.99 | 1.90 / 1.62 | 1.47 / 1.34 | 1.86 / 1.68 |
| ACTIVSg2000 B | 1999 | 16/32 | 0.86 / 1.00 | 2.42 / 2.33 | 2.39 / 2.83 | 1.57 / 1.41 | 2.32 / 1.41 |
| ACTIVSg10k B | 9999 | 4/4 | 0.82 / 0.96 | 1.54 / 1.85 | 1.53 / 1.75 | 1.35 / 1.50 | 1.35 / 1.45 |
| ieee_118b AC Jacobian | 235 | 16/32 | 0.86 / 0.93 | 2.48 / 3.29 | 2.49 / 2.60 | 1.59 / 1.57 | 2.40 / 1.69 |
| ieee_300b AC Jacobian | 529 | 16/32 | 0.86 / 0.97 | 2.47 / 3.22 | 2.47 / 2.36 | 1.59 / 1.52 | 2.39 / 1.72 |
| WECC240 AC Jacobian | 430 | 16/32 | 0.87 / 0.94 | 2.51 / 3.47 | 2.51 / 2.56 | 1.59 / 1.57 | 2.42 / 1.82 |
| Aysén mixed AC | 4660 | 8/8 | 0.82 / 0.91 | 1.94 / 2.23 | 1.92 / 2.07 | 1.50 / 1.57 | 1.50 / 1.51 |
| CEN SEN AC Jacobian | 7728 | 8/8 | 0.83 / 0.93 | 1.96 / 2.06 | 1.94 / 1.97 | 1.50 / 1.59 | 1.49 / 1.55 |
| San Joaquín AC | 2529 | 16/8 | 0.82 / 0.89 | 2.20 / 2.22 | 2.17 / 1.97 | 1.49 / 1.52 | 1.49 / 1.49 |
| plp_2y LP basis | 16789 | 4/4 | 0.83 / 0.92 | 1.56 / 1.70 | 1.55 / 1.56 | 1.33 / 1.25 | 1.33 / 1.20 |
| guatemala LP basis | 21690 | 4/4 | 0.79 / 0.88 | 1.47 / 1.37 | 1.46 / 1.32 | 1.29 / 1.08 | 1.29 / 1.09 |

Every block result is bitwise equal to the single solves (max relative
difference 0 on all 13 matrices, k = 1 .. 1024), so the backward error
is exactly that of `Numeric::solve`.  For one right-hand side use
`Numeric::solve` (a width-1 block costs 4–13 % more wall time).  The
auto width keeps the n x width workspace within 512 KiB (L2): wider
blocks lose on the large LP bases (n = 17k–22k: width 32 is 0.82–0.98x
of the single solves, width 4 is 1.3–1.6x).

PTDF entries of monitored branches (all buses as injections), plp_2y
(n = 230, 300 branches) and ACTIVSg2000 (n = 1999, 2667 branches):

| case | monitored | `ptdf` (selected) | n full solves | transpose rows |
|---|---:|---:|---:|---:|
| plp_2y | 300 | 0.41 ms | 0.45 ms | 0.75 ms |
| plp_2y | 15 | 0.086 ms | 0.23 ms | 0.021 ms |
| ACTIVSg2000 | 2667 | 33.0 ms | 51.8 ms | 83.2 ms |
| ACTIVSg2000 | 134 | 10.0 ms | 38.0 ms | 4.4 ms |

With few monitored branches a full PTDF row is cheapest as one sparse
transpose solve per branch (`solve_sparse(rows, y, 0, true)`); for all
branches `ptdf()` (selected entries of `B^-1` columns) is best.

### N-1 validation

Every single-branch outage of the reduced DC B matrices of eight real
and literature networks (bench/dc_outage_cases.py; slack bus removed),
Woodbury (`prepare_branch_outage_into`, one update per thread), the
full LODF table (`lodf()`, 64 outages per call) and a refactor of
`B'` per outage, compared on the screening output (the largest
post-outage |flow| of each outage) and on the angles:

| case | n | branches | islanding | refactor 1T | Woodbury 1T | LODF 1T | instructions refactor / Woodbury, / LODF | refactor 8T | Woodbury 8T | LODF 8T |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| IEEE 118 | 117 | 179 | 9 | 1.04 ms | 0.48 ms (2.2x) | 0.23 ms (4.6x) | 2.3x / 5.0x | 2.98 ms | 2.50 ms | 1.99 ms |
| plp_2y | 230 | 300 | 68 | 5.22 ms | 1.31 ms (4.0x) | 0.61 ms (8.5x) | 3.3x / 7.6x | 3.30 ms | 1.01 ms | 0.81 ms |
| pet27 | 247 | 317 | 51 | 5.52 ms | 1.63 ms (3.4x) | 0.85 ms (6.5x) | 3.2x / 7.5x | 1.75 ms | 0.63 ms | 0.70 ms |
| Perú | 218 | 302 | 35 | 4.38 ms | 1.49 ms (2.9x) | 0.82 ms (5.3x) | 2.8x / 6.2x | 1.50 ms | 0.63 ms | 0.66 ms |
| Guatemala | 473 | 509 | 327 | 16.7 ms | 3.56 ms (4.7x) | 1.73 ms (9.7x) | 4.2x / 13.1x | 4.98 ms | 1.18 ms | 1.23 ms |
| IEEE 300 | 299 | 409 | 90 | 7.92 ms | 2.44 ms (3.2x) | 1.06 ms (7.5x) | 3.0x / 6.8x | 2.51 ms | 0.90 ms | 0.83 ms |
| ACTIVSg2000 | 1999 | 2667 | 457 | 825 ms | 133 ms (6.2x) | 56 ms (14.7x) | 6.3x / 15.5x | 238 ms | 38.5 ms | 23.2 ms |
| ACTIVSg10k | 9999 | 12217 | 3980 | 18.1 s | 2.63 s (6.9x) | 1.45 s (12.5x) | 5.3x / 10.4x | 2.55 s | 0.335 s | 0.236 s |

(Times for the whole screening, all outages; 8 threads on a shared host,
so the small cases do not scale.)  Accuracy, against the refactor:

| case | outages kept | max rel. angle error | Woodbury berr | refined berr | refactor berr | islanding flags wrong | min rcond (kept) | max rcond (islanding) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IEEE 118 | 170 | 3.9e-15 | 4.0e-15 | 4.0e-15 | 2.9e-16 | 0 | 2.7e-2 | 5.6e-17 |
| plp_2y | 232 | 2.9e-15 | 2.8e-15 | 2.8e-15 | 2.7e-16 | 0 | 2.2e-3 | 1.1e-15 |
| pet27 | 266 | 6.1e-14 | 9.6e-15 | 1.2e-14 | 3.0e-16 | 0 | 5.2e-4 | 3.6e-14 |
| Perú | 267 | 8.9e-15 | 3.1e-15 | 5.0e-15 | 3.4e-16 | 0 | 2.4e-3 | 1.7e-16 |
| Guatemala | 182 | 5.6e-15 | 4.0e-15 | 4.0e-15 | 2.8e-16 | 0 | 7.7e-4 | 1.9e-15 |
| IEEE 300 | 319 | 5.2e-14 | 2.0e-15 | 9.5e-16 | 3.2e-16 | 0 | 4.0e-3 | 2.2e-13 |
| ACTIVSg2000 | 2210 | 9.4e-15 | 2.4e-15 | 1.7e-15 | 6.7e-16 | 0 | 7.8e-3 | 5.6e-17 |
| ACTIVSg10k | 8237 | 6.4e-14 | 1.9e-13 | 3.1e-14 | 9.4e-16 | 0 | 1.1e-4 | 1.4e-14 |

(berr: componentwise backward error against `B'`, max over the kept
outages.  Outages kept = the non-islanding ones of the accuracy pass.)
The islanding flags agree with a bridge search (Tarjan) on every case;
the gap between the islanding rcond (<= 2.2e-13) and the others
(>= 1.1e-4) is nine orders of magnitude, so `singular_tol = 1e-10` is
safe.  The Woodbury backward error is 10–200x that of a refactor but
stays below 2e-13; the refinement step brings it down where it can
(ACTIVSg10k: 1.9e-13 -> 3.1e-14).  The LODF entries agree with a
direct refactor `b_m a_m^T B'^-1 a_l` to <= 5e-13 (tests, every branch,
`GTLU_DC_CASES_DIR`).

## Parallel factor

`Options::max_threads` (default 1) lets one `Numeric::factor` /
`refactor` of the builtin backend use up to that many threads.  It
applies to the static-order factor and to the refactor after a
threshold factor (the same row kernel on the stored row order); the
threshold factor itself (Gilbert–Peierls, pivot search) stays serial.

- **Schedule**: the up-looking row kernel makes row `i` depend on the
  rows `k` with `L(i,k) != 0`: the elimination DAG (Liu 1990).  It is
  cut once per structure into independent *subtrees* (connected parts
  of the DAG, each factored by one thread in row order, without
  waiting: the bottom of Basker, Booth et al. 2016) and a *top* (the
  rows joining subtrees), done in DAG-level order, with rows waiting
  only for the rows they read (the pipeline mode of NICSLU, Chen et al.
  2013).  The schedule is built at the first factor and reused by every
  refactor.  Independent BTF blocks are independent subtrees, so the
  block-triangular order of a threshold factor is parallel in its
  refactor without anything special.
- **Determinism**: every row is computed by the serial row code
  (`src/sparse_lu_rows.hpp`), only *when* differs, so L, U, the
  statistics and every solve are bit-identical to `max_threads = 1`
  for any thread count and any executor.  A failure (zero / tiny pivot,
  NaN, perturbation limit) is the one of the smallest failing row, as
  in the serial factor; growth statistics break ties by row index.
- **Threads**: the default executor is `gtlu::shared_thread_pool()`
  (one process-wide pool of hardware-concurrency threads).  A host
  with its own pool passes a `gtlu::Executor` with
  `Numeric::set_executor` (`bulk(count, fn, ctx)`: run `fn(ctx, t)`
  for `t < count`, the caller may run them all itself).  The factor
  uses `min(max_threads, executor.concurrency())` tasks and never
  waits for a task that has not started, so it cannot deadlock on a
  busy or one-thread executor.
- **Cutoff**: a factor stays serial below `parallel_min_work`
  multiply-adds (default 2e5), or when the DAG's work is below 4x its
  pipelined critical path.  `NumericStats::last_threads` tells how
  many tasks ran.
- **Hosts with their own worker pools** (gtopt's WorkPool, gtopt-dynamics):
  when every worker already factors its own matrix, keep
  `max_threads = 1` (the threads are busy; nested parallelism only adds
  hand-offs).  Raise it only for the few large factors on an otherwise
  idle pool (a single big Jacobian, an LP basis refactored in series),
  and pass the host pool as the executor so the process does not run
  two pools of hardware-concurrency threads.
- **Solves** stay serial: a single-RHS triangular solve does about two
  flops per stored entry, so the per-row hand-off costs as much as the
  row (measured: one solve costs 3–25 % of a factor and is memory
  bound, so even a perfect split would save little).

`gtlu_par_bench` (`-DGTLU_BUILD_BENCH=ON`) times factor and refactor
for a list of thread counts on Matrix Market files or `grid:K` model
problems (`-DGTLU_BENCH_KLU=ON` adds KLU as a reference).

## Singular values and condition numbers

```cpp
#include <gtlu/dense_svd.hpp>
#include <gtlu/partial_svd.hpp>

// dense m x n, column-major: σ (non-increasing), optionally U and V
auto svd = gtlu::dense_svd(m, n, a, {.compute_u = true, .compute_v = true});
svd->kappa2();                 // σ_max / σ_min
svd->rank();                   // σ > max(m, n) eps σ_max
auto x = svd->solve(b);        // minimum-norm least squares V Σ⁺ U^T b

// large square sparse: σ_max by Lanczos on A, σ_min on A^-1 (builtin LU)
auto k = gtlu::kappa2_estimate(pattern, values);
k->kappa2;                     // a lower bound, converging from below
```

- `dense_svd`: one-sided Jacobi (Hestenes 1958) with the relative
  stopping test of Demmel and Veselić (1992), de Rijk's column sorting
  and, by default, the QR-with-column-pivoting preconditioning of Drmač
  and Veselić (2008): every singular value of a badly column-scaled
  matrix to full relative accuracy.  A pivoted QR, then about 3 n³
  flops per sweep, 5-10 sweeps: a reference, not a production SVD
  (n = 2000 in minutes).
- `largest_singular_value` / `smallest_singular_value`: Golub–Kahan–
  Lanczos bidiagonalisation with full reorthogonalisation, stopped on
  the Ritz residual (Larsen 1998).  σ_min goes through any `LinearMap`
  that applies an inverse: `LuInverseMap` (A^-1 by a `Numeric`), and
  later R^-1 of a QR, L^-T of a Cholesky of A^T A, or the Gram inverse
  (A^T A)^-1 (`InverseKind::gram`).  Valid while κ2 · eps < 1.
  `kappa2_estimate` reports `singular` (κ2 = +Inf) only on an exactly
  zero LU pivot; a pivot under the relative tolerance τ
  (`pivot_tolerance`, default `k_kappa2_pivot_tolerance` = 1e-13) or
  under the LU's roundoff floor 1e3 eps gives `ill_conditioned` with
  `kappa2_lower_bound` ≈ 1/max(τ, 1e3 eps).  Measured: the estimate is
  exact up to κ2 ≈ 1e13; past that the LU (rightly) rejects the
  pivots, so κ2 ~ 1e15 needs another inverse (QR, a dense SVD).
- Tools (`bench/`): `gtlu_svd_ref ref --index FILE` adds `kappa2_ref`
  and `rank_ref` to a suite index (dense Jacobi up to `--dense-max`,
  Lanczos above), cached per matrix in the results dir
  (`$GTLU_BENCH_RESULTS`, default `~/tmp/gtlu-bench-results/svd_ref/`),
  never in the repository; `gtlu_svd_ref study` prints the condest,
  accuracy-against-κ, rank, pseudo-inverse and perturbation-bound
  tables.  `bench/suites/svd.json` is the prescribed-spectrum family
  (kind `svd`: A = G Σ H, G and H a few levels of random rotations,
  at most 4^levels entries per row, κ 1e2..1e16, exact
  ranks).

Everything is written from the papers cited in the headers; no code of
LAPACK, Eigen, PROPACK or ARPACK was used.

## Complex systems

```cpp
#include <gtlu/sparse_lu_complex.hpp>

auto sym = gtlu::analyze(gtlu::Backend::builtin, pattern, opts);
gtlu::ComplexNumeric lu(*sym);           // shares the analysis with Numeric
std::vector<gtlu::Complex> values(pattern.nnz());
if (auto ok = lu.factor(values); !ok) { /* ok.error() */ }
lu.solve(x);                             // A x = b
lu.solve_transpose(x);                   // A^T x = b (Ybus: A^T = A)
lu.solve_conjugate_transpose(x);         // A^H x = b (adjoints, left vectors)
lu.solve(values, x);                     // + refinement (Options::refine_*)
auto kappa = lu.condest(values);         // complex Hager–Higham estimate
```

- Every `Options` field means what it means for `Numeric`: static order
  (the modulus |a_kk| in the pivot test), threshold partial pivoting
  with the BTF / minimum-degree orders, the threshold fallback, 2x2
  block pivots, static-pivot perturbation (the perturbed pivot keeps its
  phase), equilibration, growth and pivot-ratio statistics
  (`NumericStats`), refinement judged by the componentwise backward
  error, the roundoff pivot floor and the u = 1 retry
  (`threshold_retry_partial`).  Not applied to complex values (real
  kernels only): `threshold_row_test` (the column test is used),
  `condition_ice`, `max_threads` (serial factor), and the block path
  (`block_size` / `block_partition`: `factor` returns
  `Status::unavailable`).  `gtlu::multiply` / `gtlu::backward_error` have complex
  overloads taking a `SolveOp` (none, transpose, conjugate_transpose).
- `gtlu::NumericFor<T>` is `Numeric` for `double`, `ComplexNumeric` for
  `std::complex<double>`, for code templated on the scalar.
- **Builtin backend only.**  The backend tables (KLU, SuperLU, Eigen,
  host plugins) are real-only: `ComplexNumeric::factor` on a `Symbolic`
  of another backend returns `Status::unavailable`;
  `gtlu::supports_complex(backend)` says it up front.
- Native complex or the real 2n form?  On power-network admittance
  matrices (MATPOWER cases, Y(h) sweeps, shifted pencils J − σE, grid
  networks) the native complex LU factors 2.4–3.9x faster and solves
  1.3–2.8x faster than the interleaved real 2n x 2n form of the same
  matrix on the same order, in 2.2–2.5x less memory, with a smaller
  backward error before refinement.  A lossless network (R/X = 0, a
  purely imaginary Y) has a zero diagonal in its real 2n form, where the
  plain static order fails; its complex pivots j b_kk are fine.
  Measure with `gtlu_bench_complex` / `gtlu_grid_complex`.

### Complex benchmark cases

`tools/make_complex_cases.py OUT case14.m case118.m ... --grid 30 --grid
100` writes complex Matrix Market files (`complex symmetric` / `complex
general`) from MATPOWER cases (Ybus, Ybus with phase shifters, Y(h)
harmonic sweeps, shifted descriptor pencils) and grid networks (lossless
and lossy), and an `index.json` in the gtlu_bench index format with
`"scalar": "complex"` (`"real"`, the default, for the real suites).
`gtlu_bench_complex --index OUT/index.json --tier T1` runs real entries
through `Numeric` and complex ones through `ComplexNumeric` and through
the real 2n form (same metrics and tiers as the real bench: medians,
instruction counts, fill, memory, backward / forward errors, condest,
growth, sequences of refactors).  Built standalone
(`cmake -S bench/complex -DGTLU_SOURCE_DIR=<tree>`) it benchmarks any
gtopt-lu tree, which is how the real path is A/B-compared between two
revisions.

## Rectangular systems

`<gtlu/rect_pattern.hpp>`: `RectPattern` (m x n CSC, the rules of
`Pattern`), `RectPatternBuilder`, `transpose`, and the column tools
shared by both factorisations: `colamd_order` (column approximate minimum
degree of A^T A from the row cliques of A, written from Davis, Gilbert,
Larimore & Ng, ACM TOMS 2004), `column_etree` and `tree_postorder`.

### Sparse QR (`<gtlu/sparse_qr.hpp>`)

```cpp
auto sym = gtlu::analyze_qr(pattern, {});   // QrSymbolicPtr, shareable
gtlu::QrNumeric qr(*sym);                   // one per thread
if (auto ok = qr.factor(values); !ok) { /* ok.error() */ }
auto rep = qr.solve(b, x);                  // LsqReport or Error
// m >= n: x = argmin ||A x - b||;  m < n: minimum-norm solution
```

- `analyze_qr`: colamd (or natural) column order, the column
  elimination tree, the row counts of R by Gilbert–Ng–Peyton (A^T A
  variant, no A^T A formed), the structure of R and, for Householder,
  the row order and the structure of the Householder vectors.  A wide A
  is factored as A^T.
- kernels (`QrOptions::kernel`): `householder` (left-looking, Q kept as
  Householder vectors; `solve` applies Q^T) and `givens` (row-wise
  Givens, George–Heath, Q-less).
- `solve_csne`: the corrected seminormal equations (Björck) on R alone:
  R^T R x = A^T b plus `csne_steps` corrections; `LsqReport::accurate`
  turns false when u κ(R)^2 exceeds `csne_limit`.
- rank: a column with |r_kk| <= `rank_tolerance` (default 20 (m + n) eps
  max ||a_j||) is dead.  Without column pivoting this is a heuristic
  rank estimate (a dead column is near-dependent, but a nearly singular
  A may have no small r_kk; check `condest`).  A rank-deficient A is
  never solved silently: `QrRankPolicy::report` (default) returns
  `Status::singular` with the estimated rank, `basic` returns the basic
  solution (dead columns at zero; wide: the minimum-norm solution of the
  independent rows) after merging the dead rows of R by Givens.
- the rank is an estimate: dead columns get no reflection and dead rows
  are merged before it is read, so it does not depend on the column order
  in exact arithmetic, but without column pivoting roundoff can leave a
  dependent column just above the tolerance.  For rank decisions use
  `RectLuNumeric::rank()`.
- `condest`: Hager–Higham estimate of κ1(R), an estimate of κ(A).
- `QrStats`: nnz of A, R and V, Householder vectors, rotations,
  fictitious rows, rank, dead columns, the tolerance used, the extreme
  |r_kk|.  `factor` and the full-rank solves allocate nothing.

### Rectangular LU (`<gtlu/rect_lu.hpp>`)

P_r A P_c = L [U1 U2] with column rejection (left-looking
Gilbert–Peierls, threshold row pivoting with a sparsity tie-break):

- `rank()`, `basis_columns()` (r independent columns; with a priority
  order, e.g. structural columns before slacks, an LP crash / basis
  repair), `nonbasic_columns()`, `pivot_rows()`;
- `null_space()`: N = P_c [-U1^-1 U2; I] (A N = 0 up to the rejection
  tolerance);
- `least_squares()`: Peters–Wilkinson (normal equations of L, then U1).

### Least-squares routes and the benchmark

`bench/lsq/lsq_cases.hpp` (shared by the tests and `gtlu_bench_lsq`)
builds the rectangular cases (network incidence, B_f = diag(b) C, DC
state-estimation Jacobians, stacked rows, Läuchli, rank-deficient
variants, LP constraint matrices from MPS) and solves least squares by
five routes, named after their backend: `qr`, `csne` (Q-less QR +
corrected seminormal equations), `normal_lu` (A^T A by LU),
`augmented_lu` ([αI A; A^T 0] by LU with Björck's α ≈ σ_min / √2,
estimated from a first factorization) and `peters_wilkinson`.  `gtlu_bench_lsq --suite T0|T1|T2 --json OUT` reads
`bench/suites/lsq_index.json` (`"kind": "lsq"`, `"shape"`, `"task"`:
lsq / min_norm / rank / basis_select / null_space, `"factor"`); real
cases need `GTLU_REAL_MATRICES_DIR` and are skipped without it.

## Singular input

gtlu never answers a singular system silently:

- `analyze` refuses a structurally singular pattern (`Status::singular`),
  giving the structural rank and the unmatched rows and columns;
- `factor` and `refactor` report a pivot below `pivot_tolerance`, with
  its column; after a failed refactor a new `factor` works;
- with `pivot_perturbation`, the perturbed pivots are counted and the
  refined solve refuses a right-hand side outside the range of A;
- `solve` refuses a NaN or Inf in b (`Status::invalid_value`, b
  unchanged) and never returns ok with a non-finite x.

The table per stage is in [docs/benchmarks.md](docs/benchmarks.md#singular-inputs-the-contract).

## Development

| Option / tool | What |
|---|---|
| `-DGTLU_SANITIZER=address,undefined` / `thread` | sanitizer build; the concurrency tests (shared `Symbolic`, `SymbolicCache`, backend registry) are the TSan targets |
| `tools/coverage.sh` | clang source-based coverage of `src/` + `include/gtlu`, HTML report, gate: lines >= 90 %, branches >= 80 % |
| `-DGTLU_PROFILE=ON`, `tools/profile.sh` | Release `-O3 -g`, frame pointers, asserts off; perf profile, flame graph and top symbols of factor / refactor / solve |
| `tools/run_tidy.sh`, `tools/run_cppcheck.sh`, `tools/lint_strong_types.py` | static checks: clang-tidy 23 (`--base`, `--all`), cppcheck, strict-index and cast hygiene |
| `gtlu_bench --suite T0\|T1\|T2 --json OUT` | speed and stability on the matrix suite ([docs/benchmarks.md](docs/benchmarks.md)) |
| `tools/bench_run.sh`, `tools/bench_compare.py` | A/B of two revisions: one harness, interleaved runs, `perf stat`; bootstrap CI and the acceptance rule; results stay outside the tree |

Tests: `ctest --test-dir build`.  The randomized property test runs 3
seeds; `GTLU_RANDOM_SEEDS=1000` runs more.  The literature corpus
(`test/data/literature`: SuiteSparse Matrix Collection matrices and
HiGHS workloads on its LPnetlib LPs, CC BY 4.0, see its `NOTICE`) is
bundled.  The real-case matrices (`test/data/real`, from gtopt and
gtopt-dynamics cases) are not distributed: the tests that read them
report the missing bundle and pass.  The development CI
builds with g++-15 and clang-22 (with and without Eigen), runs the tests,
the T0 benchmark as a correctness gate (`--require-pass`), ASan + UBSan,
TSan, the coverage gate, and the tooling lints.

## Licence

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.  SPDX: `MIT OR Apache-2.0`.

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in gtopt-lu by you, as defined in the
Apache-2.0 license, shall be dual licensed as above, without any
additional terms or conditions.
