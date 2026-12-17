# gtlu as the basis factorisation of a simplex method

Status: implemented in HiGHS-dse (`gtopt-community/HiGHS-dse`, branch
`feat/pluggable-lu-backend`): `highs/simplex/HighsGtluBasisBackend.h` /
`.cpp` selects `gtlu::BasisLu` with `simplex_lu_backend = gtlu_basis`
(and `crossover_lu_backend = gtlu_basis`), alongside `HighsGtluBackend`
(`gtlu::Numeric`, which also uses `Numeric::solve_sparse` when built
against this branch).  cuOpt remains an integration target.

`gtlu::BasisLu` (`<gtlu/basis_lu.hpp>`) has the operations a revised
simplex method needs from its basis factorisation:

- INVERT: a triangular phase, then a Markowitz kernel
  (Suhl and Suhl 1990);
- hypersparse FTRAN and BTRAN (Gilbert and Peierls 1988; Hall and
  McKinnon 2005);
- the Forrest–Tomlin update (1972), and the product-form update as a
  baseline;
- a refactor that reuses the current pivot order.

This page covers two targets:

- **HiGHS-dse** (gtopt-community/HiGHS-dse, MIT), a fork of HiGHS;
- **the planned cuOpt fork** (Apache-2.0).

Both licences are compatible with gtlu's `MIT OR Apache-2.0`.  The page
lists what each target calls and the shape of the adapter between it and
gtlu.

## The gtlu interface

| simplex step | gtlu call | cost |
|---|---|---|
| INVERT of the basis `basic` (columns of [A \| I]) | `factor(CscView a, span basic)` | triangular phase O(nnz), plus the Markowitz kernel |
| reinversion that keeps the current order | `refactor(a, basic)` | one elimination with no search; falls back to `factor` |
| column `B^-1 a_q`, kept for the update | `ftran(SparseVec&, true)` | O(flops) when hypersparse |
| row `e_p^T B^-1` | `btran(SparseVec&)` | O(flops) when hypersparse |
| other solves (DSE weights, pricing, bound flips) | `ftran` / `btran` | as above |
| basis change: slot p takes a_q | `update(const SparseVec& x, p)` | O(nnz of spike + row eta) |
| the same, from the pivot alone (entering column = scale · last saved FTRAN column) | `update(p, alpha, scale)` | the same, no second FTRAN |
| singular basis | `Status::singular` + `deficient_slots/rows`, or `replace_singular` | |

`SparseVec` is the work vector of a simplex code: a dense value array,
an index list of the nonzeros, and `count`.  A negative `count` means
the index list is unknown.  The solves work in place.  They allocate
nothing after the first factor, and they keep the vector consistent:
every listed position is nonzero, no position is listed twice, and
entries below `drop_tolerance` are dropped.

`update` returns one of:

- `ok`;
- `refactor_needed`: the update was applied, and `update_limit` (default
  100) or the fill limit of the update file was reached;
- `unstable`: the update was not applied, because the new pivot is tiny
  or does not match the FTRAN pivot alpha_p;
- `invalid`.

On `unstable` the factors still describe the old basis.  The caller
reinverts the new basis.  This is the reinversion trigger a dual simplex
needs (Koberstein 2005).

### `factor` or `refactor` at the update limit

Use `factor()` when `update` answers `refactor_needed`.  `refactor()`
(the current order, no Markowitz search) needed more instructions than a
fresh `factor()` on every replayed path: 1.18 to 1.29 times the total
per step on the four stored paths below, because the order after a
hundred Forrest–Tomlin moves no longer suits the new basis.  `refactor`
stays for small changes to a just-factored basis (a crossover clean-up
that swaps a few columns).

### Storage and solve kernels

U is held twice, by columns (`m_uc_*`, FTRAN) and by rows (`m_ur_*`,
BTRAN); `update` changes both copies in place (Suhl and Suhl 1990;
Koberstein 2005, ch. 6).  The Forrest–Tomlin row etas are applied
row-wise: a dot product in FTRAN, a scatter in BTRAN.  L is held by
columns (FTRAN) and by rows (BTRAN), so every triangular stage runs in
the orientation that touches only the nonzeros it needs.

Each stage chooses between a Gilbert–Peierls depth-first reach and a
dense sweep, by the input density and a running prediction of the
output density (Hall and McKinnon 2005).  The reach stops once its work
passes `hyper_budget` times the length of the stage's dense sweep (0.5
by default; 1 and 2 gave 6 and 18 % more on the 99k-row path).  The
dense sweeps skip the trivial pivots: they go over work lists of the
pivots that have a U column, a U row or an L row, and finish the rest
from the index list in one pass.  The visit marks are stamps, so no
stage clears them.

Values at `drop_tolerance` are dropped inside the stages
(`drop_in_solves`), not only at the end.  Without that, entries that
cancel to about 1e-17 keep spreading through the later stages; on the
99k-row path the solves then cost twice the instructions.  The answers
of the replayed paths have the same backward error with and without it.

## HiGHS-dse: what HFactor provides today

The simplex engine (HEkk) calls the following members of `HFactor`
(`highs/util/HFactor.h`):

| HFactor | role | gtlu equivalent |
|---|---|---|
| `setup(num_col, num_row, a_start, a_index, a_value, basic_index, ...)` | binds A and the basic index array (logicals are `j >= num_col`) | the adapter keeps a `CscView` of A and the `basic_index` pointer |
| `build()` | INVERT; returns the rank deficiency; **permutes `basic_index`** so that entry i is the variable pivoted on row i | `factor(a, basic)`, then the adapter permutes `basic_index` itself (see below) |
| `ftranCall(HVector&, expected_density)` | FTRAN; with `packFlag` set it keeps the partial result for the update | `ftran(v, save_spike = packFlag)`; `expected_density` is not needed, because gtlu predicts the density per stage |
| `btranCall(HVector&, expected_density)` | BTRAN | `btran(v)` |
| `ftranCall(std::vector<double>&)` / `btranCall(...)` | dense solves | `ftran(std::span)` / `btran(std::span)` |
| `update(aq, ep, iRow, hint)` | basis change at row iRow; `hint` asks for a reinversion | `update(*aq, iRow)`: `refactor_needed` sets `hint`; `unstable` sets a "numerical trouble" rebuild reason |
| `rank_deficiency`, `row_with_no_pivot`, `var_with_no_pivot` | singular basis | `deficient_rows()` / `deficient_slots()`; `replace_singular` makes those slots logicals, as HiGHS does |
| `kernel_dim`, `build_synthetic_tick`, invert statistics | analysis only | `BasisLuStats` |

### Index convention

HiGHS indexes a basis position by its pivot row.  After `build`,
`basic_index[i]` is the variable pivoted on row i, and FTRAN returns
values by row.  gtlu keeps the caller's slot order and reports
`pivot_row(slot)`.  The adapter can do either of two things:

- **(a) permute after `factor`:** set `basic_index'[pivot_row(s)] =
  basic_index[s]`, which reproduces HiGHS's convention.  FTRAN then needs
  a slot-to-row map on the output.  That costs one O(nnz) pass, unless
  the adapter keeps its own `SparseVec` and remaps through the index list.
- **(b) keep slots:** call `factor` on the permuted `basic_index`, so
  that slot = row.  Before `factor`, the adapter reorders `basic` so that
  every slot is pivoted on its own row.  That needs a second factor, or
  a `factor` option that pivots slot j on row j where it can.

Option (a) is the cheap one.  The remap costs O(count) per solve, and
the update maps iRow to its slot once.  An open item is an option
`BasisLuOptions::row_indexed` that returns FTRAN by pivot row, which
would remove the remap.

### HVector

The HiGHS `HVector` layout is the same as `SparseVec` (count, index,
array).  The adapter hands the three fields in and out by move, O(1):

```cpp
gtlu::SparseVec v;  // kept by the adapter, empty between solves
v.adopt({.index = std::move(hv.index), .array = std::move(hv.array),
         .count = hv.count});
lu.btran(v);
auto s = v.release();
hv.index = std::move(s.index);
hv.array = std::move(s.array);
hv.count = s.count;
```

The buffers that come back may be the factor's former workspace (the
solves exchange buffers instead of copying): same sizes, same content
as the solved vector.
HiGHS also has pack fields (`packFlag`, `packCount`, `packIndex`,
`packValue`) for the partial FTRAN and BTRAN of the update.  gtlu keeps
its own spike, so the adapter ignores the pack fields.  `update` reads
only `x[slot]` and, for the product form, x itself.

### Where it plugs in

The adapter is a class `HFactorGtlu` with the HFactor member set above.
HEkk reaches the factor through a member of type `HFactor`; it is
selected by a HiGHS option (`factor_backend = gtlu`), which follows the
rule that implementations sit behind options.  Two ways to swap it in:

- **minimal:** an `HFactor` subclass whose virtual `build`, `ftranCall`,
  `btranCall` and `update` call gtlu.  This needs `virtual` on those four
  members in the fork, a one-line change each;
- **cleaner:** a small `FactorInterface` that both implementations
  satisfy, with HEkk holding a pointer to it.

`CscView` borrows HiGHS's column-wise `a_matrix` with no copy.

## cuOpt: what its simplex and crossover need

cuOpt's dual simplex, the crossover after its barrier / PDLP, and the
phase-1 repair use a basis factorisation with the same contract: factor
a basis given as a list of columns of [A | I], solve with sparse vectors,
and apply rank-one updates with a reinversion threshold.  The adapter
needs to cover the following:

- **factor and refactor** from a `basic_list` (std::vector<int>):
  `factor(a, basic)`.  The crossover reinverts often on bases that
  differ in a few columns.  `refactor(a, basic)` reuses the current order
  for those; it skips the Markowitz search and the triangular phase, and
  it falls back to a fresh factor when a pivot fails the threshold test.
- **sparse solves**: cuOpt has its own sparse-vector type (index and
  value arrays).  Converting it to `SparseVec` costs O(nnz); with
  `std::vector` storage `SparseVec::adopt` / `release` move it in and out
  instead (the dense array must be m long, as in `SparseVec`).
- **the update**: `update(x, p)` after `ftran(x, true)`.  cuOpt's own
  update is product form or Forrest–Tomlin depending on the version;
  `BasisLuOptions::update` selects either, so the comparison runs inside
  one adapter.
- **singular bases in the crossover**: `replace_singular = true` swaps
  each unpivoted slot for the logical of an unpivoted row and reports
  them.  This is the repair the crossover needs after the primal push.
- **GPU**: gtlu runs on the CPU.  cuOpt's simplex and crossover factor
  on the host, so a CPU factor fits.  A GPU triangular solve is out of
  scope.

### Crash and basis repair: reuse the rectangular LU

gtopt-lu has a rectangular LU:
`analyze_rect_lu` + `RectLuNumeric` (`<gtlu/rect_lu.hpp>`).  It has a
priority column order, `basis_columns()` (r independent columns),
`null_space()` and threshold row pivoting.  On [A | I] from real gtopt
LPs it chose much better-conditioned starting bases than the optimal
basis:

| case | its basis | the optimal basis |
|---|---|---|
| uc_small | condition 624 | 13224 |
| ieee_24b_tep | 8.2e4 | 1.9e7 |

The integration uses it in three places:

- **crash**: `basis_columns()` on [A | I], with the logicals and the
  preferred structurals first in the priority order.  The chosen columns
  become `basic`, and `BasisLu::factor` takes it from there;
- **basis repair** when `factor` reports `Status::singular`: the
  rectangular LU on the deficient block chooses replacements better
  conditioned than the plain logicals of `replace_singular`;
- **crossover start**: the same routine selects the basis from the
  barrier / PDLP support.

`BasisLu` does not duplicate any of this.  It factors and updates square
bases only.

## Adapter shape (both forks)

```cpp
// in the fork, behind its option; links gtopt-lu::gtlu
class GtluFactor {
 public:
  void setup(const CscView& a, int* basic_index);   // borrow A, basics
  int  build();                                     // factor(a, basic); rank deficiency
  void ftran(Vec& v, bool for_update);              // ftran(sv, for_update)
  void btran(Vec& v);                               // btran(sv)
  int  update(Vec& aq, int row_out);                // update(sv_aq, slot_of(row_out))
 private:
  gtlu::CscView a_;
  int* basic_ = nullptr;
  gtlu::BasisLu lu_;                                // options from the fork's settings
  std::vector<int> slot_of_row_, row_of_slot_;      // option (a) above
};
```

Each fork maps its option strings to `BasisLuOptions`:

| fork option | `BasisLuOptions` field |
|---|---|
| pivot threshold | `pivot_threshold` |
| pivot tolerance | `pivot_tolerance` |
| update limit | `update_limit` |
| update method | `update` |
| hypersparse switch | `hyper_density`, `hyper_budget` |
| zero tolerance inside the solves | `drop_in_solves` |
| Markowitz search keeps rejected rows out | `park_rejected_rows` |
| room kept in the factor storage | `storage_headroom` |
| relative zero tolerance of cancellation (c of c · eps · \|x_i before\|) | `roundoff_drop` |

The refactor clock: HiGHS reinverts when the synthetic ticks of the
solves since the last INVERT pass those of the INVERT.  `BasisLuStats`
gives both in one unit, about 7 instructions: `factor_work` and
`solve_work_since_factor` (the solves and updates since the factor;
`last_solve_work` per solve).  The weights are fitted to instruction
counts of replayed simplex paths; per unit a factor takes 6.0 to 7.7
instructions and a solve or update 4.8 to 11, so one clock weight fits
all LPs to within about 1.4x either way.  `gtlu_simplex_bench --instr`
prints the per-unit instructions of a path (`calib:`) to check it.

## Performance against HFactor

Instructions per simplex step (BTRAN e_p, FTRAN a_q, one extra
FTRAN / BTRAN pair, the update, and the reinversions every 100 updates),
counted with `perf_event_open` on the same stored path; HFactor is HiGHS
1.16 built separately and fed the dumped path (never linked into gtlu).

| path | m | BasisLu | HFactor | ratio |
|---|---:|---:|---:|---:|
| PLP 2y basis path | 32183 | 547k | 535k | 1.02 |
| CEN phase 14 | 22452 | 255k | 213k | 1.19 |
| RTS-GMLC UC | 17950 | 160k | 138k | 1.16 |
| LP 99k rows | 99033 | 1.49M | 1.57M | 0.95 |

In cycles (`perf stat`, the replay alone: a full run minus a one-step
run, one pinned core) the small paths are further off: CEN 1.4, RTS
1.3, PLP 2y 1.06 to 1.11, LP 99k 0.9 to 1.05 times HFactor.  BasisLu
retires about one instruction per cycle on CEN, HFactor about 1.2; the
FTRAN U search (0.8 per cycle), the kernel elimination and the pivot
recording have the lowest rates.

In wall time (an idle-ish 20-core host, best of 5 replays, 10 to 20
interleaved runs, geometric means; HFactor of upstream HiGHS 1.16.1,
the same HFactor code as the dse fork) BasisLu was 1.5 to 1.6 times
HFactor on CEN and RTS until the refactors stopped faulting in fresh
pages: the first refactor of a run reallocated the factor storage
(1.1k to 7k page faults per 300-step replay, against 5 for HFactor).
With `storage_headroom` and the narrower per-factor resets the replay
takes no page faults after the first factor, and the ratios are about
1.2 (CEN), 1.15 (RTS), 1.0 to 1.08 (PLP 2y) and 0.88 (LP 99k).  A
factor alone (a refactor at every step) is within 0.86 to 1.13 times
HFactor's; the rest of the CEN / RTS gap is in the solves.

The remaining gap on the small paths is the factor (CEN 173k against
152k per step) and the solves (CEN FTRAN + BTRAN + extra pair 88k
against 61k).  The Forrest–Tomlin update itself is about 1 % of a step
(2.9k against 1.0k); `update_ft` stays under 0.3 % of the profile.  The
factor's cost is spread: the triangular phase, the kernel elimination,
the two transpositions (B by rows, U by columns) and the Markowitz
search each take 7 to 12 %.

On the 99k-row LP the gap was 3.4x before this round.  Its causes, in
order of size:

1. the Markowitz search scanned again, at every pivot, the row
   singletons whose only entry failed the threshold test.  Parking them
   cut the factor to a third.
2. roundoff that cancels to about 1e-17 spread fill through the
   triangular stages.  Dropping at `drop_tolerance` inside the stages
   halved the solves.

Parking changes the pivot order, so the factors differ.  On the four
paths the worst of the four error measures (componentwise backward and
forward error of FTRAN and BTRAN) is lower with parking on three and
equal on CEN; single measures move both ways by up to 4x (all between
1e-15 and 7e-10).

Interleaved A/B against the previous commit (N = 10 per path, stored
paths, one pinned core), new / old: PLP 2y 0.68 (time 0.68, 95 % CI
0.64 to 0.72), CEN 1.008 (time 1.01, 0.92 to 1.15), RTS 0.93 (time
0.91, 0.83 to 0.98), LP 99k 0.29 (time 0.40, 0.39 to 0.41).

The kernel is larger than HFactor's (8028 against 6847 rows), but
nnz(L) and nnz(U) are close (23382 / 92158 against 23591 / 86674), the
eta file grows little, and the result vectors have the same number of
nonzeros as HFactor's (FTRAN 1689, BTRAN 906 per step).

Against the gtlu general LU (threshold pivoting, a static order) on the
same start bases, BasisLu factors in 0.3 to 0.4 of the time with 0.5 to
0.9 of the fill; `btf_amd` (feat/recovered-lu-work) does not change
that: 92k / 53k / 36k / 405k L+U+diag against BasisLu's 63k / 42k / 32k
/ 215k.

Recorded HiGHS sequences (the literature corpus: an INVERT basis and
the entering / leaving pairs HiGHS took after it; `--replay`,
`--index`), on 29 Netlib, MIPLIB and Mittelmann problems (m = 24 to
65147), the 74 sequences with at least 50 exchanges: geometric mean
1.07 of HFactor's instructions per step; per problem from 0.74 (osa_30)
to 1.45 (ken_13); 0.93 / 0.94 on the two largest (irish-electricity,
ex10).  Most recorded sequences (219 of 273) reach an exchange whose
pivot is zero in exact arithmetic, after which the recorded basis is
singular; the replay stops before it.  Until the recorder is checked,
only the long sequences count.

## Validation plan before switching a default

1. **Replay.**  `gtlu_simplex_bench` builds the path, and the private
   HFactor replay runs it (see the CHANGELOG).  The criteria are:
   - gtlu at least as accurate (componentwise backward error) as HFactor
     on every extracted basis path;
   - instructions per iteration within the bench rule.
2. **In the fork**, with the option set to gtlu, run the HiGHS LP
   regression set and the gtopt LPs: PLP 2y/5y bases, PET27, Guatemala,
   PCP week, and the failure-tagged cases in `~/tmp/gtlu-matrices`.
   Compare iteration counts, the objective, and the number of
   reinversions per reason.
3. Make gtlu the default only when step 2 is no worse on every case, and
   faster in geometric mean.

## References

- J. J. H. Forrest, J. A. Tomlin, Math. Programming 2 (1972) 263–278.
- J. R. Gilbert, T. Peierls, SIAM J. Sci. Stat. Comput. 9 (1988) 862–874.
- U. H. Suhl, L. M. Suhl, ORSA J. Comput. 2 (1990) 325–335.
- J. A. J. Hall, K. I. M. McKinnon, Comput. Optim. Appl. 32 (2005)
  259–283.
- H. M. Markowitz, Management Sci. 3 (1957) 255–269.
- A. Koberstein, The dual simplex method, techniques for a fast and
  stable implementation, PhD thesis, Universität Paderborn (2005).
