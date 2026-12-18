// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      basis_lu.hpp
 * @brief     Simplex basis factorisation: Markowitz LU, hypersparse
 *            FTRAN / BTRAN and the Forrest–Tomlin update
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * `BasisLu` is the basis factorisation of a simplex method: the m x m
 * basis B (m columns of [A | I], "slots"), factored once (INVERT), then
 * kept current across basis changes by updates instead of refactors,
 * and solved with sparse right-hand sides:
 *
 * - `factor`: singleton (triangular) phase, then a Markowitz [1] search
 *   with threshold partial pivoting on the remaining kernel ("bump"), as
 *   described by Suhl and Suhl [2]: an LP basis is mostly triangular, so
 *   only the kernel needs a numerical pivot search.
 * - `ftran` (B x = a, a column, result by slot) and `btran` (B^T y = c,
 *   c by slot, result by row) on a `SparseVec`: Gilbert–Peierls [3]
 *   depth-first reach on the graph of each triangular factor, so a
 *   sparse right-hand side costs time proportional to the flops, not to
 *   m; switched to the dense sweep per stage by the predicted density of
 *   the result, as in Hall and McKinnon [4].
 * - `update`: replaces the column of one slot by the entering column
 *   whose FTRAN the caller just made (`ftran(v, true)`).  Forrest–Tomlin
 *   [5]: the spike L^-1 a_q replaces the column of U, the row of the
 *   leaving pivot is eliminated by one row eta (the "R file") and the
 *   pivot moves to the end of the order.  The update checks its new
 *   pivot against the FTRAN pivot alpha_p (det B_new = alpha_p det B,
 *   the check of Koberstein's dual simplex [6]) and refuses an unstable
 *   one (`UpdateStatus::unstable`, factors left unchanged); after
 *   `update_limit` updates it asks for a refactor.  The product form
 *   (PFI, eta columns of B^-1 a_q; Dantzig and Orchard-Hays) is kept as
 *   the simpler baseline (`UpdateMethod::product_form`).
 * - `refactor`: a new factor that reuses the current pivot sequence
 *   (rows and slots, the update moves included) instead of searching.
 *   By default (`refactor_triangular`) the singleton phase runs as in
 *   `factor` and only the kernel follows the old order (its slots in the
 *   old order, each with its old row when that one passes the threshold
 *   test, else the active row of fewest entries that does): no
 *   Markowitz search.  It falls back to `factor` when a slot has no
 *   acceptable pivot.
 *
 * Written from the literature only:
 *  [1] H. M. Markowitz, The elimination form of the inverse and its
 *      application to linear programming, Management Sci. 3 (1957).
 *  [2] U. H. Suhl, L. M. Suhl, Computing sparse LU factorizations for
 *      large-scale linear programming bases, ORSA J. Comput. 2 (1990).
 *  [3] J. R. Gilbert, T. Peierls, Sparse partial pivoting in time
 *      proportional to arithmetic operations, SIAM J. Sci. Stat.
 *      Comput. 9 (1988).
 *  [4] J. A. J. Hall, K. I. M. McKinnon, Hyper-sparsity in the revised
 *      simplex method and how to exploit it, Comput. Optim. Appl. 32
 *      (2005).
 *  [5] J. J. H. Forrest, J. A. Tomlin, Updated triangular factors of the
 *      basis to maintain sparsity in the product form simplex method,
 *      Math. Programming 2 (1972).
 *  [6] A. Koberstein, The dual simplex method, techniques for a fast and
 *      stable implementation, PhD thesis, Paderborn (2005).
 *
 * Index spaces: a "row" is a row of B (0..m-1, the constraint), a "slot"
 * a column of B (0..m-1, the basis position).  `ftran` maps rows to
 * slots, `btran` slots to rows.
 *
 * Memory: every workspace is sized by the first `factor` and reused;
 * after it `ftran`, `btran` and `update` allocate nothing and `factor` /
 * `refactor` of a basis of similar size allocate nothing either (a
 * storage array grows only when a factor needs more room than any
 * before).  One `BasisLu` belongs to one thread at a time.
 */

#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include <gtlu/index_type.hpp>
#include <gtlu/index_vector.hpp>
#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

/// A sparse vector of dimension `size`: the dense value array plus the
/// list of the positions that may be nonzero (the representation of a
/// simplex code's work vectors).  Invariant kept by the user and by the
/// solves: every i with array[i] != 0 is in index[0, count), each
/// position at most once.  `count` < 0 marks an unknown index list (a
/// dense vector): the solves then scan the array.
struct SparseVec
{
  Index size {0};
  Index count {0};
  IndexVector<Index> index {};
  IndexVector<double> array {};

  SparseVec() = default;
  explicit SparseVec(Index n) { resize(n); }

  /// Sizes the vector (all zero).  Allocates when n grows.
  void resize(Index n);
  /// Zeroes the listed entries (all of them when the list is unknown or
  /// longer than size / 4).  No allocation.
  void clear() noexcept;
  /// Adds a nonzero at a position that is zero and not listed.
  void push(Index i, double v) noexcept
  {
    array[i] = v;
    index[count++] = i;
  }
  /// Rebuilds the index from the array (O(size)).
  void rebuild_index() noexcept;
  /// Drops |v| <= tol from the array and the list.
  void drop_small(double tol) noexcept;

  /// Caller storage handed in and out without copying (a simplex code's
  /// own work vectors, e.g. HiGHS's HVector index / array / count).
  struct Storage
  {
    std::vector<Index> index;
    std::vector<double> array;
    Index count {0};
  };
  /// Takes over `s` (moved in, O(1)): the dimension is array.size(); an
  /// index shorter than that is lengthened (the one allocation).  The
  /// struct's invariant must hold for the adopted content.
  void adopt(Storage&& s);
  /// Hands the storage back (moved out, O(1)) and leaves this vector
  /// empty (size 0).  After a solve the buffers may be the solver's
  /// former workspace (the solves exchange buffers instead of copying):
  /// same sizes, same contents as the solved vector.
  [[nodiscard]] Storage release() noexcept;
  [[nodiscard]] std::span<const Index> nonzeros() const noexcept
  {
    return {index.data(), static_cast<std::size_t>(count < 0 ? 0 : count)};
  }
};

/// A column-compressed view of a matrix (not owned): `n_cols + 1`
/// column pointers, row indices and values.  Row indices inside a
/// column need not be sorted; no duplicates.
struct CscView
{
  Index n_rows {0};
  Index n_cols {0};
  std::span<const Index> col_ptr {};
  std::span<const Index> row_idx {};
  std::span<const double> values {};
};

/// How `BasisLu::update` changes the factors.
enum class UpdateMethod : std::uint8_t
{
  forrest_tomlin,  ///< row eta on U, pivot moved to the end (default)
  product_form,  ///< eta column of B^-1 a_q appended (PFI baseline)
};

/// Per-solve choice between the dense and the hypersparse triangular
/// sweeps.
enum class SolveMode : std::uint8_t
{
  automatic,  ///< by the predicted density (Hall–McKinnon)
  dense,  ///< always the O(m + flops) sweep
  hypersparse,  ///< always the depth-first reach (O(flops))
};

struct BasisLuOptions
{
  /// Kernel threshold u in (0, 1]: a pivot a_ij is acceptable when
  /// |a_ij| >= u · max_k |a_kj| over its active column (also the row
  /// singletons of the triangular phase).  0.1 bounds the multipliers by
  /// 10, the usual simplex choice.
  double pivot_threshold {0.1};
  /// Absolute floor of an acceptable pivot (factor and update).
  double pivot_tolerance {1e-11};
  /// `refactor`: true runs the triangular (singleton) phase of a fresh
  /// factor first and reuses the old pivot order only for the kernel
  /// (its slots in the old order, each with its old row when that one
  /// passes the threshold test); false eliminates the whole basis in the
  /// old order (no triangular phase), the original refactor.
  bool refactor_triangular {true};
  /// Markowitz search: rows / columns examined after the first
  /// acceptable pivot (Zlatev's limited search); >= 1.
  Index search_limit {4};
  /// Markowitz search: a row none of whose entries passes the threshold
  /// test leaves the search until its count changes (Suhl and Suhl
  /// 1990); false scans it again at every pivot.
  bool park_rejected_rows {true};
  /// When the kernel has no acceptable pivot (B singular): false = fail
  /// with `Status::singular` (`BasisLu::deficient_slots` /
  /// `deficient_rows` list the unpivoted ones); true = replace each
  /// unpivoted slot by the unit column of an unpivoted row, report them
  /// and succeed (a simplex then makes those logicals basic).
  bool replace_singular {false};
  UpdateMethod update {UpdateMethod::forrest_tomlin};
  /// Updates after which `update` returns `refactor_needed` (applied).
  Index update_limit {100};
  /// The update is unstable when its new pivot d differs from the FTRAN
  /// pivot alpha_p · d_old by more than this, relatively:
  /// |d − alpha_p · d_old| > tol · |d|.  The factors stay unchanged.
  double update_tolerance {1e-8};
  /// `refactor_needed` also when the update file (R etas / PF etas)
  /// holds more than `update_fill_limit` · nnz(L + U) entries.
  double update_fill_limit {1.0};
  /// Solve results with |v| <= drop_tolerance are dropped (0: only exact
  /// zeros).
  double drop_tolerance {1e-14};
  /// Cancellation test of the solves: an update x_i <- x_i - a · t whose
  /// result has |x_i| <= c · eps · |x_i before| (c = roundoff_drop, eps
  /// the double epsilon) left only the rounding error of two nearly
  /// equal terms, and x_i becomes 0: roundoff fill a simplex code would
  /// otherwise carry into PRICE and its updates.  The scale is the
  /// entry's own operands, never the vector's, so an entry small by the
  /// data (a badly scaled basis or right-hand side) is kept.  0 keeps
  /// only the absolute `drop_tolerance`.
  double roundoff_drop {1e3};
  /// Drop at that tolerance inside the triangular stages too, so that
  /// roundoff (values that cancel to ~1e-17) neither spreads fill nor
  /// costs flops (Koberstein 2005, sec. 6, zero tolerances of the
  /// solves); false drops at the end only.
  bool drop_in_solves {true};
  SolveMode solve_mode {SolveMode::automatic};
  /// `automatic`: the hypersparse sweep of a stage runs when the input
  /// density (count / m) is below this and the predicted output density
  /// too (Hall and McKinnon 2005).
  double hyper_density {0.10};
  /// A hypersparse search that examines more than this times the length
  /// of the stage's dense sweep (its pivots with work) stops, and the
  /// dense sweep runs.
  double hyper_budget {0.5};
  /// Work storage whose size follows the factor (B, kernel, L, U and
  /// their temporaries) is grown to this times the size the current
  /// factor needs, and written once, so the refactors of a basis whose
  /// fill grows a little reuse touched memory instead of reallocating
  /// and faulting in fresh pages; 1 sizes it exactly (growth then
  /// doubles).
  double storage_headroom {1.25};
  /// A solve or update given a vector of the wrong size (see `ftran`) is
  /// refused and counted in `BasisLuStats::size_mismatches`; with this
  /// set, debug builds (no NDEBUG) also assert.  Tests of the refusal
  /// clear it.
  bool assert_size_mismatch {true};
};

/// What `BasisLu::update` did.
enum class UpdateStatus : std::uint8_t
{
  ok,  ///< applied
  /// applied, and the update count or fill reached its limit: refactor
  /// before the next update
  refactor_needed,
  /// not applied: the new pivot failed the stability test (tiny, or off
  /// the FTRAN pivot); the factors are those of the old basis, the
  /// caller refactors the new one
  unstable,
  /// not applied: no saved FTRAN (`ftran(v, true)`), slot out of range,
  /// or no factor
  invalid,
};

[[nodiscard]] std::string_view update_status_name(UpdateStatus s) noexcept;

struct BasisLuStats
{
  std::int64_t factors {0};
  std::int64_t refactors {0};  ///< `refactor` calls that kept the order
  std::int64_t refactor_fallbacks {0};  ///< `refactor` that re-searched
  std::int64_t updates {0};
  std::int64_t unstable_updates {0};
  std::int64_t ftrans {0};
  std::int64_t btrans {0};
  /// Triangular stages run hypersparse / dense (L, U and their
  /// transposes counted separately).
  std::int64_t hyper_stages {0};
  std::int64_t dense_stages {0};
  std::int64_t hyper_bailouts {0};  ///< reach too large, dense instead
  std::int64_t eta_skips {0};  ///< FTRAN R stages skipped (no eta read)
  /// entries the cancellation test zeroed in the update-file stages (R
  /// and PF etas); the triangular sweeps do not count theirs (counting
  /// cost 7-10 % of the solve instructions)
  std::int64_t roundoff_drops {0};
  /// Dense stages by kind: L, U, U^T, L^T (FTRAN L, FTRAN U, BTRAN U,
  /// BTRAN L).
  std::array<std::int64_t, 4> dense_by_stage {};
  /// Factor entries applied (multiply-adds) by stage, L, U, U^T, L^T:
  /// with the instruction count, the cost per flop.
  std::array<std::int64_t, 4> flops_by_stage {};
  /// The last factor: pivots with a nonempty U column / U row, rows with
  /// a nonempty L row (the work of a dense sweep).
  Index work_u_cols {0};
  Index work_u_rows {0};
  Index work_l_rows {0};
  /// Nodes reached by the hypersparse searches (all stages), and of the
  /// U / U^T stages the nodes reached and those with a nonzero value:
  /// the gap is numerical cancellation the structural search cannot see.
  std::int64_t hyper_reach {0};
  /// Work estimates in one unit, about 7 instructions (for a simplex
  /// code's refactor clock, as HiGHS's synthetic ticks): the last factor
  /// or refactor (per row, per entry of B, L and U, per kernel row, the
  /// kernel elimination and Markowitz search); the last `ftran` /
  /// `btran` on a SparseVec (fixed part, search nodes, sweep lengths,
  /// multiply-adds, dense stages, result entries); the sum of the solves
  /// and updates (spike, eta entries, U edits, compaction) since the
  /// last factor.  Calibrated on the instruction counts of replayed
  /// simplex paths: per unit 6.0-7.7 for factors, 4.8-11 for solves, so
  /// factor_work / solve work tracks the time ratio within about 1.4x
  /// either way.
  std::int64_t factor_work {0};
  std::int64_t last_solve_work {0};
  std::int64_t solve_work_since_factor {0};
  std::int64_t solve_work {0};  ///< all solves (sum of last_solve_work)
  /// pivots visited by dense sweeps and eta entries read (all stages)
  std::int64_t sweep_work {0};
  std::int64_t hyper_reach_u {0};
  std::int64_t hyper_nonzero {0};
  Index kernel_dim {0};  ///< size of the last factor's kernel
  Index rank_deficiency {0};  ///< slots replaced (`replace_singular`)
  /// The last factor: min |d| / max |d| over the pivots, max |U| / max |B|.
  double pivot_ratio {-1.0};
  double growth {-1.0};
  /// The last update: |d − alpha_p · d_old| / |d| (−1 none).
  double last_update_error {-1.0};
  double max_update_error {0.0};
  /// Solves and updates refused for a vector of the wrong size: the
  /// vector was left unchanged, so the caller must not use it as a
  /// result (refactor, or solve with another factor).
  std::int64_t size_mismatches {0};
  /// Solves given a vector longer than m whose entries all lay below m
  /// (solved on the first m positions, the size left as it was).
  std::int64_t oversized_solves {0};
};

/// Number of density streams a BasisLu keeps (see `SolveHint`).
inline constexpr std::size_t max_density_streams = 4;

/// How a solve predicts the density of its stages (Hall and McKinnon
/// 2005).  A caller that solves several kinds of right-hand side (the
/// entering column, the DSE row, the BFRT column, the pivotal row...)
/// spoils one shared running average: the sparse kinds then take dense
/// sweeps and the dense ones hypersparse searches.
struct SolveHint
{
  /// Caller's predicted output density (fraction of m, as HiGHS'
  /// `expected_density`); >= 0 replaces the running averages.
  double expected_density {-1.0};
  /// Running-average stream of this kind of solve, in
  /// [0, max_density_streams); 0 is the shared default.
  std::size_t stream {0};
};

/// The basis factorisation.  See the file comment.
class BasisLu
{
public:
  BasisLu() = default;
  explicit BasisLu(BasisLuOptions opts)
      : m_opts_(opts)
  {
  }

  [[nodiscard]] const BasisLuOptions& options() const noexcept
  {
    return m_opts_;
  }
  /// Changes the options (takes effect at the next call).
  void set_options(const BasisLuOptions& opts)
  {
    m_opts_ = opts;
    m_drop_ = opts.drop_in_solves ? opts.drop_tolerance : 0.0;
    m_cancel_ = cancel_tolerance(opts);
  }

  /// Factors B = the m x m matrix `b` (slot j = column j).
  [[nodiscard]] Expected<> factor(const CscView& b);
  /// Factors B with column j = column `basic[j]` of [A | I]: basic[j] <
  /// a.n_cols a structural column, else the unit column e_i, i =
  /// basic[j] − a.n_cols (a logical).  m = a.n_rows = basic.size().
  [[nodiscard]] Expected<> factor(const CscView& a,
                                  std::span<const Index> basic);
  /// Refactors with the current pivot sequence (the update moves
  /// included); a pivot that fails the threshold test makes it a
  /// `factor` (counted in `BasisLuStats::refactor_fallbacks`).
  [[nodiscard]] Expected<> refactor(const CscView& b);
  [[nodiscard]] Expected<> refactor(const CscView& a,
                                    std::span<const Index> basic);

  /// B x = v: v by row in, x by slot out (in place).  `save_spike`
  /// keeps what `update` needs to make the solved column the new column
  /// of some slot.
  ///
  /// Size: v.size == m, or v.size > m with every entry (the listed ones,
  /// or all when v.count < 0) below m: then the first m positions are
  /// solved and v.size stays.  Any other v is refused, never solved in
  /// part: v is left unchanged, `BasisLuStats::size_mismatches` counts
  /// it, and `last_solve_ok()` is false (debug builds assert, see
  /// `BasisLuOptions::assert_size_mismatch`).  The same holds for the
  /// dense overloads (the tail past m must be zero).
  ///
  /// `hint` guides the hypersparse / dense switch of the stages (see
  /// `SolveHint`); the default keeps one running density average per
  /// stage shared by every solve.
  void ftran(SparseVec& v, bool save_spike = false, SolveHint hint = {});
  /// B^T y = v: v by slot in, y by row out (in place).
  void btran(SparseVec& v, SolveHint hint = {});
  /// Dense right-hand sides (dense sweeps; no index).
  void ftran(std::span<double> v);
  void btran(std::span<double> v);
  /// False when the last ftran / btran refused its vector (size).
  [[nodiscard]] bool last_solve_ok() const noexcept { return m_last_solve_ok_; }

  /// Makes the entering column the column of `slot`.  `x` is the result
  /// of the last `ftran(x, true)` of that column, unchanged (x[slot] is
  /// the pivot alpha_p; the product form stores x itself).
  [[nodiscard]] UpdateStatus update(const SparseVec& x, Index slot);
  /// Forrest–Tomlin only: the entering column is `scale` times the
  /// column of the last `ftran(v, true)`, and `alpha` its pivot (the
  /// slot entry of its solve, as the caller has it).  The saved spike is
  /// scaled on use, so a column the caller rescaled (or solved in its
  /// own vector) needs no new FTRAN.  Product form: `invalid` (its eta
  /// is the whole solved column).
  [[nodiscard]] UpdateStatus update(Index slot,
                                    double alpha,
                                    double scale = 1.0);

  [[nodiscard]] Index dim() const noexcept { return m_m_; }
  [[nodiscard]] bool factored() const noexcept { return m_factored_; }
  [[nodiscard]] Index updates_since_factor() const noexcept
  {
    return m_n_updates_;
  }
  [[nodiscard]] const BasisLuStats& stats() const noexcept { return m_stats_; }
  /// nnz of L (off-diagonal), U (off-diagonal, current) and of the update
  /// file (R etas or PF etas).
  [[nodiscard]] std::int64_t l_nnz() const noexcept;
  [[nodiscard]] std::int64_t u_nnz() const noexcept { return m_u_nnz_; }
  [[nodiscard]] std::int64_t update_nnz() const noexcept;
  /// Slots / rows left unpivoted by the last factor (singular B), or
  /// replaced (`replace_singular`).
  [[nodiscard]] std::span<const Index> deficient_slots() const noexcept
  {
    return m_def_slots_;
  }
  [[nodiscard]] std::span<const Index> deficient_rows() const noexcept
  {
    return m_def_rows_;
  }
  /// The pivot row of `slot` (after updates).
  [[nodiscard]] Index pivot_row(Index slot) const noexcept
  {
    return m_prow_[slot];
  }
  /// Bytes held by the factors and the workspaces.
  [[nodiscard]] std::size_t memory_bytes() const noexcept;

private:
  // ---- factor ----
  /// false (nothing gathered, not factored): malformed `a`.
  [[nodiscard]] bool gather(const CscView& a,
                            std::span<const Index> basic,
                            bool square);
  [[nodiscard]] Expected<> factor_gathered();
  [[nodiscard]] bool refactor_gathered();
  void factor_begin();
  [[nodiscard]] bool guided_refactor();
  void triangular_phase();
  [[nodiscard]] bool kernel_phase();
  [[nodiscard]] bool forced_elimination();
  void kernel_load(bool all);
  [[nodiscard]] bool kernel_eliminate(Index pr, Index pc);
  [[nodiscard]] Index kernel_find(Index col, Index row) const noexcept;
  void kernel_col_room(Index c, Index extra);
  void kernel_row_room(Index r, Index extra);
  void kernel_compact_cols();
  void kernel_compact_rows();
  [[nodiscard]] double kernel_col_max(Index c);
  void bucket_insert(bool is_col, Index k, Index cnt) noexcept;
  void bucket_remove(bool is_col, Index k) noexcept;
  [[nodiscard]] bool markowitz_pick(Index& pr, Index& pc);
  void record_pivot(Index row, Index slot, double d);
  void record_l(Index row, double l);
  void record_u(Index slot, double u);
  void finish_factor();

  // ---- solves ----
  [[nodiscard]] bool use_hyper(Index in_count, double& avg) const noexcept;
  void begin_hint(SolveHint hint) noexcept;
  void end_hint() noexcept;
  /// A value at the roundoff level: dropped inside the solves, so that it
  /// spreads no fill (the drop tolerance of the results).
  void zero_tiny(SparseVec& v) const noexcept;
  void finish_list(SparseVec& v, Index cnt, bool fits) noexcept;
  [[nodiscard]] std::int64_t search_budget(Index dense_len) const noexcept;
  [[nodiscard]] bool tiny(double x) const noexcept
  {
    return std::abs(x) <= m_drop_;
  }
  void ftran_l(SparseVec& v);
  void ftran_r(SparseVec& v) noexcept;
  void ftran_u(SparseVec& v);
  void ftran_u_dense(SparseVec& v, SparseVec& w);
  void build_ur_list();
  void ftran_pf(SparseVec& v) noexcept;
  void btran_pf(SparseVec& v) noexcept;
  void btran_u(SparseVec& v);
  void btran_u_dense(SparseVec& v, SparseVec& w);
  void btran_r(SparseVec& v) noexcept;
  void btran_l(SparseVec& v);
  void finish_vec(SparseVec& v) noexcept;
  /// k = c · eps of the cancellation test (c = `roundoff_drop`, >= 0)
  [[nodiscard]] static double cancel_tolerance(
      const BasisLuOptions& opts) noexcept
  {
    return opts.roundoff_drop > 0.0
        ? opts.roundoff_drop * std::numeric_limits<double>::epsilon()
        : 0.0;
  }
  [[nodiscard]] std::int64_t solve_work_total() const noexcept;

  // ---- update ----
  [[nodiscard]] UpdateStatus update_ft(Index slot, double alpha, double scale);
  [[nodiscard]] UpdateStatus update_pf(const SparseVec& x, Index slot);
  [[nodiscard]] UpdateStatus update_done();
  [[nodiscard]] std::uint32_t next_stamp() noexcept;
  void push_new(SparseVec& v, Index i, double old) noexcept;
  [[nodiscard]] bool fits_size(const SparseVec& v) const noexcept;
  [[nodiscard]] bool fits_size(std::span<const double> v) const noexcept;
  void refuse_size() noexcept;
  void fit_in(const SparseVec& v);
  void fit_out(SparseVec& v);
  void ftran_m(SparseVec& v, bool save_spike, SolveHint hint);
  void btran_m(SparseVec& v, SolveHint hint);
  void u_row_room(Index r, Index extra);
  void u_col_room(Index s, Index extra);
  void u_compact_rows();
  void u_compact_cols();

  BasisLuOptions m_opts_ {};
  BasisLuStats m_stats_ {};

  // gathered B (CSC, slot columns)
  IndexVector<Index> m_b_start_ {}, m_b_idx_ {};
  IndexVector<double> m_b_val_ {};

  // pivots: row <-> slot, diagonal by row, order of pivot rows
  IndexVector<Index> m_prow_ {}, m_pcol_ {};
  IndexVector<double> m_diag_ {};
  IndexVector<Index> m_order_ {};  ///< pivot rows by position, −1 dead
  IndexVector<Index> m_pos_ {};  ///< position of a pivot row in m_order_

  // L: columns in pivot order (eta form), and row-wise for btran
  IndexVector<Index> m_l_start_ {}, m_l_idx_ {}, m_l_prow_ {};
  IndexVector<double> m_l_val_ {};
  IndexVector<Index> m_l_of_row_ {};  ///< L column of a pivot row, −1
  IndexVector<Index> m_lr_start_ {}, m_lr_idx_ {};  ///< by row: pivot rows
  IndexVector<double> m_lr_val_ {};

  // U off-diagonal: by slot (rows) and by row (slots), with room
  IndexVector<Index> m_uc_start_ {}, m_uc_len_ {}, m_uc_cap_ {};
  IndexVector<Index> m_uc_idx_ {};
  IndexVector<double> m_uc_val_ {};
  IndexVector<Index> m_ur_start_ {}, m_ur_len_ {}, m_ur_cap_ {};
  IndexVector<Index> m_ur_idx_ {};
  IndexVector<double> m_ur_val_ {};

  // update file: R row etas (FT) or PF eta columns
  IndexVector<Index> m_eta_start_ {}, m_eta_pivot_ {};  ///< row (FT) / slot
  IndexVector<Index> m_eta_idx_ {};
  IndexVector<double> m_eta_val_ {};
  IndexVector<double> m_eta_alpha_ {};  ///< PF pivot
  /// positions some FT row eta reads (FTRAN skips the R stage otherwise)
  IndexVector<std::uint8_t> m_eta_col_ {};
  IndexVector<Index> m_eta_tmp_idx_ {};  ///< the eta being built
  IndexVector<double> m_eta_tmp_val_ {};

  // saved spike of ftran(v, true)
  SparseVec m_spike_ {};

  // factor workspaces (kernel)
  IndexVector<std::uint8_t> m_row_done_ {}, m_col_done_ {};
  /// kernel rows out of their count bucket: no entry passed the
  /// threshold test; back in when their count changes
  IndexVector<std::uint8_t> m_parked_ {};
  IndexVector<Index> m_parked_list_ {};
  IndexVector<Index> m_rcount_ {}, m_ccount_ {};
  IndexVector<Index> m_br_start_ {}, m_br_idx_ {};  ///< B by row (slots)
  bool m_br_ready_ {false};  ///< B by row built (else row counts)
  IndexVector<double> m_br_val_ {};
  IndexVector<Index> m_queue_ {};
  IndexVector<Index> m_kc_start_ {}, m_kc_len_ {}, m_kc_cap_ {};
  IndexVector<Index> m_kc_idx_ {};
  IndexVector<double> m_kc_val_ {};
  IndexVector<Index> m_kr_start_ {}, m_kr_len_ {}, m_kr_cap_ {};
  IndexVector<Index> m_kr_idx_ {};
  IndexVector<double> m_kc_max_ {};  ///< cached column max, −1 stale
  IndexVector<Index> m_bk_head_c_ {}, m_bk_head_r_ {};
  IndexVector<Index> m_bk_next_ {}, m_bk_prev_ {};  ///< cols [0,m), rows [m,2m)
  IndexVector<Index> m_mark_ {};
  IndexVector<double> m_wk_ {};
  IndexVector<Index> m_tmp_idx_ {};
  IndexVector<double> m_tmp_val_ {};
  IndexVector<Index> m_seq_row_ {}, m_seq_slot_ {};  ///< refactor order
  // recorded factor (built pivot by pivot)
  IndexVector<Index> m_def_slots_ {}, m_def_rows_ {};

  // solve workspaces
  SparseVec m_work_ {};
  SparseVec m_dense_ {};  ///< the dense-span solves
  IndexVector<std::uint32_t> m_visit_ {};
  IndexVector<Index> m_stack_ {}, m_stack_pos_ {}, m_topo_ {};
  IndexVector<Index> m_heap_ {};
  // the dense sweeps visit only the pivots with work: positions (in
  // m_order_, ascending) whose U column / U row is not empty, and the
  // rows with a nonempty L row in factor order; supersets, kept by the
  // updates (the row list is rebuilt when a row gains its first entry)
  /// The FTRAN U dense sweep, one entry per pivot with a nonempty U
  /// column in pivot order (its row, slot, column storage and pivot), so
  /// that the sweep reads them in one stream instead of gathering four
  /// row- and slot-indexed arrays per pivot; a dead entry (row −1) is
  /// the old column of a slot an update replaced.  Kept by the updates
  /// (column lengths, compaction) as m_uc_start_ / m_uc_len_.
  struct UcSweep
  {
    Index row;
    Index slot;
    Index start;
    Index len;
    double diag;
  };
  std::vector<UcSweep> m_ucd_ {};
  IndexVector<Index> m_ucd_of_slot_ {};  ///< entry of a slot, −1 none
  IndexVector<Index> m_ur_list_ {};
  IndexVector<Index> m_lr_list_ {};

  // scalars, grouped by size (no padding)
  std::array<double, 4> m_avg_ {};  ///< predicted density per stage
  /// per-stream copies of m_avg_ (stream 0 = the shared default)
  std::array<std::array<double, 4>, max_density_streams> m_avgs_ {};
  /// caller's predicted density of the current solve (< 0: none)
  double m_hint_ {-1.0};
  std::size_t m_stream_ {0};  ///< density stream of the current solve
  /// drop level inside the solves (`drop_in_solves`), set by the factor
  double m_drop_ {0.0};
  /// relative zero tolerance of the cancellation test (cancel_tolerance),
  /// set by the factor
  double m_cancel_ {0.0};
  std::int64_t m_fwork_ {0};  ///< kernel elimination work of the factor
  std::int64_t m_fwork_mk_ {0};  ///< its Markowitz search work
  /// work of the update in progress: the row eta's elimination, the
  /// U line edits and any compaction (update_ft, u_*_room)
  std::int64_t m_uwork_ {0};
  /// the last solve stage listed exactly the entries above the drop
  /// tolerance (no duplicates): finish_vec has nothing to do
  bool m_clean_ {false};
  double m_dmin_ {0.0};  ///< |diagonal| range of the factor (record_pivot)
  double m_dmax_ {0.0};
  double m_b_max_ {0.0};
  std::int64_t m_lu_nnz_ {0};
  std::int64_t m_u_nnz_ {0};  ///< U off-diagonal, kept by the updates
  Index m_m_ {0};
  Index m_n_updates_ {0};
  Index m_uc_end_ {0};
  Index m_ur_end_ {0};
  Index m_kc_end_ {0};
  Index m_kr_end_ {0};
  Index m_np_ {0};  ///< pivots recorded
  std::uint32_t m_stamp_ {0};
  bool m_factored_ {false};
  bool m_pushed_ {false};  ///< a solve listed a position (maybe twice)
  bool m_spike_valid_ {false};
  bool m_ur_list_dirty_ {false};
  bool m_last_solve_ok_ {true};
  SparseVec m_fit_;  ///< size-m copy of a longer solve vector
};

}  // namespace gtlu
