// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_lu.hpp
 * @brief     Library-independent sparse LU with pluggable backends
 * @date      Sun Nov 29 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * A square, non-symmetric sparse system A x = b is solved in three
 * steps that map one to one onto KLU / SuperLU / Eigen and the builtin
 * factorisation:
 *
 * - `analyze(backend, pattern)` -> `Symbolic`: the ordering, elimination
 *   structure and pivot hints of a sparsity pattern.  Immutable after
 *   construction and safe to share read-only across threads (held by
 *   `std::shared_ptr<const Symbolic>`).
 * - `Numeric(symbolic)`: the per-thread numeric factors and every
 *   workspace (rhs scratch, permutations, the library's own common
 *   block).  `factor(values)` factors with pivoting, `refactor(values)`
 *   reuses the pivot sequence of the previous `factor`; `solve(rhs)`
 *   works in place.  A `Numeric` belongs to one thread (or one pool
 *   task) at a time.
 * - values are passed in the pattern's own CSC order: callers assemble
 *   straight into that layout (see `PatternBuilder`: a value-scatter map
 *   from the assembly order to the CSC slots, built once).
 *
 * Cost model: the backend is resolved once per `Numeric` into a table
 * of function pointers (one indirect call per factor / refactor /
 * solve, nothing per nonzero); no call copies or converts the matrix;
 * after the first `factor` the builtin backend and KLU allocate
 * nothing (SuperLU's dgstrf and Eigen's factorize allocate internally:
 * reported by the bake-off).
 *
 * Thread-safety contract: no backend keeps global or static mutable
 * state.  The only process-wide object is the registry of backends: the
 * builtin one and, opt-in at configure time (`GTLU_EIGEN`, default OFF),
 * Eigen are compiled in; KLU and SuperLU are tables a host loads itself
 * (gtopt dlopen's them as plugins) and hands over through
 * `set_external_backend_probe`, asked at most once per backend under a
 * mutex.  A backend that is not there is reported by
 * `available_backends()` (its note says why).
 */

#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <gtlu/executor.hpp>
#include <gtlu/index_type.hpp>
#include <gtlu/index_vector.hpp>
#include <gtlu/strict_index.hpp>

/// Feature macro: `Numeric::solve_sparse` / `solve_sparse_transpose` and
/// the `NumericStats` hypersparse / skipped-refinement counters exist.
#define GTLU_HAS_SPARSE_SOLVE 1

namespace gtlu
{

// One index width for the whole layer, `gtlu::Index` (std::int32_t,
// gtlu/index_type.hpp): dimensions, CSC offsets, row / column indices,
// scatter slots and pivot positions, the width KLU / SuperLU / Eigen
// take.  A `valid` pattern has n < INT32_MAX and nnz <= INT32_MAX.
// `std::size_t` stays for container sizes and byte counts only.
//
// Index domains (strict_index.hpp), typed where they cross the public
// API (`Error::col`, `PatternBuilder<>`): an LU row / column of the
// caller's (original) order, a CSC slot (the position of a value in the
// pattern's CSC order) and an entry ordinal (the k-th `add`).  A pivot
// position of a backend's permuted order never leaves its plugin.  The
// `Pattern` arrays and the plugin ABI (`Symbolic::Ops`) stay raw
// `Index`, converted once in sparse_lu.cpp.
struct LuRowTag
{
};
struct LuColTag
{
};
struct CscSlotTag
{
};
struct EntryOrdTag
{
};
using LuRow = Idx<LuRowTag>;  ///< row of A, caller's order
using LuCol = Idx<LuColTag>;  ///< column of A, caller's order
using CscSlot = Idx<CscSlotTag>;  ///< position in the CSC value array
using EntryOrd = Idx<EntryOrdTag>;  ///< k-th PatternBuilder::add
using RawIdx = Idx<RawTag>;  ///< the untyped domain (raw `Index`)

enum class Backend : std::uint8_t
{
  builtin,  ///< static-pivot up-looking LU, threshold pivoting on request
            ///< (`Options::pivoting`); always present
  klu,  ///< SuiteSparse KLU (BTF + AMD, partial pivoting), host-loaded
  eigen,  ///< Eigen SparseLU (COLAMD, supernodal), compiled in
  superlu,  ///< SuperLU serial (COLAMD, supernodal), host-loaded
};

/// "builtin", "klu", "eigen", "superlu".
[[nodiscard]] std::string_view backend_name(Backend b) noexcept;
/// The backend named `name` (ASCII case-insensitive), or nullopt.
[[nodiscard]] std::optional<Backend> parse_backend(
    std::string_view name) noexcept;

enum class Status : std::uint8_t
{
  ok,
  singular,  ///< structurally or numerically singular (zero pivot)
  tiny_pivot,  ///< a pivot failing `Options::pivot_mode` / a NaN or Inf
               ///< pivot (builtin), rcond too small (KLU)
  invalid,  ///< bad pattern / sizes / call order
  unavailable,  ///< backend not built or not provided by the host
  out_of_memory,
  failed,  ///< any other library error
  /// element growth above `Options::growth_limit` (builtin): the pivots
  /// passed, the static order is unstable; re-pivot (another backend)
  /// or take the dense LU.  Appended: the values above keep their ABI
  /// numbers.
  growth,
  /// a NaN / Inf in the matrix values (builtin, relative pivot mode or
  /// a growth limit, which read every value anyway): the input is bad,
  /// no pivot order helps.  `Error::col` = the row of A (static order;
  /// threshold: the column) where it showed.  Also a NaN / Inf in the
  /// right-hand side of a solve (every backend; `Error::col` none, the
  /// entry in the message; the rhs is left as given).  Appended.
  invalid_value,
  /// the symmetric Cholesky L L^T (`gtlu::chol`, sparse_chol.hpp) met a
  /// pivot d_k <= tolerance · a_kk (or a non-finite one): A is not
  /// positive definite.  `Error::col` = the column of A, caller's order.
  /// Appended.
  not_positive_definite,
};

struct Error
{
  Status status {Status::failed};
  /// The failing column of A in the caller's (original) order, when the
  /// backend knows it, for every backend: builtin (static order: pivot
  /// k is column k; for `growth`, the row of max|U|, which is the same
  /// position), KLU (`singular_col`), SuperLU (its permuted column
  /// mapped back through perm_c).  Eigen reports none.
  MaybeIdx<LuColTag> col {};
  std::string message {};
};

template<typename T = void>
using Expected = std::expected<T, Error>;

/// Square n x n sparsity pattern in compressed sparse column form:
/// `col_ptr` of size n + 1, `row_idx` sorted within each column, no
/// duplicates.  `analyze` checks all of it in O(n + nnz) before any
/// backend reads the pattern (n >= 0, col_ptr[0] == 0, col_ptr[n] ==
/// nnz, col_ptr non-decreasing, rows in [0, n) strictly increasing per
/// column) and returns `Status::invalid` for a malformed one, so an
/// untrusted pattern never aborts.
struct Pattern
{
  Index n {0};
  /// Index domains (all `Index` until the typed-index design lands):
  /// col_ptr[j], j an LU column in [0, n], is the first CSC slot of
  /// column j; row_idx[q], q a CSC slot in [0, nnz), is the LU row of
  /// that entry.  A value vector is indexed by CSC slot.
  IndexVector<Index> col_ptr {};
  IndexVector<Index> row_idx {};

  [[nodiscard]] Index nnz() const noexcept { return row_idx.size(); }
  [[nodiscard]] bool operator==(const Pattern&) const = default;
};

namespace detail
{
/// One `PatternBuilder` entry, raw (row, col).
struct RawEntry
{
  Index row;  ///< LU row
  Index col;  ///< LU column
};
/// The untyped core of `PatternBuilder::finish` (sparse_lu.cpp): the
/// pattern of the n x n entries and `slot[k]`, the CSC slot of entry k.
[[nodiscard]] Pattern finish_pattern(Index n,
                                     ISpan<const RawEntry> entries,
                                     IndexVector<Index>& slot);
}  // namespace detail

/// Builds a `Pattern` from the (row, col) entries in the order an
/// assembly loop produces them (duplicates allowed) and the scatter map
/// `slot[k]` = CSC slot of the k-th entry, so every later assembly with
/// the same sequence writes `values[slot[k]] += v_k` directly.
///
/// Typed by the row and column domains (default the LU's own; the AC
/// Newton code will use its equation / unknown domains): `add(RowD,
/// ColD)` returns the `EntryOrd`, and the slot map is an
/// `IndexVector<EntryOrd, CscSlot>`.  `PatternBuilder<RawIdx, RawIdx>`
/// (`RawPatternBuilder`) takes and returns raw `Index`, for the callers
/// not migrated yet.
///
/// n is the square dimension (rows and columns).  A negative n or an
/// entry outside [0, n) x [0, n) builds no CSC: the returned pattern has
/// an empty `col_ptr` (`analyze` -> `invalid`); the raw slot map is all
/// -1, the typed one is empty (no valid CscSlot exists).
template<class RowD = LuRow, class ColD = LuCol>
class PatternBuilder
{
  static constexpr bool raw =
      std::same_as<RowD, RawIdx> && std::same_as<ColD, RawIdx>;
  static_assert(raw
                    || (!std::same_as<RowD, RawIdx>
                        && !std::same_as<ColD, RawIdx>),
                "PatternBuilder: both domains raw or both typed");

public:
  using row_type = std::conditional_t<raw, Index, RowD>;
  using col_type = std::conditional_t<raw, Index, ColD>;
  using entry_type = std::conditional_t<raw, Index, EntryOrd>;
  using count_type = std::conditional_t<raw, Index, Count<EntryOrdTag>>;
  using slot_map = std::
      conditional_t<raw, IndexVector<Index>, IndexVector<EntryOrd, CscSlot>>;

  explicit PatternBuilder(Index n)
      : m_n_(n)
  {
  }
  /// Not noexcept: it allocates (std::bad_alloc) and IndexVector throws
  /// std::length_error past INT32_MAX entries.  Returns the entry's
  /// ordinal, its key in the slot map.
  entry_type add(row_type row, col_type col)
  {
    const Index k = m_entries_.push_back({
        .row = index_detail::raw_of(row),
        .col = index_detail::raw_of(col),
    });
    return entry_type {k};
  }
  [[nodiscard]] count_type size() const noexcept
  {
    return count_type {m_entries_.size()};
  }
  /// The pattern and the scatter map (one slot per `add`).
  [[nodiscard]] Pattern finish(slot_map& slot) const
  {
    if constexpr (raw) {
      return detail::finish_pattern(m_n_, m_entries_, slot);
    } else {
      IndexVector<Index> raw_slot;
      auto p = detail::finish_pattern(m_n_, m_entries_, raw_slot);
      slot.clear();
      if (!p.col_ptr.empty()) {
        slot.reserve(Count<EntryOrdTag> {raw_slot.size()});
        for (const Index q : raw_slot) {
          slot.push_back(CscSlot {q});  // the one raw -> CscSlot point
        }
      }
      return p;
    }
  }

private:
  Index m_n_;
  IndexVector<detail::RawEntry> m_entries_;
};

/// The untyped builder (raw `Index` rows, columns and slots).
using RawPatternBuilder = PatternBuilder<RawIdx, RawIdx>;

/// How the builtin backend judges a pivot d_k (`Options::pivot_mode`).
enum class PivotMode : std::uint8_t
{
  /// d_k fails when |d_k| <= pivot_tolerance · s_k, with
  /// s_k = max(max_j |a_kj|, max_{j>k} |u_kj|): the largest entry of row
  /// k of A and of the reduced row k of U, both read by the up-looking
  /// factorisation anyway (O(nnz + fill), no extra memory).  Invariant
  /// under row (equation) scaling, e.g. MW vs p.u. mismatches; it bounds
  /// |u_kj / d_k| <= 1 / tol, so x_k is never recovered from a
  /// cancellation of entries 1/tol times larger.  A NaN / Inf anywhere in
  /// row k of A or U also fails row k.  Not invariant under column
  /// scaling (no O(nnz) local test is).  Default.
  relative,
  /// d_k fails when |d_k| <= pivot_tolerance (absolute; the behaviour
  /// before `relative`, kept reachable).  A NaN / Inf off the pivots
  /// propagates to the solution.
  absolute,
};

/// "relative", "absolute".
[[nodiscard]] std::string_view pivot_mode_name(PivotMode m) noexcept;
/// The pivot mode named `name` (ASCII case-insensitive), or nullopt.
[[nodiscard]] std::optional<PivotMode> parse_pivot_mode(
    std::string_view name) noexcept;

/// How the builtin backend chooses its pivots (`Options::pivoting`).
enum class Pivoting : std::uint8_t
{
  /// The caller's order is the pivot order: pivot k is a_kk of the
  /// pattern as given; the pivots are only judged (`PivotMode`).  The
  /// order must come from the caller (minimum degree, the problem's own
  /// structure).  Default: the LU of before.
  static_order,
  /// Threshold partial pivoting (Gilbert–Peierls left-looking, KLU /
  /// UMFPACK style): columns in the `Options::ordering` pre-order, the
  /// pivot of column k is its preferred row (the diagonal, or the BTF
  /// matching) when |x_pref| >= `threshold_u` · max_i |x_i| over the
  /// rows not yet pivoted, else the largest.  Works in natural order on
  /// matrices whose diagonal is zero (an LP basis).  `refactor` keeps the
  /// pivot sequence of the last `factor` and runs the static up-looking
  /// kernel on P A Q (same pivot tests, no allocation); when that fails
  /// the next `factor` re-pivots.
  threshold,
};

/// Column pre-order of `Pivoting::threshold` (`Options::ordering`).
enum class Ordering : std::uint8_t
{
  natural,  ///< the caller's column order, diagonal preferred
  /// block triangular form: a maximum transversal (zero-free diagonal)
  /// and Tarjan's strongly connected components, the blocks in upper
  /// block-triangular order and the matched row preferred.  A nearly
  /// triangular matrix (an LP basis) becomes 1x1 blocks with no fill.
  btf,
  /// `btf`, then a minimum-degree order (Tinney scheme 2) of the
  /// symmetrised pattern inside every block of more than two columns, the
  /// matched entries on its diagonal (KLU orders its blocks by AMD of
  /// A + A^T): less fill where the blocks are large.  Analysis cost grows
  /// with the fill of the blocks.
  btf_md,
  /// `btf`, then an approximate minimum-degree order (Amestoy, Davis and
  /// Duff 1996, on the quotient graph, with supervariables and aggressive
  /// absorption) of the symmetrised pattern inside every block of more
  /// than two columns.  Memory O(nnz) and an analysis far cheaper than
  /// `btf_md`'s explicit elimination graph on large blocks, with fill of
  /// the same order.  Rows / columns of degree > max(16, 10·sqrt(n)) of
  /// a block are ordered last.
  btf_amd,
};

/// The backward error the refinement measures and stops on
/// (`Options::refine_berr`).
enum class BerrMode : std::uint8_t
{
  /// Arioli, Demmel and Duff (1989): the componentwise
  /// max_i |r_i| / (|A||x| + |b|)_i on the rows whose denominator is
  /// above tau_i = 1000·n·eps·(||A_i||_inf·||x||_inf + |b_i|), and
  /// |r_i| / ((|A||x| + |b|)_i + ||A_i||_inf·||x||_inf) on the others
  /// (a row with b_i = 0 whose entries meet only components of x that
  /// should vanish: the plain ratio is |a x_j| / |a x_j| = 1 for any
  /// roundoff x_j, and the refinement never stops).  Default.
  arioli_demmel_duff,
  /// The plain componentwise max_i |r_i| / (|A||x| + |b|)_i (Oettli and
  /// Prager), the measure before; it reads 1 on the rows above.
  componentwise,
};

/// "arioli_demmel_duff", "componentwise".
[[nodiscard]] std::string_view berr_mode_name(BerrMode m) noexcept;
/// The mode named `name` (ASCII case-insensitive), or nullopt.
[[nodiscard]] std::optional<BerrMode> parse_berr_mode(
    std::string_view name) noexcept;

/// Builtin equilibration (`Options::scaling`).
enum class Scaling : std::uint8_t
{
  none,  ///< default: the values as given
  /// row then column max-norm scaling by powers of two (LAPACK dgeequb):
  /// R A C with max_j |r_i a_ij c_j| in [1/2, 2) per row and column.
  /// Powers of two scale exactly (no rounding); recomputed by every
  /// factor and refactor, applied inside the kernels and the solves.
  max,
};

/// "static_order", "threshold" / "natural", "btf", "btf_md", "btf_amd" /
/// "none", "max".
[[nodiscard]] std::string_view pivoting_name(Pivoting p) noexcept;
[[nodiscard]] std::string_view ordering_name(Ordering o) noexcept;
[[nodiscard]] std::string_view scaling_name(Scaling s) noexcept;
/// By name (ASCII case-insensitive), or nullopt.
[[nodiscard]] std::optional<Pivoting> parse_pivoting(
    std::string_view name) noexcept;
[[nodiscard]] std::optional<Ordering> parse_ordering(
    std::string_view name) noexcept;
[[nodiscard]] std::optional<Scaling> parse_scaling(
    std::string_view name) noexcept;

// Field order is ABI: a plugin built against an older layout reads the
// prefix unchanged, so new fields are appended, never sorted by size.
struct Options  // NOLINT(clang-analyzer-optin.performance.Padding)
{
  /// Builtin: a pivot failing the `pivot_mode` test fails with
  /// `tiny_pivot` (exactly 0: `singular`); the caller then refactors with
  /// another backend or a dense LU.  Must be finite and >= 0 (`analyze`
  /// returns `invalid` otherwise); 0 fails only exact-zero and non-finite
  /// pivots.  A NaN / Inf pivot always fails (`tiny_pivot`).  Eigen:
  /// the same relative test on the pivots of its partial-pivoting LU
  /// (s_j = max |a| of the pivot's column), so a singular A never
  /// factors "ok" on a pivot of rounding size.
  double pivot_tolerance {1e-12};
  /// Pivoting backends: partial-pivoting threshold (KLU `tol`, SuperLU
  /// `DiagPivotThresh`, 1 = classic partial pivoting).
  double pivot_threshold {0.001};
  /// Time every factor / refactor / solve (`Numeric::stats`).
  bool profile {false};
  // appended fields: a plugin built against the older layout reads the
  // prefix above unchanged
  /// Builtin: the pivot test (see `PivotMode`).
  PivotMode pivot_mode {PivotMode::relative};
  /// Builtin: element-growth check.  When max|U| > growth_limit · max|A|
  /// the factor fails with `growth` at the row holding max|U| (the
  /// caller re-pivots or takes the dense LU): catches Wilkinson-type
  /// growth (2^{n−1}) that no single pivot test sees.  0 = off; otherwise
  /// >= 1 (`analyze` returns `invalid`).  With `relative` it costs one
  /// comparison per row (the row maxima are already there); with
  /// `absolute` it adds the |·| scan of A and U.
  double growth_limit {1e8};
  /// Iterative refinement of `Numeric::solve(values, rhs)` /
  /// `solve_transpose(values, rhs)` (every backend; the facade does it on
  /// the factors in place): at most `refine_max_iter` corrections
  /// x += A^-1 (b − A x), each judged by the componentwise backward error
  /// berr = max_i |r_i| / (|A||x| + |b|)_i (Oettli–Prager; Arioli,
  /// Demmel and Duff 1989).  Stops when berr <= `refine_tol`, when a
  /// correction does not halve berr, or after `refine_max_iter`; a
  /// correction that does not lower berr is undone, so the returned x
  /// never has a larger berr than the plain solve.  0 (default): off, the
  /// two-argument solves are the plain ones bit for bit.  Must be >= 0.
  std::int32_t refine_max_iter {0};
  /// The berr target of the refinement (finite, >= 0): c·eps, berr being
  /// already relative to |A||x| + |b|.  c = 4 by measurement: one
  /// correction brings berr to 0.9–1.7 eps on the LP bases and AC
  /// Jacobians of the 1.4.1 bake-off (growth up to 1e6), so the loop
  /// stops after it instead of trying a second step that cannot halve a
  /// berr at the rounding floor (bare eps did, every solve).
  double refine_tol {4.0 * std::numeric_limits<double>::epsilon()};
  /// The backward error of the refinement (`BerrMode`): the stop test,
  /// `NumericStats::last_berr_initial` / `last_berr`.  The public
  /// `backward_error` stays componentwise.
  BerrMode refine_berr {BerrMode::arioli_demmel_duff};
  /// Builtin, static-pivot perturbation (Li & Demmel, SuperLU_DIST): a
  /// finite pivot failing the `relative` test, |d_k| <= tol·s_k, is
  /// replaced by sign(d_k)·sqrt(eps)·s_k (s_k = max(max_j |a_kj|,
  /// max_{j>k} |u_kj|), the scale of the test; the sign of d_k, -0
  /// included, by std::copysign), at most
  /// `perturbation_limit` times per factor; beyond it, and for a NaN /
  /// Inf pivot or an all-zero row (s_k = 0), the factor fails as without
  /// it.  The factors are then those of A + E, E diagonal with
  /// |e_kk| <= sqrt(eps)·s_k: the solves need a correction, so the option
  /// requires `refine_max_iter` >= 1 or `caller_refines` (`analyze`
  /// returns `invalid` otherwise), `pivot_mode` relative and
  /// `pivot_tolerance` < sqrt(eps).  Count: `NumericStats::
  /// last_perturbations`; a solve on such factors is approximate (that
  /// of A + E) unless refined: the refined solves return `singular` when
  /// the berr stays above sqrt(eps) (b not in the range of a singular
  /// A), so only a consistent b is "solved".  false (default): off, the
  /// factor of before.
  /// Ignored by the pivoting backends.
  bool pivot_perturbation {false};
  /// The most perturbed pivots per factor (>= 1 with the perturbation):
  /// a few isolated tiny pivots are perturbed, a structurally rank-
  /// deficient matrix (an island, a collapse point) still fails.
  std::int32_t perturbation_limit {32};
  /// The caller corrects every solve itself (its own refinement, or a
  /// Krylov method preconditioned by these factors, e.g. FGMRES): allows
  /// `pivot_perturbation` with `refine_max_iter` 0.
  bool caller_refines {false};
  /// Builtin, optional 2x2 block pivots on caller-declared pairs: each
  /// entry k declares rows / columns (k, k+1) of the static order a pair
  /// (a dynamics solver: a bus's Vr / Vi, a machine's delta / omega).  When
  /// the scalar pivot d_k fails the `relative` test, the 2x2 block B of
  /// rows k, k+1 (eliminated by the rows before k only) is the pivot if
  /// |det B| > pivot_tolerance · s_k · s_{k+1} (the row scales of the
  /// test; invariant under row scaling); it is factored with partial
  /// pivoting inside the block (Bunch–Kaufman style, the complex Y_kk
  /// pivot of a bus).  If the block fails too, the scalar remedies
  /// follow (perturbation, else the factor fails at k).  `analyze` adds
  /// the union of each pair's patterns to the symbolic structure, so the
  /// fill may grow a little; a pair whose block is never used costs only
  /// that.  Requirements (`invalid` otherwise): strictly increasing, k in
  /// [0, n − 2], pairs disjoint (next k >= k + 2), `pivot_mode` relative.
  /// Empty (default): off, the factor and the solves of before.  Ignored
  /// by the pivoting backends.
  std::vector<Index> block_pivot_starts {};
  /// Builtin: the pivot strategy (see `Pivoting`).  `threshold` reads
  /// `threshold_u`, `ordering`, `pivot_tolerance` / `pivot_mode` (a pivot
  /// failing the column-relative test |d_k| <= tol · max_i |x_i| fails
  /// the factor, `singular` when the column is all zero) and
  /// `growth_limit`; it excludes `pivot_perturbation` and
  /// `block_pivot_starts` (`invalid`).
  Pivoting pivoting {Pivoting::static_order};
  /// Builtin, `threshold` pivoting and the fallback: the column
  /// pre-order.  Default `btf_amd`: on 792 real matrices (LP bases, AC
  /// and dynamic Jacobians, DC B matrices; KKT systems excluded, they
  /// belong to L D L^T) it fails exactly where `btf_md` fails, and
  /// analyzes + factors 1.2-2.3x faster for 0.1-5 % more fill.  `btf_md`
  /// keeps the least fill: worth it when one analysis serves many
  /// refactors.  Plain `btf` leaves one big block (an AC Jacobian) in
  /// Tarjan's order, 4-5x the fill of a minimum-degree order.
  Ordering ordering {Ordering::btf_amd};
  /// Builtin, `threshold` pivoting and the fallback: the partial-pivoting
  /// threshold u in (0, 1] (1 = classic partial pivoting).  0.1 bounds
  /// the multipliers by 10 (UMFPACK's default); the pivoting backends
  /// read `pivot_threshold` instead (KLU's 0.001).
  double threshold_u {0.1};
  /// Builtin, `static_order`: when the static order fails (a structurally
  /// zero diagonal at `analyze`, or a factor / refactor with `singular`,
  /// `tiny_pivot` or `growth`) the same matrix is factored again with
  /// threshold pivoting (`ordering`, `threshold_u`) instead of failing;
  /// later refactors keep those pivots and re-pivot themselves when they
  /// fail (static order first).  Still the builtin LU, no other backend.
  /// `NumericStats::last_threshold_fallback` / `threshold_fallbacks`.
  /// false (default): a static failure is returned, as before.
  bool threshold_fallback {false};
  /// Builtin: equilibration before the factor (both pivot strategies).
  Scaling scaling {Scaling::none};
  /// Builtin, `threshold` pivoting and the fallback, `pivot_mode`
  /// relative: judge the pivot d_k chosen in column k against the
  /// largest entry of its own row of A (of R A C with `scaling`),
  /// |d_k| <= pivot_tolerance · max_j |a_rj|, instead of the column test
  /// |d_k| <= pivot_tolerance · max_i |x_i|.  The row test is invariant
  /// under row (equation) scaling: rows graded over many decades (MW vs
  /// p.u. equations, cost rows of an LP basis) whose small rows meet the
  /// large ones' U entries in a column no longer fail with `tiny_pivot`
  /// when the matrix is well conditioned after row scaling.  Costs one
  /// O(nnz) pass of the row maxima per factor.  It does not see a row
  /// grown by the elimination (`growth_limit` does).  false (default):
  /// the column test of before.
  bool threshold_row_test {false};
  /// Builtin: after every successful factor / refactor, Bischof's
  /// incremental condition estimation (`incremental_condition`,
  /// <gtlu/condition.hpp>) of U (and L) into `NumericStats::
  /// last_ice_kappa_u` / `last_ice_kappa_l` / `last_kappa_hint`: a κ2
  /// hint for monitoring without an estimator call.  One pass over the
  /// factors, O(nnz(L + U)), about the cost of one solve; no allocation
  /// after `Numeric` creation.  Not with 2x2 block pivots in use, nor
  /// on a block-path factor (`block_size` / `block_partition`) that did
  /// not fall back (the stats stay -1).  false (default): off, the
  /// factor of before.
  bool condition_ice {false};
  /// Builtin: the most threads one factor / refactor may use, the
  /// calling thread included (README, "Parallel factor").  The static-
  /// order factor and every refactor (the fixed row structure) run on
  /// the elimination DAG of the rows; threshold pivoting (`factor` with
  /// `Pivoting::threshold`, the fallback) and the 2x2 block pivots stay
  /// serial.  The factors are the same bits for any thread count.  The
  /// threads come from the `Numeric`'s executor (`Numeric::
  /// set_executor`), else from `shared_thread_pool()`; never more than
  /// its `concurrency()`.  1 (default): serial, the factor of before.
  /// Must be in [1, 1024] (`invalid` otherwise).  A caller that already
  /// runs one `Numeric` per core keeps 1 (nested parallelism only
  /// oversubscribes).
  std::int32_t max_threads {1};
  /// Builtin, `max_threads` > 1: the least work (multiply-adds plus
  /// entries moved, as `NumericStats::last_parallel_work` counts it) of
  /// a factor that goes parallel; below it, and when the elimination
  /// DAG is a near chain (work < 1.5 x its critical path), the serial
  /// kernel runs.  Default by measurement (README, "Parallel factor"):
  /// below ~2e5 the thread wake-up and the per-row flags cost more
  /// than they save.  Finite, >= 0 (`invalid` otherwise); 0 = always
  /// parallel, the DAG test skipped too (tests).
  double parallel_min_work {2.0e5};
  /// Builtin, block path: the matrix is made of dense b x b blocks of
  /// rows / columns [k·b, (k+1)·b) (a bus's three phases, a bus's (θ, V),
  /// a machine's states).  The analysis runs on the quotient (block)
  /// graph, ordered by `ordering` with the diagonal blocks kept as pivots
  /// (b² times smaller than the scalar graph); the factor is a block
  /// up-looking LU with dense b x b kernels, partial pivoting inside each
  /// pivot block and its explicit inverse (<gtlu/block_sparse.hpp>
  /// and sparse_lu_block.cpp for the literature).  A pivot block failing
  /// the `pivot_mode` test, κ1(D) > `block_cond_limit`, or growth above
  /// `growth_limit` hands the matrix to the scalar threshold LU
  /// (`threshold_u`, on the block order expanded: pivoting across
  /// blocks), counted in `NumericStats::block_fallbacks`; a structurally
  /// absent diagonal block takes the threshold path from `analyze` on.
  /// Entries of a block missing from the pattern are explicit zeros.
  /// Values stay in the scalar CSC order (`factor(values)` as ever).
  /// Requirements (`invalid` otherwise): b in [2, 64] dividing n,
  /// `pivoting` static_order, no `block_pivot_starts` (b = 2 subsumes
  /// uniform pairs: every 2x2 diagonal block is a pivot), no
  /// `pivot_perturbation`, `scaling` none.  0 (default): off.
  Index block_size {0};
  /// Builtin, block path with variable block sizes: the n_blocks + 1
  /// block starts (0 = first, n = last, sizes 1 to 64).  Exclusive with
  /// `block_size`; same rules.  Empty (default): off.
  std::vector<Index> block_partition {};
  /// Builtin, block path: the largest κ1 = ‖D‖1 ‖D^-1‖1 of a pivot block
  /// (after the updates) taken as a block pivot; above it the factor
  /// falls back to scalar threshold pivoting.  Finite, >= 1.
  double block_cond_limit {1e10};
  /// Builtin, threshold pivoting (`Pivoting::threshold` and the
  /// fallback) with `threshold_u` < 1: a factor that fails with
  /// `tiny_pivot` or `growth` is retried once with u = 1 (classic
  /// partial pivoting).  Multipliers up to 1/u can compound: on cyclic
  /// matrices (a circulant's real 2n form in a ring order) the elements
  /// of U grow by 1e15 at u = 0.1 and by 1.2 at u = 1.  The retry's pivots
  /// are kept for the refactors.  `NumericStats::last_threshold_retry` /
  /// `threshold_retries`.  false: the failure is returned, as before.
  /// Appended (ABI: the fields above keep their offsets).
  bool threshold_retry_partial {true};

  [[nodiscard]] bool operator==(const Options&) const = default;
};

/// The immutable, shareable analysis of one pattern.
class Symbolic
{
public:
  struct Ops;  ///< backend function table (sparse_lu_backend.hpp)

  /// Frees a backend's symbolic handle through its table.
  struct SymbolicDeleter
  {
    const Ops* ops {nullptr};
    void operator()(void* handle) const noexcept;
  };
  /// Frees a backend's numeric handle through its table.
  struct NumericDeleter
  {
    const Ops* ops {nullptr};
    void operator()(void* handle) const noexcept;
  };

  Symbolic(Backend backend,
           Pattern pattern,
           const Ops* ops,
           void* handle,
           Options opts) noexcept;
  Symbolic(const Symbolic&) = delete;  // shared read-only through SymbolicPtr;
                                       // the backend handle is unique
  Symbolic& operator=(const Symbolic&) =
      delete;  // shared read-only through SymbolicPtr; the backend handle is
               // unique
  Symbolic(Symbolic&&) =
      delete;  // immutable after analyze and shared by address (SymbolicPtr)
  Symbolic& operator=(Symbolic&&) =
      delete;  // immutable after analyze and shared by address (SymbolicPtr)
  ~Symbolic() = default;  // the handle frees itself (SymbolicDeleter)

  [[nodiscard]] Backend backend() const noexcept { return m_backend_; }
  [[nodiscard]] const Pattern& pattern() const noexcept { return m_pattern_; }
  [[nodiscard]] const Options& options() const noexcept { return m_opts_; }
  /// Bytes of the backend's symbolic object (ordering, etree, ...).
  [[nodiscard]] std::size_t memory_bytes() const noexcept;
  [[nodiscard]] const Ops* ops() const noexcept { return m_ops_; }
  [[nodiscard]] const void* handle() const noexcept { return m_handle_.get(); }

private:
  Backend m_backend_;
  Pattern m_pattern_;
  const Ops* m_ops_;
  /// freed through `m_ops_` (an external table stays valid for the
  /// whole process, see `ExternalBackendProbe`)
  std::unique_ptr<void, SymbolicDeleter> m_handle_;
  Options m_opts_;
};

using SymbolicPtr = std::shared_ptr<const Symbolic>;

/// The structural rank of a pattern: the size of a maximum transversal
/// (a maximum matching of rows to columns over the entries, explicit
/// zeros included), and the rows / columns no maximum matching covers
/// (ascending; one maximum matching's, so a valid diagnosis: no value
/// can make A nonsingular while those stay as they are).
struct StructuralRank
{
  Index rank {0};
  std::vector<Index> unmatched_rows {};
  std::vector<Index> unmatched_cols {};
};

/// The structural rank of `p` (Duff's MC21: depth-first augmenting
/// paths with the cheap-assignment lookahead; O(nnz) when the diagonal
/// is full, O(n·nnz) at worst).  `p` must be well formed (see `analyze`).
[[nodiscard]] StructuralRank structural_rank(const Pattern& p);

/// Analyse `pattern` with `backend`.  `invalid` for a malformed pattern
/// or `opts` (pivot_tolerance not finite or < 0; growth_limit not 0 and
/// not >= 1).  `singular` for a structurally singular pattern (no values
/// make it nonsingular: an empty row or column, or a structural rank
/// below n), every backend: the message names the structural rank and
/// the first unmatched rows and columns (`structural_rank` lists all),
/// `Error::col` the first unmatched column.  See "Singular input" in
/// README.md for what factor, refactor and solve return.
[[nodiscard]] Expected<SymbolicPtr> analyze(Backend backend,
                                            Pattern pattern,
                                            const Options& opts = {});

/// A thread-safe store of analysed patterns: pool tasks that meet the
/// same pattern share one read-only `Symbolic` (one analysis, one copy
/// of the ordering) and keep their own `Numeric`.  A lookup locks a
/// mutex once and compares patterns (O(nnz)); it is meant for structure
/// changes, not for every factor.  At most `capacity` entries are kept
/// (later patterns are analysed but not stored).  The analysis is
/// deterministic, so which task stored an entry does not matter.
class SymbolicCache
{
public:
  explicit SymbolicCache(std::size_t capacity = 64)
      : m_capacity_(capacity)
  {
  }
  [[nodiscard]] Expected<SymbolicPtr> get(Backend backend,
                                          const Pattern& pattern,
                                          const Options& opts = {});
  [[nodiscard]] std::size_t size() const;
  [[nodiscard]] std::int32_t hits() const;

private:
  struct Item
  {
    std::uint64_t key;  ///< hash of (backend, options, pattern)
    SymbolicPtr symbolic;
  };
  mutable std::mutex m_mutex_;
  std::vector<Item> m_items_;
  std::size_t m_capacity_;
  std::int32_t m_hits_ {0};
};

struct NumericStats
{
  std::int32_t factors {0};  ///< factor (with pivoting) calls
  std::int32_t refactors {0};  ///< refactor (same pivots) calls
  std::int32_t solves {0};  ///< triangular solves (refinement included)
  double factor_seconds {0.0};  ///< factor + refactor (`profile` only)
  double solve_seconds {0.0};  ///< (`profile` only)
  /// Refinement (`Options::refine_max_iter` > 0): solves that refined,
  /// corrections over all of them, and of the last refined solve the
  /// corrections tried, berr of the plain solve and berr returned
  /// (-1: no refined solve yet).
  std::int32_t refined_solves {0};
  std::int32_t refine_steps {0};
  std::int32_t last_refine_steps {0};
  double last_berr_initial {-1.0};
  double last_berr {-1.0};
  /// `Options::pivot_perturbation` (builtin): pivots perturbed by the
  /// last factor / refactor, and over all of them.
  std::int32_t last_perturbations {0};
  std::int32_t perturbations {0};
  /// `Options::block_pivot_starts` (builtin): 2x2 block pivots used by
  /// the last factor / refactor, and over all of them.
  std::int32_t last_block_pivots {0};
  std::int32_t block_pivots {0};
  /// Element growth of the builtin factors, computed from the row maxima
  /// the pivot tests already take (no extra pass, no memory): whenever
  /// `pivot_mode` is relative or `growth_limit` > 0 (the defaults), else
  /// -1.  `last_growth` = max|U| / max|A| (U with its diagonal; a 2x2
  /// block counts its four entries), also for a factor that fails its
  /// growth test, -1 for one that fails a pivot first; `max_growth` the
  /// largest over all factors; `last_row_growth` = max_k max(|d_k|,
  /// max_j |u_kj|) / max_j |a_kj| (row-scale invariant, as the pivot
  /// test) at row `last_row_growth_row`.  A diagonal matrix gives 1.
  double last_growth {-1.0};
  double max_growth {-1.0};
  double last_row_growth {-1.0};
  Index last_row_growth_row {-1};
  /// Builtin: min_k |d_k| / max_k |d_k| of the last successful factor
  /// (the pivots of the scaled matrix with `Scaling::max`), a free
  /// first warning of ill-conditioning (KLU's rcond); -1 before one.
  double last_pivot_ratio {-1.0};
  /// `Pivoting::threshold`: pivots of the last `factor` taken off the
  /// preferred row (the diagonal / the BTF matching), the BTF blocks and
  /// the largest one (natural order: 1 block of n).
  Index last_off_preferred {0};
  Index btf_blocks {0};
  Index btf_largest_block {0};
  /// `Numeric::condest`: the last 1-norm condition estimate, -1 none.
  double last_condest {-1.0};
  /// `Options::threshold_fallback`: 1 when the last factor / refactor
  /// re-pivoted with threshold pivoting, and the count over all of them.
  std::int32_t last_threshold_fallback {0};
  std::int32_t threshold_fallbacks {0};
  /// `Options::condition_ice` (builtin): of the last successful factor /
  /// refactor, Bischof's ICE estimate of κ2(U) (U with its diagonal) and
  /// κ2(L) (unit lower), each a lower bound of the factor's κ2 (the
  /// scaled matrix's factors with `Scaling::max`), and the hint
  /// max(ICE(U), ICE(L), 1 / last_pivot_ratio), an estimate of the order
  /// of magnitude of κ2(A) that sits low: on 97 real matrices (T1 of
  /// `gtlu_bench --cond`: AC Jacobians, PTDF B, DAE Newton, LP bases,
  /// KKT) median 0.28x, worst 0.002x, 15 % more than 10x low; on the T2
  /// gallery median 0.5x, 3 % more than 10x off (low by ~n on matrices
  /// like the 1-D Laplacian whose κ comes from the product of two
  /// moderately conditioned factors); -1 none.  Monitoring rule: run a
  /// real estimate (`gtlu::condest`, block t = 2) when
  /// 10 · last_kappa_hint exceeds the alarm threshold; the factor 10
  /// covers 85 % of the real matrices, the estimate settles the rest.
  /// 1 / `last_pivot_ratio` = max|u_kk| / min|u_kk| is itself a free
  /// lower bound of κ2(U).
  double last_ice_kappa_u {-1.0};
  double last_ice_kappa_l {-1.0};
  double last_kappa_hint {-1.0};
  /// `Options::max_threads` > 1: the threads of the last factor /
  /// refactor (1: the serial kernel ran: below the cutoff, threshold
  /// pivoting, or one thread available), the factors that ran parallel,
  /// and the last schedule's work (multiply-adds plus entries moved) and
  /// critical path in the same units (work / critical = the available
  /// parallelism), 0 before one.
  std::int32_t last_threads {1};
  std::int32_t parallel_factors {0};
  double last_parallel_work {0.0};
  double last_parallel_critical {0.0};
  /// Block path (`Options::block_size` / `block_partition`): 1 when the
  /// last factor fell back from the block LU to scalar threshold
  /// pivoting (also counted in `threshold_fallbacks`), the count over
  /// all factors, the pivot block (block order) that failed (-1 none),
  /// and the largest κ1 of a pivot block of the last block factor (-1
  /// none).
  std::int32_t last_block_fallback {0};
  std::int32_t block_fallbacks {0};
  Index last_block_fallback_block {-1};
  double last_block_cond {-1.0};
  /// `Options::threshold_retry_partial`: 1 when the last factor was
  /// redone with u = 1, and the count over all of them.
  std::int32_t last_threshold_retry {0};
  std::int32_t threshold_retries {0};
  // appended fields (ABI: the fields above keep their offsets)
  /// `Numeric::solve_sparse` / `solve_sparse_transpose` (builtin scalar
  /// factors): solves run by the hypersparse reach sweeps, total nodes
  /// visited by their graph searches, and sparse solves that used the
  /// dense sweep instead (right-hand side denser than n / 8, or a reach
  /// larger than the search budget).
  std::int64_t hyper_solves {0};
  std::int64_t hyper_reach_nodes {0};
  std::int64_t hyper_dense_fallbacks {0};
  /// Refined solves (`Options::refine_max_iter` > 0) that needed no
  /// correction step: either their exact backward error (computed on
  /// the touched rows only in `solve_sparse(values, ...)`) was already
  /// <= refine_tol, or (dense solve with n <= 64 on a healthy builtin
  /// factor: growth in [0, 10], last_pivot_ratio >= 1e-6, no perturbed
  /// pivots) reading every row once gave berr <= refine_tol / 4 and
  /// skipped the refinement loop.
  std::int64_t skipped_refinements {0};
};

struct LowRankOptions;
class LowRankUpdate;

/// Per-thread numeric factors of one `Symbolic`.
class Numeric
{
public:
  /// Rule of zero: the numeric handle is a unique_ptr freed through the
  /// backend table; a moved-from Numeric has no symbolic and no handle
  /// (`factored()` false, every call `invalid`).  Self move-assignment
  /// keeps the state.
  explicit Numeric(SymbolicPtr symbolic) noexcept;

  /// Factor with pivoting; `values` in the pattern's CSC order.
  [[nodiscard]] Expected<> factor(std::span<const double> values);
  /// Refactor with the pivot sequence of the last `factor` (a `factor`
  /// when there is none).  Returns `singular` / `tiny_pivot` when that
  /// sequence no longer fits: the caller calls `factor`.
  [[nodiscard]] Expected<> refactor(std::span<const double> values);
  /// Solve A x = rhs in place.  A NaN / Inf in `rhs` is refused
  /// (`invalid_value`, rhs unchanged) and a solution that came out
  /// non-finite (overflow) is reported (`failed`, rhs holds it): a solve
  /// never returns ok with a non-finite x.  Both checks are O(n) scans,
  /// for every solve entry point (transpose, refined) and backend.
  [[nodiscard]] Expected<> solve(std::span<double> rhs);
  /// Solve A^T x = rhs in place, on the factors of the last `factor` /
  /// `refactor`: the transposed triangular sweeps (U^T, then L^T) with
  /// the row / column permutations applied in reverse.  O(nnz(L + U)),
  /// no factor, no allocation (the builtin backend and KLU; SuperLU uses
  /// the workspace of `solve`).  For condition estimators (Hager–Higham
  /// needs A^-T), adjoints and sensitivities.  Backends: builtin, KLU
  /// (klu_tsolve), SuperLU (its own transposed supernodal sweep); Eigen
  /// returns `unavailable`.  Counted in `NumericStats::solves`; same
  /// threading contract as `solve` (the Numeric's own thread).
  [[nodiscard]] Expected<> solve_transpose(std::span<double> rhs);
  /// Solve A x = rhs in place with the iterative refinement of
  /// `Options::refine_max_iter` against A = `values` (the pattern's CSC
  /// order; normally the values of the last factor, or a newer matrix of
  /// the same pattern, whose solution the stale factors then approach).
  /// Off (`refine_max_iter` 0): `solve(rhs)` bit for bit, `values` only
  /// checked for its size.  On: allocates its workspace (4 vectors of n)
  /// on the first call only; berr and the steps go to `stats()`.  For
  /// n <= 64 on a healthy builtin factor (growth in [0, 10],
  /// last_pivot_ratio >= 1e-6, no perturbed pivots), a single pass over
  /// all rows showing berr <= refine_tol / 4 returns without entering
  /// the refinement loop.
  [[nodiscard]] Expected<> solve(std::span<const double> values,
                                 std::span<double> rhs);
  /// A^T x = rhs with the same refinement (residual b − A^T x, berr with
  /// |A^T||x| + |b|); off: `solve_transpose(rhs)` bit for bit.
  [[nodiscard]] Expected<> solve_transpose(std::span<const double> values,
                                           std::span<double> rhs);
  /// Sparse-right-hand-side solve A x = rhs on the factors of the last
  /// `factor` / `refactor` (builtin scalar factors: static, threshold or
  /// scaled).  `nz` lists the positions of `rhs` that may be nonzero
  /// (each in [0, n), at most once; every other entry of `rhs` must be
  /// 0).  On the builtin backend, a sparse right-hand side (nz.size() <=
  /// n / 8) is solved by a reach on the transposed L / U graphs (FTRAN)
  /// or the row graphs of U / L (BTRAN), then sweeps only the reached
  /// rows in ascending / descending index order: every nonzero entry is
  /// bit for bit identical to `solve` (exact zeros are +0.0).  When
  /// `out_nz` is non-empty it must have size >= n and receives the
  /// ascending nonzero positions of the solution in [0, count); it may
  /// alias `nz`.  Finiteness (NaN / Inf) is checked on the `nz` entries
  /// before touching `rhs` (refused as `invalid_value`, `rhs` unchanged)
  /// and on the solution entries (`failed` on overflow).  Other backends
  /// return `unavailable`.  Counted in `NumericStats::solves` and
  /// `hyper_solves`.
  [[nodiscard]] Expected<Index> solve_sparse(std::span<const Index> nz,
                                             std::span<double> rhs,
                                             std::span<Index> out_nz = {});
  /// A^T x = rhs with the same sparse-right-hand-side contract (`nz`
  /// indexes the columns of A).
  [[nodiscard]] Expected<Index> solve_sparse_transpose(
      std::span<const Index> nz,
      std::span<double> rhs,
      std::span<Index> out_nz = {});
  /// `solve_sparse` with the iterative refinement of
  /// `Options::refine_max_iter` against A = `values` (off: `solve_sparse`
  /// directly).  The componentwise backward error is accumulated exactly
  /// on only the rows touched by `nz` and the nonzero columns of `x`
  /// (all other rows have r_i = den_i = 0), so no O(n) or O(nnz) matvec
  /// runs unless a correction with berr > refine_tol is needed.
  [[nodiscard]] Expected<Index> solve_sparse(std::span<const double> values,
                                             std::span<const Index> nz,
                                             std::span<double> rhs,
                                             std::span<Index> out_nz = {});
  /// `solve_sparse_transpose` with iterative refinement against A.
  [[nodiscard]] Expected<Index> solve_sparse_transpose(
      std::span<const double> values,
      std::span<const Index> nz,
      std::span<double> rhs,
      std::span<Index> out_nz = {});
  /// Estimate of the 1-norm condition number κ1(A) = ‖A‖1 ‖A^-1‖1 on
  /// the factors of the last factor / refactor of A = `values`: Hager's
  /// method with Higham's safeguards and extra test vector (Hager 1984;
  /// Higham, ACM TOMS 14, 1988), `gtlu::condest` with
  /// `NormEstimator::hager`: at most 5 solve + transpose-solve pairs and
  /// one extra solve, usually 2-3 pairs.  A lower bound of κ1, almost
  /// always within a factor 3; 1 / κ1 is the rcond; +Inf when a solve
  /// fails.  Needs `solve_transpose` (Eigen: `unavailable`).  Allocates
  /// a few vectors of n; the result also goes to
  /// `stats().last_condest`.  Not on any default path.  The other
  /// estimators (block 1-norm, κ∞, κ2, Skeel, mixed, componentwise,
  /// forward error bounds): <gtlu/condition.hpp>.
  [[nodiscard]] Expected<double> condest(std::span<const double> values);

  /// The executor of the parallel factor (`Options::max_threads` > 1;
  /// nullptr: `shared_thread_pool()`).  Shared ownership: the executor
  /// outlives every factor that uses it.  Not thread-safe against a
  /// concurrent factor of this Numeric (same contract as `factor`).
  void set_executor(std::shared_ptr<Executor> executor) noexcept;
  [[nodiscard]] const std::shared_ptr<Executor>& executor() const noexcept
  {
    return m_executor_;
  }

  [[nodiscard]] bool factored() const noexcept
  {
    return m_factored_ && m_handle_ != nullptr;
  }
  /// Bytes of the factors and every workspace of this object.
  [[nodiscard]] std::size_t memory_bytes() const noexcept;
  /// nnz(L + U) (the diagonal counted once).
  [[nodiscard]] std::size_t fill_nnz() const noexcept;
  [[nodiscard]] const NumericStats& stats() const noexcept { return m_stats_; }
  [[nodiscard]] const SymbolicPtr& symbolic() const noexcept
  {
    return m_symbolic_;
  }
  /// A' = A + U V^T solved on these factors without a refactor
  /// (Sherman–Morrison–Woodbury; <gtlu/low_rank.hpp>, include it to call
  /// these): U and V n x r column major, 1 <= r <= 8.  Builtin backend.
  [[nodiscard]] Expected<LowRankUpdate> prepare_update(
      std::span<const double> u, std::span<const double> v, Index r) const;
  [[nodiscard]] Expected<LowRankUpdate> prepare_update(
      std::span<const double> u,
      std::span<const double> v,
      Index r,
      const LowRankOptions& opts) const;
  /// The backend's numeric object (nullptr before the first factor), for
  /// the kernels built on the factors (`detail::builtin_factor_view`).
  [[nodiscard]] const void* handle() const noexcept { return m_handle_.get(); }
  /// Factors and refactors so far (failed ones included): changes with
  /// every call that may rewrite the factors, so an object built on them
  /// (`MultiSolver`, `LowRankUpdate`) can tell that they are stale.
  [[nodiscard]] std::int64_t factor_generation() const noexcept
  {
    return static_cast<std::int64_t>(m_stats_.factors) + m_stats_.refactors;
  }

private:
  /// One triangular solve (A or A^T) through the backend table: counted
  /// and timed, no argument checks (the callers made them).
  [[nodiscard]] Status raw_solve(std::span<double> rhs, bool transpose);
  /// The builtin backend's per-factor counters into `m_stats_`.
  void note_builtin_factor() noexcept;
  /// Hand `m_executor_` to the builtin parallel kernel (no-op otherwise).
  void apply_executor() noexcept;
  [[nodiscard]] Expected<> refined_solve(std::span<const double> values,
                                         std::span<double> rhs,
                                         bool transpose);
  [[nodiscard]] Expected<Index> sparse_solve_impl(std::span<const Index> nz,
                                                  std::span<double> rhs,
                                                  std::span<Index> out_nz,
                                                  bool transpose);
  [[nodiscard]] Expected<Index> refined_sparse_solve(
      std::span<const double> values,
      std::span<const Index> nz,
      std::span<double> rhs,
      std::span<Index> out_nz,
      bool transpose);

  /// declared before m_handle_: the numeric object is freed first
  SymbolicPtr m_symbolic_;
  std::unique_ptr<void, Symbolic::NumericDeleter> m_handle_;
  bool m_factored_ {false};
  NumericStats m_stats_ {};
  /// refinement workspace (b, r, |A||x| + |b|, the previous x): sized
  /// on the first refined solve
  std::vector<double> m_ref_b_ {}, m_ref_r_ {}, m_ref_den_ {}, m_ref_x_ {},
      m_ref_amax_ {};
  std::shared_ptr<Executor> m_executor_ {};
};

/// y = A x, or y = A^T x with `transpose`, A = `values` in the CSC order
/// of `p`.  Sizes: values nnz, x and y n (unchecked: the caller's).
void multiply(const Pattern& p,
              std::span<const double> values,
              std::span<const double> x,
              std::span<double> y,
              bool transpose = false) noexcept;

/// The componentwise backward error of x as a solution of A x = b (A^T x
/// = b with `transpose`): max_i |b − A x|_i / (|A||x| + |b|)_i (Oettli–
/// Prager), 0/0 read as 0, a nonzero residual over a zero denominator or
/// any NaN / Inf as +Inf.  Allocates two vectors of n; nullopt on a size
/// mismatch.
[[nodiscard]] std::optional<double> backward_error(
    const Pattern& p,
    std::span<const double> values,
    std::span<const double> x,
    std::span<const double> b,
    bool transpose = false);

/// A fill-reducing symmetric order for the static order (`Pivoting::
/// static_order`): the approximate minimum-degree order of the graph of
/// A + A^T (the diagonal ignored), the algorithm of `Ordering::btf_amd`
/// on the whole matrix, no BTF and no matching.  `perm[k]` is the row /
/// column of A placed at position k: factor P A P^T, P A P^T (i, j) =
/// A(perm[i], perm[j]).  For a caller whose pivots stay on the diagonal
/// (an AC Jacobian, a DAE Newton matrix with its own pairing), instead
/// of an order of its own.  `invalid` on a malformed pattern,
/// `out_of_memory`.  Deterministic.
[[nodiscard]] Expected<std::vector<Index>> amd_order(const Pattern& p);

struct BackendInfo
{
  Backend backend {Backend::builtin};
  bool available {false};
  std::string version {};  ///< library version, when known
  std::string license {};
  std::string location {};  ///< "compiled in" / the host's plugin path
  std::string note {};  ///< why it is unavailable
};

/// Every backend, available or not, in enum order.  By value: the
/// external backends are asked for at the first lookup after a probe is
/// installed (`set_external_backend_probe`), so the list may grow.
[[nodiscard]] std::vector<BackendInfo> available_backends();
[[nodiscard]] bool is_available(Backend b);
/// The registry entry of `b`; a value outside the enum (a cast from an
/// untrusted integer) gets an unavailable "unknown backend" entry.
[[nodiscard]] BackendInfo backend_info(Backend b);

/// What a host hands over for an external backend (`Backend::klu`,
/// `Backend::superlu`): its table, nullptr when it has none, and the
/// registry entry (`version`, `location`; `note` = why it is missing).
/// `info.backend` and `info.available` are set by the registry.
struct ExternalBackend
{
  const Symbolic::Ops* ops {nullptr};
  BackendInfo info {};
};

/// The host's loader of the external backends: called with `klu` or
/// `superlu`, at most once per backend and process, at the first
/// registry lookup of that backend (`analyze`, `SymbolicCache::get`,
/// `is_available`, `backend_info`, `available_backends`) after the probe
/// is installed, under the registry's mutex (it must not call back into
/// the registry).  A table it returns must stay valid for the whole
/// process (never unloaded), carry `abi == k_backend_abi` and the
/// backend asked for; otherwise the backend is reported unavailable.
using ExternalBackendProbe = ExternalBackend (*)(Backend b);

/// Install the probe (nullptr: none).  Before it, the external backends
/// are unavailable and nothing is cached, so a probe installed later is
/// still asked; a backend once probed keeps its answer.  Thread-safe.
void set_external_backend_probe(ExternalBackendProbe probe) noexcept;

/// The library version, "0.1.0".
[[nodiscard]] std::string_view version() noexcept;

/// The `auto` rule: the backend for an n x n system solved by
/// `threads` concurrent tasks, among the available ones.
[[nodiscard]] Backend choose_auto(Index n, int threads);

}  // namespace gtlu
