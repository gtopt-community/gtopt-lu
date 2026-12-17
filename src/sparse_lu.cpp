// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_lu.cpp
 * @brief     Sparse LU layer: facade, builtin backend, backend registry
 * @date      Sun Nov 29 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtlu/condition.hpp>
#include <gtlu/executor.hpp>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>

#include "sparse_internal.hpp"
#include "sparse_lu_block.hpp"
#include "sparse_lu_builtin.hpp"
#include "sparse_lu_rows.hpp"

namespace gtlu
{

std::string_view backend_name(Backend b) noexcept
{
  switch (b) {
    case Backend::builtin:
      return "builtin";
    case Backend::klu:
      return "klu";
    case Backend::eigen:
      return "eigen";
    case Backend::superlu:
      return "superlu";
  }
  return "?";
}

namespace
{
[[nodiscard]] constexpr char to_lower_char(char c) noexcept
{
  if (c >= 'A' && c <= 'Z') {
    return static_cast<char>(c + ('a' - 'A'));
  }
  return c;
}

/// `text` equals the lowercase `name` up to ASCII case.  Locale-free
/// (std::tolower depends on the C locale) and allocation-free.
[[nodiscard]] constexpr bool ascii_iequals(std::string_view text,
                                           std::string_view name) noexcept
{
  return std::ranges::equal(
      text, name, [](char a, char b) { return to_lower_char(a) == b; });
}
}  // namespace

std::optional<Backend> parse_backend(std::string_view name) noexcept
{
  for (const auto b :
       {
           Backend::builtin,
           Backend::klu,
           Backend::eigen,
           Backend::superlu,
       })
  {
    if (ascii_iequals(name, backend_name(b))) {
      return b;
    }
  }
  return std::nullopt;
}

std::string_view pivot_mode_name(PivotMode m) noexcept
{
  switch (m) {
    case PivotMode::relative:
      return "relative";
    case PivotMode::absolute:
      return "absolute";
  }
  return "?";
}

std::optional<PivotMode> parse_pivot_mode(std::string_view name) noexcept
{
  for (const auto m : {PivotMode::relative, PivotMode::absolute}) {
    if (ascii_iequals(name, pivot_mode_name(m))) {
      return m;
    }
  }
  return std::nullopt;
}

std::string_view berr_mode_name(BerrMode m) noexcept
{
  switch (m) {
    case BerrMode::arioli_demmel_duff:
      return "arioli_demmel_duff";
    case BerrMode::componentwise:
      return "componentwise";
  }
  return "?";
}

std::optional<BerrMode> parse_berr_mode(std::string_view name) noexcept
{
  for (const auto m : {BerrMode::arioli_demmel_duff, BerrMode::componentwise}) {
    if (ascii_iequals(name, berr_mode_name(m))) {
      return m;
    }
  }
  return std::nullopt;
}

std::string_view pivoting_name(Pivoting p) noexcept
{
  switch (p) {
    case Pivoting::static_order:
      return "static_order";
    case Pivoting::threshold:
      return "threshold";
  }
  return "?";
}

std::string_view ordering_name(Ordering o) noexcept
{
  switch (o) {
    case Ordering::natural:
      return "natural";
    case Ordering::btf:
      return "btf";
    case Ordering::btf_md:
      return "btf_md";
    case Ordering::btf_amd:
      return "btf_amd";
  }
  return "?";
}

std::string_view scaling_name(Scaling s) noexcept
{
  switch (s) {
    case Scaling::none:
      return "none";
    case Scaling::max:
      return "max";
  }
  return "?";
}

std::optional<Pivoting> parse_pivoting(std::string_view name) noexcept
{
  for (const auto p : {Pivoting::static_order, Pivoting::threshold}) {
    if (ascii_iequals(name, pivoting_name(p))) {
      return p;
    }
  }
  return std::nullopt;
}

std::optional<Ordering> parse_ordering(std::string_view name) noexcept
{
  for (const auto o :
       {Ordering::natural, Ordering::btf, Ordering::btf_md, Ordering::btf_amd})
  {
    if (ascii_iequals(name, ordering_name(o))) {
      return o;
    }
  }
  return std::nullopt;
}

std::optional<Scaling> parse_scaling(std::string_view name) noexcept
{
  for (const auto v : {Scaling::none, Scaling::max}) {
    if (ascii_iequals(name, scaling_name(v))) {
      return v;
    }
  }
  return std::nullopt;
}

Pattern detail::finish_pattern(Index n,
                               ISpan<const RawEntry> entries,
                               IndexVector<Index>& slot)
{
  Pattern p;
  p.n = n;
  // m <= INT32_MAX: `add` throws std::length_error past it (IndexVector)
  const Index m = entries.size();
  // An entry outside [0, n) x [0, n) or n outside [0, INT32_MAX): no CSC
  // is built (it would index out of bounds); the empty col_ptr makes
  // `analyze` return `invalid`, every slot is -1.
  const bool in_range =
      n >= 0 && n < std::numeric_limits<Index>::max()
      && std::ranges::all_of(
          entries,
          [&](const RawEntry& e)
          { return e.row >= 0 && e.row < n && e.col >= 0 && e.col < n; });
  if (!in_range) {
    slot.assign(m, -1);
    return p;
  }
  // sort the entry indices by (col, row), merge duplicates.  Two
  // counting-sort passes (LSD: by row, then stably by column) give the
  // order of a stable comparison sort by (col, row), ties in `add`
  // order, in O(m + n) instead of O(m log m).
  IndexVector<Index> idx(m);
  {
    IndexVector<Index> by_row(m);
    IndexVector<Index> start(n + 1);
    const auto pass = [&](auto key, const auto& in, IndexVector<Index>& out)
    {
      std::ranges::fill(start, Index {0});
      for (const Index k : in) {
        ++start[key(entries[k]) + 1];
      }
      std::partial_sum(start.begin(), start.end(), start.begin());
      for (const Index k : in) {
        out[start[key(entries[k])]++] = k;
      }
    };
    pass([](const RawEntry& e) { return e.row; }, indices(entries), by_row);
    pass([](const RawEntry& e) { return e.col; }, by_row, idx);
  }
  slot.assign(m, -1);
  p.col_ptr.assign(n + 1, 0);
  p.row_idx.reserve(m);
  Index nnz = 0;
  Index last_row = -1;
  Index last_col = -1;
  for (const Index k : idx) {
    const auto& e = entries[k];
    if (e.row != last_row || e.col != last_col) {
      p.row_idx.push_back(e.row);
      ++nnz;
      ++p.col_ptr[e.col + 1];
      last_row = e.row;
      last_col = e.col;
    }
    slot[k] = nnz - 1;
  }
  std::partial_sum(p.col_ptr.begin(), p.col_ptr.end(), p.col_ptr.begin());
  return p;
}

// --------------------------------------------------------------------
// builtin backend: static pivot order (the caller's), up-looking LU
// with the row patterns of L and U computed once by `analyze`.
// --------------------------------------------------------------------
namespace
{

/// The symbolic structure (src/sparse_lu_builtin.hpp): shared with the
/// complex numeric object, which factors on the same analysis.
using detail::BuiltinSymbolic;

struct ParallelRowsDeleter
{
  void operator()(detail::ParallelRows* p) const noexcept
  {
    detail::free_parallel_rows(p);
  }
};

struct BuiltinNumeric
{
  // members by alignment (containers / pointers, doubles, 64-bit, int32s,
  // flags): no padding
  IndexVector<double> l, u, d, w;
  /// 2x2 block pivots of the last factor (sized n only when pairs are
  /// declared): blk[k] = 1 when (k, k+1) is a block pivot, its
  /// off-diagonals B01 / B10 (d[k], d[k+1] hold B00 / B11; the U slot of
  /// B01 and the L slot of B10 hold 0)
  IndexVector<char> blk {};
  IndexVector<double> b01 {}, b10 {};
  /// Options::pivoting threshold: the pivots, the structure of P A Q and
  /// the Gilbert–Peierls workspace; `tf_valid` once a factor succeeded
  /// (a refactor then runs the static kernel on `rows`)
  detail::ThresholdLu tf {};
  detail::BuiltinRows rows {};
  /// Options::scaling max: r / c by row / column of A, rs / cs by pivot
  /// position (rs[k] = r[prow[k]], cs[k] = c[q[k]]); 1 without scaling.
  /// `tmp` is the solve's permuted right-hand side.
  IndexVector<double> r {}, c {}, rs {}, cs {}, tmp {};
  /// Options::condition_ice: the ICE workspace (n), empty when off
  std::vector<double> ice {};
  /// Options::max_threads > 1: the parallel kernel's state
  /// (sparse_lu_parallel.cpp), nullptr otherwise; `rows_gen` counts the
  /// threshold factors (each one may change `rows`)
  std::unique_ptr<detail::ParallelRows, ParallelRowsDeleter> par {};
  /// the block path (BuiltinSymbolic::block): its factors; whether the
  /// last factor handed the matrix to the threshold fallback (a pivot
  /// block singular / ill-conditioned, or growth) is `block_fell_back`,
  /// at which block (block order) `block_fail`, and the largest κ1 of a
  /// pivot block `block_cond`
  std::unique_ptr<detail::BlockNumeric> block {};
  double tol {1e-12};
  double growth_limit {0.0};  ///< 0 = off
  /// Element growth of the last factor (NumericStats::last_growth, ...):
  /// max|U| / max|A| (U with its diagonal), and the largest per-row
  /// ratio max(|d_k|, max_j |u_kj|) / max_j |a_kj| with its row; -1 when
  /// not computed (`absolute` mode without growth_limit: no row maxima)
  /// or the factor failed before its end
  double growth {-1.0};
  double row_growth {-1.0};
  /// min |d_k| / max |d_k| of the last successful factor, -1 none
  double pivot_ratio {-1.0};
  double block_cond {-1.0};  ///< the block path, see `block` above
  double u_threshold {0.1};
  std::uint64_t rows_gen {0};
  /// Options::pivot_perturbation / perturbation_limit
  std::int32_t perturb_limit {0};
  std::int32_t perturbations {0};  ///< of the last factor
  std::int32_t nblocks {0};
  Index row_growth_row {-1};
  Index block_fail {-1};  ///< the block path, see `block` above
  PivotMode mode {PivotMode::relative};
  bool perturb {false};
  /// `threshold`: the factors held are threshold ones (P A Q, `rows`);
  /// `threshold_mode`: Pivoting::threshold configured; `fallback`:
  /// Options::threshold_fallback; `fell_back`: the last factor did
  bool threshold {false};
  bool threshold_mode {false};
  bool fallback {false};
  bool fell_back {false};
  bool block_fell_back {false};  ///< the block path, see `block` above
  bool row_test {false};  ///< Options::threshold_row_test
  /// Options::threshold_retry_partial; `retried`: the last factor did
  bool retry_partial {true};
  bool retried {false};
  bool tf_valid {false};
  bool scaled {false};
  /// Hypersparse right-hand sides (`Numeric::solve_sparse`, n >= 64):
  /// dense value workspace (all zero between solves), DFS stamp marks,
  /// stack, per-frame edge cursor, finish-order list, and the inverse of
  /// `order.q` (column of A -> pivot position) for threshold factors.
  IndexVector<double> hs_x {};
  IndexVector<std::uint32_t> hs_mark {};
  IndexVector<Index> hs_seeds {}, hs_stack {}, hs_iter {}, hs_topo {},
      hs_qinv {};
  /// Transposed sparsity graphs of L and U, built after each scalar
  /// factor / refactor for the reach searches of `solve_sparse` FTRAN:
  /// column j of L lists rows i > j; column j of U lists rows i < j.
  /// Built on demand by the first hypersparse solve after a factor /
  /// refactor (`lt_valid`), so callers that never call `solve_sparse`
  /// (the DAE integrators, AC Newton) never pay for them.
  IndexVector<Index> lt_ptr {}, lt_col {}, ut_ptr {}, ut_col {};
  std::uint32_t hs_stamp {0};
  bool lt_valid {false};
};

/// The growth record of a factor: the totals and the worst row.
struct GrowthTrack
{
  double a_max {0.0};  ///< max |A|
  double u_max {0.0};  ///< max |U|, diagonal included
  Index u_arg {0};  ///< row of u_max
  double row_max {-1.0};  ///< worst per-row ratio
  Index row_arg {-1};

  /// rows [i, i + 1 or i] with their largest |A| and |U| entries
  void add(Index i, double a_row, double u_row) noexcept
  {
    a_max = std::max(a_max, a_row);
    if (u_row > u_max) {
      u_max = u_row;
      u_arg = i;
    }
    if (a_row > 0.0) {
      if (const double r = u_row / a_row; r > row_max) {
        row_max = r;
        row_arg = i;
      }
    }
  }
  /// into `f` (the stats of the facade)
  void store(BuiltinNumeric& f) const noexcept
  {
    f.growth = a_max > 0.0 ? u_max / a_max : -1.0;
    f.row_growth = row_max;
    f.row_growth_row = row_arg;
  }
};

/// [[a, b], [c, d]] [x; y] = [r; s] by Gaussian elimination with
/// partial pivoting inside the 2x2 block; r, s become x, y.  The caller
/// made sure the block is nonsingular (its determinant test).
void solve2(
    double a, double b, double c, double d, double& r, double& s) noexcept
{
  if (std::abs(c) > std::abs(a)) {
    std::swap(a, c);
    std::swap(b, d);
    std::swap(r, s);
  }
  const double m = c / a;
  const double y = (s - (m * r)) / (d - (m * b));
  const double x = (r - (b * y)) / a;
  r = x;
  s = y;
}

/// sqrt(eps) = 2^-26 exactly: the static-pivot perturbation (Li & Demmel)
constexpr double k_sqrt_eps = 0x1p-26;

Status builtin_analyze(const Pattern& p,
                       // the static pivot order needs no pivot option at
                       // analyze; only the declared block pairs shape it
                       const Options& opts,
                       void** out,
                       Index* index) noexcept
{
  try {
    auto s = std::make_unique<BuiltinSymbolic>();
    s->n = p.n;
    s->pivoting = opts.pivoting;
    s->scaling = opts.scaling;
    if (opts.block_size > 1 || !opts.block_partition.empty()) {
      // the block path; the threshold factor (on the block order, or on
      // a scalar order when a diagonal block is absent) is its fallback
      s->pattern = p;
      s->fallback = true;
      s->static_ok = false;
      auto blk = std::make_shared<detail::BlockSymbolic>();
      const auto st = detail::block_analyze(p, opts, *blk, s->order, *index);
      if (st == Status::ok) {
        s->block = std::move(blk);
      } else if (st == Status::singular) {
        // a structurally zero pivot block: threshold factors only
        if (const auto st2 =
                detail::column_order(p, opts.ordering, s->order, *index);
            st2 != Status::ok)
        {
          return st2;
        }
        *index = -1;
      } else {
        return st;
      }
      *out = s.release();
      return Status::ok;
    }
    const bool thr = opts.pivoting == Pivoting::threshold;
    s->fallback = !thr && opts.threshold_fallback;
    if (thr || s->fallback || opts.scaling != Scaling::none) {
      s->pattern = p;
    }
    if (thr || s->fallback) {
      const auto st = detail::column_order(p, opts.ordering, s->order, *index);
      if (st != Status::ok) {
        return st;  // structurally singular: the static order is too
      }
      if (thr) {
        *out = s.release();
        return Status::ok;
      }
    }
    const std::span<const Index> starts {opts.block_pivot_starts};
    if (const auto st = detail::builtin_rows(
            p, std::numeric_limits<Index>::max(), *s, *index, starts);
        st != Status::ok)
    {
      if (!s->fallback || st != Status::singular) {
        return st;
      }
      // a structurally zero diagonal: threshold factors only
      s->static_ok = false;
      s->a_ptr.clear();
      s->a_col.clear();
      s->a_pos.clear();
      s->l_ptr.clear();
      s->l_col.clear();
      s->u_ptr.clear();
      s->u_col.clear();
      *index = -1;
      *out = s.release();
      return Status::ok;
    }
    if (!starts.empty()) {
      s->block_start.assign(p.n, 0);
      s->u01.assign(p.n, 0);
      s->l10.assign(p.n, 0);
      for (const Index k : starts) {
        s->block_start[k] = 1;
        s->u01[k] = static_cast<char>(s->u_ptr[k] < s->u_ptr[k + 1]
                                      && s->u_col[s->u_ptr[k]] == k + 1);
        s->l10[k] = static_cast<char>(s->l_ptr[k + 1] < s->l_ptr[k + 2]
                                      && s->l_col[s->l_ptr[k + 2] - 1] == k);
      }
    }
    *out = s.release();
    return Status::ok;
  } catch (const std::bad_alloc&) {
    return Status::out_of_memory;
  } catch (...) {
    return Status::failed;
  }
}

void builtin_free_symbolic(void* s) noexcept
{
  const std::unique_ptr<BuiltinSymbolic> own {static_cast<BuiltinSymbolic*>(s)};
}

std::size_t builtin_symbolic_bytes(const void* sp) noexcept
{
  const auto& s = *static_cast<const BuiltinSymbolic*>(sp);
  return sizeof(s)
      + (sizeof(Index)
         * (s.a_ptr.capacity() + s.a_col.capacity() + s.a_pos.capacity()
            + s.l_ptr.capacity() + s.l_col.capacity() + s.u_ptr.capacity()
            + s.u_col.capacity() + s.order.q.capacity()
            + s.order.prefer.capacity() + s.pattern.col_ptr.capacity()
            + s.pattern.row_idx.capacity()))
      + s.block_start.capacity() + s.u01.capacity() + s.l10.capacity()
      + (s.block ? detail::block_symbolic_bytes(*s.block) : 0);
}

Status builtin_create(  // the sizes come from the symbolic object
    const Pattern& /*p*/,
    const Options& opts,
    const void* sp,
    void** out) noexcept
{
  try {
    const auto& s = *static_cast<const BuiltinSymbolic*>(sp);
    auto num = std::make_unique<BuiltinNumeric>();
    num->l.assign(s.l_col.size(), 0.0);
    num->u.assign(s.u_col.size(), 0.0);
    num->d.assign(s.n, 0.0);
    num->w.assign(s.n, 0.0);
    num->tol = opts.pivot_tolerance;
    num->mode = opts.pivot_mode;
    num->growth_limit = opts.growth_limit;
    num->perturb = opts.pivot_perturbation;
    num->perturb_limit = opts.perturbation_limit;
    num->threshold_mode = s.pivoting == Pivoting::threshold;
    num->threshold = num->threshold_mode;
    num->fallback = s.fallback;
    num->u_threshold = opts.threshold_u;
    num->row_test = opts.threshold_row_test;
    num->retry_partial = opts.threshold_retry_partial;
    num->scaled = s.scaling != Scaling::none;
    if (num->threshold_mode || num->fallback || num->scaled) {
      num->r.assign(s.n, 1.0);
      num->c.assign(s.n, 1.0);
      num->rs.assign(s.n, 1.0);
      num->cs.assign(s.n, 1.0);
      num->tmp.assign(s.n, 0.0);
    }
    if (s.n >= 64) {
      num->hs_x.assign(s.n, 0.0);
      num->hs_mark.assign(s.n, 0);
      num->hs_seeds.resize(s.n);
      num->hs_stack.resize(s.n);
      num->hs_iter.resize(s.n);
      num->hs_topo.resize(s.n);
      if (num->threshold_mode || num->fallback) {
        num->hs_qinv.resize(s.n);
      }
    }
    if (opts.condition_ice) {
      num->ice.assign(static_cast<std::size_t>(s.n), 0.0);
    }
    // the 2x2 block kernel stays serial (its pairs couple two rows)
    if (s.block_start.empty()) {
      num->par.reset(detail::make_parallel_rows({
          .max_threads = opts.max_threads,
          .min_work = opts.parallel_min_work,
      }));
    }
    if (!s.block_start.empty()) {
      num->blk.assign(s.n, 0);
      num->b01.assign(s.n, 0.0);
      num->b10.assign(s.n, 0.0);
    }
    if (s.block) {
      num->block = std::make_unique<detail::BlockNumeric>();
      if (const auto st = detail::block_create(*s.block, opts, *num->block);
          st != Status::ok)
      {
        return st;
      }
    }
    *out = num.release();
    return Status::ok;
  } catch (const std::bad_alloc&) {
    return Status::out_of_memory;
  } catch (...) {
    // noexcept: any other exception (std::length_error from a size
    // past IndexVector's INT32_MAX, ...) must not reach std::terminate.
    // No test injects one: every size here comes from a symbolic that
    // `analyze` already built, so only bad_alloc is reachable.
    return Status::failed;
  }
}

// The pivot tests rely on strict IEEE 754 arithmetic: `v * 0.0` is NaN
// exactly when v is NaN or ±Inf, `x > tol` is false for a NaN x, and
// isfinite() is not folded to true.  -ffast-math / -ffinite-math-only
// let the compiler assume no NaN / Inf and drop all of it, silently
// accepting a non-finite factorisation.
static_assert(std::numeric_limits<double>::is_iec559,
              "the sparse LU pivot tests need IEEE 754 doubles");
#if defined(__FAST_MATH__) \
    || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#  error "sparse_lu.cpp must not be built with -ffast-math / -ffinite-math-only"
#endif

/// One row of the up-looking LU with declared 2x2 block pairs
/// (`builtin_factor_blocks`): what the pivot tests read.
struct BlockRow
{
  double di {0.0};
  double a_row {0.0};
  double u_row {0.0};
  double poison {0.0};
  /// the largest partial sum of d_i (`scalar_factor`'s roundoff floor)
  double dmag {0.0};
  /// w[skip] when the row skipped the elimination by row `skip` (the
  /// B10 entry of a block's second row), else 0
  double skipped {0.0};
};

/// Row i of L, D, U: as `builtin_factor` (scalar pivots: the same
/// operations in the same order), except that (a) a block pivot (k, k+1)
/// used earlier eliminates columns k and k+1 together, [l_ik, l_ik+1] =
/// [w_k, w_k+1] B_k^-1, and (b) with `skip` >= 0 (the second row of a
/// block being tried) column `skip` is not eliminated: its value is
/// returned in `skipped` and its L slot holds 0.  Leaves w clean.
BlockRow builtin_block_row(const BuiltinSymbolic& s,
                           BuiltinNumeric& f,
                           const double* values,
                           Index i,
                           Index skip) noexcept
{
  double* w = f.w.data();
  const Index* l_col = s.l_col.data();
  const Index* u_col = s.u_col.data();
  double* l = f.l.data();
  double* u = f.u.data();
  const double* d = f.d.data();
  BlockRow r;
  for (Index q = s.a_ptr[i]; q < s.a_ptr[i + 1]; ++q) {
    const double v = values[s.a_pos[q]];
    w[s.a_col[q]] = v;
    r.a_row = std::max(r.a_row, std::abs(v));
    r.poison += v * 0.0;
  }
  r.dmag = std::abs(w[i]);
  const auto eliminate = [&](Index k, double lik)
  {
    // a block row's B01 slot holds 0: skip it (k + 1 is eliminated
    // with the block, not by this update)
    const Index q0 = s.u_ptr[k] + ((f.blk[k] != 0 && s.u01[k] != 0) ? 1 : 0);
    if (lik != 0.0) {
      for (Index q = q0; q < s.u_ptr[k + 1]; ++q) {
        w[u_col[q]] -= lik * u[q];
      }
    }
    r.dmag = std::max(r.dmag, std::abs(w[i]));
  };
  for (Index p = s.l_ptr[i]; p < s.l_ptr[i + 1]; ++p) {
    const Index k = l_col[p];
    if (k == skip) {
      r.skipped = w[k];
      r.poison += r.skipped * 0.0;
      l[p] = 0.0;
      w[k] = 0.0;
      continue;
    }
    if (f.blk[k] != 0) {
      // block (k, k+1): the symbolic union puts k + 1 at p + 1
      double lk = w[k];
      double lk1 = w[k + 1];
      solve2(d[k], f.b10[k], f.b01[k], d[k + 1], lk, lk1);  // B^T y = w
      l[p] = lk;
      l[p + 1] = lk1;
      w[k] = 0.0;
      w[k + 1] = 0.0;
      eliminate(k, lk);
      eliminate(k + 1, lk1);
      r.poison += (lk + lk1) * 0.0;
      ++p;
      continue;
    }
    const double lik = w[k] / d[k];
    l[p] = lik;
    w[k] = 0.0;
    eliminate(k, lik);
    r.poison += lik * 0.0;
  }
  r.di = w[i];
  f.d[i] = r.di;
  w[i] = 0.0;
  for (Index q = s.u_ptr[i]; q < s.u_ptr[i + 1]; ++q) {
    const double v = w[u_col[q]];
    u[q] = v;
    w[u_col[q]] = 0.0;
    r.u_row = std::max(r.u_row, std::abs(v));
    r.poison += v * 0.0;
  }
  return r;
}

/// `builtin_factor` with declared 2x2 block pairs (`Options::
/// block_pivot_starts`, relative mode).  Row k of a pair whose scalar
/// pivot fails: row k+1 is computed without the elimination by row k,
/// and the block B = [[d_k, u_k,k+1], [w_k+1,k, d_k+1]] is the pivot when
/// |det B| > tol · s_k · s_k+1.  Otherwise the scalar remedies of
/// `builtin_factor` (perturbation, else failure at k); row k+1 is then
/// recomputed as a scalar row by the next iteration (every row is
/// computed from A afresh).
Status builtin_factor_blocks(const BuiltinSymbolic& s,
                             BuiltinNumeric& f,
                             const double* values,
                             Index* index) noexcept
{
  const Index n = s.n;
  double* u = f.u.data();
  double* d = f.d.data();
  const bool growth = f.growth_limit > 0.0;
  GrowthTrack g;
  f.growth = -1.0;
  f.row_growth = -1.0;
  f.row_growth_row = -1;
  f.perturbations = 0;
  f.nblocks = 0;
  std::ranges::fill(f.blk, char {0});
  for (Index i = 0; i < n; ++i) {
    const auto r = builtin_block_row(s, f, values, i, -1);
    double di = r.di;
    const double s_i = std::max(r.a_row, r.u_row);
    const double scale = s_i + r.poison;
    if (!std::isfinite(di) || !(std::abs(di) > f.tol * scale)
        || !(std::abs(di) > detail::k_pivot_roundoff * r.dmag))
    {
      if (s.block_start[i] != 0 && std::isfinite(di) && std::isfinite(scale)) {
        const auto r2 = builtin_block_row(s, f, values, i + 1, i);
        const double b01 = s.u01[i] != 0 ? u[s.u_ptr[i]] : 0.0;
        const double b10 = r2.skipped;
        const double d1 = r2.di;
        const double s_1 =
            std::max({r2.a_row, r2.u_row, std::abs(b10)}) + r2.poison;
        const double det = (di * d1) - (b01 * b10);
        if (std::isfinite(det) && std::isfinite(s_1)
            && std::abs(det) > f.tol * s_i * s_1
            && std::abs(det) > detail::k_pivot_roundoff
                    * std::max(std::abs(di * d1), std::abs(b01 * b10)))
        {
          f.blk[i] = 1;
          f.b01[i] = b01;
          f.b10[i] = b10;
          if (s.u01[i] != 0) {
            u[s.u_ptr[i]] = 0.0;  // B01 lives in b01 now
          }
          ++f.nblocks;
          // the block's rows count together (relative mode: the row
          // maxima are always there)
          g.add(i,
                std::max(r.a_row, r2.a_row),
                std::max({std::abs(di),
                          std::abs(d1),
                          std::abs(b01),
                          std::abs(b10),
                          r.u_row,
                          r2.u_row}));
          ++i;  // row i + 1 is done
          continue;
        }
      }
      if (f.perturb && std::isfinite(di) && std::isfinite(scale) && s_i > 0.0
          && f.perturbations < f.perturb_limit)
      {
        di = std::copysign(k_sqrt_eps * s_i, di);
        d[i] = di;
        ++f.perturbations;
      } else {
        *index = i;
        return di == 0.0 ? Status::singular : Status::tiny_pivot;
      }
    }
    g.add(i, r.a_row, std::max(std::abs(di), r.u_row));
  }
  g.store(f);
  if (growth && g.u_max > f.growth_limit * g.a_max) {
    *index = g.u_arg;
    return Status::growth;
  }
  return Status::ok;
}

/// `builtin_solve` with 2x2 block pivots: the forward sweep is the same
/// (a block's L slot holds 0); the backward sweep keeps the second row of
/// a block undivided and solves the block at its first row.
void builtin_solve_blocks(const BuiltinSymbolic& s,
                          const BuiltinNumeric& f,
                          double* b) noexcept
{
  const Index n = s.n;
  const Index* l_ptr = s.l_ptr.data();
  const Index* l_col = s.l_col.data();
  const Index* u_ptr = s.u_ptr.data();
  const Index* u_col = s.u_col.data();
  const double* l = f.l.data();
  const double* u = f.u.data();
  const double* d = f.d.data();
  for (Index i = 0; i < n; ++i) {
    double acc = b[i];
    for (Index p = l_ptr[i]; p < l_ptr[i + 1]; ++p) {
      acc -= l[p] * b[l_col[p]];
    }
    b[i] = acc;
  }
  for (Index i = n; i-- > 0;) {
    const bool first = f.blk[i] != 0;
    const Index q0 = u_ptr[i] + ((first && s.u01[i] != 0) ? 1 : 0);
    double acc = b[i];
    for (Index q = q0; q < u_ptr[i + 1]; ++q) {
      acc -= u[q] * b[u_col[q]];
    }
    if (i > 0 && f.blk[i - 1] != 0) {
      b[i] = acc;  // second row of a block: solved with the first
    } else if (first) {
      double x1 = b[i + 1];
      solve2(d[i], f.b01[i], f.b10[i], d[i + 1], acc, x1);
      b[i] = acc;
      b[i + 1] = x1;
    } else {
      b[i] = acc / d[i];
    }
  }
}

/// `builtin_solve_transpose` with 2x2 block pivots: (D + U)^T y = b by
/// rows, a block solved with B^T at its first row before both rows of U
/// scatter; L^T unchanged (a block's L slot holds 0).
void builtin_solve_transpose_blocks(const BuiltinSymbolic& s,
                                    const BuiltinNumeric& f,
                                    double* b) noexcept
{
  const Index n = s.n;
  const Index* l_ptr = s.l_ptr.data();
  const Index* l_col = s.l_col.data();
  const Index* u_ptr = s.u_ptr.data();
  const Index* u_col = s.u_col.data();
  const double* l = f.l.data();
  const double* u = f.u.data();
  const double* d = f.d.data();
  const auto scatter = [&](Index i, Index q0, double yi)
  {
    if (yi != 0.0) {
      for (Index q = q0; q < u_ptr[i + 1]; ++q) {
        b[u_col[q]] -= u[q] * yi;
      }
    }
  };
  for (Index i = 0; i < n; ++i) {
    if (f.blk[i] != 0) {
      double y0 = b[i];
      double y1 = b[i + 1];
      solve2(d[i], f.b10[i], f.b01[i], d[i + 1], y0, y1);  // B^T y = b
      b[i] = y0;
      b[i + 1] = y1;
      scatter(i, u_ptr[i] + (s.u01[i] != 0 ? 1 : 0), y0);
      scatter(i + 1, u_ptr[i + 1], y1);
      ++i;
      continue;
    }
    const double yi = b[i] / d[i];
    b[i] = yi;
    scatter(i, u_ptr[i], yi);
  }
  for (Index i = n; i-- > 0;) {
    const double xi = b[i];
    if (xi != 0.0) {
      for (Index p = l_ptr[i]; p < l_ptr[i + 1]; ++p) {
        b[l_col[p]] -= l[p] * xi;
      }
    }
  }
}

/// The pivot tests (Options::pivot_mode, growth_limit) need, per row
/// k, the largest |a_kj| and |u_kj|; they are taken while the row is
/// scattered and copied out, so they cost one |·| and max per entry of
/// A and of L + U (and a multiply-add that turns any NaN / Inf of the
/// row into a NaN scale), nothing per elimination flop.
///
/// `Scaled`: the entry a_ij of the rows' order enters as rs_i·a_ij·cs_j
/// (`Options::scaling`); the unscaled instance is the kernel of before.
/// `s` is the static structure: the symbolic one, or the threshold
/// pivots' structure of P A Q (`BuiltinNumeric::rows`).
template<bool Scaled>
Status scalar_factor(const detail::BuiltinRows& s,
                     Index n,
                     BuiltinNumeric& f,
                     const double* values,
                     Index* index,
                     std::uint64_t structure) noexcept
{
  const bool relative = f.mode == PivotMode::relative;
  const bool growth = f.growth_limit > 0.0;
  const bool scan = relative || growth;
  // one row = detail::factor_row (sparse_lu_rows.hpp), shared with the
  // parallel kernel so that both compute the same bits
  const detail::RowArgs args {
      .a_ptr = s.a_ptr.data(),
      .a_col = s.a_col.data(),
      .a_pos = s.a_pos.data(),
      .l_ptr = s.l_ptr.data(),
      .l_col = s.l_col.data(),
      .u_ptr = s.u_ptr.data(),
      .u_col = s.u_col.data(),
      .values = values,
      .rs = f.rs.data(),
      .cs = f.cs.data(),
      .l = f.l.data(),
      .u = f.u.data(),
      .d = f.d.data(),
      .tol = f.tol,
      .relative = relative,
      .scan = scan,
      .perturb = f.perturb,
  };
  GrowthTrack g;  // growth and the stats, whenever the row maxima exist
  f.growth = -1.0;
  f.row_growth = -1.0;
  f.row_growth_row = -1;
  f.perturbations = 0;
  // Options::max_threads > 1: the rows on the elimination DAG
  // (sparse_lu_parallel.cpp); it declines (-1) below the work cutoff
  detail::RowsOutcome par_out;
  Status par_st = Status::ok;
  Index par_index = -1;
  if (f.par != nullptr
      && detail::parallel_rows_factor(*f.par,
                                      s,
                                      structure,
                                      args,
                                      Scaled,
                                      f.perturb_limit,
                                      n,
                                      par_out,
                                      par_st,
                                      par_index)
          >= 0)
  {
    f.perturbations = par_out.perturbations;
    if (par_st != Status::ok) {
      *index = par_index;
      return par_st;
    }
    g.a_max = par_out.a_max;
    g.u_max = par_out.u_max;
    g.u_arg = par_out.u_arg;
    g.row_max = par_out.row_max;
    g.row_arg = par_out.row_arg;
  } else {
    double* w = f.w.data();
    for (Index i = 0; i < n; ++i) {
      // rows below i were not started: w is clean on every return
      const auto r = detail::factor_row<Scaled>(
          args, i, w, f.perturbations < f.perturb_limit, detail::NoWait {});
      if (r.status != Status::ok) {
        *index = i;
        return r.status;
      }
      if (r.perturbed) {
        ++f.perturbations;
      }
      if (scan) {
        g.add(i, r.a_row, std::max(std::abs(f.d[i]), r.u_row));
      }
    }
  }
  if (scan) {
    g.store(f);
  }
  if (growth && g.u_max > f.growth_limit * g.a_max) {
    *index = g.u_arg;
    return Status::growth;
  }
  return Status::ok;
}

/// min_k |d_k| / max_k |d_k| (1 for n = 0; 0 when a pivot is 0)
[[nodiscard]] double pivot_ratio_of(const IndexVector<double>& d) noexcept
{
  double lo = std::numeric_limits<double>::infinity();
  double hi = 0.0;
  for (const double v : d) {
    lo = std::min(lo, std::abs(v));
    hi = std::max(hi, std::abs(v));
  }
  if (hi > 0.0) {
    return lo / hi;
  }
  return d.empty() ? 1.0 : 0.0;
}

/// rs / cs in pivot order from r / c (the threshold pivots P, Q, or the
/// identity of the static order)
void permute_scales(const BuiltinSymbolic& s, BuiltinNumeric& f) noexcept
{
  for (Index k = 0; k < s.n; ++k) {
    f.rs[k] = f.r[f.threshold ? f.tf.prow[k] : k];
    f.cs[k] = f.c[f.threshold ? s.order.q[k] : k];
  }
}

/// `structure`: which row structure `rows` is (0 the symbolic one, else
/// the generation of the threshold pivots' `f.rows`), for the schedule
/// of the parallel kernel
Status run_scalar(const detail::BuiltinRows& rows,
                  Index n,
                  BuiltinNumeric& f,
                  const double* values,
                  Index* index,
                  std::uint64_t structure) noexcept
{
  return f.scaled ? scalar_factor<true>(rows, n, f, values, index, structure)
                  : scalar_factor<false>(rows, n, f, values, index, structure);
}

/// A pivot position of the threshold order -> the column of A
[[nodiscard]] Index threshold_column(const BuiltinSymbolic& s, Index k) noexcept
{
  return k >= 0 && k < s.n ? s.order.q[k] : -1;
}

/// The threshold factor (Pivoting::threshold, or the fallback of the
void build_transposed_factors(const detail::BuiltinRows& rows,
                              BuiltinNumeric& f) noexcept;

/// static order): `f.threshold` is set, `tf_valid` on success.
Status threshold_factor_of(const BuiltinSymbolic& s,
                           BuiltinNumeric& f,
                           const double* values,
                           Index* index) noexcept
{
  f.threshold = true;
  f.tf_valid = false;
  ++f.rows_gen;  // new pivots, new `rows`: the parallel schedule is stale
  f.perturbations = 0;
  f.nblocks = 0;
  if (f.scaled) {
    detail::equilibrate(s.pattern, values, f.r.data(), f.c.data());
  }
  f.retried = false;
  Index k = -1;
  const auto run = [&](double u)
  {
    k = -1;
    const detail::ThresholdParams prm {
        .u = u,
        .tol = f.tol,
        .relative = f.mode == PivotMode::relative,
        .row_test = f.row_test,
    };
    auto st = detail::threshold_factor(s.pattern,
                                       s.order,
                                       values,
                                       f.scaled ? f.r.data() : nullptr,
                                       f.scaled ? f.c.data() : nullptr,
                                       prm,
                                       f.tf,
                                       f.rows,
                                       f.l,
                                       f.u,
                                       f.d,
                                       k);
    f.growth = f.tf.growth;
    f.row_growth = f.tf.row_growth;
    f.row_growth_row = f.tf.row_growth_row;
    if (st == Status::ok && f.growth_limit > 0.0 && f.growth > f.growth_limit) {
      k = f.tf.growth_row;
      st = Status::growth;
    }
    return st;
  };
  auto st = run(f.u_threshold);
  // Options::threshold_retry_partial: multipliers up to 1/u compounded
  // (growth, or a pivot judged against a grown U): once with u = 1
  if ((st == Status::tiny_pivot || st == Status::growth) && f.retry_partial
      && f.u_threshold < 1.0)
  {
    st = run(1.0);
    f.retried = st == Status::ok;
  }
  if (st != Status::ok) {
    *index = threshold_column(s, k);
    return st;
  }
  if (f.scaled) {
    permute_scales(s, f);
  }
  if (!f.hs_qinv.empty()) {
    const Index* q = s.order.q.data();
    for (Index k = 0; k < s.n; ++k) {
      f.hs_qinv[q[k]] = k;
    }
  }
  f.tf_valid = true;
  f.pivot_ratio = pivot_ratio_of(f.d);
  f.lt_valid = false;  // transposed graphs: on demand (solve_sparse)
  return Status::ok;
}

/// Transposed sparsity graphs of L and U for the reach searches of
/// `solve_sparse` FTRAN: a nonzero w_j in L w = y can only feed rows
/// i > j with L(i, j) != 0 (column j of L), and a nonzero z_j in
/// (D + U) z = w can only feed rows i < j with U(i, j) != 0 (column j
/// of U).  Uses `f.hs_iter` as the column cursors.
void build_transposed_factors(const detail::BuiltinRows& rows,
                              BuiltinNumeric& f) noexcept
{
  if (f.hs_x.empty()) {
    return;
  }
  const Index n = rows.l_ptr.size() - 1;
  const Index* lp = rows.l_ptr.data();
  const Index* lc = rows.l_col.data();
  const Index* up = rows.u_ptr.data();
  const Index* uc = rows.u_col.data();
  f.lt_ptr.assign(n + 1, 0);
  f.ut_ptr.assign(n + 1, 0);
  f.lt_col.resize(lp[n]);
  f.ut_col.resize(up[n]);
  for (Index i = 0; i < n; ++i) {
    for (Index p = lp[i]; p < lp[i + 1]; ++p) {
      ++f.lt_ptr[lc[p] + 1];
    }
    for (Index q = up[i]; q < up[i + 1]; ++q) {
      ++f.ut_ptr[uc[q] + 1];
    }
  }
  for (Index j = 0; j < n; ++j) {
    f.lt_ptr[j + 1] += f.lt_ptr[j];
    f.ut_ptr[j + 1] += f.ut_ptr[j];
    f.hs_iter[j] = f.lt_ptr[j];
  }
  for (Index i = 0; i < n; ++i) {
    for (Index p = lp[i]; p < lp[i + 1]; ++p) {
      f.lt_col[f.hs_iter[lc[p]]++] = i;
    }
  }
  for (Index j = 0; j < n; ++j) {
    f.hs_iter[j] = f.ut_ptr[j];
  }
  for (Index i = 0; i < n; ++i) {
    for (Index q = up[i]; q < up[i + 1]; ++q) {
      f.ut_col[f.hs_iter[uc[q]]++] = i;
    }
  }
}

/// A static-order failure that the threshold fallback may repair: a
/// pivot the order cannot take, not an invalid value or a resource error
[[nodiscard]] constexpr bool repairable(Status st) noexcept
{
  return st == Status::singular || st == Status::tiny_pivot
      || st == Status::growth;
}

Status builtin_factor(const void* sp,
                      void* np,
                      const double* values,
                      Index* index) noexcept
{
  const auto& s = *static_cast<const BuiltinSymbolic*>(sp);
  auto& f = *static_cast<BuiltinNumeric*>(np);
  f.lt_valid = false;  // new factors: their transposed graphs on demand
  f.pivot_ratio = -1.0;
  f.fell_back = false;
  f.block_fell_back = false;
  f.block_fail = -1;
  f.block_cond = -1.0;
  if (f.threshold_mode) {
    return threshold_factor_of(s, f, values, index);
  }
  if (s.block) {
    auto& bn = *f.block;
    const auto st = detail::block_factor(*s.block, bn, values, *index);
    f.growth = bn.growth;
    f.row_growth = bn.row_growth;
    f.row_growth_row = bn.row_growth_row;
    f.block_cond = bn.max_block_cond;
    f.perturbations = 0;
    f.nblocks = 0;
    if (st == Status::ok) {
      f.threshold = false;
      f.tf_valid = false;
      f.pivot_ratio = bn.pivot_ratio;
      return st;
    }
    if (!repairable(st)) {
      return st;
    }
    // a pivot block failed: pivot across blocks (scalar threshold LU on
    // the block order)
    f.block_fail = bn.fail_block;
    const auto st2 = threshold_factor_of(s, f, values, index);
    f.fell_back = st2 == Status::ok;
    f.block_fell_back = f.fell_back;
    return st2;
  }
  if (s.static_ok) {
    f.threshold = false;
    Status st = Status::ok;
    if (!s.block_start.empty()) {
      st = builtin_factor_blocks(s, f, values, index);
    } else {
      if (f.scaled) {
        detail::equilibrate(s.pattern, values, f.r.data(), f.c.data());
        permute_scales(s, f);
      }
      st = run_scalar(s, s.n, f, values, index, 0);
    }
    if (st == Status::ok) {
      f.pivot_ratio = pivot_ratio_of(f.d);
      f.lt_valid = false;  // transposed graphs: on demand (solve_sparse)
      return st;
    }
    if (!s.fallback || !repairable(st)) {
      return st;
    }
  }
  // Options::threshold_fallback: re-pivot this matrix
  const auto st = threshold_factor_of(s, f, values, index);
  f.fell_back = st == Status::ok;
  return st;
}

/// Threshold factors held (Pivoting::threshold, or a fallback): the
/// static kernel on their pivots (none yet, or they failed: a factor).
/// Static order: the factor.
Status builtin_refactor(const void* sp,
                        void* np,
                        const double* values,
                        Index* index) noexcept
{
  const auto& s = *static_cast<const BuiltinSymbolic*>(sp);
  auto& f = *static_cast<BuiltinNumeric*>(np);
  if (!f.threshold || !f.tf_valid) {
    return builtin_factor(sp, np, values, index);
  }
  f.lt_valid = false;
  f.pivot_ratio = -1.0;
  f.fell_back = false;  // the pivots of before: no new fallback
  if (f.scaled) {
    detail::equilibrate(s.pattern, values, f.r.data(), f.c.data());
    permute_scales(s, f);
  }
  Index k = -1;
  const auto st = run_scalar(f.rows, s.n, f, values, &k, f.rows_gen);
  if (st != Status::ok) {
    f.tf_valid = false;
    if (f.fallback && repairable(st)) {
      // the fallback re-pivots at once (static order first): its callers
      // (AC Newton, the DAE solver) never re-factor a builtin themselves
      return builtin_factor(sp, np, values, index);
    }
    *index = threshold_column(s, k);
    return st;
  }
  f.pivot_ratio = pivot_ratio_of(f.d);
  f.lt_valid = false;  // transposed graphs: on demand (solve_sparse)
  return Status::ok;
}

/// L (D + U) x = b in place on the static row structure `s`.
void solve_rows(const detail::BuiltinRows& s,
                Index n,
                const BuiltinNumeric& f,
                double* b) noexcept
{
  // the hottest call of the Newton loop: hoist every array out of the
  // loops, as builtin_factor does (same operations, same order)
  const Index* l_ptr = s.l_ptr.data();
  const Index* l_col = s.l_col.data();
  const Index* u_ptr = s.u_ptr.data();
  const Index* u_col = s.u_col.data();
  const double* l = f.l.data();
  const double* u = f.u.data();
  const double* d = f.d.data();
  for (Index i = 0; i < n; ++i) {
    double acc = b[i];
    for (Index p = l_ptr[i]; p < l_ptr[i + 1]; ++p) {
      acc -= l[p] * b[l_col[p]];
    }
    b[i] = acc;
  }
  for (Index i = n; i-- > 0;) {
    double acc = b[i];
    for (Index q = u_ptr[i]; q < u_ptr[i + 1]; ++q) {
      acc -= u[q] * b[u_col[q]];
    }
    b[i] = acc / d[i];
  }
}

Status builtin_solve(const void* sp, void* np, double* b) noexcept
{
  const auto& s = *static_cast<const BuiltinSymbolic*>(sp);
  auto& f = *static_cast<BuiltinNumeric*>(np);
  if (f.nblocks > 0) {
    builtin_solve_blocks(s, f, b);
    return Status::ok;
  }
  if (s.block && !f.threshold) {
    detail::block_solve(*s.block, *f.block, b);
    return Status::ok;
  }
  if (!f.threshold && !f.scaled) {
    solve_rows(s, s.n, f, b);
    return Status::ok;
  }
  // P R A C Q = L U: y = P R b, L U z = y, x = C Q z
  const Index n = s.n;
  const Index* prow = f.threshold ? f.tf.prow.data() : nullptr;
  const Index* q = f.threshold ? s.order.q.data() : nullptr;
  double* y = f.tmp.data();
  if (f.scaled) {
    for (Index k = 0; k < n; ++k) {
      y[k] = f.rs[k] * b[prow != nullptr ? prow[k] : k];
    }
  } else {
    for (Index k = 0; k < n; ++k) {
      y[k] = b[prow != nullptr ? prow[k] : k];
    }
  }
  solve_rows(f.threshold ? f.rows : static_cast<const detail::BuiltinRows&>(s),
             n,
             f,
             y);
  if (f.scaled) {
    for (Index k = 0; k < n; ++k) {
      b[q != nullptr ? q[k] : k] = f.cs[k] * y[k];
    }
  } else {
    for (Index k = 0; k < n; ++k) {
      b[q != nullptr ? q[k] : k] = y[k];
    }
  }
  return Status::ok;
}

/// A = L (D + U), L unit lower, U strictly upper, both stored by rows
/// (static order: no permutation).  A^T x = b: (D + U)^T y = b, a
/// forward sweep by the rows of U (= the columns of U^T), then L^T x =
/// y, a backward sweep by the rows of L; each entry read once.
void solve_rows_transpose(const detail::BuiltinRows& s,
                          Index n,
                          const BuiltinNumeric& f,
                          double* b) noexcept
{
  const Index* l_ptr = s.l_ptr.data();
  const Index* l_col = s.l_col.data();
  const Index* u_ptr = s.u_ptr.data();
  const Index* u_col = s.u_col.data();
  const double* l = f.l.data();
  const double* u = f.u.data();
  const double* d = f.d.data();
  for (Index i = 0; i < n; ++i) {
    const double yi = b[i] / d[i];
    b[i] = yi;
    if (yi != 0.0) {
      for (Index q = u_ptr[i]; q < u_ptr[i + 1]; ++q) {
        b[u_col[q]] -= u[q] * yi;
      }
    }
  }
  for (Index i = n; i-- > 0;) {
    const double xi = b[i];
    if (xi != 0.0) {
      for (Index p = l_ptr[i]; p < l_ptr[i + 1]; ++p) {
        b[l_col[p]] -= l[p] * xi;
      }
    }
  }
}

Status builtin_solve_transpose(const void* sp, void* np, double* b) noexcept
{
  const auto& s = *static_cast<const BuiltinSymbolic*>(sp);
  auto& f = *static_cast<BuiltinNumeric*>(np);
  if (f.nblocks > 0) {
    builtin_solve_transpose_blocks(s, f, b);
    return Status::ok;
  }
  if (s.block && !f.threshold) {
    detail::block_solve_transpose(*s.block, *f.block, b);
    return Status::ok;
  }
  if (!f.threshold && !f.scaled) {
    solve_rows_transpose(s, s.n, f, b);
    return Status::ok;
  }
  // A^T = C^-1 Q (L U)^T P R^-1: z = Q^T C b, (L U)^T y = z, x = R P^T y
  const Index n = s.n;
  const Index* prow = f.threshold ? f.tf.prow.data() : nullptr;
  const Index* q = f.threshold ? s.order.q.data() : nullptr;
  double* z = f.tmp.data();
  if (f.scaled) {
    for (Index k = 0; k < n; ++k) {
      z[k] = f.cs[k] * b[q != nullptr ? q[k] : k];
    }
  } else {
    for (Index k = 0; k < n; ++k) {
      z[k] = b[q != nullptr ? q[k] : k];
    }
  }
  solve_rows_transpose(
      f.threshold ? f.rows : static_cast<const detail::BuiltinRows&>(s),
      n,
      f,
      z);
  if (f.scaled) {
    for (Index k = 0; k < n; ++k) {
      b[prow != nullptr ? prow[k] : k] = f.rs[k] * z[k];
    }
  } else {
    for (Index k = 0; k < n; ++k) {
      b[prow != nullptr ? prow[k] : k] = z[k];
    }
  }
  return Status::ok;
}

/// Next DFS stamp of the hypersparse workspaces (clears the marks on
/// wraparound, once every 2^32 searches).
std::uint32_t next_hs_stamp(BuiltinNumeric& f) noexcept
{
  ++f.hs_stamp;
  if (f.hs_stamp == 0) {
    std::ranges::fill(f.hs_mark, 0);
    f.hs_stamp = 1;
  }
  return f.hs_stamp;
}

/// Reachable set of the graph `ptr[u]..ptr[u+1]` -> `col` from `seeds`,
/// sorted in ascending order so each stage sweeps its rows in the exact
/// index order of the dense kernels (bit-for-bit identical arithmetic).
/// Returns the node count, or -1 when the reach exceeds `budget`.
Index reach_sorted(std::span<const Index> seeds,
                   const Index* ptr,
                   const Index* col,
                   std::uint32_t* mark,
                   const std::uint32_t stamp,
                   Index* stack,
                   Index* out,
                   const Index budget) noexcept
{
  Index sp = 0;
  Index n_out = 0;
  for (const Index s : seeds) {
    if (mark[s] == stamp) {
      continue;
    }
    mark[s] = stamp;
    out[n_out++] = s;
    stack[sp++] = s;
    while (sp > 0) {
      const Index u = stack[--sp];
      for (Index p = ptr[u]; p < ptr[u + 1]; ++p) {
        const Index v = col[p];
        if (mark[v] != stamp) {
          mark[v] = stamp;
          out[n_out++] = v;
          stack[sp++] = v;
          if (n_out > budget || sp > budget) {
            return -1;
          }
        }
      }
    }
  }
  std::sort(out, out + n_out);
  return n_out;
}

/// Sparse-right-hand-side solve on the builtin factors: Gilbert–Peierls
/// reach per triangular stage, so only the reachable rows are swept, in
/// the same arithmetic order as the dense sweeps (bit-for-bit the same
/// nonzero entries).  `b` holds zeros outside `nz` on entry.
Status builtin_solve_sparse(const BuiltinSymbolic& s,
                            BuiltinNumeric& f,
                            std::span<const Index> nz,
                            double* b,
                            Index* out_nz,
                            Index& out_count,
                            const bool transpose,
                            bool& used_hyper,
                            Index& reach_nodes) noexcept
{
  const Index n = s.n;
  out_count = 0;
  used_hyper = false;
  reach_nodes = 0;
  if (f.nblocks > 0 || (s.block && !f.threshold)) {
    if (transpose) {
      builtin_solve_transpose_blocks(s, f, b);
    } else {
      builtin_solve_blocks(s, f, b);
    }
  } else if (f.hs_x.empty() || static_cast<Index>(nz.size()) > n / 8) {
    if (transpose) {
      builtin_solve_transpose(&s, &f, b);
    } else {
      builtin_solve(&s, &f, b);
    }
  } else {
    used_hyper = true;
    const auto& rows =
        f.threshold ? f.rows : static_cast<const detail::BuiltinRows&>(s);
    const Index* prow = f.threshold ? f.tf.prow.data() : nullptr;
    const Index* q = f.threshold ? s.order.q.data() : nullptr;
    const Index* in_inv = f.threshold
        ? (transpose ? f.hs_qinv.data() : f.tf.pinv.data())
        : nullptr;
    const Index* out_perm = transpose ? prow : q;
    const double* in_scale =
        f.scaled ? (transpose ? f.cs.data() : f.rs.data()) : nullptr;
    const double* out_scale =
        f.scaled ? (transpose ? f.rs.data() : f.cs.data()) : nullptr;
    const Index* l_ptr = rows.l_ptr.data();
    const Index* l_col = rows.l_col.data();
    const Index* u_ptr = rows.u_ptr.data();
    const Index* u_col = rows.u_col.data();
    const double* l = f.l.data();
    const double* u = f.u.data();
    const double* d = f.d.data();
    double* x = f.hs_x.data();
    if (!f.lt_valid) {
      // the factors' transposed graphs, once per factor (not per factor
      // of callers that only solve dense right-hand sides)
      build_transposed_factors(rows, f);
      f.lt_valid = true;
    }

    Index n_seeds = 0;
    for (const Index r : nz) {
      const Index k = in_inv != nullptr ? in_inv[r] : r;
      const double v = in_scale != nullptr ? in_scale[k] * b[r] : b[r];
      if (v != 0.0) {
        x[k] += v;
        f.hs_seeds[n_seeds++] = k;
      }
    }
    // nz and out_nz may alias: the input is read, clear b[nz] now
    for (const Index r : nz) {
      b[r] = 0.0;
    }

    auto write_dense = [&]() noexcept
    {
      bool finite = true;
      Index count = 0;
      for (Index i = 0; i < n; ++i) {
        const double z = x[i];
        x[i] = 0.0;
        const double v = out_scale != nullptr ? out_scale[i] * z : z;
        if (v != 0.0) {
          const Index c = out_perm != nullptr ? out_perm[i] : i;
          b[c] = v;
          if (out_nz != nullptr) {
            out_nz[count] = c;
          }
          ++count;
          finite = finite && std::isfinite(v);
        }
      }
      out_count = count;
      return finite ? Status::ok : Status::failed;
    };

    const Index budget = std::max<Index>(64, n / 4);
    // Stage 1: L (FTRAN, reach on L^T) or U^T (BTRAN, reach on U rows)
    const Index nt1 =
        reach_sorted({f.hs_seeds.data(), static_cast<std::size_t>(n_seeds)},
                     transpose ? u_ptr : f.lt_ptr.data(),
                     transpose ? u_col : f.lt_col.data(),
                     f.hs_mark.data(),
                     next_hs_stamp(f),
                     f.hs_stack.data(),
                     f.hs_topo.data(),
                     budget);
    if (nt1 < 0) {
      used_hyper = false;
      if (transpose) {
        solve_rows_transpose(rows, n, f, x);
      } else {
        solve_rows(rows, n, f, x);
      }
      return write_dense();
    }
    reach_nodes += nt1;
    Index n_mid = 0;
    if (!transpose) {
      for (Index t = 0; t < nt1; ++t) {
        const Index i = f.hs_topo[t];
        double acc = x[i];
        for (Index p = l_ptr[i]; p < l_ptr[i + 1]; ++p) {
          acc -= l[p] * x[l_col[p]];
        }
        x[i] = acc;
        if (acc != 0.0) {
          f.hs_seeds[n_mid++] = i;
        }
      }
    } else {
      for (Index t = 0; t < nt1; ++t) {
        const Index i = f.hs_topo[t];
        const double wi = x[i] / d[i];
        x[i] = wi;
        if (wi != 0.0) {
          for (Index q2 = u_ptr[i]; q2 < u_ptr[i + 1]; ++q2) {
            x[u_col[q2]] -= u[q2] * wi;
          }
          f.hs_seeds[n_mid++] = i;
        }
      }
    }

    // Stage 2: U (FTRAN, reach on U^T) or L^T (BTRAN, reach on L rows)
    const Index nt2 =
        reach_sorted({f.hs_seeds.data(), static_cast<std::size_t>(n_mid)},
                     transpose ? l_ptr : f.ut_ptr.data(),
                     transpose ? l_col : f.ut_col.data(),
                     f.hs_mark.data(),
                     next_hs_stamp(f),
                     f.hs_stack.data(),
                     f.hs_topo.data(),
                     budget);
    if (nt2 < 0) {
      used_hyper = false;
      if (transpose) {
        for (Index i = n; i-- > 0;) {
          const double xi = x[i];
          if (xi != 0.0) {
            for (Index p = l_ptr[i]; p < l_ptr[i + 1]; ++p) {
              x[l_col[p]] -= l[p] * xi;
            }
          }
        }
      } else {
        for (Index i = n; i-- > 0;) {
          double acc = x[i];
          for (Index q2 = u_ptr[i]; q2 < u_ptr[i + 1]; ++q2) {
            acc -= u[q2] * x[u_col[q2]];
          }
          x[i] = acc / d[i];
        }
      }
      return write_dense();
    }
    reach_nodes += nt2;
    if (!transpose) {
      for (Index t = nt2; t-- > 0;) {
        const Index i = f.hs_topo[t];
        double acc = x[i];
        for (Index q2 = u_ptr[i]; q2 < u_ptr[i + 1]; ++q2) {
          acc -= u[q2] * x[u_col[q2]];
        }
        x[i] = acc / d[i];
      }
    } else {
      for (Index t = nt2; t-- > 0;) {
        const Index i = f.hs_topo[t];
        const double xi = x[i];
        if (xi != 0.0) {
          for (Index p = l_ptr[i]; p < l_ptr[i + 1]; ++p) {
            x[l_col[p]] -= l[p] * xi;
          }
        }
      }
    }
    bool finite = true;
    Index count = 0;
    for (Index t = 0; t < nt2; ++t) {
      const Index i = f.hs_topo[t];
      const double z = x[i];
      x[i] = 0.0;
      const double v = out_scale != nullptr ? out_scale[i] * z : z;
      if (v != 0.0) {
        const Index c = out_perm != nullptr ? out_perm[i] : i;
        b[c] = v;
        if (out_nz != nullptr) {
          out_nz[count] = c;
        }
        ++count;
        finite = finite && std::isfinite(v);
      }
    }
    out_count = count;
    return finite ? Status::ok : Status::failed;
  }

  // Dense path (block factors, small n, or a dense right-hand side):
  // rhs already holds zeros outside nz.
  bool finite = true;
  for (Index i = 0; i < n; ++i) {
    if (b[i] != 0.0) {
      if (out_nz != nullptr) {
        out_nz[out_count] = i;
      }
      ++out_count;
      finite = finite && std::isfinite(b[i]);
    }
  }
  return finite ? Status::ok : Status::failed;
}

void builtin_free_numeric(void* np) noexcept
{
  const std::unique_ptr<BuiltinNumeric> own {static_cast<BuiltinNumeric*>(np)};
}

std::size_t builtin_numeric_bytes(const void* np) noexcept
{
  const auto& f = *static_cast<const BuiltinNumeric*>(np);
  return sizeof(BuiltinNumeric)
      + (sizeof(double)
         * (f.l.capacity() + f.u.capacity() + f.d.capacity() + f.w.capacity()
            + f.b01.capacity() + f.b10.capacity() + f.r.capacity()
            + f.c.capacity() + f.rs.capacity() + f.cs.capacity()
            + f.tmp.capacity() + f.tf.lx.capacity() + f.tf.ux.capacity()
            + f.tf.x.capacity() + f.ice.capacity() + f.hs_x.capacity()))
      + (sizeof(Index)
         * (f.tf.prow.capacity() + f.tf.pinv.capacity() + f.tf.lp.capacity()
            + f.tf.li.capacity() + f.tf.up.capacity() + f.tf.ui.capacity()
            + f.tf.mark.capacity() + f.tf.stack.capacity()
            + f.tf.pstack.capacity() + f.tf.reach.capacity()
            + f.rows.a_ptr.capacity() + f.rows.a_col.capacity()
            + f.rows.a_pos.capacity() + f.rows.l_ptr.capacity()
            + f.rows.l_col.capacity() + f.rows.u_ptr.capacity()
            + f.rows.u_col.capacity() + f.hs_seeds.capacity()
            + f.hs_stack.capacity() + f.hs_iter.capacity()
            + f.hs_topo.capacity() + f.hs_qinv.capacity() + f.hs_mark.capacity()
            + f.lt_ptr.capacity() + f.lt_col.capacity() + f.ut_ptr.capacity()
            + f.ut_col.capacity()))
      + f.blk.capacity() + detail::parallel_rows_bytes(f.par.get())
      + (f.block ? detail::block_numeric_bytes(*f.block) : 0);
}

std::size_t builtin_fill(const void* np) noexcept
{
  const auto& f = *static_cast<const BuiltinNumeric*>(np);
  if (f.block && !f.threshold) {
    return detail::block_fill(*f.block);
  }
  // container sizes: summed as std::size_t (three Index sizes may
  // exceed INT32_MAX together)
  return f.l.std().size() + f.u.std().size() + f.d.std().size();
}

const char* builtin_version() noexcept
{
  return GTLU_VERSION;
}

constexpr Symbolic::Ops k_builtin_ops {
    .abi = k_backend_abi,
    .backend = Backend::builtin,
    .license = "MIT OR Apache-2.0 (gtopt-lu)",
    .version = builtin_version,
    .analyze = builtin_analyze,
    .free_symbolic = builtin_free_symbolic,
    .symbolic_bytes = builtin_symbolic_bytes,
    .create = builtin_create,
    .factor = builtin_factor,
    .refactor = builtin_refactor,
    .solve = builtin_solve,
    .free_numeric = builtin_free_numeric,
    .numeric_bytes = builtin_numeric_bytes,
    .fill_nnz = builtin_fill,
    .solve_transpose = builtin_solve_transpose,
};

}  // namespace

namespace detail
{

Status builtin_rows(const Pattern& p,
                    Index fill_limit,
                    BuiltinRows& s,
                    Index& index,
                    std::span<const Index> block_starts) noexcept
{
  try {
    const Index n = p.n;
    // CSR of A
    s.a_ptr.assign(n + 1, 0);
    for (const Index r : p.row_idx) {
      ++s.a_ptr[r + 1];
    }
    for (Index i = 0; i < n; ++i) {
      s.a_ptr[i + 1] += s.a_ptr[i];
    }
    s.a_col.resize(p.nnz());
    s.a_pos.resize(p.nnz());
    {
      auto next = s.a_ptr;
      for (Index j = 0; j < n; ++j) {
        for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
          const Index at = next[p.row_idx[q]]++;
          s.a_col[at] = j;
          s.a_pos[at] = q;
        }
      }
    }
    // symbolic up-looking factorisation: row i of L∪U is the closure
    // of A(i,:) under "k < i in the row adds U(k,:)".  The closure is a
    // set, so the visiting order does not change it: a stack (DFS)
    // reaches the same columns as the former min-heap in increasing k,
    // without the O(log) heap operations, and the sort below fixes the
    // stored order.
    IndexVector<char> mark(n, 0);
    IndexVector<Index> stack;
    IndexVector<Index> row;
    // declared 2x2 pairs: partner[k] = k + 1, partner[k + 1] = k
    IndexVector<Index> partner;
    if (!block_starts.empty()) {
      partner.assign(n, -1);
      for (const Index k : block_starts) {
        partner[k] = k + 1;
        partner[k + 1] = k;
      }
    }
    s.l_ptr.assign(n + 1, 0);
    s.u_ptr.assign(n + 1, 0);
    s.l_col.clear();
    s.u_col.clear();
    for (Index i = 0; i < n; ++i) {
      row.clear();
      stack.clear();
      const auto add = [&](Index j)
      {
        if (mark[j] == 0) {
          mark[j] = 1;
          row.push_back(j);
          if (j < i) {
            stack.push_back(j);
          }
        }
      };
      // a pair (k, k+1) before row i enters it whole: a block pivot
      // eliminates both columns together (and scatters both U rows)
      const auto visit = [&](Index j)
      {
        add(j);
        if (!partner.empty() && j < i) {
          if (const Index pj = partner[j]; pj >= 0 && pj < i) {
            add(pj);
          }
        }
      };
      for (Index q = s.a_ptr[i]; q < s.a_ptr[i + 1]; ++q) {
        visit(s.a_col[q]);
      }
      while (!stack.empty()) {
        const Index k = stack.back();
        stack.pop_back();
        for (Index q = s.u_ptr[k]; q < s.u_ptr[k + 1]; ++q) {
          visit(s.u_col[q]);
        }
      }
      std::ranges::sort(row);
      bool has_diag = false;
      Index l_cnt = 0;
      Index u_cnt = 0;
      for (const Index j : row) {
        mark[j] = 0;
        if (j < i) {
          ++l_cnt;
        } else if (j > i) {
          ++u_cnt;
        } else {
          has_diag = true;
        }
      }
      if (!has_diag) {
        index = i;
        return Status::singular;  // structurally zero pivot
      }
      // checked before the row is stored: the fill offsets stay Index
      if (l_cnt > fill_limit - s.l_ptr[i] || u_cnt > fill_limit - s.u_ptr[i]) {
        index = i;
        return Status::out_of_memory;  // fill beyond the Index offsets
      }
      for (const Index j : row) {
        if (j < i) {
          s.l_col.push_back(j);
        } else if (j > i) {
          s.u_col.push_back(j);
        }
      }
      s.l_ptr[i + 1] = s.l_ptr[i] + l_cnt;
      s.u_ptr[i + 1] = s.u_ptr[i] + u_cnt;
    }
    // l_col / u_col grew by push_back: drop the growth slack, so the
    // shared symbolic holds (and symbolic_bytes reports) the fill only
    s.l_col.shrink_to_fit();
    s.u_col.shrink_to_fit();
    return Status::ok;
  } catch (const std::bad_alloc&) {
    return Status::out_of_memory;
  } catch (...) {
    return Status::failed;
  }
}

bool builtin_factor_view(const Symbolic& sym,
                         const void* numeric,
                         FactorView& out) noexcept
{
  if (sym.ops() != &k_builtin_ops || numeric == nullptr
      || sym.handle() == nullptr)
  {
    return false;
  }
  const auto& s = *static_cast<const BuiltinSymbolic*>(sym.handle());
  const auto& f = *static_cast<const BuiltinNumeric*>(numeric);
  // the rows of the factors held: threshold ones (P A Q) or the static
  // structure of `analyze`, as builtin_solve reads them
  const detail::BuiltinRows& rows =
      f.threshold ? f.rows : static_cast<const detail::BuiltinRows&>(s);
  const bool permuted = f.threshold || f.scaled;
  out = FactorView {
      .n = s.n,
      .l_ptr = rows.l_ptr.data(),
      .l_col = rows.l_col.data(),
      .u_ptr = rows.u_ptr.data(),
      .u_col = rows.u_col.data(),
      .l = f.l.data(),
      .u = f.u.data(),
      .d = f.d.data(),
      .prow = f.threshold ? f.tf.prow.data() : nullptr,
      .q = f.threshold ? s.order.q.data() : nullptr,
      .rs = permuted ? f.rs.data() : nullptr,
      .cs = permuted ? f.cs.data() : nullptr,
      .block_pivots = f.nblocks > 0,
  };
  return true;
}

const Symbolic::Ops* builtin_ops() noexcept
{
  return &k_builtin_ops;
}
}  // namespace detail

// --------------------------------------------------------------------
// registry: the builtin and Eigen tables, the host's external tables
// --------------------------------------------------------------------
namespace
{

/// Every backend, in enum (= registry slot) order.
constexpr std::array k_backends {
    Backend::builtin,
    Backend::klu,
    Backend::eigen,
    Backend::superlu,
};

/// The registry slot of `b`; nullopt for a value outside the enum (a
/// cast from an untrusted integer), which every caller reports as
/// `unavailable` instead of indexing past the tables.
[[nodiscard]] constexpr std::optional<std::size_t> slot(Backend b) noexcept
{
  const std::size_t i = std::to_underlying(b);
  if (i >= k_backends.size() || k_backends[i] != b) {
    return std::nullopt;
  }
  return i;
}

[[nodiscard]] constexpr bool is_external(Backend b) noexcept
{
  return b == Backend::klu || b == Backend::superlu;
}

std::string_view license_of(Backend b)
{
  switch (b) {
    case Backend::builtin:
      return "MIT OR Apache-2.0 (gtopt-lu)";
    case Backend::klu:
      return "LGPL-2.1-or-later (SuiteSparse KLU/AMD/COLAMD/BTF)";
    case Backend::eigen:
      return "MPL-2.0 (Eigen)";
    case Backend::superlu:
      return "BSD-3-Clause (SuperLU)";
  }
  return "";
}

/// The note of an external backend before a host installed its probe.
constexpr std::string_view k_no_probe_note =
    "external backend: not provided by the host (no backend probe "
    "installed, see gtlu::set_external_backend_probe)";

struct Registry
{
  struct Entry
  {
    const Symbolic::Ops* ops {nullptr};
    BackendInfo info {};
    bool probed {false};  ///< external: the probe has answered
  };

  /// The builtin and Eigen entries are final at construction; the
  /// external ones are filled by `probe_locked` under `mutex`, once.
  mutable std::mutex mutex;
  std::array<Entry, k_backends.size()> entries {};
  ExternalBackendProbe probe {nullptr};

  Registry()
  {
    for (const auto b : k_backends) {
      auto& e = entries.at(std::to_underlying(b));
      e.info = BackendInfo {
          .backend = b,
          .license = std::string(license_of(b)),
      };
      if (is_external(b)) {
        e.info.note = std::string(k_no_probe_note);
      }
    }
    auto& builtin = entries.at(std::to_underlying(Backend::builtin));
    builtin.ops = detail::builtin_ops();
    builtin.info.available = true;
    builtin.info.version = std::string("gtopt-lu ") + GTLU_VERSION;
    builtin.info.location = "compiled in";
    auto& eigen = entries.at(std::to_underlying(Backend::eigen));
    if (const auto* e = detail::eigen_ops(); e != nullptr) {
      eigen.ops = e;
      eigen.info.available = true;
      eigen.info.version = detail::eigen_version();
      eigen.info.location = "compiled in";
    } else {
      eigen.info.note =
          "built without Eigen; reconfigure gtopt-lu with -DGTLU_EIGEN=ON";
    }
  }

  /// Ask the probe for the external backend of `e`, at most once per
  /// backend and only once a probe is installed.  `mutex` held.
  void probe_locked(Backend b, Entry& e) const
  {
    if (!is_external(b) || e.probed || probe == nullptr) {
      return;
    }
    e.probed = true;
    ExternalBackend got {};
    try {
      got = probe(b);
    } catch (...) {  // a host probe that throws: the backend is missing
      e.info.note = "the host's backend probe failed";
      return;
    }
    const auto* ops = got.ops;
    got.info.backend = b;
    got.info.available = false;
    if (got.info.license.empty()) {
      got.info.license = std::string(license_of(b));
    }
    if (ops != nullptr && (ops->abi != k_backend_abi || ops->backend != b)) {
      got.info.note = std::format(
          "the host's {} table was refused: ABI {} / backend {}, expected "
          "ABI {} / backend {}",
          backend_name(b),
          ops->abi,
          backend_name(ops->backend),
          k_backend_abi,
          backend_name(b));
      ops = nullptr;
    }
    if (ops != nullptr) {
      got.info.available = true;
      got.info.note.clear();
      if (got.info.version.empty() && ops->version != nullptr) {
        got.info.version = ops->version();
      }
    } else if (got.info.note.empty()) {
      got.info.note =
          std::format("{}: not provided by the host", backend_name(b));
    }
    e.ops = ops;
    e.info = std::move(got.info);
  }

  /// The table and registry entry of `b` (an unknown value: none),
  /// probing an external backend first.
  [[nodiscard]] Entry lookup(Backend b)
  {
    const auto i = slot(b);
    if (!i) {
      return Entry {
          .info =
              BackendInfo {
                  .backend = b,
                  .note = "unknown backend",
              },
      };
    }
    auto& e = entries.at(*i);
    if (!is_external(b)) {
      return e;  // final since construction: no lock needed
    }
    const std::scoped_lock lock(mutex);
    probe_locked(b, e);
    return e;
  }
};

Registry& registry()
{
  // a function-local static: initialised once, thread-safe (C++11
  // magic statics); the external entries change only under its mutex
  static Registry r;
  return r;
}

}  // namespace

void set_external_backend_probe(ExternalBackendProbe probe) noexcept
{
  auto& r = registry();
  const std::scoped_lock lock(r.mutex);
  r.probe = probe;
}

std::string_view version() noexcept
{
  return GTLU_VERSION;
}

namespace
{

/// `index` is the raw ABI value (an original column, -1 = none): its
/// one conversion to the typed `Error::col`.
Error make_error(Backend b, Status s, Index index, std::string_view what)
{
  const auto col = MaybeIdx<LuColTag>::from_raw(index);
  return Error {
      .status = s,
      .col = col,
      .message = std::format(
          "sparse LU ({}): {}{}",
          backend_name(b),
          what,
          col ? std::format(" at column {}", col.value_of()) : std::string {}),
  };
}

std::string_view status_text(Status s)
{
  switch (s) {
    case Status::ok:
      return "ok";
    case Status::singular:
      return "singular matrix";
    case Status::tiny_pivot:
      return "pivot below the tolerance or non-finite";
    case Status::growth:
      return "element growth above the limit (re-pivot or dense LU)";
    case Status::invalid_value:
      return "NaN or Inf in the input values";
    case Status::not_positive_definite:
      return "matrix not positive definite";
    case Status::invalid:
      return "invalid input";
    case Status::unavailable:
      return "backend unavailable";
    case Status::out_of_memory:
      return "out of memory";
    case Status::failed:
      return "library error";
  }
  return "?";
}

/// Why `opts` is unusable, or empty.
std::string invalid_options(const Options& opts)
{
  if (!std::isfinite(opts.pivot_tolerance) || opts.pivot_tolerance < 0.0) {
    return std::format("pivot_tolerance must be finite and >= 0 (got {})",
                       opts.pivot_tolerance);
  }
  if (!std::isfinite(opts.growth_limit)
      || (opts.growth_limit != 0.0 && opts.growth_limit < 1.0))
  {
    return std::format(
        "growth_limit must be 0 (off) or a finite value >= 1 (got {})",
        opts.growth_limit);
  }
  if (opts.refine_max_iter < 0) {
    return std::format("refine_max_iter must be >= 0 (got {})",
                       opts.refine_max_iter);
  }
  if (!std::isfinite(opts.refine_tol) || opts.refine_tol < 0.0) {
    return std::format("refine_tol must be finite and >= 0 (got {})",
                       opts.refine_tol);
  }
  if ((opts.pivoting == Pivoting::threshold || opts.threshold_fallback)
      && (opts.threshold_u <= 0.0 || opts.threshold_u > 1.0
          || std::isnan(opts.threshold_u)))
  {
    return std::format("threshold_u must be in (0, 1] (got {})",
                       opts.threshold_u);
  }
  if (opts.threshold_row_test && opts.pivot_mode != PivotMode::relative) {
    return "threshold_row_test needs pivot_mode relative (the absolute "
           "test has no scale to compare with)";
  }
  if (opts.pivoting == Pivoting::threshold) {
    if (opts.pivot_perturbation) {
      return "pivot_perturbation is a static-order remedy: it needs "
             "pivoting static_order (threshold pivoting re-pivots instead)";
    }
    if (!opts.block_pivot_starts.empty()) {
      return "block_pivot_starts needs pivoting static_order (the pairs "
             "are positions of the caller's order)";
    }
  }
  if (opts.max_threads < 1 || opts.max_threads > 1024) {
    return std::format("max_threads must be in [1, 1024] (got {})",
                       opts.max_threads);
  }
  if (!std::isfinite(opts.parallel_min_work) || opts.parallel_min_work < 0.0) {
    return std::format("parallel_min_work must be finite and >= 0 (got {})",
                       opts.parallel_min_work);
  }
  if (opts.scaling != Scaling::none && !opts.block_pivot_starts.empty()) {
    return "scaling is not available with block_pivot_starts";
  }
  if (opts.pivot_perturbation) {
    if (opts.refine_max_iter < 1 && !opts.caller_refines) {
      return "pivot_perturbation needs refinement: refine_max_iter >= 1, "
             "or caller_refines when the caller corrects the solves itself "
             "(FGMRES); the perturbed factors alone solve A + E, not A";
    }
    if (opts.pivot_mode != PivotMode::relative) {
      return "pivot_perturbation needs pivot_mode relative (the perturbation "
             "is sqrt(eps) times the row scale of the relative test)";
    }
    if (opts.perturbation_limit < 1) {
      return std::format(
          "perturbation_limit must be >= 1 with pivot_perturbation (got {})",
          opts.perturbation_limit);
    }
    if (!(opts.pivot_tolerance < k_sqrt_eps)) {
      return std::format(
          "pivot_perturbation needs pivot_tolerance < sqrt(eps) = {} (got "
          "{}): the perturbed pivot must pass the test",
          k_sqrt_eps,
          opts.pivot_tolerance);
    }
  }
  return {};
}

/// Why the block path of `opts` (`block_size`, `block_partition`) is
/// unusable for an n x n pattern, or empty.
std::string block_defect(const Options& opts, Index n)
{
  const bool sized = opts.block_size != 0;
  const bool parted = !opts.block_partition.empty();
  if (!sized && !parted) {
    return {};
  }
  if (sized && parted) {
    return "block_size and block_partition are exclusive (a partition "
           "declares the sizes itself)";
  }
  if (sized && (opts.block_size < 0 || opts.block_size == 1)) {
    return std::format("block_size must be 0 (off) or >= 2 (got {})",
                       opts.block_size);
  }
  if (!sized && opts.block_partition.size() < 2 && n > 0) {
    return "block_partition must hold the n_blocks + 1 block starts";
  }
  if (opts.pivoting != Pivoting::static_order) {
    return "the block path pivots inside its diagonal blocks and falls "
           "back to threshold pivoting itself: it needs pivoting "
           "static_order";
  }
  if (!opts.block_pivot_starts.empty()) {
    return "block_pivot_starts and the block path are exclusive: "
           "block_size 2 pivots on every 2x2 diagonal block (it subsumes "
           "uniform pairs); declared pairs need the scalar path";
  }
  if (opts.pivot_perturbation) {
    return "pivot_perturbation is a scalar static-order remedy: the block "
           "path falls back to threshold pivoting instead";
  }
  if (opts.scaling != Scaling::none) {
    return "scaling is not available with the block path";
  }
  if (opts.threshold_u <= 0.0 || opts.threshold_u > 1.0
      || std::isnan(opts.threshold_u))
  {
    return std::format(
        "threshold_u must be in (0, 1] (got {}): the block "
        "path falls back to threshold pivoting",
        opts.threshold_u);
  }
  if (!std::isfinite(opts.block_cond_limit) || opts.block_cond_limit < 1.0) {
    return std::format("block_cond_limit must be finite and >= 1 (got {})",
                       opts.block_cond_limit);
  }
  if (sized) {
    if (opts.block_size > 64) {
      return std::format("block_size must be <= 64 (got {})", opts.block_size);
    }
    if (n % opts.block_size != 0) {
      return std::format(
          "block_size {} does not divide n = {}", opts.block_size, n);
    }
    return {};
  }
  const auto& part = opts.block_partition;
  if (part.front() != 0 || part.back() != n) {
    return std::format("block_partition must start at 0 and end at n = {}", n);
  }
  for (std::size_t k = 1; k < part.size(); ++k) {
    const Index sz = part[k] - part[k - 1];
    if (sz < 1 || sz > 64) {
      return std::format(
          "block_partition: block {} has {} rows (1 to 64 allowed)", k - 1, sz);
    }
  }
  return {};
}

/// Why `opts.block_pivot_starts` is unusable for an n x n pattern, or
/// empty: k in [0, n − 2], strictly increasing by >= 2 (disjoint pairs),
/// relative pivot mode.
std::string block_pivot_defect(const Options& opts, Index n)
{
  const auto& starts = opts.block_pivot_starts;
  if (starts.empty()) {
    return {};
  }
  if (opts.pivot_mode != PivotMode::relative) {
    return "block_pivot_starts needs pivot_mode relative (the 2x2 test "
           "uses the row scales of the relative test)";
  }
  Index prev = -2;
  for (std::size_t j = 0; j < starts.size(); ++j) {
    const Index k = starts[j];
    if (k < 0 || k > n - 2) {
      return std::format(
          "block_pivot_starts[{}] = {} is outside [0, n - 2 = {}]",
          j,
          k,
          n - 2);
    }
    if (k < prev + 2) {
      return std::format(
          "block_pivot_starts[{}] = {}: pairs must be increasing and "
          "disjoint (after {})",
          j,
          k,
          prev);
    }
    prev = k;
  }
  return {};
}

/// O(n + nnz) structural check of a raw CSC pattern, run before any
/// backend indexes it: n in [0, INT32_MAX) (so n + 1, the col_ptr size,
/// is an Index), col_ptr of size n + 1 from 0 to nnz and non-decreasing
/// (checked over the whole array before a single row index is read, so
/// every col_ptr value is a valid bound of row_idx), rows in [0, n) and
/// strictly increasing in each column (sorted, no duplicates).
/// nnz <= INT32_MAX follows from col_ptr.back() == nnz.  Returns what is
/// wrong, naming the first bad column / CSC slot, or "" when well formed.
[[nodiscard]] std::string pattern_defect(const Pattern& p)
{
  if (p.n < 0 || p.n == std::numeric_limits<Index>::max()) {
    return std::format("n = {} is outside [0, INT32_MAX)", p.n);
  }
  if (p.col_ptr.size() != p.n + 1) {
    return std::format("col_ptr has {} entries, expected n + 1 = {}",
                       p.col_ptr.size(),
                       p.n + 1);
  }
  if (p.col_ptr.front() != 0) {
    return std::format("col_ptr[0] = {}, expected 0", p.col_ptr.front());
  }
  if (p.col_ptr.back() != p.row_idx.size()) {
    return std::format("col_ptr[n] = {} but row_idx has {} entries",
                       p.col_ptr.back(),
                       p.row_idx.size());
  }
  // col_ptr[j] is the first CSC slot of LU column j
  if (const auto it = std::ranges::is_sorted_until(p.col_ptr);
      it != p.col_ptr.end())
  {
    const auto at = it - p.col_ptr.begin();  // col_ptr[at - 1] > col_ptr[at]
    return std::format("col_ptr decreases at column {} ({} > {})",
                       at - 1,
                       *std::prev(it),
                       *it);
  }
  for (Index j = 0; j < p.n; ++j) {
    const auto first = p.row_idx.begin() + p.col_ptr[j];
    const auto rows =
        std::ranges::subrange(first, p.row_idx.begin() + p.col_ptr[j + 1]);
    // row_idx[q] is the LU row of CSC slot q
    if (const auto bad = std::ranges::find_if(
            rows, [&](Index r) { return r < 0 || r >= p.n; });
        bad != rows.end())
    {
      return std::format("column {}: row {} at CSC slot {} is outside [0, {})",
                         j,
                         *bad,
                         bad - p.row_idx.begin(),
                         p.n);
    }
    if (const auto dup =
            std::ranges::adjacent_find(rows, std::greater_equal {});
        dup != rows.end())
    {
      return std::format(
          "column {}: rows not strictly increasing at CSC slot {} ({} then {})",
          j,
          (dup - p.row_idx.begin()) + 1,
          *dup,
          *std::next(dup));
    }
  }
  return {};
}

}  // namespace

std::vector<BackendInfo> available_backends()
{
  std::vector<BackendInfo> out;
  out.reserve(k_backends.size());
  for (const auto b : k_backends) {
    out.push_back(registry().lookup(b).info);
  }
  return out;
}

bool is_available(Backend b)
{
  return registry().lookup(b).ops != nullptr;
}

BackendInfo backend_info(Backend b)
{
  return registry().lookup(b).info;
}

Backend choose_auto(Index /*n*/, int /*threads*/)
{
  // The bake-off rule (gtopt 1.4.1): the builtin LU at every
  // size and thread count.  Through the Newton loop it matched or beat
  // KLU on IEEE 118 and ACTIVSg2000 at 1-16 threads with less memory per
  // thread and no allocation after the first factor; SuperLU and Eigen
  // were 2-4x slower.  There is no automatic fallback to another backend:
  // a builtin failure (singular / tiny_pivot / growth) is returned to the
  // caller, and a pivoting backend runs only when it is named.
  return Backend::builtin;
}

Symbolic::Symbolic(Backend backend,
                   Pattern pattern,
                   const Ops* ops,
                   void* handle,
                   Options opts) noexcept
    : m_backend_(backend)
    , m_pattern_(std::move(pattern))
    , m_ops_(ops)
    , m_handle_(handle, SymbolicDeleter {.ops = ops})
    , m_opts_(std::move(opts))
{
}

void Symbolic::SymbolicDeleter::operator()(void* handle) const noexcept
{
  ops->free_symbolic(handle);
}

void Symbolic::NumericDeleter::operator()(void* handle) const noexcept
{
  ops->free_numeric(handle);
}

std::size_t Symbolic::memory_bytes() const noexcept
{
  return sizeof(*this)
      + (sizeof(Index)
         * (m_pattern_.col_ptr.capacity() + m_pattern_.row_idx.capacity()))
      + (m_handle_ != nullptr ? m_ops_->symbolic_bytes(m_handle_.get()) : 0);
}

StructuralRank structural_rank(const Pattern& p)
{
  // MC21 (Duff 1981): an augmenting path from every column, depth
  // first, each column first trying a cheap unmatched row (the
  // lookahead: its pointer only moves forward over the whole run), each
  // column visited once per search
  const auto n = static_cast<std::size_t>(std::max<Index>(p.n, 0));
  const Index* cp = p.col_ptr.data();
  const Index* ri = p.row_idx.data();
  std::vector<Index> row_of_col(n, -1);
  std::vector<Index> col_of_row(n, -1);
  std::vector<Index> cheap(p.col_ptr.begin(),
                           p.col_ptr.begin() + static_cast<std::ptrdiff_t>(n));
  std::vector<Index> seen(n, -1);
  std::vector<Index> js(n, 0);  // DFS stack: column
  std::vector<Index> is(n, 0);  // the row taken at that level
  std::vector<Index> ps(n, 0);  // resume point in the column
  Index rank = 0;
  for (Index k = 0; k < p.n; ++k) {
    std::size_t head = 0;
    js[0] = k;
    bool found = false;
    bool alive = true;
    while (alive) {
      const auto j = static_cast<std::size_t>(js[head]);
      if (seen[j] != k) {
        seen[j] = k;
        Index t = cheap[j];
        for (; t < cp[j + 1]; ++t) {
          if (col_of_row[static_cast<std::size_t>(ri[t])] < 0) {
            found = true;
            is[head] = ri[t];
            ++t;
            break;
          }
        }
        cheap[j] = t;
        if (found) {
          break;
        }
        ps[head] = cp[j];
      }
      bool pushed = false;
      for (Index t = ps[head]; t < cp[j + 1]; ++t) {
        const Index jj = col_of_row[static_cast<std::size_t>(ri[t])];
        if (jj < 0 || seen[static_cast<std::size_t>(jj)] == k) {
          continue;
        }
        ps[head] = t + 1;
        is[head] = ri[t];
        js[++head] = jj;
        pushed = true;
        break;
      }
      if (!pushed) {
        if (head == 0) {
          alive = false;
        } else {
          --head;
        }
      }
    }
    if (!found) {
      continue;
    }
    for (std::size_t h = head + 1; h-- > 0;) {
      const auto row = static_cast<std::size_t>(is[h]);
      col_of_row[row] = js[h];
      row_of_col[static_cast<std::size_t>(js[h])] = is[h];
    }
    ++rank;
  }
  StructuralRank out {.rank = rank};
  for (Index k = 0; k < p.n; ++k) {
    if (col_of_row[static_cast<std::size_t>(k)] < 0) {
      out.unmatched_rows.push_back(k);
    }
    if (row_of_col[static_cast<std::size_t>(k)] < 0) {
      out.unmatched_cols.push_back(k);
    }
  }
  return out;
}

namespace
{
/// "3, 7, 9" (at most `max` of them, then ", ...").
[[nodiscard]] std::string index_list(const std::vector<Index>& v,
                                     std::size_t max = 8)
{
  std::string out;
  for (std::size_t k = 0; k < v.size() && k < max; ++k) {
    out += std::format("{}{}", k == 0 ? "" : ", ", v[k]);
  }
  if (v.size() > max) {
    out += ", ...";
  }
  return out;
}
}  // namespace

Expected<SymbolicPtr> analyze(Backend backend,
                              Pattern pattern,
                              const Options& opts)
{
  const auto entry = registry().lookup(backend);
  if (entry.ops == nullptr) {
    return std::unexpected(
        make_error(backend, Status::unavailable, -1, entry.info.note));
  }
  const auto* ops = entry.ops;
  if (const auto why = pattern_defect(pattern); !why.empty()) {
    return std::unexpected(make_error(
        backend, Status::invalid, -1, "malformed CSC pattern: " + why));
  }
  if (const auto why = invalid_options(opts); !why.empty()) {
    return std::unexpected(make_error(backend, Status::invalid, -1, why));
  }
  if (const auto why = block_pivot_defect(opts, pattern.n); !why.empty()) {
    return std::unexpected(make_error(backend, Status::invalid, -1, why));
  }
  if (const auto why = block_defect(opts, pattern.n); !why.empty()) {
    return std::unexpected(make_error(backend, Status::invalid, -1, why));
  }
  // written through `void**` by the backend, then owned by Symbolic
  void* handle = nullptr;  // NOLINT(misc-const-correctness)
  Index index = -1;
  const auto st = ops->analyze(pattern, opts, &handle, &index);
  const auto sr = structural_rank(pattern);
  const auto rank_note = std::format(
      "structural rank {} of {}; unmatched columns [{}], unmatched rows [{}]",
      sr.rank,
      pattern.n,
      index_list(sr.unmatched_cols),
      index_list(sr.unmatched_rows));
  if (st != Status::ok) {
    // the backend's own column (static order: the zero diagonal), with
    // the structural diagnosis next to it
    if (handle != nullptr) {
      ops->free_symbolic(handle);
    }
    auto e = make_error(backend, st, index, status_text(st));
    if (st == Status::singular) {
      e.message += sr.rank < pattern.n
          ? "; structurally singular, " + rank_note
          : std::format(
                "; structural rank {} (full): a zero diagonal the "
                "static order cannot pivot past",
                sr.rank);
    }
    return std::unexpected(std::move(e));
  }
  // structurally singular: no values can help, so say where (every
  // backend; the pivoting ones would fail only at factor)
  if (sr.rank < pattern.n) {
    ops->free_symbolic(handle);
    return std::unexpected(Error {
        .status = Status::singular,
        .col = MaybeIdx<LuColTag>::from_raw(sr.unmatched_cols.front()),
        .message = std::format("sparse LU ({}): structurally singular, {}",
                               backend_name(backend),
                               rank_note),
    });
  }
  return std::make_shared<const Symbolic>(
      backend, std::move(pattern), ops, handle, opts);
}

namespace
{
/// A 64-bit hash of what `SymbolicCache` compares: equal (backend,
/// options, pattern) give equal keys, so a key mismatch skips the
/// O(nnz) comparison.  -0.0 is hashed as +0.0 (they compare equal).
[[nodiscard]] std::uint64_t cache_key(Backend backend,
                                      const Pattern& p,
                                      const Options& o) noexcept
{
  std::uint64_t h = 0x9E3779B97F4A7C15ULL;
  const auto mix = [&h](std::uint64_t v)
  {
    h = (h ^ v) * 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 31U;
  };
  const auto mix_real = [&](double x)
  { mix(std::bit_cast<std::uint64_t>(x + 0.0)); };
  mix(std::to_underlying(backend));
  mix_real(o.pivot_tolerance);
  mix_real(o.pivot_threshold);
  mix(o.profile ? 1U : 0U);
  mix(std::to_underlying(o.pivot_mode));
  mix_real(o.growth_limit);
  mix(std::bit_cast<std::uint32_t>(o.refine_max_iter));
  mix_real(o.refine_tol);
  mix(std::to_underlying(o.refine_berr));
  mix(o.pivot_perturbation ? 1U : 0U);
  mix(std::bit_cast<std::uint32_t>(o.perturbation_limit));
  mix(o.caller_refines ? 1U : 0U);
  mix(o.block_pivot_starts.size());
  for (const Index k : o.block_pivot_starts) {
    mix(std::bit_cast<std::uint32_t>(k));
  }
  mix(std::to_underlying(o.pivoting));
  mix(std::to_underlying(o.ordering));
  mix(std::to_underlying(o.scaling));
  mix_real(o.threshold_u);
  mix(o.threshold_fallback ? 1U : 0U);
  mix(o.threshold_row_test ? 1U : 0U);
  mix(o.condition_ice ? 1U : 0U);
  mix(std::bit_cast<std::uint32_t>(o.max_threads));
  mix_real(o.parallel_min_work);
  mix(std::bit_cast<std::uint32_t>(o.block_size));
  mix(o.block_partition.size());
  for (const Index k : o.block_partition) {
    mix(std::bit_cast<std::uint32_t>(k));
  }
  mix_real(o.block_cond_limit);
  mix(o.threshold_retry_partial ? 1U : 0U);
  mix(std::bit_cast<std::uint32_t>(p.n));
  mix(std::bit_cast<std::uint32_t>(p.col_ptr.size()));
  for (const Index v : p.col_ptr) {
    mix(std::bit_cast<std::uint32_t>(v));
  }
  for (const Index v : p.row_idx) {
    mix(std::bit_cast<std::uint32_t>(v));
  }
  return h;
}
}  // namespace

Expected<SymbolicPtr> SymbolicCache::get(Backend backend,
                                         const Pattern& pattern,
                                         const Options& opts)
{
  // O(nnz) once per lookup; each cached entry then costs a key compare,
  // and the full comparison runs only on a key match
  const auto key = cache_key(backend, pattern, opts);
  const auto match = [&](const Item& item)
  {
    const auto& s = *item.symbolic;
    return item.key == key && s.backend() == backend && s.options() == opts
        && s.pattern() == pattern;
  };
  {
    const std::scoped_lock lock(m_mutex_);
    if (const auto it = std::ranges::find_if(m_items_, match);
        it != m_items_.end())
    {
      ++m_hits_;
      return it->symbolic;
    }
  }
  // analyse outside the lock; keep the first entry stored
  auto sym = analyze(backend, pattern, opts);
  if (!sym) {
    return sym;
  }
  const std::scoped_lock lock(m_mutex_);
  if (const auto it = std::ranges::find_if(m_items_, match);
      it != m_items_.end())
  {
    ++m_hits_;
    return it->symbolic;
  }
  if (m_items_.size() < m_capacity_) {
    m_items_.push_back(Item {.key = key, .symbolic = *sym});
  }
  return sym;
}

std::size_t SymbolicCache::size() const
{
  const std::scoped_lock lock(m_mutex_);
  return m_items_.size();
}

std::int32_t SymbolicCache::hits() const
{
  const std::scoped_lock lock(m_mutex_);
  return m_hits_;
}

Numeric::Numeric(SymbolicPtr symbolic) noexcept
    : m_symbolic_(std::move(symbolic))
    , m_handle_(nullptr,
                Symbolic::NumericDeleter {
                    .ops = m_symbolic_ ? m_symbolic_->ops() : nullptr,
                })
{
}

namespace
{
/// The builtin numeric object behind `handle` when `sym` is the builtin
/// backend (same TU: its per-factor counters reach `NumericStats`
/// without a backend-table entry), else nullptr.
[[nodiscard]] BuiltinNumeric* builtin_numeric(const Symbolic& sym,
                                              void* handle) noexcept
{
  return sym.ops() == &k_builtin_ops && handle != nullptr
      ? static_cast<BuiltinNumeric*>(handle)
      : nullptr;
}

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t0)
{
  return std::chrono::duration<double>(Clock::now() - t0).count();
}
}  // namespace

Expected<> Numeric::factor(std::span<const double> values)
{
  if (!m_symbolic_
      || std::cmp_not_equal(values.size(), m_symbolic_->pattern().nnz()))
  {
    return std::unexpected(Error {
        .status = Status::invalid,
        .message = "sparse LU: factor without a symbolic / wrong value count",
    });
  }
  const auto& sym = *m_symbolic_;
  const auto* ops = sym.ops();
  if (m_handle_ == nullptr) {
    // written through `void**` by the backend, then owned by m_handle_
    void* handle = nullptr;  // NOLINT(misc-const-correctness)
    const auto st =
        ops->create(sym.pattern(), sym.options(), sym.handle(), &handle);
    m_handle_.reset(handle);
    if (st != Status::ok) {
      return std::unexpected(
          make_error(sym.backend(), st, -1, status_text(st)));
    }
  }
  const bool prof = sym.options().profile;
  const auto t0 = prof ? Clock::now() : Clock::time_point {};
  Index index = -1;
  apply_executor();
  const auto st =
      ops->factor(sym.handle(), m_handle_.get(), values.data(), &index);
  ++m_stats_.factors;
  if (prof) {
    m_stats_.factor_seconds += since(t0);
  }
  m_factored_ = st == Status::ok;
  note_builtin_factor();
  if (st != Status::ok) {
    return std::unexpected(
        make_error(sym.backend(), st, index, status_text(st)));
  }
  return {};
}

Expected<> Numeric::refactor(std::span<const double> values)
{
  if (!factored()) {
    return factor(values);
  }
  const auto& sym = *m_symbolic_;
  if (std::cmp_not_equal(values.size(), sym.pattern().nnz())) {
    return std::unexpected(Error {
        .status = Status::invalid,
        .message = "sparse LU: refactor with a wrong value count",
    });
  }
  const bool prof = sym.options().profile;
  const auto t0 = prof ? Clock::now() : Clock::time_point {};
  Index index = -1;
  apply_executor();
  const auto st =
      sym.ops()->refactor(sym.handle(), m_handle_.get(), values.data(), &index);
  ++m_stats_.refactors;
  if (prof) {
    m_stats_.factor_seconds += since(t0);
  }
  m_factored_ = st == Status::ok;
  note_builtin_factor();
  if (st != Status::ok) {
    return std::unexpected(
        make_error(sym.backend(), st, index, status_text(st)));
  }
  return {};
}

namespace
{
/// Options::condition_ice: Bischof's ICE of U and L of the last
/// successful factor into the stats (-1 when off, failed, with 2x2
/// block pivots in use, or when the block path (`block_size` /
/// `block_partition`) factored without falling back: its factors live
/// in `BlockNumeric`, not in the scalar rows).
void note_ice(const Symbolic& sym, BuiltinNumeric& f, bool ok, NumericStats& st)
{
  st.last_ice_kappa_u = -1.0;
  st.last_ice_kappa_l = -1.0;
  st.last_kappa_hint = -1.0;
  if (!ok || f.ice.empty() || f.nblocks > 0) {
    return;
  }
  const auto& s = *static_cast<const BuiltinSymbolic*>(sym.handle());
  if (s.block && !f.threshold) {
    return;
  }
  const detail::BuiltinRows& rows =
      f.threshold ? f.rows : static_cast<const detail::BuiltinRows&>(s);
  const auto ice_u = incremental_condition(
      TriangularRows {
          .n = s.n,
          .ptr = rows.u_ptr,
          .cols = rows.u_col,
          .values = f.u,
          .diag = f.d,
          .upper = true,
      },
      f.ice);
  const auto ice_l = incremental_condition(
      TriangularRows {
          .n = s.n,
          .ptr = rows.l_ptr,
          .cols = rows.l_col,
          .values = f.l,
          .diag = {},
          .upper = false,
      },
      f.ice);
  st.last_ice_kappa_u = ice_u.kappa;
  st.last_ice_kappa_l = ice_l.kappa;
  if (ice_u.kappa >= 0.0 && ice_l.kappa >= 0.0) {
    const double piv = f.pivot_ratio > 0.0
        ? 1.0 / f.pivot_ratio
        : std::numeric_limits<double>::infinity();
    // max, not the product κ2(L) κ2(U) (an upper estimate that over-
    // shoots 6x on the median of the gallery): within 10x of κ2(A) on
    // 97 % of it (gtlu_bench --cond T2)
    st.last_kappa_hint = std::max({ice_u.kappa, ice_l.kappa, piv});
  }
}
}  // namespace

void Numeric::set_executor(std::shared_ptr<Executor> executor) noexcept
{
  m_executor_ = std::move(executor);
}

void Numeric::apply_executor() noexcept
{
  if (!m_symbolic_ || m_symbolic_->ops() != &k_builtin_ops
      || m_handle_ == nullptr)
  {
    return;
  }
  auto& f = *static_cast<BuiltinNumeric*>(m_handle_.get());
  if (f.par != nullptr) {
    // each factor starts serial; the kernel records what it used
    detail::set_parallel_executor(*f.par, m_executor_.get());
    detail::reset_parallel_last(*f.par);
  }
}

void Numeric::note_builtin_factor() noexcept
{
  auto* f = builtin_numeric(*m_symbolic_, m_handle_.get());
  if (f == nullptr) {
    return;
  }
  note_ice(*m_symbolic_, *f, m_factored_, m_stats_);
  m_stats_.last_perturbations = f->perturbations;
  m_stats_.perturbations += f->perturbations;
  m_stats_.last_block_pivots = f->nblocks;
  m_stats_.block_pivots += f->nblocks;
  m_stats_.last_growth = f->growth;
  m_stats_.last_row_growth = f->row_growth;
  m_stats_.last_row_growth_row = f->row_growth_row;
  m_stats_.max_growth = std::max(m_stats_.max_growth, f->growth);
  m_stats_.last_pivot_ratio = f->pivot_ratio;
  if (f->par != nullptr) {
    const int t = detail::parallel_last_threads(*f->par);
    m_stats_.last_threads = t;
    m_stats_.parallel_factors += t > 1 ? 1 : 0;
    const auto info = detail::parallel_schedule_info(*f->par);
    m_stats_.last_parallel_work = info.work;
    m_stats_.last_parallel_critical = info.critical;
  }
  m_stats_.last_threshold_fallback = f->fell_back ? 1 : 0;
  m_stats_.threshold_fallbacks += f->fell_back ? 1 : 0;
  m_stats_.last_block_fallback = f->block_fell_back ? 1 : 0;
  m_stats_.block_fallbacks += f->block_fell_back ? 1 : 0;
  m_stats_.last_block_fallback_block = f->block_fail;
  m_stats_.last_block_cond = f->block_cond;
  m_stats_.last_threshold_retry = f->retried ? 1 : 0;
  m_stats_.threshold_retries += f->retried ? 1 : 0;
  if (f->threshold) {
    const auto& s = *static_cast<const BuiltinSymbolic*>(m_symbolic_->handle());
    m_stats_.last_off_preferred = f->tf.off_preferred;
    m_stats_.btf_blocks = s.order.blocks;
    m_stats_.btf_largest_block = s.order.largest_block;
  }
}

Status Numeric::raw_solve(std::span<double> rhs, bool transpose)
{
  const auto& sym = *m_symbolic_;
  const bool prof = sym.options().profile;
  const auto t0 = prof ? Clock::now() : Clock::time_point {};
  const auto* ops = sym.ops();
  const auto st = transpose
      ? ops->solve_transpose(sym.handle(), m_handle_.get(), rhs.data())
      : ops->solve(sym.handle(), m_handle_.get(), rhs.data());
  ++m_stats_.solves;
  if (prof) {
    m_stats_.solve_seconds += since(t0);
  }
  return st;
}

namespace
{
/// The first non-finite entry of `x`, -1 when all are finite.
[[nodiscard]] Index first_non_finite(std::span<const double> x) noexcept
{
  const auto it =
      std::ranges::find_if(x, [](double v) { return !std::isfinite(v); });
  return it == x.end() ? -1 : static_cast<Index>(it - x.begin());
}

/// The solve contract on a non-finite rhs (before) / x (after): an
/// error, never ok with a NaN / Inf solution.
[[nodiscard]] Expected<> rhs_check(std::span<const double> rhs)
{
  if (const auto i = first_non_finite(rhs); i >= 0) {
    return std::unexpected(Error {
        .status = Status::invalid_value,
        .message = std::format(
            "sparse LU: NaN or Inf in the right-hand side (entry {})", i),
    });
  }
  return {};
}

[[nodiscard]] Expected<> solution_check(std::span<const double> x)
{
  if (const auto i = first_non_finite(x); i >= 0) {
    return std::unexpected(Error {
        .status = Status::failed,
        .message = std::format(
            "sparse LU: the solution is not finite (entry {}; overflow)", i),
    });
  }
  return {};
}
}  // namespace

Expected<> Numeric::solve(std::span<double> rhs)
{
  // never reaches ops->solve unfactored: KLU / SuperLU dereference their
  // factors there, which are null before a factor or after a failed one
  if (!factored() || std::cmp_not_equal(rhs.size(), m_symbolic_->pattern().n)) {
    return std::unexpected(Error {
        .status = Status::invalid,
        .message = "sparse LU: solve before a factor / wrong rhs size",
    });
  }
  if (auto ok = rhs_check(rhs); !ok) {
    return ok;
  }
  const auto st = raw_solve(rhs, /*transpose=*/false);
  if (st != Status::ok) {
    return std::unexpected(
        make_error(m_symbolic_->backend(), st, -1, status_text(st)));
  }
  return solution_check(rhs);
}

Expected<> Numeric::solve_transpose(std::span<double> rhs)
{
  if (!factored() || std::cmp_not_equal(rhs.size(), m_symbolic_->pattern().n)) {
    return std::unexpected(Error {
        .status = Status::invalid,
        .message =
            "sparse LU: transpose solve before a factor / wrong rhs size",
    });
  }
  const auto& sym = *m_symbolic_;
  if (sym.ops()->solve_transpose == nullptr) {
    return std::unexpected(Error {
        .status = Status::unavailable,
        .message = std::format("sparse LU {}: no transpose solve",
                               backend_name(sym.backend())),
    });
  }
  if (auto ok = rhs_check(rhs); !ok) {
    return ok;
  }
  const auto st = raw_solve(rhs, /*transpose=*/true);
  if (st != Status::ok) {
    return std::unexpected(make_error(sym.backend(), st, -1, status_text(st)));
  }
  return solution_check(rhs);
}

Expected<> Numeric::solve(std::span<const double> values, std::span<double> rhs)
{
  return refined_solve(values, rhs, /*transpose=*/false);
}

Expected<> Numeric::solve_transpose(std::span<const double> values,
                                    std::span<double> rhs)
{
  return refined_solve(values, rhs, /*transpose=*/true);
}

namespace
{
/// The normwise residual ‖b − A x‖∞ / ‖b‖∞ a refined solve on perturbed
/// factors must reach: sqrt(eps).  A consistent b converges to the
/// rounding level; an inconsistent one keeps ‖r‖ ~ ‖b‖.
constexpr double k_perturbed_residual_max = 1.4901161193847656e-08;

/// r = b − op(A) x and den = |op(A)||x| + |b| (op(A) = A or A^T, A in
/// the CSC order of `p`); returns berr = max_i |r_i| / den_i, 0/0 read
/// as 0, anything else non-finite as +Inf.  No allocation.
/// One row's backward error under `BerrMode` (`add`: Arioli–Demmel–Duff
/// with tau = 1000·n·eps·(||A_i||·||x|| + |b_i|), else componentwise);
/// -1 for a 0 / 0 row (solved exactly, skipped), +inf for a residual
/// over a zero denominator.
[[nodiscard]] inline double row_berr(double ri,
                                     double den,
                                     double b_abs,
                                     double a_row_x,
                                     double tau_c,
                                     bool add) noexcept
{
  if (add && den <= tau_c * (a_row_x + b_abs)) {
    den += a_row_x;  // ADD's second ratio: the row's normwise scale
  }
  if (ri == 0.0 && den == 0.0) {
    return -1.0;
  }
  return ri / den;
}

double residual_berr(const Pattern& p,
                     const double* v,
                     const double* x,
                     const double* b,
                     double* r,
                     double* den,
                     bool transpose,
                     // BerrMode::arioli_demmel_duff: n row maxima of
                     // |A| (workspace, non-transpose); nullptr: the
                     // plain componentwise berr
                     double* amax = nullptr,
                     bool add = false) noexcept
{
  add = add && amax != nullptr;
  const Index n = p.n;
  const Index* col_ptr = p.col_ptr.data();
  const Index* row_idx = p.row_idx.data();
  if (transpose) {
    // (A^T x)_j = column j of A dotted with x
    for (Index j = 0; j < n; ++j) {
      double acc = b[j];
      double mag = std::abs(b[j]);
      double am = 0.0;
      for (Index q = col_ptr[j]; q < col_ptr[j + 1]; ++q) {
        const double xi = x[row_idx[q]];
        acc -= v[q] * xi;
        mag += std::abs(v[q]) * std::abs(xi);
        am = std::max(am, std::abs(v[q]));
      }
      r[j] = acc;
      den[j] = mag;
      if (add) {
        amax[j] = am;
      }
    }
  } else {
    for (Index i = 0; i < n; ++i) {
      r[i] = b[i];
      den[i] = std::abs(b[i]);
    }
    if (add) {
      std::fill_n(amax, n, 0.0);
    }
    for (Index j = 0; j < n; ++j) {
      const double xj = x[j];
      const double axj = std::abs(xj);
      for (Index q = col_ptr[j]; q < col_ptr[j + 1]; ++q) {
        r[row_idx[q]] -= v[q] * xj;
        den[row_idx[q]] += std::abs(v[q]) * axj;
      }
      if (add) {
        for (Index q = col_ptr[j]; q < col_ptr[j + 1]; ++q) {
          amax[row_idx[q]] = std::max(amax[row_idx[q]], std::abs(v[q]));
        }
      }
    }
  }
  double xnorm = 0.0;
  if (add) {
    for (Index j = 0; j < n; ++j) {
      xnorm = std::max(xnorm, std::abs(x[j]));
    }
  }
  const double tau_c =
      1000.0 * static_cast<double>(n) * std::numeric_limits<double>::epsilon();
  constexpr double inf = std::numeric_limits<double>::infinity();
  double berr = 0.0;
  for (Index i = 0; i < n; ++i) {
    const double q = row_berr(std::abs(r[i]),
                              den[i],
                              std::abs(b[i]),
                              add ? amax[i] * xnorm : 0.0,
                              tau_c,
                              add);
    if (q < 0.0) {
      continue;  // 0 / 0: an empty row solved exactly
    }
    if (!std::isfinite(q)) {
      return inf;  // NaN / Inf, or a residual over a zero denominator
    }
    berr = std::max(berr, q);
  }
  return berr;
}

[[nodiscard]] Expected<> check_sparse_args(const SymbolicPtr& sym,
                                           const bool factored,
                                           std::span<const Index> nz,
                                           std::span<const double> rhs,
                                           std::span<const Index> out_nz)
{
  if (!sym || !factored || std::cmp_not_equal(rhs.size(), sym->pattern().n)
      || (!out_nz.empty() && std::cmp_less(out_nz.size(), sym->pattern().n)))
  {
    return std::unexpected(Error {
        .status = Status::invalid,
        .message = "sparse LU: sparse solve before a factor / wrong rhs or "
                   "index size",
    });
  }
  if (sym->backend() != Backend::builtin) {
    return std::unexpected(Error {
        .status = Status::unavailable,
        .message = std::format("sparse LU {}: no sparse-rhs solve",
                               backend_name(sym->backend())),
    });
  }
  const Index n = sym->pattern().n;
  for (const Index i : nz) {
    if (i < 0 || i >= n) {
      return std::unexpected(Error {
          .status = Status::invalid,
          .message = std::format(
              "sparse LU: sparse rhs index {} out of [0, {})", i, n),
      });
    }
    if (!std::isfinite(rhs[static_cast<std::size_t>(i)])) {
      return std::unexpected(Error {
          .status = Status::invalid_value,
          .message = std::format(
              "sparse LU: NaN or Inf in the right-hand side (entry {})", i),
      });
    }
  }
  return {};
}

/// True when the builtin scalar factor is healthy enough that a solve
/// whose sampled backward error is already below refine_tol / 4 needs no
/// full residual pass or correction.
[[nodiscard]] bool factor_healthy_for_skip(const BuiltinNumeric* f) noexcept
{
  return f != nullptr && f->nblocks == 0
      && !(f->block != nullptr && !f->threshold) && f->growth >= 0.0
      && f->growth <= 10.0 && f->pivot_ratio >= 1e-6;
}

/// Backward error on every row (A x = b, read from the CSR of the
/// builtin scalar factors) or column (A^T x = b, read from the CSC
/// pattern) when n <= 64, so the result is the exact berr.  Used only
/// for small dense right-hand sides where sampling all of them is cheap.
double full_small_residual_berr(const BuiltinSymbolic& s,
                                const BuiltinNumeric& f,
                                const Pattern& p,
                                const double* v,
                                const double* x,
                                const double* b,
                                const bool transpose,
                                const bool add) noexcept
{
  const Index n = p.n;
  const Index ns = std::min<Index>(n, 64);
  double berr = 0.0;
  double xnorm = 0.0;
  if (add) {
    for (Index j = 0; j < n; ++j) {
      xnorm = std::max(xnorm, std::abs(x[j]));
    }
  }
  const double tau_c =
      1000.0 * static_cast<double>(n) * std::numeric_limits<double>::epsilon();
  if (transpose) {
    const Index* cp = p.col_ptr.data();
    const Index* ri = p.row_idx.data();
    for (Index t = 0; t < ns; ++t) {
      const Index j =
          static_cast<Index>((static_cast<std::int64_t>(t) * n) / ns);
      double acc = b[j];
      double mag = std::abs(b[j]);
      double am = 0.0;
      for (Index q = cp[j]; q < cp[j + 1]; ++q) {
        const double xi = x[ri[q]];
        acc -= v[q] * xi;
        mag += std::abs(v[q]) * std::abs(xi);
        am = std::max(am, std::abs(v[q]));
      }
      const double c =
          row_berr(std::abs(acc), mag, std::abs(b[j]), am * xnorm, tau_c, add);
      if (c < 0.0) {
        continue;
      }
      if (!std::isfinite(c)) {
        return std::numeric_limits<double>::infinity();
      }
      berr = std::max(berr, c);
    }
  } else {
    const auto& rows =
        f.threshold ? f.rows : static_cast<const detail::BuiltinRows&>(s);
    const Index* ap = rows.a_ptr.data();
    const Index* ac = rows.a_col.data();
    const Index* apos = rows.a_pos.data();
    const Index* prow = f.threshold ? f.tf.prow.data() : nullptr;
    const Index* q = f.threshold ? s.order.q.data() : nullptr;
    for (Index t = 0; t < ns; ++t) {
      const Index k =
          static_cast<Index>((static_cast<std::int64_t>(t) * n) / ns);
      const Index r_orig = prow != nullptr ? prow[k] : k;
      double acc = b[r_orig];
      double mag = std::abs(b[r_orig]);
      double am = 0.0;
      for (Index e = ap[k]; e < ap[k + 1]; ++e) {
        const Index j = q != nullptr ? q[ac[e]] : ac[e];
        const double a = v[apos[e]];
        const double xj = x[j];
        acc -= a * xj;
        mag += std::abs(a) * std::abs(xj);
        am = std::max(am, std::abs(a));
      }
      const double c = row_berr(
          std::abs(acc), mag, std::abs(b[r_orig]), am * xnorm, tau_c, add);
      if (c < 0.0) {
        continue;
      }
      if (!std::isfinite(c)) {
        return std::numeric_limits<double>::infinity();
      }
      berr = std::max(berr, c);
    }
  }
  return berr;
}

/// Exact componentwise backward error of a sparse solution `x` (whose
/// nonzeros are the ascending list `x_nz`, all other entries of `x`
/// being 0) against `b` (nonzero only on `b_nz`), accumulated only on
/// the rows touched by `b` and `op(A) x` in the same index order as
/// `residual_berr` (rows outside the touched set have r_i = den_i = 0).
/// `r` and `den` must be all zero on entry and are left all zero.
double sparse_residual_berr(const BuiltinSymbolic& s,
                            const BuiltinNumeric& f,
                            const Pattern& p,
                            const double* v,
                            const double* x,
                            std::span<const Index> x_nz,
                            const double* b,
                            std::span<const Index> b_nz,
                            double* r,
                            double* den,
                            std::uint32_t* mark,
                            const std::uint32_t stamp,
                            Index* touched,
                            const bool transpose) noexcept
{
  Index nt = 0;
  auto touch = [&](Index i) noexcept
  {
    if (mark[i] != stamp) {
      mark[i] = stamp;
      touched[nt++] = i;
    }
  };
  for (const Index i : b_nz) {
    r[i] = b[i];
    den[i] = std::abs(b[i]);
    touch(i);
  }
  if (!transpose) {
    const Index* cp = p.col_ptr.data();
    const Index* ri = p.row_idx.data();
    for (const Index j : x_nz) {
      const double xj = x[j];
      const double axj = std::abs(xj);
      for (Index q = cp[j]; q < cp[j + 1]; ++q) {
        const Index i = ri[q];
        r[i] -= v[q] * xj;
        den[i] += std::abs(v[q]) * axj;
        touch(i);
      }
    }
  } else {
    const auto& rows =
        f.threshold ? f.rows : static_cast<const detail::BuiltinRows&>(s);
    const Index* ap = rows.a_ptr.data();
    const Index* ac = rows.a_col.data();
    const Index* apos = rows.a_pos.data();
    for (const Index i : x_nz) {
      const double xi = x[i];
      const double axi = std::abs(xi);
      for (Index e = ap[i]; e < ap[i + 1]; ++e) {
        const Index j = ac[e];
        const double a = v[apos[e]];
        r[j] -= a * xi;
        den[j] += std::abs(a) * axi;
        touch(j);
      }
    }
  }
  constexpr double inf = std::numeric_limits<double>::infinity();
  double berr = 0.0;
  for (Index t = 0; t < nt; ++t) {
    const Index i = touched[t];
    const double ri = std::abs(r[i]);
    const double di = den[i];
    r[i] = 0.0;
    den[i] = 0.0;
    if (ri == 0.0 && di == 0.0) {
      continue;
    }
    const double c = ri / di;
    if (!std::isfinite(c)) {
      return inf;
    }
    berr = std::max(berr, c);
  }
  return berr;
}
}  // namespace

Expected<Index> Numeric::sparse_solve_impl(std::span<const Index> nz,
                                           std::span<double> rhs,
                                           std::span<Index> out_nz,
                                           const bool transpose)
{
  if (auto ok = check_sparse_args(m_symbolic_, factored(), nz, rhs, out_nz);
      !ok)
  {
    return std::unexpected(std::move(ok.error()));
  }
  const auto& sym = *m_symbolic_;
  if (transpose && sym.ops()->solve_transpose == nullptr) {
    return std::unexpected(Error {
        .status = Status::unavailable,
        .message = std::format("sparse LU {}: no transpose solve",
                               backend_name(sym.backend())),
    });
  }
  auto* f = builtin_numeric(sym, m_handle_.get());
  const auto& s = *static_cast<const BuiltinSymbolic*>(sym.handle());
  const bool prof = sym.options().profile;
  const auto t0 = prof ? Clock::now() : Clock::time_point {};
  Index count = 0;
  bool used_hyper = false;
  Index reach_nodes = 0;
  const auto st = builtin_solve_sparse(s,
                                       *f,
                                       nz,
                                       rhs.data(),
                                       out_nz.empty() ? nullptr : out_nz.data(),
                                       count,
                                       transpose,
                                       used_hyper,
                                       reach_nodes);
  ++m_stats_.solves;
  if (used_hyper) {
    ++m_stats_.hyper_solves;
    m_stats_.hyper_reach_nodes += reach_nodes;
  } else {
    ++m_stats_.hyper_dense_fallbacks;
  }
  if (prof) {
    m_stats_.solve_seconds += since(t0);
  }
  if (st != Status::ok) {
    if (st == Status::failed) {
      return std::unexpected(Error {
          .status = Status::failed,
          .message = "sparse LU: the solution is not finite (overflow)",
      });
    }
    return std::unexpected(make_error(sym.backend(), st, -1, status_text(st)));
  }
  return count;
}

Expected<Index> Numeric::solve_sparse(std::span<const Index> nz,
                                      std::span<double> rhs,
                                      std::span<Index> out_nz)
{
  return sparse_solve_impl(nz, rhs, out_nz, /*transpose=*/false);
}

Expected<Index> Numeric::solve_sparse_transpose(std::span<const Index> nz,
                                                std::span<double> rhs,
                                                std::span<Index> out_nz)
{
  return sparse_solve_impl(nz, rhs, out_nz, /*transpose=*/true);
}

Expected<Index> Numeric::solve_sparse(std::span<const double> values,
                                      std::span<const Index> nz,
                                      std::span<double> rhs,
                                      std::span<Index> out_nz)
{
  return refined_sparse_solve(values, nz, rhs, out_nz, /*transpose=*/false);
}

Expected<Index> Numeric::solve_sparse_transpose(std::span<const double> values,
                                                std::span<const Index> nz,
                                                std::span<double> rhs,
                                                std::span<Index> out_nz)
{
  return refined_sparse_solve(values, nz, rhs, out_nz, /*transpose=*/true);
}

Expected<Index> Numeric::refined_sparse_solve(std::span<const double> values,
                                              std::span<const Index> nz,
                                              std::span<double> rhs,
                                              std::span<Index> out_nz,
                                              const bool transpose)
{
  if (!m_symbolic_
      || std::cmp_not_equal(values.size(), m_symbolic_->pattern().nnz()))
  {
    return std::unexpected(Error {
        .status = Status::invalid,
        .message = "sparse LU: refined solve with a wrong value count",
    });
  }
  const auto& sym = *m_symbolic_;
  const auto max_iter = sym.options().refine_max_iter;
  if (max_iter <= 0) {
    return sparse_solve_impl(nz, rhs, out_nz, transpose);
  }
  if (auto ok = check_sparse_args(m_symbolic_, factored(), nz, rhs, out_nz);
      !ok)
  {
    return std::unexpected(std::move(ok.error()));
  }
  if (transpose && sym.ops()->solve_transpose == nullptr) {
    return std::unexpected(Error {
        .status = Status::unavailable,
        .message = std::format("sparse LU {}: no transpose solve",
                               backend_name(sym.backend())),
    });
  }
  const auto n = static_cast<std::size_t>(sym.pattern().n);
  if (m_ref_b_.size() != n) {
    m_ref_b_.assign(n, 0.0);
    m_ref_r_.assign(n, 0.0);
    m_ref_den_.assign(n, 0.0);
    m_ref_x_.assign(n, 0.0);
  }
  auto* bn = builtin_numeric(sym, m_handle_.get());
  if (n < 64 || bn == nullptr || bn->hs_seeds.size() < sym.pattern().n) {
    auto r = refined_solve(values, rhs, transpose);
    if (!r) {
      return std::unexpected(std::move(r.error()));
    }
    Index count = 0;
    for (std::size_t i = 0; i < n; ++i) {
      if (rhs[i] != 0.0) {
        if (!out_nz.empty()) {
          out_nz[count] = static_cast<Index>(i);
        }
        ++count;
      }
    }
    return count;
  }
  // Pass a buffer for the solution's support when the caller did not
  // ask for it: the exact sparse residual reads only those columns.
  const std::span<Index> support =
      out_nz.empty() ? std::span<Index>(bn->hs_seeds.data(), n) : out_nz;
  std::ranges::copy(rhs, m_ref_b_.begin());
  auto first = sparse_solve_impl(nz, rhs, support, transpose);
  if (!first) {
    return first;
  }
  Index count = *first;
  const auto& p = sym.pattern();
  const double tol = sym.options().refine_tol;
  const double* v = values.data();
  const double* x = rhs.data();
  const auto x_nz = [&]() -> std::span<const Index>
  { return {support.data(), static_cast<std::size_t>(count)}; };
  const auto sparse_berr_of = [&]() -> double
  {
    return sparse_residual_berr(
        *static_cast<const BuiltinSymbolic*>(sym.handle()),
        *bn,
        p,
        v,
        x,
        x_nz(),
        m_ref_b_.data(),
        nz,
        m_ref_r_.data(),
        m_ref_den_.data(),
        bn->hs_mark.data(),
        next_hs_stamp(*bn),
        bn->hs_stack.data(),
        transpose);
  };
  double best = sparse_berr_of();
  ++m_stats_.refined_solves;
  m_stats_.last_berr_initial = best;
  std::int32_t steps = 0;
  if (best <= tol) {
    ++m_stats_.skipped_refinements;
  }
  while (steps < max_iter && best > tol) {
    // The correction needs the dense residual r; the scalar berr above
    // already decided no correction was needed on healthy solves.
    (void)residual_berr(p,
                        v,
                        x,
                        m_ref_b_.data(),
                        m_ref_r_.data(),
                        m_ref_den_.data(),
                        transpose);
    std::ranges::copy(rhs, m_ref_x_.begin());
    if (const auto st = raw_solve(m_ref_r_, transpose); st != Status::ok) {
      std::ranges::copy(m_ref_x_, rhs.begin());
      break;
    }
    for (std::size_t i = 0; i < n; ++i) {
      rhs[i] += m_ref_r_[i];
    }
    ++steps;
    count = 0;
    for (std::size_t i = 0; i < n; ++i) {
      if (rhs[i] != 0.0) {
        support[count++] = static_cast<Index>(i);
      }
    }
    std::ranges::fill(m_ref_r_, 0.0);
    std::ranges::fill(m_ref_den_, 0.0);
    const double berr = sparse_berr_of();
    if (!(berr < best)) {
      std::ranges::copy(m_ref_x_, rhs.begin());
      count = 0;
      for (std::size_t i = 0; i < n; ++i) {
        if (rhs[i] != 0.0) {
          support[count++] = static_cast<Index>(i);
        }
      }
      break;
    }
    const bool stagnating = berr > 0.5 * best;
    best = berr;
    if (stagnating) {
      break;
    }
  }
  m_stats_.refine_steps += steps;
  m_stats_.last_refine_steps = steps;
  m_stats_.last_berr = best;
  if (m_stats_.last_perturbations > 0) {
    (void)residual_berr(p,
                        v,
                        x,
                        m_ref_b_.data(),
                        m_ref_r_.data(),
                        m_ref_den_.data(),
                        transpose);
    double rmax = 0.0;
    double bmax = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      rmax = std::max(rmax, std::abs(m_ref_r_[i]));
      bmax = std::max(bmax, std::abs(m_ref_b_[i]));
    }
    if (!(rmax <= k_perturbed_residual_max * bmax)) {
      return std::unexpected(Error {
          .status = Status::singular,
          .message = std::format(
              "sparse LU ({}): the matrix is singular to working precision "
              "({} perturbed pivots) and the right-hand side is not in its "
              "range: ||b - A x|| / ||b|| = {:.2e} after refinement (x holds "
              "the last iterate)",
              backend_name(sym.backend()),
              m_stats_.last_perturbations,
              bmax > 0.0 ? rmax / bmax : rmax),
      });
    }
  }
  return count;
}

Expected<> Numeric::refined_solve(std::span<const double> values,
                                  std::span<double> rhs,
                                  bool transpose)
{
  if (!m_symbolic_
      || std::cmp_not_equal(values.size(), m_symbolic_->pattern().nnz()))
  {
    return std::unexpected(Error {
        .status = Status::invalid,
        .message = "sparse LU: refined solve with a wrong value count",
    });
  }
  const auto& sym = *m_symbolic_;
  const auto max_iter = sym.options().refine_max_iter;
  if (max_iter <= 0) {
    return transpose ? solve_transpose(rhs) : solve(rhs);  // off: plain
  }
  const auto n = static_cast<std::size_t>(sym.pattern().n);
  if (!factored() || rhs.size() != n) {
    return transpose ? solve_transpose(rhs) : solve(rhs);  // their error
  }
  if (m_ref_b_.size() != n) {
    m_ref_b_.assign(n, 0.0);
    m_ref_r_.assign(n, 0.0);
    m_ref_den_.assign(n, 0.0);
    m_ref_x_.assign(n, 0.0);
  }
  std::ranges::copy(rhs, m_ref_b_.begin());
  if (auto r = transpose ? solve_transpose(rhs) : solve(rhs); !r) {
    return r;
  }
  const auto& p = sym.pattern();
  const double tol = sym.options().refine_tol;
  const bool add_berr =
      sym.options().refine_berr == BerrMode::arioli_demmel_duff;
  if (add_berr && m_ref_amax_.size() != n) {
    m_ref_amax_.assign(n, 0.0);
  }
  if (p.n <= 64 && m_stats_.last_perturbations == 0 && tol > 0.0) {
    const auto* bn = builtin_numeric(sym, m_handle_.get());
    if (factor_healthy_for_skip(bn)) {
      const double sample = full_small_residual_berr(
          *static_cast<const BuiltinSymbolic*>(sym.handle()),
          *bn,
          p,
          values.data(),
          rhs.data(),
          m_ref_b_.data(),
          transpose,
          add_berr);
      if (sample <= 0.25 * tol) {
        ++m_stats_.skipped_refinements;
        ++m_stats_.refined_solves;
        m_stats_.last_berr_initial = sample;
        m_stats_.last_berr = sample;
        m_stats_.last_refine_steps = 0;
        return {};
      }
    }
  }
  const double* v = values.data();
  const double* x = rhs.data();
  const auto berr_of = [&]
  {
    return residual_berr(p,
                         v,
                         x,
                         m_ref_b_.data(),
                         m_ref_r_.data(),
                         m_ref_den_.data(),
                         transpose,
                         m_ref_amax_.data(),
                         add_berr);
  };
  double best = berr_of();
  ++m_stats_.refined_solves;
  m_stats_.last_berr_initial = best;
  std::int32_t steps = 0;
  if (best <= tol) {
    ++m_stats_.skipped_refinements;
  }
  while (steps < max_iter && best > tol) {
    std::ranges::copy(rhs, m_ref_x_.begin());
    // the correction d = op(A)^-1 r, in place in r
    if (const auto st = raw_solve(m_ref_r_, transpose); st != Status::ok) {
      std::ranges::copy(m_ref_x_, rhs.begin());
      break;  // keep the best x; the solve itself worked once
    }
    for (std::size_t i = 0; i < n; ++i) {
      rhs[i] += m_ref_r_[i];
    }
    ++steps;
    const double berr = berr_of();
    if (!(berr < best)) {
      // no progress: undo, so berr never grows (Arioli–Demmel–Duff)
      std::ranges::copy(m_ref_x_, rhs.begin());
      break;
    }
    const bool stagnating = berr > 0.5 * best;
    best = berr;
    if (stagnating) {
      break;  // not halved: further steps would not pay
    }
  }
  m_stats_.refine_steps += steps;
  m_stats_.last_refine_steps = steps;
  m_stats_.last_berr = best;
  if (m_stats_.last_perturbations > 0) {
    // perturbed pivots (A singular to working precision): x solves
    // (A + E) x = b.  For b in the range of A the refinement drives
    // r = b − A x to the rounding level; for b off it (inconsistent) x
    // grows along the null space as 1/sqrt(eps) and r stays O(‖b‖) --
    // the componentwise berr is then small (|A||x| is huge), so the
    // normwise ‖r‖ / ‖b‖ decides.  Never an ok x for an inconsistent b.
    (void)berr_of();  // r of the x kept
    double rmax = 0.0;
    double bmax = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      rmax = std::max(rmax, std::abs(m_ref_r_[i]));
      bmax = std::max(bmax, std::abs(m_ref_b_[i]));
    }
    if (!(rmax <= k_perturbed_residual_max * bmax)) {
      return std::unexpected(Error {
          .status = Status::singular,
          .message = std::format(
              "sparse LU ({}): the matrix is singular to working precision "
              "({} perturbed pivots) and the right-hand side is not in its "
              "range: ||b - A x|| / ||b|| = {:.2e} after refinement (x holds "
              "the last iterate)",
              backend_name(sym.backend()),
              m_stats_.last_perturbations,
              bmax > 0.0 ? rmax / bmax : rmax),
      });
    }
  }
  return {};
}

Expected<double> Numeric::condest(std::span<const double> values)
{
  // Hager–Higham (gtlu::condest, condition.cpp), the estimator of before
  auto r = gtlu::condest(*this,
                         values,
                         CondOptions {
                             .norm = CondNorm::one,
                             .kind = CondKind::normwise,
                             .estimator = NormEstimator::hager,
                         });
  if (!r) {
    return std::unexpected(std::move(r.error()));
  }
  m_stats_.last_condest = r->kappa;
  return r->kappa;
}

std::size_t Numeric::memory_bytes() const noexcept
{
  return sizeof(*this)
      + (sizeof(double)
         * (m_ref_b_.capacity() + m_ref_r_.capacity() + m_ref_den_.capacity()
            + m_ref_x_.capacity()))
      + (m_handle_ != nullptr
             ? m_symbolic_->ops()->numeric_bytes(m_handle_.get())
             : 0);
}

void multiply(const Pattern& p,
              std::span<const double> values,
              std::span<const double> x,
              std::span<double> y,
              bool transpose) noexcept
{
  const Index n = p.n;
  const Index* col_ptr = p.col_ptr.data();
  const Index* row_idx = p.row_idx.data();
  const double* v = values.data();
  const double* xp = x.data();
  double* yp = y.data();
  if (transpose) {
    for (Index j = 0; j < n; ++j) {
      double acc = 0.0;
      for (Index q = col_ptr[j]; q < col_ptr[j + 1]; ++q) {
        acc += v[q] * xp[row_idx[q]];
      }
      yp[j] = acc;
    }
    return;
  }
  std::fill_n(yp, n, 0.0);
  for (Index j = 0; j < n; ++j) {
    const double xj = xp[j];
    for (Index q = col_ptr[j]; q < col_ptr[j + 1]; ++q) {
      yp[row_idx[q]] += v[q] * xj;
    }
  }
}

Expected<std::vector<Index>> amd_order(const Pattern& p)
{
  if (const auto why = pattern_defect(p); !why.empty()) {
    return std::unexpected(Error {
        .status = Status::invalid,
        .message = "amd_order: malformed CSC pattern: " + why,
    });
  }
  try {
    std::vector<std::vector<Index>> adj(static_cast<std::size_t>(p.n));
    for (Index j = 0; j < p.n; ++j) {
      for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
        if (const Index i = p.row_idx[q]; i != j) {
          adj[static_cast<std::size_t>(i)].push_back(j);
          adj[static_cast<std::size_t>(j)].push_back(i);
        }
      }
    }
    for (auto& a : adj) {
      std::ranges::sort(a);
      const auto [first, last] = std::ranges::unique(a);
      a.erase(first, last);
    }
    return detail::amd_graph_order(std::move(adj));
  } catch (const std::bad_alloc&) {
    return std::unexpected(Error {
        .status = Status::out_of_memory,
        .message = "amd_order: out of memory",
    });
  }
}

std::optional<double> backward_error(const Pattern& p,
                                     std::span<const double> values,
                                     std::span<const double> x,
                                     std::span<const double> b,
                                     bool transpose)
{
  const auto n = static_cast<std::size_t>(std::max<Index>(p.n, 0));
  if (p.col_ptr.size() != p.n + 1 || std::cmp_not_equal(values.size(), p.nnz())
      || x.size() != n || b.size() != n)
  {
    return std::nullopt;
  }
  std::vector<double> r(n, 0.0);
  std::vector<double> den(n, 0.0);
  return residual_berr(
      p, values.data(), x.data(), b.data(), r.data(), den.data(), transpose);
}

std::size_t Numeric::fill_nnz() const noexcept
{
  return factored() ? m_symbolic_->ops()->fill_nnz(m_handle_.get()) : 0;
}

std::string detail::csc_pattern_defect(const Pattern& p)
{
  return pattern_defect(p);
}

}  // namespace gtlu
