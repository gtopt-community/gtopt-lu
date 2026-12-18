// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      basis_lu_solve.cpp
 * @brief     BasisLu: hypersparse FTRAN / BTRAN, Forrest–Tomlin and
 *            product-form updates
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Operator form of the factors (basis_lu.cpp): B = L R^-1 U, so
 *
 *   FTRAN  x = B^-1 a   = U^-1 · R · L^-1 · a      (then the PF etas)
 *   BTRAN  y = B^-T c   = L^-T · R^T · U^-T · c    (PF etas first)
 *
 * with R = R_k ··· R_1, R_t = I − e_r eta_t^T the row eta of update t.
 *
 * Each triangular stage (L, U, U^T, L^T) runs either as the dense sweep
 * over the pivots in order, O(pivots + flops), or hypersparse: the
 * nonzero set of the result is the set of nodes reachable from the
 * nonzeros of the right-hand side in the graph of the factor, and a
 * depth-first search returns it in topological order (Gilbert and
 * Peierls, SIAM J. Sci. Stat. Comput. 9, 1988), O(flops).  The choice is
 * made per stage as in Hall and McKinnon (Comput. Optim. Appl. 32, 2005):
 * hypersparse when the right-hand side is sparse and the results of the
 * stage have been sparse (a running average); a search whose reach
 * passes twice the density threshold stops and the dense sweep runs.
 *
 * The Forrest–Tomlin update (Math. Programming 2, 1972): with slot s
 * pivoted on row r, the spike L^-1 a_q (after the R etas) replaces
 * column s of U; row r's other entries lie right of the pivot, so they
 * are eliminated by the rows of U that pivot them, in pivot order (a
 * sparse U^T solve restricted to that row, driven by a heap of
 * positions), which gives the row eta and the new diagonal
 * d = spike_r − eta · spike; the pivot (r, s) moves to the end of the
 * order.  det B_new = alpha_p det B_old, so d must equal alpha_p · d_old
 * up to rounding: a relative mismatch above `update_tolerance`, a tiny
 * or non-finite d reject the update (Koberstein, PhD thesis 2005, uses
 * the same comparison to trigger a refactor).
 */

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <utility>

#include <gtlu/basis_lu.hpp>

namespace gtlu
{

namespace
{

// the stages with a density prediction (index into m_avg_)
constexpr std::size_t stage_l = 0;
constexpr std::size_t stage_u = 1;
constexpr std::size_t stage_ut = 2;
constexpr std::size_t stage_lt = 3;

// work of a solve beyond its stages (solve_work_total): the fixed part
// and the result entries
constexpr std::int64_t solve_work_fixed = 115;
constexpr std::int64_t solve_work_result = 6;

/// Depth-first reach of the nonzeros of `v` in a graph given by `adj`
/// (node -> span of successors).  The reached nodes are written to
/// topo[start, n) in topological order (every node before its
/// successors) and `start` is returned, or −1 when the work of the
/// search (nodes plus successors examined) passes `limit` (nothing
/// modified but the marks): the dense sweep is then cheaper.
template<class Adj>
[[nodiscard]] Index basis_lu_reach(const SparseVec& v,
                                   const Adj& adj,
                                   std::int64_t limit,
                                   IndexVector<std::uint32_t>& visit,
                                   std::uint32_t stamp,
                                   IndexVector<Index>& stack,
                                   IndexVector<Index>& stack_pos,
                                   IndexVector<Index>& topo,
                                   Index n,
                                   double tol)
{
  Index out = n;
  std::int64_t work = 0;
  for (Index t = 0; t < v.count; ++t) {
    const Index seed = v.index[t];
    // a listed zero (an earlier stage cancelled it) starts no search: a
    // node only reachable from zeros stays zero
    if (visit[seed] == stamp || std::abs(v.array[seed]) <= tol) {
      continue;
    }
    visit[seed] = stamp;
    Index sp = 1;
    stack[0] = seed;
    stack_pos[0] = 0;
    while (sp > 0) {
      const Index node = stack[sp - 1];
      const std::span<const Index> next = adj(node);
      const auto len = static_cast<Index>(next.size());
      Index p = stack_pos[sp - 1];
      const Index p0 = p;
      while (p < len && visit[next[static_cast<std::size_t>(p)]] == stamp) {
        ++p;
      }
      work += p - p0 + 1;
      if (work > limit) {
        return -1;
      }
      if (p < len) {
        const Index child = next[static_cast<std::size_t>(p)];
        stack_pos[sp - 1] = p + 1;
        visit[child] = stamp;
        if (adj(child).empty()) {
          topo[--out] = child;  // a leaf finishes at once
          continue;
        }
        stack[sp] = child;
        stack_pos[sp] = 0;
        ++sp;
      } else {
        --sp;
        topo[--out] = node;
      }
    }
  }
  return out;
}

/// x_i − a_i · t with the cancellation test: a result with |x_i| <=
/// k · |x_i before| is what is left of two nearly equal terms, the
/// rounding error of the larger one, so it becomes 0 (k = c · eps, the
/// relative zero tolerance of `roundoff_drop`).  The scale is the entry's
/// own operands, so an entry small by the data (a tiny right-hand side,
/// a badly scaled basis) is kept: no floor relative to the vector.  A NaN
/// stays.
[[nodiscard]] inline double basis_lu_cancel(double old,
                                            double now,
                                            double k) noexcept
{
  return std::abs(now) <= k * std::abs(old) ? 0.0 : now;
}

/// The same, counting a drop (the update-file stages: their entries are
/// few).
[[nodiscard]] inline double basis_lu_cancel(double old,
                                            double now,
                                            double k,
                                            std::int64_t& drops) noexcept
{
  const double kept = basis_lu_cancel(old, now, k);
  drops += static_cast<std::int64_t>(kept != now);
  return kept;
}

/// x_i -= a_i · t over one factor column / row, with the cancellation
/// test (raw pointers: the stores cannot alias the loop bounds).  The
/// drops are not counted here: that cost 7-10 % of the solve
/// instructions.
inline void basis_lu_axpy(double* va,
                          const Index* idx,
                          const double* val,
                          Index n,
                          double t,
                          double k) noexcept
{
  for (Index q = 0; q < n; ++q) {
    const Index i = idx[q];
    const double old = va[i];
    const double now = old - (val[q] * t);
    va[i] = basis_lu_cancel(old, now, k);
  }
}

/// The same, listing the positions that were zero (the index list of a
/// dense sweep grows with the fill); false when the list is full.
inline bool basis_lu_axpy_list(double* va,
                               Index* vi,
                               Index& cnt,
                               Index cap,
                               const Index* idx,
                               const double* val,
                               Index n,
                               double t,
                               double k) noexcept
{
  if (cnt + n <= cap) {
    // room for every entry: the position is always written and the count
    // only advances on a new nonzero, so there is no branch on the fill
    // (whether a position was zero is data-dependent and mispredicts)
    Index c = cnt;
    for (Index q = 0; q < n; ++q) {
      const Index i = idx[q];
      const double old = va[i];
      const double now = old - (val[q] * t);
      va[i] = basis_lu_cancel(old, now, k);
      vi[c] = i;
      c += static_cast<Index>(old == 0.0);
    }
    cnt = c;
    return true;
  }
  bool fits = true;
  for (Index q = 0; q < n; ++q) {
    const Index i = idx[q];
    const double old = va[i];
    const double now = old - (val[q] * t);
    va[i] = basis_lu_cancel(old, now, k);
    if (old == 0.0) {
      if (cnt < cap) {
        vi[cnt++] = i;
      } else {
        fits = false;
      }
    }
  }
  return fits;
}

/// Grows `v` to at least `n` elements, keeping its content: to the
/// larger of twice its size and `headroom` times `n`.
template<class T>
void basis_lu_solve_ensure(IndexVector<T>& v, Index n, double headroom)
{
  if (v.size() < n) {
    const auto twice = static_cast<std::int64_t>(v.size()) * 2;
    const auto room = static_cast<std::int64_t>(
        std::ceil(static_cast<double>(n) * std::max(headroom, 1.0)));
    const auto cap = std::min<std::int64_t>(std::max(twice, room),
                                            std::numeric_limits<Index>::max());
    v.resize(static_cast<Index>(std::max<std::int64_t>(cap, n)));
  }
}

/// The running density average of a stage (Hall–McKinnon's prediction).
void basis_lu_note_density(double& avg, Index count, Index m) noexcept
{
  const double d = m > 0 ? static_cast<double>(count) / m : 0.0;
  avg = (0.9 * avg) + (0.1 * d);
}

/// How many entries ahead the dense sweeps prefetch: their reads of the
/// work vector (and of the factor's per-pivot arrays) are a gather by
/// row index, a cache miss each on a large basis, while the pivot list
/// that gives the rows is read in order, so the addresses are known in
/// advance.  A hint only: no result changes.
constexpr Index sweep_prefetch = 16;

/// True for +0.0 only: a sweep may skip storing 0.0 over it.  -0.0
/// (an exact cancellation) is still overwritten with +0.0, as before
/// the skip, so the work vectors stay bit for bit what they were.
[[nodiscard]] inline bool basis_lu_pos_zero(double x) noexcept
{
  return std::bit_cast<std::uint64_t>(x) == 0;
}

/// Prefetch hint for a read of `p` (no-op where unsupported).
inline void basis_lu_prefetch(const void* p) noexcept
{
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(p, 0, 1);
#else
  (void)p;
#endif
}

}  // namespace

std::uint32_t BasisLu::next_stamp() noexcept
{
  if (++m_stamp_ == 0) {
    std::ranges::fill(m_visit_, 0U);
    m_stamp_ = 1;
  }
  return m_stamp_;
}

void BasisLu::push_new(SparseVec& v, Index i, double old) noexcept
{
  // a position that was zero may be unlisted: list it (a duplicate is
  // harmless until finish_vec, which removes them)
  if (old == 0.0 && v.count >= 0) {
    m_pushed_ = true;
    if (v.count < v.index.size()) {
      v.index[v.count++] = i;
    } else {
      v.rebuild_index();
    }
  }
}

void BasisLu::finish_list(SparseVec& v, Index cnt, bool fits) noexcept
{
  if (v.count < 0) {
    return;  // no list kept
  }
  if (cnt != v.count) {
    m_pushed_ = true;  // positions listed by a sweep (maybe twice)
  }
  v.count = cnt;
  if (!fits) {
    v.rebuild_index();  // the list overflowed: one scan
  }
}

void BasisLu::zero_tiny(SparseVec& v) const noexcept
{
  for (Index t = 0; t < v.count; ++t) {
    const Index i = v.index[t];
    if (tiny(v.array[i])) {
      v.array[i] = 0.0;
    }
  }
}

void BasisLu::begin_hint(SolveHint hint) noexcept
{
  m_hint_ = hint.expected_density;
  m_stream_ = std::min(hint.stream, max_density_streams - 1);
  if (m_stream_ != 0) {
    m_avgs_[0] = m_avg_;
    m_avg_ = m_avgs_[m_stream_];
  }
}

void BasisLu::end_hint() noexcept
{
  if (m_stream_ != 0) {
    m_avgs_[m_stream_] = m_avg_;
    m_avg_ = m_avgs_[0];
    m_stream_ = 0;
  }
  m_hint_ = -1.0;
}

std::int64_t BasisLu::search_budget(Index dense_len) const noexcept
{
  if (m_opts_.solve_mode == SolveMode::hypersparse) {
    return std::numeric_limits<std::int64_t>::max();
  }
  // the search stops once it costs about what the dense sweep over the
  // pivots with work would (Hall and McKinnon 2005 switch on predicted
  // density; this bounds the loss of a wrong prediction)
  return static_cast<std::int64_t>(
      m_opts_.hyper_budget
      * static_cast<double>(std::max<Index>(dense_len, 1)));
}

bool BasisLu::use_hyper(Index in_count, double& avg) const noexcept
{
  switch (m_opts_.solve_mode) {
    case SolveMode::dense:
      return false;
    case SolveMode::hypersparse:
      return in_count >= 0;
    case SolveMode::automatic:
      break;
  }
  const double lim = m_opts_.hyper_density * m_m_;
  const double predicted = m_hint_ >= 0.0 ? m_hint_ : avg;
  return in_count >= 0 && in_count < lim && predicted * m_m_ < lim;
}

void BasisLu::finish_vec(SparseVec& v) noexcept
{
  if (m_clean_) {
    m_clean_ = false;  // the last stage listed exactly the kept entries
    return;
  }
  const double tol = m_opts_.drop_tolerance;
  if (v.count < 0) {
    v.drop_small(tol);
    return;
  }
  if (!m_pushed_) {
    // the list came from one search or one scan: no duplicates
    v.drop_small(tol);
    return;
  }
  // an update file listed positions: drop the small entries and the
  // positions listed twice
  m_pushed_ = false;
  const std::uint32_t st = next_stamp();
  Index c = 0;
  for (Index t = 0; t < v.count; ++t) {
    const Index i = v.index[t];
    const double a = v.array[i];
    if (a == 0.0 || m_visit_[i] == st) {
      continue;
    }
    if (std::abs(a) <= tol) {
      v.array[i] = 0.0;
      continue;
    }
    m_visit_[i] = st;
    v.index[c++] = i;
  }
  v.count = c;
}

std::int64_t BasisLu::solve_work_total() const noexcept
{
  // units of about 7 instructions (fitted to the instruction counts of
  // the solves and updates of 145 replayed simplex paths, spread 4.8-11
  // per unit): a search node, a pivot visited by a sweep or an eta
  // entry read, a multiply-add, a dense stage's fixed part
  std::int64_t flops = 0;
  for (const auto f : m_stats_.flops_by_stage) {
    flops += f;
  }
  return (7 * m_stats_.hyper_reach) + (4 * m_stats_.sweep_work) + (3 * flops)
      + (180 * m_stats_.dense_stages);
}

// ------------------------------------------------------------------ FTRAN

void BasisLu::ftran_l(SparseVec& v)
{
  const Index nl = m_l_prow_.size();
  if (nl == 0) {
    return;
  }
  const Index m = m_m_;
  if (use_hyper(v.count, m_avg_[stage_l])) {
    const std::int64_t limit = search_budget(nl);
    const auto adj = [this](Index r) -> std::span<const Index>
    {
      const Index k = m_l_of_row_[r];
      if (k < 0) {
        return {};
      }
      const Index b = m_l_start_[k];
      return {m_l_idx_.data() + b,
              static_cast<std::size_t>(m_l_start_[k + 1] - b)};
    };
    zero_tiny(v);  // the search skips them: none may stay behind
    const Index start = basis_lu_reach(v,
                                       adj,
                                       limit,
                                       m_visit_,
                                       next_stamp(),
                                       m_stack_,
                                       m_stack_pos_,
                                       m_topo_,
                                       m,
                                       m_drop_);
    if (start >= 0) {
      ++m_stats_.hyper_stages;
      m_stats_.hyper_reach += m - start;
      for (Index t = start; t < m; ++t) {
        const Index r = m_topo_[t];
        const Index k = m_l_of_row_[r];
        const double xr = v.array[r];
        if (tiny(xr)) {
          v.array[r] = 0.0;  // roundoff: no fill from it
          continue;
        }
        if (k < 0) {
          continue;
        }
        const Index b = m_l_start_[k];
        const Index n = m_l_start_[k + 1] - b;
        m_stats_.flops_by_stage[stage_l] += n;
        basis_lu_axpy(v.array.data(),
                      m_l_idx_.data() + b,
                      m_l_val_.data() + b,
                      n,
                      xr,
                      m_cancel_);
      }
      v.count = m - start;
      for (Index t = start; t < m; ++t) {
        v.index[t - start] = m_topo_[t];
      }
      basis_lu_note_density(m_avg_[stage_l], v.count, m);
      return;
    }
    ++m_stats_.hyper_bailouts;
  }
  ++m_stats_.dense_stages;
  ++m_stats_.dense_by_stage[stage_l];
  m_stats_.sweep_work += nl;
  const double tol = m_drop_;
  double* va = v.array.data();
  Index cnt = v.count;
  bool fits = cnt >= 0;
  const Index* l_prow = m_l_prow_.data();
  for (Index k = 0; k < nl; ++k) {
    if (k + sweep_prefetch < nl) {
      basis_lu_prefetch(va + l_prow[k + sweep_prefetch]);
    }
    const Index r = l_prow[k];
    const double xr = va[r];
    if (std::abs(xr) <= tol) {
      if (!basis_lu_pos_zero(xr)) {
        va[r] = 0.0;
      }
      continue;
    }
    const Index b = m_l_start_[k];
    const Index n = m_l_start_[k + 1] - b;
    m_stats_.flops_by_stage[stage_l] += n;
    if (fits) {
      // the list grows with the fill: no O(m) scan
      fits = basis_lu_axpy_list(va,
                                v.index.data(),
                                cnt,
                                v.size,
                                m_l_idx_.data() + b,
                                m_l_val_.data() + b,
                                n,
                                xr,
                                m_cancel_);
    } else {
      basis_lu_axpy(
          va, m_l_idx_.data() + b, m_l_val_.data() + b, n, xr, m_cancel_);
    }
  }
  finish_list(v, cnt, fits);
  basis_lu_note_density(m_avg_[stage_l], v.count, m);
}

void BasisLu::ftran_r(SparseVec& v) noexcept
{
  const Index ne = m_eta_pivot_.size();
  if (ne == 0) {
    return;
  }
  if (v.count >= 0) {
    // every dot product is zero unless a nonzero sits on a position some
    // row eta reads (an eta only changes v through its dot product)
    bool hit = false;
    for (Index t = 0; t < v.count && !hit; ++t) {
      hit = m_eta_col_[v.index[t]] != 0;
    }
    if (!hit) {
      ++m_stats_.eta_skips;
      return;
    }
  }
  m_stats_.sweep_work += m_eta_idx_.size() + ne;
  for (Index t = 0; t < ne; ++t) {
    double dot = 0.0;
    for (Index q = m_eta_start_[t]; q < m_eta_start_[t + 1]; ++q) {
      dot += m_eta_val_[q] * v.array[m_eta_idx_[q]];
    }
    if (dot != 0.0) {
      const Index r = m_eta_pivot_[t];
      const double old = v.array[r];
      v.array[r] =
          basis_lu_cancel(old, old - dot, m_cancel_, m_stats_.roundoff_drops);
      push_new(v, r, old);
    }
  }
}

void BasisLu::ftran_u(SparseVec& v)
{
  const Index m = m_m_;
  const double fin = m_opts_.drop_tolerance;
  SparseVec& w = m_work_;  // slot space, all zero
  bool done = false;
  if (use_hyper(v.count, m_avg_[stage_u])) {
    const std::int64_t limit = search_budget(static_cast<Index>(m_ucd_.size()));
    const auto adj = [this](Index r) -> std::span<const Index>
    {
      const Index s = m_pcol_[r];
      return {m_uc_idx_.data() + m_uc_start_[s],
              static_cast<std::size_t>(m_uc_len_[s])};
    };
    zero_tiny(v);  // the search skips them: none may stay behind
    const Index start = basis_lu_reach(v,
                                       adj,
                                       limit,
                                       m_visit_,
                                       next_stamp(),
                                       m_stack_,
                                       m_stack_pos_,
                                       m_topo_,
                                       m,
                                       m_drop_);
    if (start >= 0) {
      ++m_stats_.hyper_stages;
      m_stats_.hyper_reach += m - start;
      Index c = 0;
      const double tol = m_drop_;
      double* va = v.array.data();
      double* wa = w.array.data();
      Index* wi = w.index.data();
      std::int64_t flops = 0;
      for (Index t = start; t < m; ++t) {
        const Index r = m_topo_[t];
        const double zr = va[r];
        va[r] = 0.0;
        if (std::abs(zr) <= tol) {
          continue;
        }
        const Index s = m_pcol_[r];
        const double xs = zr / m_diag_[r];
        const double ax = std::abs(xs);
        if (ax > fin) {  // the final drop, done here
          wa[s] = xs;
          wi[c++] = s;
        }
        const Index b = m_uc_start_[s];
        const Index n = m_uc_len_[s];
        flops += n;
        basis_lu_axpy(
            va, m_uc_idx_.data() + b, m_uc_val_.data() + b, n, xs, m_cancel_);
      }
      m_stats_.flops_by_stage[stage_u] += flops;
      w.count = c;
      m_stats_.hyper_nonzero += c;
      m_stats_.hyper_reach_u += m - start;
      done = true;
    } else {
      ++m_stats_.hyper_bailouts;
    }
  }
  if (!done) {
    ftran_u_dense(v, w);
  }
  basis_lu_note_density(m_avg_[stage_u], w.count, m);
  m_pushed_ = false;  // the new list has no duplicates
  m_clean_ = true;  // nor entries at the drop tolerance: no finish pass
  // v (row space) is all zero now: hand the result over
  std::swap(v.array, w.array);
  std::swap(v.index, w.index);
  v.count = w.count;
  w.count = 0;
}

void BasisLu::ftran_u_dense(SparseVec& v, SparseVec& w)
{
  const double fin = m_opts_.drop_tolerance;
  ++m_stats_.dense_stages;
  ++m_stats_.dense_by_stage[stage_u];
  m_stats_.sweep_work += v.count < 0
      ? m_order_.size()
      : static_cast<Index>(m_ucd_.size()) + v.count;
  Index c = 0;
  if (v.count < 0) {
    // no index list: every pivot, last to first
    for (Index p = m_order_.size() - 1; p >= 0; --p) {
      const Index r = m_order_[p];
      if (r < 0) {
        continue;
      }
      const double zr = v.array[r];
      if (tiny(zr)) {
        v.array[r] = 0.0;
        continue;
      }
      v.array[r] = 0.0;
      const Index s = m_pcol_[r];
      const double xs = zr / m_diag_[r];
      const double ax = std::abs(xs);
      if (ax > fin) {  // the final drop, done here
        w.array[s] = xs;
        w.index[c++] = s;
      }
      const Index b = m_uc_start_[s];
      m_stats_.flops_by_stage[stage_u] += m_uc_len_[s];
      basis_lu_axpy(v.array.data(),
                    m_uc_idx_.data() + b,
                    m_uc_val_.data() + b,
                    m_uc_len_[s],
                    xs,
                    m_cancel_);
    }
    w.count = c;
    return;
  }
  // only the pivots whose U column is not empty, last to first; the
  // others (logicals, most of the triangular part) change nothing below
  // them, so their values are final at the end and one pass over the
  // index list (kept through the fill) finishes them
  const double tol = m_drop_;
  double* va = v.array.data();
  double* wa = w.array.data();
  Index* wi = w.index.data();
  const UcSweep* ucd = m_ucd_.data();
  Index cnt = v.count;
  bool fits = true;
  std::int64_t flops = 0;
  for (auto t = static_cast<Index>(m_ucd_.size()) - 1; t >= 0; --t) {
    if (t >= sweep_prefetch) {
      basis_lu_prefetch(va + std::max<Index>(ucd[t - sweep_prefetch].row, 0));
    }
    const UcSweep& e = ucd[t];
    const Index r = e.row;
    if (r < 0) {
      continue;
    }
    const double zr = va[r];
    if (basis_lu_pos_zero(zr)) {
      continue;  // most pivots: no store, the cache line stays clean
    }
    va[r] = 0.0;
    if (std::abs(zr) <= tol) {
      continue;
    }
    const Index s = e.slot;
    const double xs = zr / e.diag;
    const double ax = std::abs(xs);
    if (ax > fin) {  // the final drop, done here
      wa[s] = xs;
      wi[c++] = s;
    }
    const Index b = e.start;
    const Index n = e.len;
    flops += n;
    if (fits) {
      fits = basis_lu_axpy_list(va,
                                v.index.data(),
                                cnt,
                                v.size,
                                m_uc_idx_.data() + b,
                                m_uc_val_.data() + b,
                                n,
                                xs,
                                m_cancel_);
    } else {
      basis_lu_axpy(
          va, m_uc_idx_.data() + b, m_uc_val_.data() + b, n, xs, m_cancel_);
    }
  }
  m_stats_.flops_by_stage[stage_u] += flops;
  finish_list(v, cnt, fits);
  const Index* vi = v.index.data();
  const Index* pcol = m_pcol_.data();
  const double* diag = m_diag_.data();
  const Index nv = v.count;
  for (Index t = 0; t < nv; ++t) {
    if (t + sweep_prefetch < nv) {
      const Index ra = vi[t + sweep_prefetch];
      basis_lu_prefetch(va + ra);
      basis_lu_prefetch(pcol + ra);
      basis_lu_prefetch(diag + ra);
    }
    const Index r = vi[t];
    const double zr = va[r];
    if (basis_lu_pos_zero(zr)) {
      continue;  // done above or listed twice
    }
    va[r] = 0.0;
    if (std::abs(zr) <= tol) {
      continue;  // roundoff
    }
    const Index s = pcol[r];
    const double xs = zr / diag[r];
    const double ax = std::abs(xs);
    if (ax > fin) {  // the final drop, done here
      wa[s] = xs;
      wi[c++] = s;
    }
  }
  w.count = c;
}

void BasisLu::ftran_pf(SparseVec& v) noexcept
{
  const Index ne = m_eta_pivot_.size();
  m_stats_.sweep_work += m_eta_idx_.size() + ne;
  for (Index t = 0; t < ne; ++t) {
    const Index s = m_eta_pivot_[t];
    const double xs0 = v.array[s];
    if (tiny(xs0)) {
      v.array[s] = 0.0;
      continue;
    }
    const double xs = xs0 / m_eta_alpha_[t];
    v.array[s] = xs;
    for (Index q = m_eta_start_[t]; q < m_eta_start_[t + 1]; ++q) {
      const Index i = m_eta_idx_[q];
      const double old = v.array[i];
      v.array[i] = basis_lu_cancel(
          old, old - (m_eta_val_[q] * xs), m_cancel_, m_stats_.roundoff_drops);
      push_new(v, i, old);
    }
  }
}

bool BasisLu::fits_size(const SparseVec& v) const noexcept
{
  if (v.size == m_m_) {
    return true;
  }
  if (v.size < m_m_ || std::cmp_less(v.array.size(), v.size)) {
    return false;
  }
  if (v.count >= 0) {
    if (std::cmp_less(v.index.size(), v.count)) {
      return false;
    }
    for (Index t = 0; t < v.count; ++t) {
      if (v.index[t] < 0 || v.index[t] >= m_m_) {
        return false;
      }
    }
    return true;
  }
  for (Index i = m_m_; i < v.size; ++i) {
    if (v.array[i] != 0.0) {
      return false;
    }
  }
  return true;
}

bool BasisLu::fits_size(std::span<const double> v) const noexcept
{
  if (std::cmp_less(v.size(), m_m_)) {
    return false;
  }
  return std::ranges::all_of(v.subspan(static_cast<std::size_t>(m_m_)),
                             [](double x) { return x == 0.0; });
}

void BasisLu::fit_in(const SparseVec& v)
{
  if (m_fit_.size != m_m_) {
    m_fit_.resize(m_m_);
  }
  m_fit_.clear();
  if (v.count >= 0) {
    for (Index t = 0; t < v.count; ++t) {
      const Index i = v.index[t];
      if (v.array[i] != 0.0 && m_fit_.array[i] == 0.0) {
        m_fit_.push(i, v.array[i]);
      }
    }
  } else {
    for (Index i = 0; i < m_m_; ++i) {
      m_fit_.array[i] = v.array[i];
    }
    m_fit_.count = -1;
  }
}

void BasisLu::fit_out(SparseVec& v)
{
  if (v.count >= 0) {
    for (Index t = 0; t < v.count; ++t) {
      v.array[v.index[t]] = 0.0;
    }
  } else {
    for (Index i = 0; i < m_m_; ++i) {
      v.array[i] = 0.0;
    }
  }
  if (m_fit_.count >= 0) {
    for (Index t = 0; t < m_fit_.count; ++t) {
      const Index i = m_fit_.index[t];
      v.array[i] = m_fit_.array[i];
      v.index[t] = i;
    }
    v.count = m_fit_.count;
  } else {
    for (Index i = 0; i < m_m_; ++i) {
      v.array[i] = m_fit_.array[i];
    }
    v.count = -1;
  }
  m_fit_.clear();
}

void BasisLu::refuse_size() noexcept
{
  ++m_stats_.size_mismatches;
  m_last_solve_ok_ = false;
  assert(!m_opts_.assert_size_mismatch
         && "BasisLu: solve or update vector of the wrong size");
}

void BasisLu::ftran(SparseVec& v, bool save_spike, SolveHint hint)
{
  m_last_solve_ok_ = true;
  if (!m_factored_) {
    return;
  }
  if (v.size == m_m_) {
    ftran_m(v, save_spike, hint);
    return;
  }
  if (!fits_size(v)) {
    refuse_size();
    return;
  }
  // longer than m, entries below m: solve a copy of size m (the solves
  // swap storage with the work vectors, which are of size m), then
  // write it back into v, whose storage and size stay
  ++m_stats_.oversized_solves;
  fit_in(v);
  ftran_m(m_fit_, save_spike, hint);
  fit_out(v);
}

void BasisLu::ftran_m(SparseVec& v, bool save_spike, SolveHint hint)
{
  begin_hint(hint);
  ++m_stats_.ftrans;
  const std::int64_t w0 = solve_work_total();
  m_pushed_ = false;
  m_clean_ = false;
  if (v.count < 0) {
    v.rebuild_index();
  }
  ftran_l(v);
  const bool ft = m_opts_.update == UpdateMethod::forrest_tomlin;
  if (ft) {
    ftran_r(v);
    if (save_spike) {
      m_spike_.clear();
      for (Index t = 0; t < v.count; ++t) {
        const Index i = v.index[t];
        const double a = v.array[i];
        if (a != 0.0 && m_spike_.array[i] == 0.0) {
          m_spike_.push(i, a);
        }
      }
      m_spike_valid_ = true;
    }
  }
  ftran_u(v);
  if (!ft) {
    m_clean_ = false;
    ftran_pf(v);
    m_spike_valid_ = save_spike || m_spike_valid_;
  }
  finish_vec(v);
  m_stats_.last_solve_work = solve_work_total() - w0 + solve_work_fixed
      + (solve_work_result * static_cast<std::int64_t>(v.count));
  m_stats_.solve_work_since_factor += m_stats_.last_solve_work;
  m_stats_.solve_work += m_stats_.last_solve_work;
  end_hint();
}

// ------------------------------------------------------------------ BTRAN

void BasisLu::btran_pf(SparseVec& v) noexcept
{
  m_stats_.sweep_work += m_eta_idx_.size() + m_eta_pivot_.size();
  for (Index t = m_eta_pivot_.size() - 1; t >= 0; --t) {
    const Index s = m_eta_pivot_[t];
    double dot = 0.0;
    for (Index q = m_eta_start_[t]; q < m_eta_start_[t + 1]; ++q) {
      dot += m_eta_val_[q] * v.array[m_eta_idx_[q]];
    }
    const double old = v.array[s];
    const double nv =
        basis_lu_cancel(old, old - dot, m_cancel_, m_stats_.roundoff_drops)
        / m_eta_alpha_[t];
    if (nv != old) {
      v.array[s] = nv;
      push_new(v, s, old);
    }
  }
}

void BasisLu::btran_u(SparseVec& v)
{
  const Index m = m_m_;
  SparseVec& w = m_work_;  // row space, all zero
  bool done = false;
  if (use_hyper(v.count, m_avg_[stage_ut])) {
    // the list may lag the updates by a few rows: a budget, not a count
    const std::int64_t limit = search_budget(m_ur_list_.size());
    const auto adj = [this](Index s) -> std::span<const Index>
    {
      const Index r = m_prow_[s];
      return {m_ur_idx_.data() + m_ur_start_[r],
              static_cast<std::size_t>(m_ur_len_[r])};
    };
    zero_tiny(v);  // the search skips them: none may stay behind
    const Index start = basis_lu_reach(v,
                                       adj,
                                       limit,
                                       m_visit_,
                                       next_stamp(),
                                       m_stack_,
                                       m_stack_pos_,
                                       m_topo_,
                                       m,
                                       m_drop_);
    if (start >= 0) {
      ++m_stats_.hyper_stages;
      m_stats_.hyper_reach += m - start;
      Index c = 0;
      const double tol = m_drop_;
      double* va = v.array.data();
      double* wa = w.array.data();
      Index* wi = w.index.data();
      std::int64_t flops = 0;
      for (Index t = start; t < m; ++t) {
        const Index s = m_topo_[t];
        const double cs = va[s];
        va[s] = 0.0;
        if (std::abs(cs) <= tol) {
          continue;
        }
        const Index r = m_prow_[s];
        const double wr = cs / m_diag_[r];
        wa[r] = wr;
        wi[c++] = r;
        const Index b = m_ur_start_[r];
        const Index n = m_ur_len_[r];
        flops += n;
        basis_lu_axpy(
            va, m_ur_idx_.data() + b, m_ur_val_.data() + b, n, wr, m_cancel_);
      }
      m_stats_.flops_by_stage[stage_ut] += flops;
      w.count = c;
      m_stats_.hyper_nonzero += c;
      m_stats_.hyper_reach_u += m - start;
      done = true;
    } else {
      ++m_stats_.hyper_bailouts;
    }
  }
  if (!done) {
    btran_u_dense(v, w);
  }
  basis_lu_note_density(m_avg_[stage_ut], w.count, m);
  std::swap(v.array, w.array);
  std::swap(v.index, w.index);
  v.count = w.count;
  w.count = 0;
}

void BasisLu::build_ur_list()
{
  m_ur_list_.clear();
  for (Index p = 0; p < m_order_.size(); ++p) {
    const Index r = m_order_[p];
    if (r >= 0 && m_ur_len_[r] > 0) {
      m_ur_list_.push_back(p);
    }
  }
  m_ur_list_dirty_ = false;
}

void BasisLu::btran_u_dense(SparseVec& v, SparseVec& w)
{
  ++m_stats_.dense_stages;
  ++m_stats_.dense_by_stage[stage_ut];
  m_stats_.sweep_work +=
      v.count < 0 ? m_order_.size() : m_ur_list_.size() + v.count;
  Index c = 0;
  if (v.count < 0) {
    // no index list: every pivot, first to last
    for (const Index r : m_order_) {
      if (r < 0) {
        continue;
      }
      const Index s = m_pcol_[r];
      const double cs = v.array[s];
      if (tiny(cs)) {
        v.array[s] = 0.0;
        continue;
      }
      v.array[s] = 0.0;
      const double wr = cs / m_diag_[r];
      w.array[r] = wr;
      w.index[c++] = r;
      const Index b = m_ur_start_[r];
      m_stats_.flops_by_stage[stage_ut] += m_ur_len_[r];
      basis_lu_axpy(v.array.data(),
                    m_ur_idx_.data() + b,
                    m_ur_val_.data() + b,
                    m_ur_len_[r],
                    wr,
                    m_cancel_);
    }
    w.count = c;
    return;
  }
  if (m_ur_list_dirty_) {
    build_ur_list();
  }
  // only the pivots whose U row is not empty, first to last; the rest
  // at the end from the index list (as in ftran_u_dense)
  const double tol = m_drop_;
  double* va = v.array.data();
  double* wa = w.array.data();
  Index* wi = w.index.data();
  const Index* order = m_order_.data();
  const Index* list = m_ur_list_.data();
  const Index nlist = m_ur_list_.size();
  Index cnt = v.count;
  bool fits = true;
  std::int64_t flops = 0;
  const Index* pcol = m_pcol_.data();
  for (Index t = 0; t < nlist; ++t) {
    if (t + sweep_prefetch < nlist) {
      const Index ra = order[list[t + sweep_prefetch]];
      if (ra >= 0) {
        basis_lu_prefetch(va + pcol[ra]);
      }
    }
    const Index r = order[list[t]];
    if (r < 0) {
      continue;
    }
    const Index s = pcol[r];
    const double cs = va[s];
    if (basis_lu_pos_zero(cs)) {
      continue;
    }
    va[s] = 0.0;
    if (std::abs(cs) <= tol) {
      continue;
    }
    const double wr = cs / m_diag_[r];
    wa[r] = wr;
    wi[c++] = r;
    const Index b = m_ur_start_[r];
    const Index n = m_ur_len_[r];
    flops += n;
    if (fits) {
      fits = basis_lu_axpy_list(va,
                                v.index.data(),
                                cnt,
                                v.size,
                                m_ur_idx_.data() + b,
                                m_ur_val_.data() + b,
                                n,
                                wr,
                                m_cancel_);
    } else {
      basis_lu_axpy(
          va, m_ur_idx_.data() + b, m_ur_val_.data() + b, n, wr, m_cancel_);
    }
  }
  m_stats_.flops_by_stage[stage_ut] += flops;
  finish_list(v, cnt, fits);
  const Index* vi = v.index.data();
  const Index nv = v.count;
  for (Index t = 0; t < nv; ++t) {
    if (t + sweep_prefetch < nv) {
      const Index sa = vi[t + sweep_prefetch];
      basis_lu_prefetch(va + sa);
      basis_lu_prefetch(m_prow_.data() + sa);
    }
    const Index s = vi[t];
    const double cs = va[s];
    if (basis_lu_pos_zero(cs)) {
      continue;
    }
    va[s] = 0.0;
    if (std::abs(cs) <= tol) {
      continue;
    }
    const Index r = m_prow_[s];
    wa[r] = cs / m_diag_[r];
    wi[c++] = r;
  }
  w.count = c;
}

void BasisLu::btran_r(SparseVec& v) noexcept
{
  m_stats_.sweep_work += m_eta_pivot_.size();
  for (Index t = m_eta_pivot_.size() - 1; t >= 0; --t) {
    const double wr = v.array[m_eta_pivot_[t]];
    if (tiny(wr)) {
      v.array[m_eta_pivot_[t]] = 0.0;
      continue;
    }
    for (Index q = m_eta_start_[t]; q < m_eta_start_[t + 1]; ++q) {
      const Index k = m_eta_idx_[q];
      const double old = v.array[k];
      v.array[k] = basis_lu_cancel(
          old, old - (m_eta_val_[q] * wr), m_cancel_, m_stats_.roundoff_drops);
      push_new(v, k, old);
    }
  }
}

void BasisLu::btran_l(SparseVec& v)
{
  const Index nl = m_l_prow_.size();
  if (nl == 0) {
    return;
  }
  const Index m = m_m_;
  if (use_hyper(v.count, m_avg_[stage_lt])) {
    const std::int64_t limit = search_budget(m_lr_list_.size());
    const auto adj = [this](Index i) -> std::span<const Index>
    {
      const Index b = m_lr_start_[i];
      return {m_lr_idx_.data() + b,
              static_cast<std::size_t>(m_lr_start_[i + 1] - b)};
    };
    zero_tiny(v);  // the search skips them: none may stay behind
    const Index start = basis_lu_reach(v,
                                       adj,
                                       limit,
                                       m_visit_,
                                       next_stamp(),
                                       m_stack_,
                                       m_stack_pos_,
                                       m_topo_,
                                       m,
                                       m_drop_);
    if (start >= 0) {
      ++m_stats_.hyper_stages;
      m_stats_.hyper_reach += m - start;
      const double tol = m_drop_;
      const double fin = m_opts_.drop_tolerance;
      double* va = v.array.data();
      Index* vi = v.index.data();
      Index c = 0;
      std::int64_t flops = 0;
      for (Index t = start; t < m; ++t) {
        const Index i = m_topo_[t];
        const double xi = va[i];
        if (std::abs(xi) <= tol) {
          va[i] = 0.0;
          continue;
        }
        const Index b = m_lr_start_[i];
        const Index n = m_lr_start_[i + 1] - b;
        flops += n;
        basis_lu_axpy(
            va, m_lr_idx_.data() + b, m_lr_val_.data() + b, n, xi, m_cancel_);
        // the value of i is final (its predecessors came first): the
        // final drop happens here, no finish pass
        const double ax = std::abs(xi);
        if (ax > fin) {
          vi[c++] = i;
        } else {
          va[i] = 0.0;
        }
      }
      m_stats_.flops_by_stage[stage_lt] += flops;
      v.count = c;
      m_pushed_ = false;
      m_clean_ = true;
      basis_lu_note_density(m_avg_[stage_lt], v.count, m);
      return;
    }
    ++m_stats_.hyper_bailouts;
  }
  ++m_stats_.dense_stages;
  ++m_stats_.dense_by_stage[stage_lt];
  m_stats_.sweep_work += m_lr_list_.size();
  // by rows of L, last pivot first: a row's value is final once the rows
  // pivoted after it are done; only the rows with multipliers
  const double tol = m_drop_;
  double* va = v.array.data();
  const Index* list = m_lr_list_.data();
  Index cnt = v.count;
  bool fits = cnt >= 0;
  std::int64_t flops = 0;
  const Index* lr_start = m_lr_start_.data();
  for (Index t = m_lr_list_.size() - 1; t >= 0; --t) {
    if (t >= sweep_prefetch) {
      const Index ia = list[t - sweep_prefetch];
      basis_lu_prefetch(va + ia);
      basis_lu_prefetch(lr_start + ia);
    }
    const Index i = list[t];
    const double xi = va[i];
    if (std::abs(xi) <= tol) {
      if (!basis_lu_pos_zero(xi)) {
        va[i] = 0.0;
      }
      continue;
    }
    const Index b = lr_start[i];
    const Index n = m_lr_start_[i + 1] - b;
    flops += n;
    if (fits) {
      fits = basis_lu_axpy_list(va,
                                v.index.data(),
                                cnt,
                                v.size,
                                m_lr_idx_.data() + b,
                                m_lr_val_.data() + b,
                                n,
                                xi,
                                m_cancel_);
    } else {
      basis_lu_axpy(
          va, m_lr_idx_.data() + b, m_lr_val_.data() + b, n, xi, m_cancel_);
    }
  }
  m_stats_.flops_by_stage[stage_lt] += flops;
  finish_list(v, cnt, fits);
  basis_lu_note_density(m_avg_[stage_lt], v.count, m);
}

void BasisLu::btran(SparseVec& v, SolveHint hint)
{
  m_last_solve_ok_ = true;
  if (!m_factored_) {
    return;
  }
  if (v.size == m_m_) {
    btran_m(v, hint);
    return;
  }
  if (!fits_size(v)) {
    refuse_size();
    return;
  }
  // longer than m, entries below m: solve a copy of size m (the solves
  // swap storage with the work vectors, which are of size m), then
  // write it back into v, whose storage and size stay
  ++m_stats_.oversized_solves;
  fit_in(v);
  btran_m(m_fit_, hint);
  fit_out(v);
}

void BasisLu::btran_m(SparseVec& v, SolveHint hint)
{
  begin_hint(hint);
  ++m_stats_.btrans;
  const std::int64_t w0 = solve_work_total();
  m_pushed_ = false;
  m_clean_ = false;
  if (v.count < 0) {
    v.rebuild_index();
  }
  const bool ft = m_opts_.update == UpdateMethod::forrest_tomlin;
  if (!ft) {
    btran_pf(v);
  }
  btran_u(v);
  if (ft) {
    btran_r(v);
  }
  btran_l(v);
  finish_vec(v);
  m_stats_.last_solve_work = solve_work_total() - w0 + solve_work_fixed
      + (solve_work_result * static_cast<std::int64_t>(v.count));
  m_stats_.solve_work_since_factor += m_stats_.last_solve_work;
  m_stats_.solve_work += m_stats_.last_solve_work;
  end_hint();
}

void BasisLu::ftran(std::span<double> v)
{
  m_last_solve_ok_ = true;
  if (!m_factored_) {
    return;
  }
  if (std::cmp_not_equal(v.size(), m_m_)) {
    if (!fits_size(v)) {
      refuse_size();
      return;
    }
    ++m_stats_.oversized_solves;
    v = v.first(static_cast<std::size_t>(m_m_));
  }
  if (m_dense_.size != m_m_) {
    m_dense_.resize(m_m_);
  }
  std::ranges::copy(v, m_dense_.array.begin());
  m_dense_.count = -1;
  const SolveMode keep = m_opts_.solve_mode;
  m_opts_.solve_mode = SolveMode::dense;
  ftran(m_dense_, /*save_spike=*/false);
  m_opts_.solve_mode = keep;
  std::ranges::copy(m_dense_.array, v.begin());
  m_dense_.clear();
}

void BasisLu::btran(std::span<double> v)
{
  m_last_solve_ok_ = true;
  if (!m_factored_) {
    return;
  }
  if (std::cmp_not_equal(v.size(), m_m_)) {
    if (!fits_size(v)) {
      refuse_size();
      return;
    }
    ++m_stats_.oversized_solves;
    v = v.first(static_cast<std::size_t>(m_m_));
  }
  if (m_dense_.size != m_m_) {
    m_dense_.resize(m_m_);
  }
  std::ranges::copy(v, m_dense_.array.begin());
  m_dense_.count = -1;
  const SolveMode keep = m_opts_.solve_mode;
  m_opts_.solve_mode = SolveMode::dense;
  btran(m_dense_);
  m_opts_.solve_mode = keep;
  std::ranges::copy(m_dense_.array, v.begin());
  m_dense_.clear();
}

// ------------------------------------------------------------------ update

UpdateStatus BasisLu::update(const SparseVec& x, Index slot)
{
  if (m_factored_ && x.size != m_m_) {
    refuse_size();  // not applied: the caller refactors
    return UpdateStatus::invalid;
  }
  if (!m_factored_ || slot < 0 || slot >= m_m_) {
    return UpdateStatus::invalid;
  }
  const Index e0 = m_eta_idx_.size();
  m_uwork_ = 0;
  const UpdateStatus st = m_opts_.update == UpdateMethod::forrest_tomlin
      ? update_ft(slot, x.array[slot], 1.0)
      : update_pf(x, slot);
  // work: the spike read, the eta entries written, the U edits
  const std::int64_t w =
      (x.count < 0 ? m_m_ : x.count) + (m_eta_idx_.size() - e0) + 1 + m_uwork_;
  m_stats_.solve_work_since_factor += w;
  return st;
}

UpdateStatus BasisLu::update_done()
{
  ++m_n_updates_;
  ++m_stats_.updates;
  m_spike_valid_ = false;
  const auto file = static_cast<double>(m_eta_idx_.size());
  if (m_n_updates_ >= m_opts_.update_limit
      || file > m_opts_.update_fill_limit * static_cast<double>(m_lu_nnz_))
  {
    return UpdateStatus::refactor_needed;
  }
  return UpdateStatus::ok;
}

UpdateStatus BasisLu::update_pf(const SparseVec& x, Index slot)
{
  const double alpha = x.array[slot];
  if (!std::isfinite(alpha) || std::abs(alpha) <= m_opts_.pivot_tolerance) {
    ++m_stats_.unstable_updates;
    m_stats_.last_update_error = -1.0;
    return UpdateStatus::unstable;
  }
  const auto add = [&](Index i)
  {
    const double a = x.array[i];
    if (i != slot && a != 0.0) {
      m_eta_idx_.push_back(i);
      m_eta_val_.push_back(a);
    }
  };
  if (x.count < 0) {
    for (Index i = 0; i < m_m_; ++i) {
      add(i);
    }
  } else {
    for (Index t = 0; t < x.count; ++t) {
      add(x.index[t]);
    }
  }
  m_eta_pivot_.push_back(slot);
  m_eta_alpha_.push_back(alpha);
  m_eta_start_.push_back(m_eta_idx_.size());
  m_stats_.last_update_error = 0.0;
  return update_done();
}

void BasisLu::u_compact_rows()
{
  const Index m = m_m_;
  basis_lu_solve_ensure(m_tmp_idx_, m_ur_end_, m_opts_.storage_headroom);
  basis_lu_solve_ensure(m_tmp_val_, m_ur_end_, m_opts_.storage_headroom);
  Index p = 0;
  for (Index r = 0; r < m; ++r) {
    const Index b = m_ur_start_[r];
    const Index len = m_ur_len_[r];
    for (Index t = 0; t < len; ++t) {
      m_tmp_idx_[p + t] = m_ur_idx_[b + t];
      m_tmp_val_[p + t] = m_ur_val_[b + t];
    }
    m_ur_start_[r] = p;
    m_ur_cap_[r] = len;
    p += len;
  }
  std::copy_n(m_tmp_idx_.begin(), p, m_ur_idx_.begin());
  std::copy_n(m_tmp_val_.begin(), p, m_ur_val_.begin());
  m_ur_end_ = p;
  m_uwork_ += m + (2 * static_cast<std::int64_t>(p));
}

void BasisLu::u_compact_cols()
{
  const Index m = m_m_;
  basis_lu_solve_ensure(m_tmp_idx_, m_uc_end_, m_opts_.storage_headroom);
  basis_lu_solve_ensure(m_tmp_val_, m_uc_end_, m_opts_.storage_headroom);
  // in pivot order, as finish_factor lays them out
  Index p = 0;
  for (const Index r : m_order_) {
    if (r < 0) {
      continue;
    }
    const Index s = m_pcol_[r];
    const Index b = m_uc_start_[s];
    const Index len = m_uc_len_[s];
    for (Index t = 0; t < len; ++t) {
      m_tmp_idx_[p + t] = m_uc_idx_[b + t];
      m_tmp_val_[p + t] = m_uc_val_[b + t];
    }
    m_uc_start_[s] = p;
    m_uc_cap_[s] = len;
    p += len;
  }
  std::copy_n(m_tmp_idx_.begin(), p, m_uc_idx_.begin());
  std::copy_n(m_tmp_val_.begin(), p, m_uc_val_.begin());
  m_uc_end_ = p;
  for (UcSweep& e : m_ucd_) {
    if (e.row >= 0) {
      e.start = m_uc_start_[e.slot];
    }
  }
  m_uwork_ += m + (2 * static_cast<std::int64_t>(p));
}

void BasisLu::u_row_room(Index r, Index extra)
{
  const Index len = m_ur_len_[r];
  if (len + extra <= m_ur_cap_[r]) {
    return;
  }
  const Index cap = len + extra + std::max<Index>(4, len / 2);
  if (m_ur_end_ + cap > m_ur_idx_.size()) {
    u_compact_rows();
    if (m_ur_end_ + cap > m_ur_idx_.size()) {
      basis_lu_solve_ensure(
          m_ur_idx_, m_ur_end_ + cap, m_opts_.storage_headroom);
      basis_lu_solve_ensure(
          m_ur_val_, m_ur_end_ + cap, m_opts_.storage_headroom);
    }
  }
  const Index b = m_ur_start_[r];
  const Index nb = m_ur_end_;
  m_uwork_ += len;
  for (Index t = 0; t < len; ++t) {
    m_ur_idx_[nb + t] = m_ur_idx_[b + t];
    m_ur_val_[nb + t] = m_ur_val_[b + t];
  }
  m_ur_start_[r] = nb;
  m_ur_cap_[r] = cap;
  m_ur_end_ += cap;
}

void BasisLu::u_col_room(Index s, Index extra)
{
  // a new column replaces the old one wholesale: fresh room at the end
  m_uc_len_[s] = 0;
  m_uc_cap_[s] = 0;
  if (m_uc_end_ + extra > m_uc_idx_.size()) {
    u_compact_cols();
    if (m_uc_end_ + extra > m_uc_idx_.size()) {
      basis_lu_solve_ensure(
          m_uc_idx_, m_uc_end_ + extra, m_opts_.storage_headroom);
      basis_lu_solve_ensure(
          m_uc_val_, m_uc_end_ + extra, m_opts_.storage_headroom);
    }
  }
  m_uc_start_[s] = m_uc_end_;
  m_uc_cap_[s] = extra;
  m_uc_end_ += extra;
}

UpdateStatus BasisLu::update(Index slot, double alpha, double scale)
{
  if (!m_factored_ || slot < 0 || slot >= m_m_
      || m_opts_.update != UpdateMethod::forrest_tomlin || !std::isfinite(scale)
      || scale == 0.0)
  {
    return UpdateStatus::invalid;
  }
  const Index e0 = m_eta_idx_.size();
  const Index spike = m_spike_.count;  // update_ft clears the spike
  m_uwork_ = 0;
  const UpdateStatus st = update_ft(slot, alpha, scale);
  // work: the spike read, the eta entries written, the U edits
  const std::int64_t w = spike + (m_eta_idx_.size() - e0) + 1 + m_uwork_;
  m_stats_.solve_work_since_factor += w;
  return st;
}

UpdateStatus BasisLu::update_ft(Index slot, double alpha, double scale)
{
  if (!m_spike_valid_) {
    return UpdateStatus::invalid;
  }
  const Index r = m_prow_[slot];
  const double d_old = m_diag_[r];
  // 1. the row eta: eliminate row r right of its pivot, in pivot order
  //    (a heap of positions), read-only on the factors
  const std::uint32_t st = next_stamp();
  m_eta_tmp_idx_.clear();
  m_eta_tmp_val_.clear();
  Index hn = 0;
  const auto heap_push = [&](Index j)
  {
    ++m_uwork_;
    m_heap_[hn++] = m_pos_[m_prow_[j]];
    std::push_heap(m_heap_.begin(), m_heap_.begin() + hn, std::greater<> {});
  };
  {
    const Index b = m_ur_start_[r];
    for (Index t = 0; t < m_ur_len_[r]; ++t) {
      const Index j = m_ur_idx_[b + t];
      m_wk_[j] = m_ur_val_[b + t];
      m_visit_[j] = st;
      heap_push(j);
    }
  }
  double emax = 0.0;
  while (hn > 0) {
    std::pop_heap(m_heap_.begin(), m_heap_.begin() + hn, std::greater<> {});
    const Index k = m_order_[m_heap_[--hn]];
    const Index j = m_pcol_[k];
    const double val = m_wk_[j];
    m_wk_[j] = 0.0;
    ++m_uwork_;
    if (val == 0.0) {
      continue;
    }
    m_uwork_ += m_ur_len_[k];
    const double e = val / m_diag_[k];
    emax = std::max(emax, std::abs(e));
    m_eta_tmp_idx_.push_back(k);
    m_eta_tmp_val_.push_back(e);
    const Index b = m_ur_start_[k];
    for (Index t = 0; t < m_ur_len_[k]; ++t) {
      const Index j2 = m_ur_idx_[b + t];
      if (m_visit_[j2] != st) {
        m_visit_[j2] = st;
        heap_push(j2);
      }
      m_wk_[j2] -= e * m_ur_val_[b + t];
    }
  }
  // 2. the new diagonal and its check against the FTRAN pivot (the
  //    spike of the entering column is scale times the saved one)
  double d_new = m_spike_.array[r];
  for (Index t = 0; t < m_eta_tmp_idx_.size(); ++t) {
    d_new -= m_eta_tmp_val_[t] * m_spike_.array[m_eta_tmp_idx_[t]];
  }
  d_new *= scale;
  const double expect = alpha * d_old;
  const double err = std::abs(d_new - expect)
      / std::max(std::abs(d_new), std::numeric_limits<double>::min());
  m_stats_.last_update_error = err;
  if (!std::isfinite(d_new) || !std::isfinite(err)
      || std::abs(d_new) <= m_opts_.pivot_tolerance
      || err > m_opts_.update_tolerance)
  {
    ++m_stats_.unstable_updates;
    return UpdateStatus::unstable;
  }
  m_stats_.max_update_error = std::max(m_stats_.max_update_error, err);
  // 3. remove the old column of slot from the rows that hold it
  {
    const Index b = m_uc_start_[slot];
    for (Index t = 0; t < m_uc_len_[slot]; ++t) {
      const Index i = m_uc_idx_[b + t];
      const Index rb = m_ur_start_[i];
      Index& rl = m_ur_len_[i];
      m_uwork_ += rl;
      for (Index q = 0; q < rl; ++q) {
        if (m_ur_idx_[rb + q] == slot) {
          m_ur_idx_[rb + q] = m_ur_idx_[rb + rl - 1];
          m_ur_val_[rb + q] = m_ur_val_[rb + rl - 1];
          --rl;
          break;
        }
      }
    }
    m_u_nnz_ -= m_uc_len_[slot];
    m_uc_len_[slot] = 0;
    if (const Index e = m_ucd_of_slot_[slot]; e >= 0) {
      m_ucd_[static_cast<std::size_t>(e)].row = -1;  // the old column
      m_ucd_[static_cast<std::size_t>(e)].len = 0;
      m_ucd_of_slot_[slot] = -1;
    }
  }
  // 4. remove row r from the columns that hold it
  {
    const Index b = m_ur_start_[r];
    for (Index t = 0; t < m_ur_len_[r]; ++t) {
      const Index j = m_ur_idx_[b + t];
      const Index cb = m_uc_start_[j];
      Index& cl = m_uc_len_[j];
      m_uwork_ += cl;
      for (Index q = 0; q < cl; ++q) {
        if (m_uc_idx_[cb + q] == r) {
          m_uc_idx_[cb + q] = m_uc_idx_[cb + cl - 1];
          m_uc_val_[cb + q] = m_uc_val_[cb + cl - 1];
          --cl;
          if (const Index e = m_ucd_of_slot_[j]; e >= 0) {
            m_ucd_[static_cast<std::size_t>(e)].len = cl;
          }
          break;
        }
      }
    }
    m_u_nnz_ -= m_ur_len_[r];
    m_ur_len_[r] = 0;
  }
  // 5. the spike is the new column of slot (row r is its diagonal)
  {
    const double tol = m_opts_.drop_tolerance;
    Index n = 0;
    for (Index t = 0; t < m_spike_.count; ++t) {
      const Index i = m_spike_.index[t];
      n += (i != r && std::abs(scale * m_spike_.array[i]) > tol) ? 1 : 0;
    }
    u_col_room(slot, n);
    m_u_nnz_ += n;
    const Index cb = m_uc_start_[slot];
    for (Index t = 0; t < m_spike_.count; ++t) {
      const Index i = m_spike_.index[t];
      const double a = scale * m_spike_.array[i];
      if (i == r || !(std::abs(a) > tol)) {
        continue;
      }
      m_uc_idx_[cb + m_uc_len_[slot]] = i;
      m_uc_val_[cb + m_uc_len_[slot]] = a;
      ++m_uc_len_[slot];
      if (m_ur_len_[i] == 0) {
        m_ur_list_dirty_ = true;  // a row gains its first entry
      }
      u_row_room(i, 1);
      const Index at = m_ur_start_[i] + m_ur_len_[i]++;
      m_ur_idx_[at] = slot;
      m_ur_val_[at] = a;
    }
  }
  // 6. the pivot moves to the end of the order
  m_diag_[r] = d_new;
  m_order_[m_pos_[r]] = -1;
  m_pos_[r] = m_order_.push_back(r);
  if (m_uc_len_[slot] > 0) {
    m_ucd_of_slot_[slot] = static_cast<Index>(m_ucd_.size());
    m_ucd_.push_back({
        .row = r,
        .slot = slot,
        .start = m_uc_start_[slot],
        .len = m_uc_len_[slot],
        .diag = d_new,
    });
  }
  // 7. the row eta joins the R file
  if (!m_eta_tmp_idx_.empty()) {
    for (Index t = 0; t < m_eta_tmp_idx_.size(); ++t) {
      m_eta_idx_.push_back(m_eta_tmp_idx_[t]);
      m_eta_col_[m_eta_tmp_idx_[t]] = 1;
      m_eta_val_.push_back(m_eta_tmp_val_[t]);
    }
    m_eta_pivot_.push_back(r);
    m_eta_start_.push_back(m_eta_idx_.size());
  }
  m_spike_.clear();
  return update_done();
}

}  // namespace gtlu
