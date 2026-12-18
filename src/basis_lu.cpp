// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      basis_lu.cpp
 * @brief     BasisLu: factor (triangular phase + Markowitz kernel),
 *            refactor on the current order
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * The factorisation (INVERT) follows the scheme of Suhl and Suhl (ORSA
 * J. Comput. 2, 1990): an LP basis is mostly triangular, so
 *
 * 1. the triangular phase takes column singletons (a column with one
 *    entry in the active rows: no multipliers) and row singletons (a row
 *    with one entry in the active columns: multipliers, no fill), none of
 *    which changes a value of the remaining matrix;
 * 2. the kernel ("bump") left over is factored by right-looking Gaussian
 *    elimination with Markowitz's pivot choice (Management Sci. 3, 1957):
 *    the entry of least (r_i − 1)(c_j − 1) among those passing the
 *    threshold test |a_ij| >= u · max_k |a_kj|, searched in the rows and
 *    columns of least count first and stopped a few lines after the
 *    first acceptable one (Zlatev's limited search, SIAM J. Numer. Anal.
 *    17, 1980).  The kernel is held column-wise with values and row-wise
 *    as a pattern (the layout of Reid's MA28 / Gill et al.'s LUSOL
 *    descriptions), lines with no room move to the end of their array.
 *
 * The result is B = L R^-1 U in the operator sense used by the solves
 * (basis_lu_solve.cpp): L a product of column etas in pivot order, U
 * upper triangular in the pivot order (a pivot = row r, slot s, diagonal
 * d_r), R the row etas of the Forrest–Tomlin updates (empty after a
 * factor).
 */

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <span>
#include <utility>

#include <gtlu/basis_lu.hpp>

namespace gtlu
{

namespace
{

/// Grows `v` to at least `n` elements, keeping its content: to the
/// larger of twice its size and `headroom` times `n`
/// (`BasisLuOptions::storage_headroom`).  `resize` writes the new
/// elements, so the pages are touched here, once.
template<class T>
void basis_lu_ensure(IndexVector<T>& v, Index n, double headroom)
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

/// Keeps room for `headroom` times `n` elements in a vector that grows
/// by `push_back` (L, the eta file): the capacity is raised and the new
/// room written once, so later pushes land on touched pages; size and
/// content stay.
template<class T>
void basis_lu_room(IndexVector<T>& v, Index n, double headroom)
{
  const auto want = static_cast<std::int64_t>(
      std::ceil(static_cast<double>(n) * std::max(headroom, 1.0)));
  if (std::cmp_less(v.capacity(), want)
      && want <= std::numeric_limits<Index>::max())
  {
    const Index size = v.size();
    v.resize(static_cast<Index>(want));
    v.resize(size);
  }
}

/// `v` sized to exactly n, content left as is (new elements zero): for
/// arrays whose every element the factor writes before it reads one.
template<class T>
void basis_lu_size(IndexVector<T>& v, Index n)
{
  if (v.size() != n) {
    v.resize(n);
  }
}

/// `v` sized to exactly n (no shrink of the capacity), filled with x.
template<class T>
void basis_lu_assign(IndexVector<T>& v, Index n, const T& x)
{
  v.assign(n, x);
}

}  // namespace

// ---------------------------------------------------------------- SparseVec

void SparseVec::resize(Index n)
{
  size = n;
  count = 0;
  index.assign(n, 0);
  array.assign(n, 0.0);
}

void SparseVec::clear() noexcept
{
  if (count < 0 || count > size / 4) {
    std::ranges::fill(array, 0.0);
  } else {
    for (Index t = 0; t < count; ++t) {
      array[index[t]] = 0.0;
    }
  }
  count = 0;
}

void SparseVec::rebuild_index() noexcept
{
  Index c = 0;
  for (Index i = 0; i < size; ++i) {
    if (array[i] != 0.0) {
      index[c++] = i;
    }
  }
  count = c;
}

void SparseVec::adopt(Storage&& s)
{
  Storage t = std::move(s);
  array = IndexVector<double>(std::move(t.array));
  size = array.size();
  if (std::cmp_less(t.index.size(), size)) {
    t.index.resize(static_cast<std::size_t>(size));
  }
  index = IndexVector<Index>(std::move(t.index));
  count = t.count;
}

SparseVec::Storage SparseVec::release() noexcept
{
  Storage s {
      .index = index.release(),
      .array = array.release(),
      .count = count,
  };
  size = 0;
  count = 0;
  return s;
}

void SparseVec::drop_small(double tol) noexcept
{
  if (count < 0) {
    for (Index i = 0; i < size; ++i) {
      if (std::abs(array[i]) <= tol) {
        array[i] = 0.0;
      }
    }
    rebuild_index();
    return;
  }
  Index c = 0;
  for (Index t = 0; t < count; ++t) {
    const Index i = index[t];
    if (std::abs(array[i]) <= tol) {
      array[i] = 0.0;
    } else {
      index[c++] = i;
    }
  }
  count = c;
}

std::string_view update_status_name(UpdateStatus s) noexcept
{
  switch (s) {
    case UpdateStatus::ok:
      return "ok";
    case UpdateStatus::refactor_needed:
      return "refactor_needed";
    case UpdateStatus::unstable:
      return "unstable";
    case UpdateStatus::invalid:
      return "invalid";
  }
  return "unknown";
}

// ------------------------------------------------------------------ gather

bool BasisLu::gather(const CscView& a,
                     std::span<const Index> basic,
                     bool square)
{
  const Index m = square ? a.n_cols : static_cast<Index>(basic.size());
  // A malformed matrix (col_ptr not monotone, a row outside [0, m)) is
  // refused before anything is written: the row counts and the storage
  // below are sized from it.  O(nnz(B)), the gather's own cost.
  const auto entries = std::min(a.row_idx.size(), a.values.size());
  Index nnz = 0;
  for (Index j = 0; j < m; ++j) {
    const Index col = square ? j : basic[static_cast<std::size_t>(j)];
    if (col < a.n_cols) {
      const Index b = a.col_ptr[static_cast<std::size_t>(col)];
      const Index e = a.col_ptr[static_cast<std::size_t>(col) + 1];
      if (b < 0 || e < b || std::cmp_greater(e, entries)) {
        m_factored_ = false;
        return false;
      }
      for (Index p = b; p < e; ++p) {
        const Index r = a.row_idx[static_cast<std::size_t>(p)];
        if (r < 0 || r >= m) {
          m_factored_ = false;
          return false;
        }
      }
      nnz += e - b;
    } else {
      if (col - a.n_cols >= m) {
        m_factored_ = false;
        return false;
      }
      nnz += 1;
    }
  }
  m_m_ = m;
  basis_lu_size(m_b_start_, m + 1);
  basis_lu_ensure(m_b_idx_, nnz, m_opts_.storage_headroom);
  basis_lu_ensure(m_b_val_, nnz, m_opts_.storage_headroom);
  // row counts for B by rows (factor_gathered), in the same pass, at
  // the row's own index (factor_gathered fills each row from its end)
  basis_lu_assign(m_br_start_, m + 1, Index {0});
  Index q = 0;
  double bmax = 0.0;
  for (Index j = 0; j < m; ++j) {
    m_b_start_[j] = q;
    const Index col = square ? j : basic[static_cast<std::size_t>(j)];
    if (col < a.n_cols) {
      const auto b =
          static_cast<std::size_t>(a.col_ptr[static_cast<std::size_t>(col)]);
      const auto e = static_cast<std::size_t>(
          a.col_ptr[static_cast<std::size_t>(col) + 1]);
      for (auto p = b; p < e; ++p) {
        if (a.values[p] != 0.0) {
          m_b_idx_[q] = a.row_idx[p];
          m_b_val_[q] = a.values[p];
          ++m_br_start_[a.row_idx[p]];
          bmax = std::max(bmax, std::abs(a.values[p]));
          ++q;
        }
      }
    } else {
      m_b_idx_[q] = col - a.n_cols;
      m_b_val_[q] = 1.0;
      ++m_br_start_[col - a.n_cols];
      bmax = std::max(bmax, 1.0);
      ++q;
    }
  }
  m_b_start_[m] = q;
  m_b_max_ = bmax;
  m_br_ready_ = false;  // m_br_start_ holds the row counts
  return true;
}

// ------------------------------------------------------------------ factor

Expected<> BasisLu::factor(const CscView& b)
{
  if (b.n_rows != b.n_cols || b.n_rows < 0
      || b.col_ptr.size() != static_cast<std::size_t>(b.n_cols) + 1)
  {
    return std::unexpected(Error {
        .status = Status::invalid,
        .message = "BasisLu::factor: B must be square, col_ptr n + 1",
    });
  }
  if (!gather(b, {}, /*square=*/true)) {
    return std::unexpected(Error {
        .status = Status::invalid,
        .message = "BasisLu: malformed matrix (col_ptr not monotone or a "
                   "row index outside [0, m))",
    });
  }
  return factor_gathered();
}

Expected<> BasisLu::factor(const CscView& a, std::span<const Index> basic)
{
  if (std::cmp_not_equal(basic.size(), a.n_rows)
      || a.col_ptr.size() != static_cast<std::size_t>(a.n_cols) + 1)
  {
    return std::unexpected(Error {
        .status = Status::invalid,
        .message = "BasisLu::factor: basic.size() must equal the rows of A",
    });
  }
  for (const Index v : basic) {
    if (v < 0 || v >= a.n_cols + a.n_rows) {
      return std::unexpected(Error {
          .status = Status::invalid,
          .message = std::format("BasisLu::factor: basic index {} out of "
                                 "[0, {})",
                                 v,
                                 a.n_cols + a.n_rows),
      });
    }
  }
  if (!gather(a, basic, /*square=*/false)) {
    return std::unexpected(Error {
        .status = Status::invalid,
        .message = "BasisLu: malformed matrix (col_ptr not monotone or a "
                   "row index outside [0, m))",
    });
  }
  return factor_gathered();
}

Expected<> BasisLu::refactor(const CscView& b)
{
  if (!m_factored_ || b.n_cols != m_m_ || b.n_rows != m_m_
      || b.col_ptr.size() != static_cast<std::size_t>(b.n_cols) + 1)
  {
    return factor(b);
  }
  if (!gather(b, {}, /*square=*/true)) {
    return factor(b);  // reports the malformed matrix
  }
  if (refactor_gathered()) {
    return {};
  }
  ++m_stats_.refactor_fallbacks;
  return factor_gathered();
}

Expected<> BasisLu::refactor(const CscView& a, std::span<const Index> basic)
{
  if (!m_factored_ || std::cmp_not_equal(basic.size(), m_m_) || a.n_rows != m_m_
      || a.col_ptr.size() != static_cast<std::size_t>(a.n_cols) + 1)
  {
    return factor(a, basic);
  }
  for (const Index v : basic) {
    if (v < 0 || v >= a.n_cols + a.n_rows) {
      return factor(a, basic);  // reports the bad index
    }
  }
  if (!gather(a, basic, /*square=*/false)) {
    return factor(a, basic);  // reports the malformed matrix
  }
  if (refactor_gathered()) {
    return {};
  }
  ++m_stats_.refactor_fallbacks;
  return factor_gathered();
}

/// Resets the recorded factor and sizes the per-row arrays.
void BasisLu::record_pivot(Index row, Index slot, double d)
{
  // close the L column of the previous pivot
  if (m_np_ > 0) {
    const Index prev = m_order_[m_np_ - 1];
    const Index l_end = m_l_idx_.size();
    if (l_end > m_l_start_.back()) {
      m_l_of_row_[prev] = m_l_prow_.push_back(prev);
      m_l_start_.push_back(l_end);
    }
  }
  const double ad = std::abs(d);
  if (m_np_ == 0) {
    m_dmin_ = ad;
    m_dmax_ = ad;
  } else {
    m_dmin_ = ad < m_dmin_ ? ad : m_dmin_;
    m_dmax_ = ad > m_dmax_ ? ad : m_dmax_;
  }
  m_order_[m_np_] = row;
  m_pos_[row] = m_np_;
  ++m_np_;
  m_prow_[slot] = row;
  m_pcol_[row] = slot;
  m_diag_[row] = d;
  m_ur_start_[row] = m_ur_end_;
  m_ur_len_[row] = 0;
}

void BasisLu::record_l(Index row, double l)
{
  m_l_idx_.push_back(row);
  m_l_val_.push_back(l);
}

void BasisLu::record_u(Index slot, double u)
{
  if (u == 0.0) {
    return;
  }
  basis_lu_ensure(m_ur_idx_, m_ur_end_ + 1, m_opts_.storage_headroom);
  basis_lu_ensure(m_ur_val_, m_ur_end_ + 1, m_opts_.storage_headroom);
  m_ur_idx_[m_ur_end_] = slot;
  m_ur_val_[m_ur_end_] = u;
  ++m_ur_end_;
  ++m_ur_len_[m_order_[m_np_ - 1]];
  ++m_uc_len_[slot];
}

/// The state every factor starts from (pivots, L, U, counts cleared)
/// and B by row.
void BasisLu::factor_begin()
{
  const Index m = m_m_;
  m_fwork_ = 0;
  m_fwork_mk_ = 0;
  m_factored_ = false;
  m_spike_valid_ = false;
  m_n_updates_ = 0;
  m_np_ = 0;
  m_def_slots_.clear();
  m_def_rows_.clear();
  m_stats_.rank_deficiency = 0;
  m_stats_.kernel_dim = 0;

  // written by record_pivot for every pivot before any read (the
  // unpivoted rows / slots of a singular B get their reset below)
  basis_lu_size(m_prow_, m);
  basis_lu_size(m_pcol_, m);
  basis_lu_size(m_diag_, m);
  basis_lu_size(m_pos_, m);
  basis_lu_size(m_ur_start_, m);
  basis_lu_size(m_ur_cap_, m);  // finish_factor
  basis_lu_size(m_rcount_, m);  // triangular_phase
  basis_lu_size(m_ccount_, m);
  m_order_.reserve(m + m_opts_.update_limit + 1);
  m_order_.resize(m);  // shrinks without writing; record_pivot fills it
  m_l_start_.clear();
  m_l_start_.push_back(0);
  m_l_idx_.clear();
  m_l_val_.clear();
  m_l_prow_.clear();
  basis_lu_size(m_l_of_row_, m);
  basis_lu_size(m_ur_len_, m);
  basis_lu_size(m_uc_len_, m);
  basis_lu_size(m_row_done_, m);
  basis_lu_size(m_col_done_, m);
  m_ur_end_ = 0;
  basis_lu_ensure(m_ur_idx_, m_b_start_[m] + m, m_opts_.storage_headroom);
  basis_lu_ensure(m_ur_val_, m_b_start_[m] + m, m_opts_.storage_headroom);

  // the per-row / per-slot state that must start cleared, in one pass;
  // B by row: running ends of the row counts gather left at each row
  // (B by row once per gather: a refactor that falls back to a factor
  // starts again from the same B)
  const bool by_row = !m_br_ready_;
  Index end = 0;
  for (Index k = 0; k < m; ++k) {
    m_l_of_row_[k] = -1;
    m_ur_len_[k] = 0;
    m_uc_len_[k] = 0;  // U column counts (record_u)
    m_row_done_[k] = 0;
    m_col_done_[k] = 0;
    m_ccount_[k] = m_b_start_[k + 1] - m_b_start_[k];
    if (by_row) {
      end += m_br_start_[k];
      m_br_start_[k] = end;
    }
  }
  if (!by_row) {
    return;
  }
  const Index nnz = m_b_start_[m];
  m_br_start_[m] = nnz;
  basis_lu_ensure(m_br_idx_, nnz, m_opts_.storage_headroom);
  basis_lu_ensure(m_br_val_, nnz, m_opts_.storage_headroom);
  // each row filled from its end, slots in decreasing order, so the rows
  // list their slots in increasing order and each start lands in place
  for (Index j = m - 1; j >= 0; --j) {
    for (Index q = m_b_start_[j + 1] - 1; q >= m_b_start_[j]; --q) {
      const Index at = --m_br_start_[m_b_idx_[q]];
      m_br_idx_[at] = j;
      m_br_val_[at] = m_b_val_[q];
    }
  }
  m_br_ready_ = true;
}

Expected<> BasisLu::factor_gathered()
{
  const Index m = m_m_;
  ++m_stats_.factors;
  factor_begin();
  triangular_phase();
  if (!kernel_phase()) {
    // unpivoted rows / slots: B is singular
    for (Index j = 0; j < m; ++j) {
      if (m_col_done_[j] == 0) {
        m_def_slots_.push_back(j);
      }
    }
    for (Index i = 0; i < m; ++i) {
      if (m_row_done_[i] == 0) {
        m_def_rows_.push_back(i);
      }
    }
    // the pivot maps of the unpivoted rows / slots (no record_pivot)
    for (const Index j : m_def_slots_) {
      m_prow_[j] = -1;
    }
    for (const Index i : m_def_rows_) {
      m_pcol_[i] = -1;
      m_pos_[i] = -1;
      m_diag_[i] = 0.0;
      m_ur_start_[i] = 0;
    }
    if (!m_opts_.replace_singular) {
      const Index first = m_def_slots_.empty() ? 0 : m_def_slots_[0];
      return std::unexpected(Error {
          .status = Status::singular,
          .col = MaybeIdx<LuColTag> {LuCol {first}},
          .message = std::format("BasisLu::factor: singular basis, rank "
                                 "deficiency {}",
                                 m_def_slots_.size()),
      });
    }
    // the unit column e_r in place of each unpivoted slot: no L, no U
    // entry of its own; the U entries other rows hold in the slot belong
    // to the old column and are dropped below.
    const Index nd = m_def_slots_.size();
    for (Index t = 0; t < nd; ++t) {
      m_col_done_[m_def_slots_[t]] = 2;  // replaced
      m_row_done_[m_def_rows_[t]] = 1;
      record_pivot(m_def_rows_[t], m_def_slots_[t], 1.0);
    }
    for (Index i = 0; i < m; ++i) {
      const Index b = m_ur_start_[i];
      Index len = m_ur_len_[i];
      for (Index t = 0; t < len;) {
        if (m_col_done_[m_ur_idx_[b + t]] == 2) {
          --len;
          m_ur_idx_[b + t] = m_ur_idx_[b + len];
          m_ur_val_[b + t] = m_ur_val_[b + len];
        } else {
          ++t;
        }
      }
      m_ur_len_[i] = len;
    }
    // the U column counts, after the dropped entries
    std::ranges::fill(m_uc_len_, 0);
    for (Index i = 0; i < m; ++i) {
      for (Index t = 0; t < m_ur_len_[i]; ++t) {
        ++m_uc_len_[m_ur_idx_[m_ur_start_[i] + t]];
      }
    }
    m_stats_.rank_deficiency = nd;
  }
  finish_factor();
  return {};
}

void BasisLu::triangular_phase()
{
  const Index m = m_m_;
  const double u = m_opts_.pivot_threshold;
  const double tol = m_opts_.pivot_tolerance;
  basis_lu_ensure(m_queue_, m, m_opts_.storage_headroom);
  // column singletons: one entry in the active rows, no multipliers
  Index qn = 0;
  for (Index j = 0; j < m; ++j) {
    if (m_ccount_[j] == 1) {
      m_queue_[qn++] = j;
    }
  }
  while (qn > 0) {
    const Index j = m_queue_[--qn];
    if (m_col_done_[j] != 0 || m_ccount_[j] != 1) {
      continue;
    }
    Index i = -1;
    double v = 0.0;
    for (Index q = m_b_start_[j]; q < m_b_start_[j + 1]; ++q) {
      if (m_row_done_[m_b_idx_[q]] == 0) {
        i = m_b_idx_[q];
        v = m_b_val_[q];
        break;
      }
    }
    if (i < 0 || !(std::abs(v) > tol)) {
      continue;  // left to the kernel (it fails there: singular)
    }
    record_pivot(i, j, v);
    m_row_done_[i] = 1;
    m_col_done_[j] = 1;
    // the active part of row i is its U row (record_u inlined: the room
    // for every entry of B was made by factor_gathered)
    Index* ur_idx = m_ur_idx_.data();
    double* ur_val = m_ur_val_.data();
    Index end = m_ur_end_;
    for (Index q = m_br_start_[i]; q < m_br_start_[i + 1]; ++q) {
      const Index c = m_br_idx_[q];
      if (m_col_done_[c] != 0) {
        continue;
      }
      const double u = m_br_val_[q];
      if (u != 0.0) {
        ur_idx[end] = c;
        ur_val[end] = u;
        ++end;
        ++m_uc_len_[c];
      }
      if (--m_ccount_[c] == 1) {
        m_queue_[qn++] = c;
      }
    }
    m_ur_len_[i] = end - m_ur_end_;
    m_ur_end_ = end;
  }
  // active row counts, and the row singletons: one entry in the active
  // columns, multipliers but no fill; the threshold test keeps the
  // multipliers bounded by 1 / u
  qn = 0;
  for (Index i = 0; i < m; ++i) {
    Index c = 0;
    if (m_row_done_[i] == 0) {
      for (Index q = m_br_start_[i]; q < m_br_start_[i + 1]; ++q) {
        c += m_col_done_[m_br_idx_[q]] == 0 ? 1 : 0;
      }
      if (c == 1) {
        m_queue_[qn++] = i;
      }
    }
    m_rcount_[i] = c;
  }
  while (qn > 0) {
    const Index i = m_queue_[--qn];
    if (m_row_done_[i] != 0 || m_rcount_[i] != 1) {
      continue;
    }
    Index j = -1;
    double v = 0.0;
    for (Index q = m_br_start_[i]; q < m_br_start_[i + 1]; ++q) {
      if (m_col_done_[m_br_idx_[q]] == 0) {
        j = m_br_idx_[q];
        v = m_br_val_[q];
        break;
      }
    }
    if (j < 0) {
      continue;
    }
    double cmax = 0.0;
    for (Index q = m_b_start_[j]; q < m_b_start_[j + 1]; ++q) {
      if (m_row_done_[m_b_idx_[q]] == 0) {
        cmax = std::max(cmax, std::abs(m_b_val_[q]));
      }
    }
    if (!(std::abs(v) > tol) || std::abs(v) < u * cmax) {
      continue;  // left to the kernel's threshold search
    }
    record_pivot(i, j, v);
    m_row_done_[i] = 1;
    m_col_done_[j] = 1;
    for (Index q = m_b_start_[j]; q < m_b_start_[j + 1]; ++q) {
      const Index k = m_b_idx_[q];
      if (m_row_done_[k] != 0) {
        continue;
      }
      record_l(k, m_b_val_[q] / v);
      if (--m_rcount_[k] == 1) {
        m_queue_[qn++] = k;
      }
    }
  }
}

// ------------------------------------------------------------------ kernel

void BasisLu::kernel_load(bool all)
{
  const Index m = m_m_;
  basis_lu_size(m_kc_start_, m);
  basis_lu_size(m_kc_len_, m);
  basis_lu_size(m_kc_cap_, m);
  basis_lu_size(m_kr_start_, m);
  basis_lu_size(m_kr_len_, m);
  basis_lu_size(m_kr_cap_, m);
  basis_lu_size(m_kc_max_, m);
  // the active entries per line: after the triangular phase its active
  // column / row counts are exact (no pass over B); all = B itself
  if (all) {
    basis_lu_size(m_ccount_, m);
    basis_lu_assign(m_rcount_, m, Index {0});
    for (Index j = 0; j < m; ++j) {
      m_ccount_[j] = m_b_start_[j + 1] - m_b_start_[j];
      for (Index q = m_b_start_[j]; q < m_b_start_[j + 1]; ++q) {
        ++m_rcount_[m_b_idx_[q]];
      }
    }
  }
  // room: each line gets its length plus slack, the arrays twice that;
  // the lines start empty (filled below)
  Index nnz = 0;
  Index pc = 0;
  Index pr = 0;
  for (Index k = 0; k < m; ++k) {
    const Index lc = all || m_col_done_[k] == 0 ? m_ccount_[k] : 0;
    const Index lr = all || m_row_done_[k] == 0 ? m_rcount_[k] : 0;
    nnz += lc;
    m_kc_start_[k] = pc;
    m_kc_cap_[k] = lc + (lc > 0 ? 4 : 0);
    m_kc_len_[k] = 0;
    m_kc_max_[k] = -1.0;
    pc += m_kc_cap_[k];
    m_kr_start_[k] = pr;
    m_kr_cap_[k] = lr + (lr > 0 ? 4 : 0);
    m_kr_len_[k] = 0;
    pr += m_kr_cap_[k];
  }
  basis_lu_ensure(m_kc_idx_, (2 * pc) + nnz, m_opts_.storage_headroom);
  basis_lu_ensure(m_kc_val_, (2 * pc) + nnz, m_opts_.storage_headroom);
  basis_lu_ensure(m_kr_idx_, (2 * pr) + nnz, m_opts_.storage_headroom);
  m_kc_end_ = pc;
  m_kr_end_ = pr;
  for (Index j = 0; j < m; ++j) {
    if (!all && m_col_done_[j] != 0) {
      continue;
    }
    for (Index q = m_b_start_[j]; q < m_b_start_[j + 1]; ++q) {
      const Index i = m_b_idx_[q];
      if (all || m_row_done_[i] == 0) {
        const Index cq = m_kc_start_[j] + m_kc_len_[j]++;
        m_kc_idx_[cq] = i;
        m_kc_val_[cq] = m_b_val_[q];
        m_kr_idx_[m_kr_start_[i] + m_kr_len_[i]++] = j;
      }
    }
  }
#ifndef NDEBUG
  for (Index k = 0; k < m; ++k) {
    assert((!all && m_col_done_[k] != 0) || m_kc_len_[k] == m_ccount_[k]);
    assert((!all && m_row_done_[k] != 0) || m_kr_len_[k] == m_rcount_[k]);
  }
#endif
  // kernel_eliminate checks every mark on use: no reset needed
  basis_lu_size(m_mark_, m);
  basis_lu_ensure(m_queue_, m, m_opts_.storage_headroom);
}

double BasisLu::kernel_col_max(Index c)
{
  if (m_kc_max_[c] < 0.0) {
    double mx = 0.0;
    const Index b = m_kc_start_[c];
    for (Index t = 0; t < m_kc_len_[c]; ++t) {
      mx = std::max(mx, std::abs(m_kc_val_[b + t]));
    }
    m_kc_max_[c] = mx;
  }
  return m_kc_max_[c];
}

Index BasisLu::kernel_find(Index col, Index row) const noexcept
{
  const Index b = m_kc_start_[col];
  for (Index t = 0; t < m_kc_len_[col]; ++t) {
    if (m_kc_idx_[b + t] == row) {
      return b + t;
    }
  }
  return -1;
}

void BasisLu::kernel_compact_cols()
{
  // copy the live columns to the front, in order of their start, through
  // the scratch arrays (sized once, reused)
  const Index m = m_m_;
  // each live column gets its length + 4: that may exceed the old end
  // (a full column had no slack), so size both arrays for it first
  Index need = 0;
  for (Index c = 0; c < m; ++c) {
    if (m_col_done_[c] == 0 && m_kc_cap_[c] != 0) {
      need += m_kc_len_[c] + 4;
    }
  }
  basis_lu_ensure(m_tmp_idx_, need, m_opts_.storage_headroom);
  basis_lu_ensure(m_tmp_val_, need, m_opts_.storage_headroom);
  basis_lu_ensure(m_kc_idx_, need, m_opts_.storage_headroom);
  basis_lu_ensure(m_kc_val_, need, m_opts_.storage_headroom);
  Index p = 0;
  for (Index c = 0; c < m; ++c) {
    if (m_col_done_[c] != 0 || m_kc_cap_[c] == 0) {
      m_kc_cap_[c] = 0;
      m_kc_len_[c] = 0;
      continue;
    }
    const Index b = m_kc_start_[c];
    for (Index t = 0; t < m_kc_len_[c]; ++t) {
      m_tmp_idx_[p + t] = m_kc_idx_[b + t];
      m_tmp_val_[p + t] = m_kc_val_[b + t];
    }
    m_kc_start_[c] = p;
    m_kc_cap_[c] = m_kc_len_[c] + 4;
    p += m_kc_cap_[c];
  }
  for (Index q = 0; q < p; ++q) {
    m_kc_idx_[q] = m_tmp_idx_[q];
    m_kc_val_[q] = m_tmp_val_[q];
  }
  m_kc_end_ = p;
}

void BasisLu::kernel_compact_rows()
{
  const Index m = m_m_;
  // each live row gets its length + 4 (see kernel_compact_cols)
  Index need = 0;
  for (Index r = 0; r < m; ++r) {
    if (m_row_done_[r] == 0 && m_kr_cap_[r] != 0) {
      need += m_kr_len_[r] + 4;
    }
  }
  basis_lu_ensure(m_tmp_idx_, need, m_opts_.storage_headroom);
  basis_lu_ensure(m_kr_idx_, need, m_opts_.storage_headroom);
  Index p = 0;
  for (Index r = 0; r < m; ++r) {
    if (m_row_done_[r] != 0 || m_kr_cap_[r] == 0) {
      m_kr_cap_[r] = 0;
      m_kr_len_[r] = 0;
      continue;
    }
    const Index b = m_kr_start_[r];
    for (Index t = 0; t < m_kr_len_[r]; ++t) {
      m_tmp_idx_[p + t] = m_kr_idx_[b + t];
    }
    m_kr_start_[r] = p;
    m_kr_cap_[r] = m_kr_len_[r] + 4;
    p += m_kr_cap_[r];
  }
  for (Index q = 0; q < p; ++q) {
    m_kr_idx_[q] = m_tmp_idx_[q];
  }
  m_kr_end_ = p;
}

void BasisLu::kernel_col_room(Index c, Index extra)
{
  const Index len = m_kc_len_[c];
  if (len + extra <= m_kc_cap_[c]) {
    return;
  }
  const Index cap = len + extra + std::max<Index>(4, len);
  if (m_kc_end_ + cap > m_kc_idx_.size()) {
    kernel_compact_cols();
    if (m_kc_end_ + cap > m_kc_idx_.size()) {
      basis_lu_ensure(m_kc_idx_, m_kc_end_ + cap, m_opts_.storage_headroom);
      basis_lu_ensure(m_kc_val_, m_kc_end_ + cap, m_opts_.storage_headroom);
    }
  }
  const Index b = m_kc_start_[c];
  const Index nb = m_kc_end_;
  for (Index t = 0; t < len; ++t) {
    m_kc_idx_[nb + t] = m_kc_idx_[b + t];
    m_kc_val_[nb + t] = m_kc_val_[b + t];
  }
  m_kc_start_[c] = nb;
  m_kc_cap_[c] = cap;
  m_kc_end_ += cap;
}

void BasisLu::kernel_row_room(Index r, Index extra)
{
  const Index len = m_kr_len_[r];
  if (len + extra <= m_kr_cap_[r]) {
    return;
  }
  const Index cap = len + extra + std::max<Index>(4, len);
  if (m_kr_end_ + cap > m_kr_idx_.size()) {
    kernel_compact_rows();
    if (m_kr_end_ + cap > m_kr_idx_.size()) {
      basis_lu_ensure(m_kr_idx_, m_kr_end_ + cap, m_opts_.storage_headroom);
    }
  }
  const Index b = m_kr_start_[r];
  const Index nb = m_kr_end_;
  for (Index t = 0; t < len; ++t) {
    m_kr_idx_[nb + t] = m_kr_idx_[b + t];
  }
  m_kr_start_[r] = nb;
  m_kr_cap_[r] = cap;
  m_kr_end_ += cap;
}

// count buckets: nodes [0, m) are columns, [m, 2m) rows; the count a
// node was filed under is kept in m_ccount_ / m_rcount_
void BasisLu::bucket_insert(bool is_col, Index k, Index cnt) noexcept
{
  const Index node = is_col ? k : m_m_ + k;
  auto& head = is_col ? m_bk_head_c_ : m_bk_head_r_;
  (is_col ? m_ccount_ : m_rcount_)[k] = cnt;
  m_bk_prev_[node] = -1;
  m_bk_next_[node] = head[cnt];
  if (head[cnt] >= 0) {
    m_bk_prev_[head[cnt]] = node;
  }
  head[cnt] = node;
}

void BasisLu::bucket_remove(bool is_col, Index k) noexcept
{
  if (!is_col && m_parked_[k] != 0) {
    m_parked_[k] = 0;  // out of the buckets already
    return;
  }
  const Index node = is_col ? k : m_m_ + k;
  auto& head = is_col ? m_bk_head_c_ : m_bk_head_r_;
  const Index cnt = (is_col ? m_ccount_ : m_rcount_)[k];
  const Index p = m_bk_prev_[node];
  const Index n = m_bk_next_[node];
  if (p >= 0) {
    m_bk_next_[p] = n;
  } else {
    head[cnt] = n;
  }
  if (n >= 0) {
    m_bk_prev_[n] = p;
  }
}

bool BasisLu::markowitz_pick(Index& pr, Index& pc)
{
  const Index m = m_m_;
  const double u = m_opts_.pivot_threshold;
  const double tol = m_opts_.pivot_tolerance;
  const Index limit = std::max<Index>(1, m_opts_.search_limit);
  std::int64_t best = std::numeric_limits<std::int64_t>::max();
  double best_abs = 0.0;
  Index searched = 0;
  bool found = false;
  const auto consider = [&](Index r, Index c, double v, std::int64_t cost)
  {
    const double a = std::abs(v);
    if (cost < best || (cost == best && a > best_abs)) {
      best = cost;
      best_abs = a;
      pr = r;
      pc = c;
      found = true;
    }
  };
  for (Index cnt = 1; cnt <= m; ++cnt) {
    const auto floor_cost = static_cast<std::int64_t>(cnt - 1) * (cnt - 1);
    for (Index node = m_bk_head_c_[cnt]; node >= 0; node = m_bk_next_[node]) {
      const Index c = node;
      const double cmax = kernel_col_max(c);
      const Index b = m_kc_start_[c];
      m_fwork_mk_ += 1 + m_kc_len_[c];
      for (Index t = 0; t < m_kc_len_[c]; ++t) {
        const double v = m_kc_val_[b + t];
        const double a = std::abs(v);
        if (a > tol && a >= u * cmax) {
          const Index r = m_kc_idx_[b + t];
          consider(
              r, c, v, static_cast<std::int64_t>(m_kr_len_[r] - 1) * (cnt - 1));
        }
      }
      if (found && (++searched >= limit || best <= floor_cost)) {
        return true;
      }
    }
    for (Index node = m_bk_head_r_[cnt]; node >= 0;) {
      const Index next = m_bk_next_[node];
      const Index r = node - m;
      const Index b = m_kr_start_[r];
      bool any = false;
      m_fwork_mk_ += 1 + m_kr_len_[r];
      for (Index t = 0; t < m_kr_len_[r]; ++t) {
        const Index c = m_kr_idx_[b + t];
        m_fwork_mk_ += m_kc_len_[c];  // kernel_find
        const Index q = kernel_find(c, r);
        if (q < 0) {
          continue;
        }
        const double v = m_kc_val_[q];
        const double a = std::abs(v);
        if (a > tol && a >= u * kernel_col_max(c)) {
          any = true;
          consider(
              r, c, v, static_cast<std::int64_t>(cnt - 1) * (m_kc_len_[c] - 1));
        }
      }
      if (!any && m_opts_.park_rejected_rows) {
        // no entry of the row is an acceptable pivot: park the row, so
        // that later searches do not scan it again (Suhl and Suhl 1990
        // keep such rows out of the search in the same way); a change of
        // its count brings it back
        bucket_remove(/*is_col=*/false, r);
        m_parked_[r] = 1;
        m_parked_list_.push_back(r);
      } else if (found && (++searched >= limit || best <= floor_cost)) {
        return true;
      }
      node = next;
    }
    if (found && best <= static_cast<std::int64_t>(cnt) * cnt) {
      return true;
    }
  }
  return found;
}

bool BasisLu::kernel_eliminate(Index pr, Index pc)
{
  const Index q = kernel_find(pc, pr);
  if (q < 0) {
    return false;
  }
  const double piv = m_kc_val_[q];
  const bool buckets = !m_bk_head_c_.empty();
  if (buckets) {
    bucket_remove(/*is_col=*/true, pc);
    bucket_remove(/*is_col=*/false, pr);
  }
  m_row_done_[pr] = 1;
  m_col_done_[pc] = 1;
  record_pivot(pr, pc, piv);
  // L column: the other entries of column pc; pc leaves their rows
  const Index l_begin = m_l_idx_.size();
  {
    const Index b = m_kc_start_[pc];
    for (Index t = 0; t < m_kc_len_[pc]; ++t) {
      const Index k = m_kc_idx_[b + t];
      if (k == pr) {
        continue;
      }
      record_l(k, m_kc_val_[b + t] / piv);
      const Index rb = m_kr_start_[k];
      Index& rl = m_kr_len_[k];
      for (Index s = 0; s < rl; ++s) {
        if (m_kr_idx_[rb + s] == pc) {
          m_kr_idx_[rb + s] = m_kr_idx_[rb + rl - 1];
          --rl;
          break;
        }
      }
    }
    m_kc_len_[pc] = 0;
  }
  const Index l_end = m_l_idx_.size();
  // U row: the other entries of row pr, each column updated by the L
  // column (right-looking), fill appended.  The row is copied first: a
  // fill may compact the row storage, which drops the done row pr.
  const Index rlen = m_kr_len_[pr];
  {
    const Index rb = m_kr_start_[pr];
    for (Index s = 0; s < rlen; ++s) {
      m_queue_[s] = m_kr_idx_[rb + s];
    }
  }
  m_kr_len_[pr] = 0;
  m_fwork_ += static_cast<std::int64_t>(rlen) * (1 + l_end - l_begin);
  for (Index s = 0; s < rlen; ++s) {
    const Index c = m_queue_[s];
    if (c == pc) {
      continue;
    }
    m_fwork_ += m_kc_len_[c];
    // positions of the rows of column c (offsets, checked on use), and
    // the entry of row pr, in one pass
    const Index cb = m_kc_start_[c];
    Index cq = -1;
    for (Index t = 0; t < m_kc_len_[c]; ++t) {
      const Index k = m_kc_idx_[cb + t];
      m_mark_[k] = t;
      if (k == pr) {
        cq = cb + t;
      }
    }
    double uval = 0.0;
    if (cq >= 0) {
      uval = m_kc_val_[cq];
      const Index last = cb + m_kc_len_[c] - 1;
      m_kc_idx_[cq] = m_kc_idx_[last];
      m_kc_val_[cq] = m_kc_val_[last];
      m_mark_[m_kc_idx_[cq]] = cq - cb;
      --m_kc_len_[c];
    }
    m_kc_max_[c] = -1.0;
    if (uval == 0.0) {
      continue;
    }
    record_u(c, uval);
    if (l_end == l_begin) {
      continue;
    }
    for (Index e = l_begin; e < l_end; ++e) {
      const Index k = m_l_idx_[e];
      const double delta = -m_l_val_[e] * uval;
      const Index t = m_mark_[k];
      if (t >= 0 && t < m_kc_len_[c] && m_kc_idx_[m_kc_start_[c] + t] == k) {
        m_kc_val_[m_kc_start_[c] + t] += delta;
      } else {
        kernel_col_room(c, 1);
        const Index at = m_kc_start_[c] + m_kc_len_[c];
        m_kc_idx_[at] = k;
        m_kc_val_[at] = delta;
        m_mark_[k] = m_kc_len_[c]++;
        kernel_row_room(k, 1);
        m_kr_idx_[m_kr_start_[k] + m_kr_len_[k]++] = c;
      }
    }
  }
  if (buckets) {
    for (Index e = l_begin; e < l_end; ++e) {
      const Index k = m_l_idx_[e];
      bucket_remove(/*is_col=*/false, k);
      bucket_insert(/*is_col=*/false, k, m_kr_len_[k]);
    }
    for (Index s = 0; s < rlen; ++s) {
      const Index c = m_queue_[s];
      if (c == pc || m_col_done_[c] != 0) {
        continue;
      }
      bucket_remove(/*is_col=*/true, c);
      bucket_insert(/*is_col=*/true, c, m_kc_len_[c]);
    }
  }
  return true;
}

bool BasisLu::kernel_phase()
{
  const Index m = m_m_;
  Index nk = 0;
  for (Index j = 0; j < m; ++j) {
    nk += m_col_done_[j] == 0 ? 1 : 0;
  }
  m_stats_.kernel_dim = nk;
  if (nk == 0) {
    return true;
  }
  kernel_load(/*all=*/false);
  basis_lu_assign(m_bk_head_c_, m + 1, Index {-1});
  basis_lu_assign(m_bk_head_r_, m + 1, Index {-1});
  // bucket_insert writes both links of a node before any read
  basis_lu_size(m_bk_next_, 2 * m);
  basis_lu_size(m_bk_prev_, 2 * m);
  for (Index k = 0; k < m; ++k) {
    if (m_col_done_[k] == 0) {
      bucket_insert(/*is_col=*/true, k, m_kc_len_[k]);
    }
    if (m_row_done_[k] == 0) {
      bucket_insert(/*is_col=*/false, k, m_kr_len_[k]);
    }
  }
  // all zero between factors: each exit clears the rows it parked
  basis_lu_size(m_parked_, m);
#ifndef NDEBUG
  for (Index k = 0; k < m; ++k) {
    assert(m_parked_[k] == 0);
  }
#endif
  m_parked_list_.clear();
  const auto unpark = [this]
  {
    for (const Index r : m_parked_list_) {
      m_parked_[r] = 0;
    }
    m_parked_list_.clear();
    m_bk_head_c_.clear();
  };
  for (Index step = 0; step < nk; ++step) {
    Index pr = -1;
    Index pc = -1;
    bool picked = markowitz_pick(pr, pc);
    if (!picked && !m_parked_list_.empty()) {
      // the parked rows back into the search, then once more
      for (const Index r : m_parked_list_) {
        if (m_parked_[r] != 0 && m_row_done_[r] == 0) {
          m_parked_[r] = 0;
          bucket_insert(/*is_col=*/false, r, m_kr_len_[r]);
        }
      }
      m_parked_list_.clear();
      picked = markowitz_pick(pr, pc);
    }
    if (!picked || !kernel_eliminate(pr, pc)) {
      unpark();
      return false;
    }
  }
  unpark();
  return true;
}

bool BasisLu::forced_elimination()
{
  // the whole matrix, eliminated in the given order (no search)
  const Index m = m_m_;
  const double u = m_opts_.pivot_threshold;
  const double tol = m_opts_.pivot_tolerance;
  kernel_load(/*all=*/true);
  m_bk_head_c_.clear();
  for (Index k = 0; k < m; ++k) {
    const Index r = m_seq_row_[k];
    const Index s = m_seq_slot_[k];
    const Index q = kernel_find(s, r);
    if (q < 0) {
      return false;
    }
    const double a = std::abs(m_kc_val_[q]);
    if (!(a > tol) || a < u * kernel_col_max(s)) {
      return false;
    }
    if (!kernel_eliminate(r, s)) {
      return false;
    }
  }
  return true;
}

bool BasisLu::guided_refactor()
{
  // the triangular phase as a fresh factor (cheap, and it finds the
  // singletons of the new basis, wherever the old order had them)
  factor_begin();
  triangular_phase();
  const Index m = m_m_;
  Index nk = 0;
  for (Index j = 0; j < m; ++j) {
    nk += m_col_done_[j] == 0 ? 1 : 0;
  }
  m_stats_.kernel_dim = nk;
  if (nk == 0) {
    return true;
  }
  // the kernel in the old order of its slots, no Markowitz search: each
  // slot keeps its old pivot row when that row is active and its entry
  // passes the threshold test, else the active row of fewest entries
  // among those that pass (largest |a| on a tie)
  kernel_load(/*all=*/false);
  m_bk_head_c_.clear();  // no count buckets: kernel_eliminate skips them
  const double u = m_opts_.pivot_threshold;
  const double tol = m_opts_.pivot_tolerance;
  for (Index t = 0; t < m; ++t) {
    const Index s = m_seq_slot_[t];
    if (m_col_done_[s] != 0) {
      continue;
    }
    const double cmax = kernel_col_max(s);
    const double floor = std::max(tol, u * cmax);
    Index pr = -1;
    {
      const Index r = m_seq_row_[t];
      if (m_row_done_[r] == 0) {
        const Index q = kernel_find(s, r);
        if (q >= 0 && std::abs(m_kc_val_[q]) > tol
            && std::abs(m_kc_val_[q]) >= floor)
        {
          pr = r;
        }
      }
    }
    if (pr < 0) {
      Index best_len = std::numeric_limits<Index>::max();
      double best_abs = 0.0;
      const Index b = m_kc_start_[s];
      for (Index e = 0; e < m_kc_len_[s]; ++e) {
        const Index k = m_kc_idx_[b + e];
        const double a = std::abs(m_kc_val_[b + e]);
        if (!(a > tol) || a < floor) {
          continue;
        }
        const Index len = m_kr_len_[k];
        if (len < best_len || (len == best_len && a > best_abs)) {
          best_len = len;
          best_abs = a;
          pr = k;
        }
      }
      m_fwork_ += m_kc_len_[s];
    }
    if (pr < 0 || !kernel_eliminate(pr, s)) {
      return false;  // no acceptable pivot left: a fresh factor decides
    }
  }
  return true;
}

bool BasisLu::refactor_gathered()
{
  const Index m = m_m_;
  // the current pivot sequence, the update moves included
  basis_lu_ensure(m_seq_row_, m, m_opts_.storage_headroom);
  basis_lu_ensure(m_seq_slot_, m, m_opts_.storage_headroom);
  Index k = 0;
  for (const Index r : m_order_) {
    if (r >= 0) {
      m_seq_row_[k] = r;
      m_seq_slot_[k] = m_pcol_[r];
      ++k;
    }
  }
  if (k != m) {
    return false;
  }
  ++m_stats_.refactors;
  if (m_opts_.refactor_triangular) {
    if (!guided_refactor()) {
      --m_stats_.refactors;
      return false;
    }
    finish_factor();
    return true;
  }
  m_fwork_ = 0;
  m_fwork_mk_ = 0;
  m_factored_ = false;
  m_spike_valid_ = false;
  m_n_updates_ = 0;
  m_np_ = 0;
  m_def_slots_.clear();
  m_def_rows_.clear();
  m_stats_.rank_deficiency = 0;
  basis_lu_assign(m_prow_, m, Index {-1});
  basis_lu_assign(m_pcol_, m, Index {-1});
  m_order_.resize(m);
  m_l_start_.clear();
  m_l_start_.push_back(0);
  m_l_idx_.clear();
  m_l_val_.clear();
  m_l_prow_.clear();
  basis_lu_assign(m_l_of_row_, m, Index {-1});
  basis_lu_assign(m_ur_len_, m, Index {0});
  basis_lu_assign(m_uc_len_, m, Index {0});  // U column counts (record_u)
  m_ur_end_ = 0;
  basis_lu_assign(m_row_done_, m, std::uint8_t {0});
  basis_lu_assign(m_col_done_, m, std::uint8_t {0});
  if (!forced_elimination()) {
    --m_stats_.refactors;
    return false;
  }
  m_stats_.kernel_dim = 0;
  finish_factor();
  return true;
}

void BasisLu::finish_factor()
{
  const Index m = m_m_;
  // close the last L column
  if (m_np_ > 0) {
    const Index prev = m_order_[m_np_ - 1];
    const Index l_end = m_l_idx_.size();
    if (l_end > m_l_start_.back()) {
      m_l_of_row_[prev] = m_l_prow_.push_back(prev);
      m_l_start_.push_back(l_end);
    }
  }
  // U rows: no slack yet (a row that grows moves to the end); U by
  // column, from the rows (the column counts were kept by record_u)
  basis_lu_size(m_uc_start_, m);
  basis_lu_size(m_uc_cap_, m);
  // the columns laid out in pivot order, the order of the dense sweeps
  // (last to first): their reads of U stream through memory instead of
  // jumping by slot
  Index p = 0;
  for (Index k = 0; k < m; ++k) {
    m_ur_cap_[k] = m_ur_len_[k];
  }
  for (Index q = 0; q < m_order_.size(); ++q) {
    const Index r = m_order_[q];
    if (r < 0) {
      continue;
    }
    const Index k = m_pcol_[r];
    m_uc_start_[k] = p;
    m_uc_cap_[k] = m_uc_len_[k];
    p += m_uc_len_[k];
    m_uc_len_[k] = 0;
  }
  const Index unnz = p;
  // twice the room: Forrest–Tomlin appends new columns / row entries
  basis_lu_ensure(m_uc_idx_, (2 * unnz) + m, m_opts_.storage_headroom);
  basis_lu_ensure(m_uc_val_, (2 * unnz) + m, m_opts_.storage_headroom);
  basis_lu_ensure(m_ur_idx_, m_ur_end_ + unnz + m, m_opts_.storage_headroom);
  basis_lu_ensure(m_ur_val_, m_ur_end_ + unnz + m, m_opts_.storage_headroom);
  m_uc_end_ = unnz;
  double umax = 0.0;
  for (Index i = 0; i < m; ++i) {
    const Index b = m_ur_start_[i];
    for (Index t = 0; t < m_ur_len_[i]; ++t) {
      const Index s = m_ur_idx_[b + t];
      const Index at = m_uc_start_[s] + m_uc_len_[s]++;
      const double u = m_ur_val_[b + t];
      m_uc_idx_[at] = i;
      m_uc_val_[at] = u;
      umax = std::max(umax, std::abs(u));
    }
  }
  // L by row: the pivot rows each row's multipliers feed (btran); the
  // counts at each row's own index, their running ends, then each row
  // filled from its end in decreasing L order (same order as before,
  // and each start lands in place)
  const Index nl = m_l_prow_.size();
  basis_lu_assign(m_lr_start_, m + 1, Index {0});
  const Index lnnz = m_l_idx_.size();
  for (Index q = 0; q < lnnz; ++q) {
    ++m_lr_start_[m_l_idx_[q]];
  }
  {
    Index end = 0;
    for (Index i = 0; i < m; ++i) {
      end += m_lr_start_[i];
      m_lr_start_[i] = end;
    }
    m_lr_start_[m] = lnnz;
  }
  basis_lu_ensure(m_lr_idx_, lnnz, m_opts_.storage_headroom);
  basis_lu_ensure(m_lr_val_, lnnz, m_opts_.storage_headroom);
  for (Index k = nl - 1; k >= 0; --k) {
    const Index r = m_l_prow_[k];
    for (Index q = m_l_start_[k + 1] - 1; q >= m_l_start_[k]; --q) {
      const Index at = --m_lr_start_[m_l_idx_[q]];
      m_lr_idx_[at] = r;
      m_lr_val_[at] = m_l_val_[q];
    }
  }
  // the pivots with work for the dense sweeps
  m_ucd_.clear();
  basis_lu_assign(m_ucd_of_slot_, m, Index {-1});
  m_ur_list_.clear();
  m_lr_list_.clear();
  for (Index q = 0; q < m_order_.size(); ++q) {
    const Index r = m_order_[q];
    if (r < 0) {
      continue;
    }
    const Index s = m_pcol_[r];
    if (m_uc_len_[s] > 0) {
      m_ucd_of_slot_[s] = static_cast<Index>(m_ucd_.size());
      m_ucd_.push_back({
          .row = r,
          .slot = s,
          .start = m_uc_start_[s],
          .len = m_uc_len_[s],
          .diag = m_diag_[r],
      });
    }
    if (m_ur_len_[r] > 0) {
      m_ur_list_.push_back(q);
    }
    if (m_lr_start_[r + 1] > m_lr_start_[r]) {
      m_lr_list_.push_back(r);
    }
  }
  m_ur_list_dirty_ = false;
  // the updates append one entry each: room for them, kept over factors
  m_ucd_.reserve(m_ucd_.size()
                 + static_cast<std::size_t>(std::min(m_opts_.update_limit, m)));
  m_stats_.work_u_cols = static_cast<Index>(m_ucd_.size());
  m_stats_.work_u_rows = m_ur_list_.size();
  m_stats_.work_l_rows = m_lr_list_.size();
  // update file empty; its room follows the longest file so far
  {
    const double h = m_opts_.storage_headroom;
    basis_lu_room(m_eta_idx_, m_eta_idx_.size(), h);
    basis_lu_room(m_eta_val_, m_eta_val_.size(), h);
    basis_lu_room(m_eta_start_, m_eta_start_.size(), h);
    basis_lu_room(m_eta_pivot_, m_eta_pivot_.size(), h);
    basis_lu_room(m_eta_alpha_, m_eta_alpha_.size(), h);
    basis_lu_room(m_l_idx_, m_l_idx_.size(), h);
    basis_lu_room(m_l_val_, m_l_val_.size(), h);
    basis_lu_room(m_l_start_, m_l_start_.size(), h);
    basis_lu_room(m_l_prow_, m_l_prow_.size(), h);
  }
  // the eta-column marks are set only at entries of the eta file
  if (m_eta_col_.size() == m) {
    for (const Index i : m_eta_idx_) {
      m_eta_col_[i] = 0;
    }
  } else {
    basis_lu_assign(m_eta_col_, m, std::uint8_t {0});
  }
  m_eta_start_.clear();
  m_eta_start_.push_back(0);
  m_eta_pivot_.clear();
  m_eta_idx_.clear();
  m_eta_val_.clear();
  m_eta_alpha_.clear();
  m_lu_nnz_ = static_cast<std::int64_t>(lnnz) + unnz + m;
  // work estimate, in units of about 7 instructions (fitted to the
  // instruction counts of the refactors of 57 replayed simplex paths,
  // spread 6.0-7.7 per unit): a fixed part, per row (slack and singleton
  // detection, permutations), per entry of B, L and U (read, built,
  // transposed), per kernel row, and the kernel elimination and
  // Markowitz search counted where they run
  m_stats_.factor_work = 2200 + (40 * static_cast<std::int64_t>(m))
      + (6 * static_cast<std::int64_t>(m_b_start_[m]))
      + (40 * static_cast<std::int64_t>(lnnz))
      + (20 * static_cast<std::int64_t>(unnz))
      + (140 * static_cast<std::int64_t>(m_stats_.kernel_dim)) + (2 * m_fwork_)
      + m_fwork_mk_;
  m_stats_.solve_work_since_factor = 0;
  m_u_nnz_ = unnz;
  // statistics: pivot ratio and growth
  // (the diagonal range was kept by record_pivot)
  const double dmin = m_np_ > 0 ? m_dmin_ : 0.0;
  const double dmax = m_np_ > 0 ? m_dmax_ : 0.0;
  m_stats_.pivot_ratio = dmax > 0.0 ? dmin / dmax : 0.0;
  m_stats_.growth = m_b_max_ > 0.0 ? std::max(umax, dmax) / m_b_max_ : -1.0;
  m_drop_ = m_opts_.drop_in_solves ? m_opts_.drop_tolerance : 0.0;
  m_cancel_ = cancel_tolerance(m_opts_);
  // solve workspaces
  if (m_work_.size != m) {
    m_work_.resize(m);
  } else {
    m_work_.clear();
  }
  if (m_spike_.size != m) {
    m_spike_.resize(m);
  }
  // stamps run on over factors (next_stamp clears at wrap-around)
  if (m_visit_.size() != m) {
    basis_lu_assign(m_visit_, m, std::uint32_t {0});
    m_stamp_ = 0;
  }
  basis_lu_ensure(m_stack_, m, m_opts_.storage_headroom);
  basis_lu_ensure(m_stack_pos_, m, m_opts_.storage_headroom);
  basis_lu_ensure(m_topo_, m, m_opts_.storage_headroom);
  basis_lu_ensure(m_heap_, m, m_opts_.storage_headroom);
  // the update's row workspace: every entry it writes it zeroes again
  if (m_wk_.size() != m) {
    basis_lu_assign(m_wk_, m, 0.0);
  }
  m_factored_ = true;
}

std::int64_t BasisLu::l_nnz() const noexcept
{
  return m_l_idx_.size();
}

std::int64_t BasisLu::update_nnz() const noexcept
{
  return m_eta_idx_.size();
}

std::size_t BasisLu::memory_bytes() const noexcept
{
  std::size_t b = 0;
  const auto add = [&b](const auto& v)
  { b += v.capacity() * sizeof(*v.data()); };
  add(m_b_start_);
  add(m_b_idx_);
  add(m_b_val_);
  add(m_prow_);
  add(m_pcol_);
  add(m_diag_);
  add(m_order_);
  add(m_pos_);
  add(m_l_start_);
  add(m_l_idx_);
  add(m_l_prow_);
  add(m_l_val_);
  add(m_l_of_row_);
  add(m_lr_start_);
  add(m_lr_idx_);
  add(m_lr_val_);
  add(m_uc_start_);
  add(m_uc_len_);
  add(m_uc_cap_);
  add(m_uc_idx_);
  add(m_uc_val_);
  add(m_ucd_);
  add(m_ucd_of_slot_);
  add(m_ur_start_);
  add(m_ur_len_);
  add(m_ur_cap_);
  add(m_ur_idx_);
  add(m_ur_val_);
  add(m_eta_start_);
  add(m_eta_pivot_);
  add(m_eta_idx_);
  add(m_eta_val_);
  add(m_eta_alpha_);
  add(m_eta_tmp_idx_);
  add(m_eta_tmp_val_);
  add(m_dense_.index);
  add(m_dense_.array);
  add(m_row_done_);
  add(m_col_done_);
  add(m_rcount_);
  add(m_ccount_);
  add(m_br_start_);
  add(m_br_idx_);
  add(m_br_val_);
  add(m_queue_);
  add(m_kc_start_);
  add(m_kc_len_);
  add(m_kc_cap_);
  add(m_kc_idx_);
  add(m_kc_val_);
  add(m_kr_start_);
  add(m_kr_len_);
  add(m_kr_cap_);
  add(m_kr_idx_);
  add(m_kc_max_);
  add(m_bk_head_c_);
  add(m_bk_head_r_);
  add(m_bk_next_);
  add(m_bk_prev_);
  add(m_mark_);
  add(m_wk_);
  add(m_tmp_idx_);
  add(m_tmp_val_);
  add(m_seq_row_);
  add(m_seq_slot_);
  add(m_visit_);
  add(m_stack_);
  add(m_stack_pos_);
  add(m_topo_);
  add(m_heap_);
  add(m_work_.index);
  add(m_work_.array);
  add(m_spike_.index);
  add(m_spike_.array);
  return b;
}

}  // namespace gtlu
