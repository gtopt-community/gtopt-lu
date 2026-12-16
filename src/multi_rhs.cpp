// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      multi_rhs.cpp
 * @brief     Block, sparse and selected-entry solves on builtin factors
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Written from the literature, no code taken from any other solver:
 *
 * - block triangular sweeps: one pass over the rows of L and U per block
 *   of KB right-hand sides held row-major (n x KB), so the update of a
 *   row is a fixed-length loop over the block, contiguous in memory,
 *   that the compiler turns into SIMD instructions (a "level 2.5"
 *   triangular solve; Duff, Erisman and Reid, "Direct Methods for Sparse
 *   Matrices", 2nd ed., OUP 2017, §7.10);
 * - the reach of a sparse right-hand side: Gilbert and Peierls 1988 (the
 *   nonzeros of L^-1 b are the nodes reachable from those of b in the
 *   graph of L); the union over a block bounds the forward sweep of the
 *   whole block;
 * - selected entries: x_W, W a set of unknowns, needs the backward
 *   sweep on the closure of W in the graph of U only (Amestoy, Duff,
 *   L'Excellent, Rouet, SIAM J. Sci. Comput. 37(2), 2015; Tinney,
 *   Brandwajn, Chan, IEEE PAS-104(2), 1985, "sparse vector methods").
 *
 * Bitwise: per column, `dense_block` and the sparse forward sweep do the
 * operations of builtin_solve (sparse_lu.cpp) in its order (a row
 * outside the reach is 0 there too: 0 − l·0 = 0), so `solve` matches
 * `Numeric::solve` bit for bit unless the compiler contracts a − l·b
 * into an FMA in one and not the other (-ffp-contract; GCC and Clang do
 * not without FMA in the target, the default x86-64 one).
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include <gtlu/low_rank.hpp>
#include <gtlu/multi_rhs.hpp>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>

#include "multi_rhs_detail.hpp"

namespace gtlu
{
namespace detail
{

// --------------------------------------------------------------------
// plan
// --------------------------------------------------------------------

std::size_t MrhsPlan::bytes() const noexcept
{
  return sizeof(MrhsPlan)
      + (sizeof(Index)
         * (pinv.std().capacity() + qinv.std().capacity()
            + lc_ptr.std().capacity() + lc_row.std().capacity()));
}

bool plan_current(const MrhsPlan& plan) noexcept
{
  return plan.lu != nullptr && plan.lu->factored()
      && plan.lu->factor_generation() == plan.generation;
}

Expected<std::shared_ptr<const MrhsPlan>> make_plan(const Numeric& lu)
{
  if (!lu.factored() || !lu.symbolic()) {
    return std::unexpected(Error {
        .status = Status::invalid,
        .message = "multi-RHS solve: the LU is not factored",
    });
  }
  auto plan = std::make_shared<MrhsPlan>();
  if (!builtin_factor_view(*lu.symbolic(), lu.handle(), plan->f)) {
    return std::unexpected(Error {
        .status = Status::unavailable,
        .message =
            std::format("multi-RHS solve: needs the builtin backend (got {})",
                        backend_name(lu.symbolic()->backend())),
    });
  }
  if (plan->f.block_pivots) {
    return std::unexpected(Error {
        .status = Status::unavailable,
        .message = "multi-RHS solve: factors with 2x2 block pivots",
    });
  }
  plan->lu = &lu;
  plan->generation = lu.factor_generation();
  const auto& f = plan->f;
  const Index n = f.n;
  if (f.prow != nullptr) {
    plan->pinv.assign(n, 0);
    for (Index k = 0; k < n; ++k) {
      plan->pinv[f.prow[k]] = k;
    }
  }
  if (f.q != nullptr) {
    plan->qinv.assign(n, 0);
    for (Index k = 0; k < n; ++k) {
      plan->qinv[f.q[k]] = k;
    }
  }
  // L by columns (pattern only): a counting transpose of its rows
  plan->lc_ptr.assign(n + 1, 0);
  for (Index i = 0; i < n; ++i) {
    for (Index p = f.l_ptr[i]; p < f.l_ptr[i + 1]; ++p) {
      ++plan->lc_ptr[f.l_col[p] + 1];
    }
  }
  for (Index j = 0; j < n; ++j) {
    plan->lc_ptr[j + 1] += plan->lc_ptr[j];
  }
  plan->lc_row.assign(plan->lc_ptr[n], 0);
  IndexVector<Index> next(n, 0);
  for (Index j = 0; j < n; ++j) {
    next[j] = plan->lc_ptr[j];
  }
  for (Index i = 0; i < n; ++i) {
    for (Index p = f.l_ptr[i]; p < f.l_ptr[i + 1]; ++p) {
      plan->lc_row[next[f.l_col[p]]++] = i;  // rows ascending per column
    }
  }
  return std::shared_ptr<const MrhsPlan> {std::move(plan)};
}

// --------------------------------------------------------------------
// lane
// --------------------------------------------------------------------

void MrhsLane::reserve(Index n, Index width)
{
  const auto need =
      static_cast<std::size_t>(n) * static_cast<std::size_t>(width);
  if (w.size() < need) {
    w.assign(need, 0.0);
    dirty = false;
  }
  if (mark.size() < n) {
    mark.assign(n, 0);
    stamp = 0;
    list.reserve(n);
    stack.reserve(n);
  }
}

void MrhsLane::reserve_refine(Index n, Index width)
{
  reserve(n, width);
  const auto need =
      static_cast<std::size_t>(n) * static_cast<std::size_t>(width);
  if (b0.size() < need) {
    b0.assign(need, 0.0);
    r.assign(need, 0.0);
    xp.assign(need, 0.0);
  }
  if (den.size() < static_cast<std::size_t>(n)) {
    den.assign(static_cast<std::size_t>(n), 0.0);
  }
}

std::size_t MrhsLane::bytes() const noexcept
{
  return sizeof(MrhsLane)
      + (sizeof(double)
         * (w.capacity() + in_val.capacity() + b0.capacity() + r.capacity()
            + xp.capacity() + den.capacity()))
      + (sizeof(Index)
         * (mark.std().capacity() + list.std().capacity()
            + stack.std().capacity() + in_ptr.std().capacity()
            + in_row.std().capacity()));
}

Index block_width_for(Index k) noexcept
{
  Index w = 1;
  while (w < k && w < k_max_block) {
    w *= 2;
  }
  return w;
}

Index next_stamp(IndexVector<Index>& mark, Index& stamp) noexcept
{
  if (stamp == std::numeric_limits<Index>::max()) {
    std::ranges::fill(mark.std(), 0);
    stamp = 0;
  }
  return ++stamp;
}

namespace
{

// ---- the sweeps: W is row-major n x KB ------------------------------

/// L y = W on the rows `rows` (ascending; nullptr: all n), gather form
/// (builtin_solve's forward sweep per column).
template<int KB>
void forward_l(const FactorView& f,
               double* w,
               const Index* rows,
               Index nrows) noexcept
{
  const Index* l_ptr = f.l_ptr;
  const Index* l_col = f.l_col;
  const double* l = f.l;
  for (Index t = 0; t < nrows; ++t) {
    const Index i = rows != nullptr ? rows[t] : t;
    double* wi = w + (static_cast<std::ptrdiff_t>(i) * KB);
    std::array<double, KB> acc {};
    for (int r = 0; r < KB; ++r) {
      acc[r] = wi[r];
    }
    for (Index p = l_ptr[i]; p < l_ptr[i + 1]; ++p) {
      const double lv = l[p];
      const double* wc = w + (static_cast<std::ptrdiff_t>(l_col[p]) * KB);
      for (int r = 0; r < KB; ++r) {
        acc[r] -= lv * wc[r];
      }
    }
    for (int r = 0; r < KB; ++r) {
      wi[r] = acc[r];
    }
  }
}

/// (D + U) x = W on the rows `rows` (descending; nullptr: all n, n − 1
/// first), gather form.
template<int KB>
void backward_u(const FactorView& f,
                double* w,
                const Index* rows,
                Index nrows) noexcept
{
  const Index* u_ptr = f.u_ptr;
  const Index* u_col = f.u_col;
  const double* u = f.u;
  const double* d = f.d;
  for (Index t = 0; t < nrows; ++t) {
    const Index i = rows != nullptr ? rows[t] : nrows - 1 - t;
    double* wi = w + (static_cast<std::ptrdiff_t>(i) * KB);
    std::array<double, KB> acc {};
    for (int r = 0; r < KB; ++r) {
      acc[r] = wi[r];
    }
    for (Index q = u_ptr[i]; q < u_ptr[i + 1]; ++q) {
      const double uv = u[q];
      const double* wc = w + (static_cast<std::ptrdiff_t>(u_col[q]) * KB);
      for (int r = 0; r < KB; ++r) {
        acc[r] -= uv * wc[r];
      }
    }
    const double di = d[i];
    for (int r = 0; r < KB; ++r) {
      wi[r] = acc[r] / di;
    }
  }
}

template<int KB>
[[nodiscard]] bool any_nonzero(const std::array<double, KB>& v) noexcept
{
  bool nz = false;
  for (int r = 0; r < KB; ++r) {
    nz = nz || v[r] != 0.0;
  }
  return nz;
}

/// (D + U)^T y = W on the rows `rows` (ascending; nullptr: all), scatter
/// form (builtin_solve_transpose): row i of U pushes y_i to its columns.
template<int KB>
void forward_ut(const FactorView& f,
                double* w,
                const Index* rows,
                Index nrows) noexcept
{
  const Index* u_ptr = f.u_ptr;
  const Index* u_col = f.u_col;
  const double* u = f.u;
  const double* d = f.d;
  for (Index t = 0; t < nrows; ++t) {
    const Index i = rows != nullptr ? rows[t] : t;
    double* wi = w + (static_cast<std::ptrdiff_t>(i) * KB);
    std::array<double, KB> y {};
    const double di = d[i];
    for (int r = 0; r < KB; ++r) {
      y[r] = wi[r] / di;
      wi[r] = y[r];
    }
    if (!any_nonzero<KB>(y)) {
      continue;
    }
    for (Index q = u_ptr[i]; q < u_ptr[i + 1]; ++q) {
      const double uv = u[q];
      double* wc = w + (static_cast<std::ptrdiff_t>(u_col[q]) * KB);
      for (int r = 0; r < KB; ++r) {
        wc[r] -= uv * y[r];
      }
    }
  }
}

/// L^T x = W on the rows `rows` (descending; nullptr: all), scatter
/// form; with `cmark` only into the rows marked `cstamp` (the closure).
template<int KB>
void backward_lt(const FactorView& f,
                 double* w,
                 const Index* rows,
                 Index nrows,
                 const Index* cmark,
                 Index cstamp) noexcept
{
  const Index* l_ptr = f.l_ptr;
  const Index* l_col = f.l_col;
  const double* l = f.l;
  for (Index t = 0; t < nrows; ++t) {
    const Index i = rows != nullptr ? rows[t] : nrows - 1 - t;
    const double* wi = w + (static_cast<std::ptrdiff_t>(i) * KB);
    std::array<double, KB> x {};
    for (int r = 0; r < KB; ++r) {
      x[r] = wi[r];
    }
    if (!any_nonzero<KB>(x)) {
      continue;
    }
    for (Index p = l_ptr[i]; p < l_ptr[i + 1]; ++p) {
      const Index j = l_col[p];
      if (cmark != nullptr && cmark[j] != cstamp) {
        continue;
      }
      const double lv = l[p];
      double* wc = w + (static_cast<std::ptrdiff_t>(j) * KB);
      for (int r = 0; r < KB; ++r) {
        wc[r] -= lv * x[r];
      }
    }
  }
}

// ---- dense blocks ---------------------------------------------------

/// Rows per tile of the gather / scatter: a tile of W (TILE x KB) and
/// of each column of B stay in L1 while the block is transposed.
constexpr Index k_tile = 64;

/// W(k, r) = scale_k B(map_k, r) for r < cols, 0 for cols <= r < KB.
template<int KB, bool Full>
void gather(const Index* map,
            const double* scale,
            const double* b,
            Index ld,
            Index cols,
            double* w,
            Index n) noexcept
{
  const Index nc = Full ? KB : cols;
  for (Index k0 = 0; k0 < n; k0 += k_tile) {
    const Index k1 = std::min(n, k0 + k_tile);
    for (Index r = 0; r < nc; ++r) {
      const double* br = b + (static_cast<std::ptrdiff_t>(r) * ld);
      if (map != nullptr && scale != nullptr) {
        for (Index k = k0; k < k1; ++k) {
          w[(static_cast<std::ptrdiff_t>(k) * KB) + r] = scale[k] * br[map[k]];
        }
      } else if (map != nullptr) {
        for (Index k = k0; k < k1; ++k) {
          w[(static_cast<std::ptrdiff_t>(k) * KB) + r] = br[map[k]];
        }
      } else if (scale != nullptr) {
        for (Index k = k0; k < k1; ++k) {
          w[(static_cast<std::ptrdiff_t>(k) * KB) + r] = scale[k] * br[k];
        }
      } else {
        for (Index k = k0; k < k1; ++k) {
          w[(static_cast<std::ptrdiff_t>(k) * KB) + r] = br[k];
        }
      }
    }
    if constexpr (!Full) {
      for (Index k = k0; k < k1; ++k) {
        for (Index r = nc; r < KB; ++r) {
          w[(static_cast<std::ptrdiff_t>(k) * KB) + r] = 0.0;
        }
      }
    }
  }
}

/// B(map_k, r) = scale_k W(k, r) for r < cols.
template<int KB, bool Full>
void scatter(const Index* map,
             const double* scale,
             const double* w,
             double* b,
             Index ld,
             Index cols,
             Index n) noexcept
{
  const Index nc = Full ? KB : cols;
  for (Index k0 = 0; k0 < n; k0 += k_tile) {
    const Index k1 = std::min(n, k0 + k_tile);
    for (Index r = 0; r < nc; ++r) {
      double* br = b + (static_cast<std::ptrdiff_t>(r) * ld);
      if (map != nullptr && scale != nullptr) {
        for (Index k = k0; k < k1; ++k) {
          br[map[k]] = scale[k] * w[(static_cast<std::ptrdiff_t>(k) * KB) + r];
        }
      } else if (map != nullptr) {
        for (Index k = k0; k < k1; ++k) {
          br[map[k]] = w[(static_cast<std::ptrdiff_t>(k) * KB) + r];
        }
      } else if (scale != nullptr) {
        for (Index k = k0; k < k1; ++k) {
          br[k] = scale[k] * w[(static_cast<std::ptrdiff_t>(k) * KB) + r];
        }
      } else {
        for (Index k = k0; k < k1; ++k) {
          br[k] = w[(static_cast<std::ptrdiff_t>(k) * KB) + r];
        }
      }
    }
  }
}

template<int KB>
void sweeps(const FactorView& f, double* w, bool transpose) noexcept
{
  const Index n = f.n;
  if (transpose) {
    forward_ut<KB>(f, w, nullptr, n);
    backward_lt<KB>(f, w, nullptr, n, nullptr, 0);
  } else {
    forward_l<KB>(f, w, nullptr, n);
    backward_u<KB>(f, w, nullptr, n);
  }
}

template<int KB>
void dense_impl(const FactorView& f,
                MrhsLane& lane,
                double* b,
                Index kb,
                Index ld,
                bool transpose) noexcept
{
  const Index n = f.n;
  // A: y_k = rs_k b_{prow_k}; A^T: z_k = cs_k b_{q_k}
  const Index* in_map = transpose ? f.q : f.prow;
  const double* in_scale = transpose ? f.cs : f.rs;
  const Index* out_map = transpose ? f.prow : f.q;
  const double* out_scale = transpose ? f.rs : f.cs;
  if (KB == 1 && in_map == nullptr && in_scale == nullptr) {
    sweeps<1>(f, b, transpose);  // one column, no P / R / C: in place
    return;
  }
  double* w = lane.w.data();
  if (kb == KB) {
    gather<KB, true>(in_map, in_scale, b, ld, kb, w, n);
  } else {
    gather<KB, false>(in_map, in_scale, b, ld, kb, w, n);
  }
  sweeps<KB>(f, w, transpose);
  if (kb == KB) {
    scatter<KB, true>(out_map, out_scale, w, b, ld, kb, n);
  } else {
    scatter<KB, false>(out_map, out_scale, w, b, ld, kb, n);
  }
  lane.dirty = true;
}

// ---- sparse blocks --------------------------------------------------

/// Marks and lists the nodes reachable from the listed starts in the
/// graph (ptr, idx) (the starts are already marked and listed).
void reach_of(const Index* ptr,
              const Index* idx,
              IndexVector<Index>& mark,
              Index stamp,
              IndexVector<Index>& list,
              IndexVector<Index>& stack)
{
  stack.clear();
  for (const Index s : list) {
    stack.push_back(s);
  }
  while (!stack.empty()) {
    const Index j = stack.std().back();
    stack.std().pop_back();
    for (Index p = ptr[j]; p < ptr[j + 1]; ++p) {
      const Index i = idx[p];
      if (mark[i] != stamp) {
        mark[i] = stamp;
        list.push_back(i);
        stack.push_back(i);
      }
    }
  }
}

template<int KB>
void sparse_impl(const MrhsPlan& plan,
                 MrhsLane& lane,
                 const SparseColumns& rhs,
                 Index c0,
                 Index kb,
                 bool transpose,
                 const SparseOutput& out)
{
  const auto& f = plan.f;
  const Index n = f.n;
  double* w = lane.w.data();
  if (lane.dirty) {
    std::fill_n(w, static_cast<std::size_t>(n) * KB, 0.0);
    lane.dirty = false;
  }
  const Index stamp = next_stamp(lane.mark, lane.stamp);
  // the right-hand side into pivot order: A: row i -> pinv, scale rs;
  // A^T: row j -> qinv, scale cs
  const IndexVector<Index>& in_inv = transpose ? plan.qinv : plan.pinv;
  const double* in_scale = transpose ? f.cs : f.rs;
  lane.list.clear();
  for (Index c = 0; c < kb; ++c) {
    const Index col = c0 + c;
    for (Index e = rhs.col_ptr[col];
         e < rhs.col_ptr[static_cast<std::size_t>(col) + 1];
         ++e)
    {
      const Index row = rhs.row_idx[e];
      const Index pos = in_inv.empty() ? row : in_inv[row];
      const double v = rhs.values.empty() ? 1.0 : rhs.values[e];
      w[(static_cast<std::ptrdiff_t>(pos) * KB) + c] +=
          in_scale != nullptr ? in_scale[pos] * v : v;
      if (lane.mark[pos] != stamp) {
        lane.mark[pos] = stamp;
        lane.list.push_back(pos);
      }
    }
  }
  // the union reach: A: the graph of L by columns; A^T: U by rows.  The
  // list never grows past n, reserved by MrhsLane::reserve: no
  // allocation (push_back below capacity).
  if (transpose) {
    reach_of(f.u_ptr, f.u_col, lane.mark, stamp, lane.list, lane.stack);
  } else {
    reach_of(plan.lc_ptr.data(),
             plan.lc_row.data(),
             lane.mark,
             stamp,
             lane.list,
             lane.stack);
  }
  const Index nreach = lane.list.size();
  const bool dense_fwd = nreach > n / 4;
  if (!dense_fwd) {
    std::ranges::sort(lane.list.std());
  }
  const Index* rows = dense_fwd ? nullptr : lane.list.data();
  const Index nrows = dense_fwd ? n : nreach;
  if (transpose) {
    forward_ut<KB>(f, w, rows, nrows);
  } else {
    forward_l<KB>(f, w, rows, nrows);
  }
  const Index* out_map = transpose ? f.prow : f.q;
  const double* out_scale = transpose ? f.rs : f.cs;
  if (out.want == nullptr) {
    // every unknown
    if (transpose) {
      backward_lt<KB>(f, w, nullptr, n, nullptr, 0);
    } else {
      backward_u<KB>(f, w, nullptr, n);
    }
    for (Index k = 0; k < n; ++k) {
      const Index dst = out_map != nullptr ? out_map[k] : k;
      const double* wk = w + (static_cast<std::ptrdiff_t>(k) * KB);
      for (Index r = 0; r < kb; ++r) {
        out.x[(static_cast<std::ptrdiff_t>(c0 + r) * out.ld) + dst] =
            out_scale != nullptr ? out_scale[k] * wk[r] : wk[r];
      }
    }
    lane.dirty = true;
    return;
  }
  // the selected unknowns: the backward sweep on their closure only;
  // a closure of more than half the rows costs more by index than the
  // plain sweep (same values: the rows outside it are never read)
  const bool dense_bwd = out.nclosure > n / 2;
  if (transpose) {
    if (dense_bwd) {
      backward_lt<KB>(f, w, nullptr, n, nullptr, 0);
    } else {
      backward_lt<KB>(f, w, out.closure, out.nclosure, out.cmark, out.cstamp);
    }
  } else if (dense_bwd) {
    backward_u<KB>(f, w, nullptr, n);
  } else {
    backward_u<KB>(f, w, out.closure, out.nclosure);
  }
  for (Index t = 0; t < out.nw; ++t) {
    const Index k = out.want[t];
    const double* wk = w + (static_cast<std::ptrdiff_t>(k) * KB);
    for (Index r = 0; r < kb; ++r) {
      out.out[(static_cast<std::ptrdiff_t>(c0 + r) * out.nw) + t] =
          out_scale != nullptr ? out_scale[k] * wk[r] : wk[r];
    }
  }
  // back to zero: only the reach (forward) and the closure (backward)
  // were written (A^T's scatter is restricted to the closure)
  if (dense_fwd || dense_bwd) {
    std::fill_n(w, static_cast<std::size_t>(n) * KB, 0.0);
    return;
  }
  for (const Index i : lane.list) {
    std::fill_n(w + (static_cast<std::ptrdiff_t>(i) * KB), KB, 0.0);
  }
  for (Index t = 0; t < out.nclosure; ++t) {
    std::fill_n(
        w + (static_cast<std::ptrdiff_t>(out.closure[t]) * KB), KB, 0.0);
  }
}

}  // namespace

void dense_block(const MrhsPlan& plan,
                 MrhsLane& lane,
                 double* b,
                 Index kb,
                 Index ld,
                 bool transpose) noexcept
{
  switch (block_width_for(kb)) {
    case 1:
      dense_impl<1>(plan.f, lane, b, kb, ld, transpose);
      break;
    case 2:
      dense_impl<2>(plan.f, lane, b, kb, ld, transpose);
      break;
    case 4:
      dense_impl<4>(plan.f, lane, b, kb, ld, transpose);
      break;
    case 8:
      dense_impl<8>(plan.f, lane, b, kb, ld, transpose);
      break;
    case 16:
      dense_impl<16>(plan.f, lane, b, kb, ld, transpose);
      break;
    default:
      dense_impl<32>(plan.f, lane, b, kb, ld, transpose);
      break;
  }
}

void sparse_block(const MrhsPlan& plan,
                  MrhsLane& lane,
                  const SparseColumns& rhs,
                  Index c0,
                  Index kb,
                  bool transpose,
                  const SparseOutput& out)
{
  switch (block_width_for(kb)) {
    case 1:
      sparse_impl<1>(plan, lane, rhs, c0, kb, transpose, out);
      break;
    case 2:
      sparse_impl<2>(plan, lane, rhs, c0, kb, transpose, out);
      break;
    case 4:
      sparse_impl<4>(plan, lane, rhs, c0, kb, transpose, out);
      break;
    case 8:
      sparse_impl<8>(plan, lane, rhs, c0, kb, transpose, out);
      break;
    case 16:
      sparse_impl<16>(plan, lane, rhs, c0, kb, transpose, out);
      break;
    default:
      sparse_impl<32>(plan, lane, rhs, c0, kb, transpose, out);
      break;
  }
}

void backward_closure(const MrhsPlan& plan,
                      std::span<const Index> want,
                      bool transpose,
                      IndexVector<Index>& mark,
                      Index stamp,
                      IndexVector<Index>& stack,
                      IndexVector<Index>& closure)
{
  closure.clear();
  for (const Index k : want) {
    if (mark[k] != stamp) {
      mark[k] = stamp;
      closure.push_back(k);
    }
  }
  // A: x_i needs x_j for every U entry (i, j); A^T: x_j needs x_i for
  // every L entry (i, j), i.e. the rows of L's column j
  if (transpose) {
    reach_of(
        plan.lc_ptr.data(), plan.lc_row.data(), mark, stamp, closure, stack);
  } else {
    reach_of(plan.f.u_ptr, plan.f.u_col, mark, stamp, closure, stack);
  }
  std::ranges::sort(closure.std(), std::greater<> {});
}

// --------------------------------------------------------------------
// the pool
// --------------------------------------------------------------------

LanePool::LanePool(int workers)
{
  m_threads_.reserve(static_cast<std::size_t>(std::max(workers, 0)));
  for (int i = 0; i < workers; ++i) {
    const auto id = static_cast<std::size_t>(i) + 1;
    m_threads_.emplace_back([this, id](const std::stop_token& st)
                            { loop(st, id); });
  }
}

LanePool::~LanePool()
{
  for (auto& t : m_threads_) {
    t.request_stop();
  }
  // the jthreads join in their destructors; a stop request wakes the
  // condition_variable_any waits
}

void LanePool::loop(const std::stop_token& st, std::size_t id)
{
  std::uint64_t seen = 0;
  while (true) {
    LaneExecutor::LaneFn fn = nullptr;
    void* ctx = nullptr;
    {
      std::unique_lock lock(m_mutex_);
      if (!m_start_.wait(lock, st, [&] { return m_generation_ != seen; })) {
        return;  // stop requested
      }
      seen = m_generation_;
      if (id >= m_lanes_) {
        continue;  // not part of this run
      }
      fn = m_fn_;
      ctx = m_ctx_;
    }
    fn(ctx, id);
    {
      const std::scoped_lock lock(m_mutex_);
      --m_pending_;
    }
    m_done_.notify_one();
  }
}

void LanePool::run(std::size_t lanes, LaneExecutor::LaneFn fn, void* ctx)
{
  lanes = std::min(lanes, m_threads_.size() + 1);
  if (lanes > 1) {
    {
      const std::scoped_lock lock(m_mutex_);
      m_fn_ = fn;
      m_ctx_ = ctx;
      m_lanes_ = lanes;
      m_pending_ = lanes - 1;
      ++m_generation_;
    }
    m_start_.notify_all();
  }
  fn(ctx, 0);
  if (lanes > 1) {
    std::unique_lock lock(m_mutex_);
    m_done_.wait(lock, [&] { return m_pending_ == 0; });
  }
}

}  // namespace detail

// --------------------------------------------------------------------
// MultiSolver
// --------------------------------------------------------------------

namespace
{

/// The block width of `requested` (0 = auto).  Auto, by measurement
/// (README "Multi-RHS speed"; 13 B matrices, AC Jacobians and LP bases,
/// n = 117 .. 21690): the n x width workspace must stay in L2, so the
/// width is the largest whose n · width · 8 bytes fit in 512 KiB — for
/// A (gather sweeps, the block held in registers) 16, 8 or 4; for A^T
/// (scatter sweeps, the block streamed) 32 when it fits, else 8 or 4.
[[nodiscard]] Index resolve_block_size(Index requested,
                                       Index n,
                                       bool transpose) noexcept
{
  if (requested <= 0) {
    constexpr std::int64_t budget = std::int64_t {512} * 1024;
    const auto fits = [&](Index w)
    { return std::int64_t {n} * w * std::int64_t {8} <= budget; };
    const Index wide = transpose ? 32 : 16;
    if (fits(wide)) {
      return wide;
    }
    return fits(8) ? 8 : 4;
  }
  Index w = 1;
  while (w * 2 <= requested && w * 2 <= detail::k_max_block) {
    w *= 2;
  }
  return w;
}

[[nodiscard]] Error invalid(std::string message)
{
  return Error {.status = Status::invalid, .message = std::move(message)};
}

[[nodiscard]] Index blocks_of(Index k, Index kb) noexcept
{
  return (k + kb - 1) / kb;
}

/// The shape check of a dense n x k block with leading dimension ld.
[[nodiscard]] Expected<Index> check_dense(std::span<const double> b,
                                          Index n,
                                          Index k,
                                          Index ld)
{
  if (ld == 0) {
    ld = n;
  }
  if (k < 0 || ld < n
      || (k > 0
          && b.size()
              < (static_cast<std::size_t>(k - 1) * static_cast<std::size_t>(ld))
                  + static_cast<std::size_t>(n)))
  {
    return std::unexpected(invalid(std::format(
        "multi-RHS solve: a block of {} columns, ld {} (n {}) does not fit "
        "in {} values",
        k,
        ld,
        n,
        b.size())));
  }
  return ld;
}

/// The checks of a sparse right-hand side of op(A) (n rows).
[[nodiscard]] Expected<> check_sparse(const SparseColumns& rhs, Index n)
{
  if (rhs.cols < 0 || std::cmp_not_equal(rhs.col_ptr.size(), rhs.cols + 1)) {
    return std::unexpected(
        invalid("multi-RHS solve: sparse right-hand side needs cols + 1 "
                "column pointers"));
  }
  if (rhs.col_ptr[0] != 0
      || std::cmp_not_equal(rhs.col_ptr[rhs.cols], rhs.row_idx.size())
      || (!rhs.values.empty() && rhs.values.size() != rhs.row_idx.size()))
  {
    return std::unexpected(
        invalid("multi-RHS solve: sparse right-hand side sizes"));
  }
  for (Index c = 0; c < rhs.cols; ++c) {
    if (rhs.col_ptr[static_cast<std::size_t>(c) + 1] < rhs.col_ptr[c]) {
      return std::unexpected(
          invalid("multi-RHS solve: column pointers decrease"));
    }
  }
  for (const Index i : rhs.row_idx) {
    if (i < 0 || i >= n) {
      return std::unexpected(invalid(std::format(
          "multi-RHS solve: right-hand side row {} outside [0, {})", i, n)));
    }
  }
  return {};
}

/// r = b − op(A) x, den = |op(A)||x| + |b| for one column; returns the
/// componentwise backward error (Oettli–Prager; 0/0 as 0, any other
/// non-finite ratio as +Inf), as Numeric::refined_solve.
double column_berr(const Pattern& p,
                   const double* v,
                   const double* x,
                   const double* b,
                   double* r,
                   double* den,
                   bool transpose) noexcept
{
  const Index n = p.n;
  const Index* col_ptr = p.col_ptr.data();
  const Index* row_idx = p.row_idx.data();
  if (transpose) {
    for (Index j = 0; j < n; ++j) {
      double acc = b[j];
      double mag = std::abs(b[j]);
      for (Index q = col_ptr[j]; q < col_ptr[j + 1]; ++q) {
        const double xi = x[row_idx[q]];
        acc -= v[q] * xi;
        mag += std::abs(v[q]) * std::abs(xi);
      }
      r[j] = acc;
      den[j] = mag;
    }
  } else {
    for (Index i = 0; i < n; ++i) {
      r[i] = b[i];
      den[i] = std::abs(b[i]);
    }
    for (Index j = 0; j < n; ++j) {
      const double xj = x[j];
      const double axj = std::abs(xj);
      for (Index q = col_ptr[j]; q < col_ptr[j + 1]; ++q) {
        r[row_idx[q]] -= v[q] * xj;
        den[row_idx[q]] += std::abs(v[q]) * axj;
      }
    }
  }
  double berr = 0.0;
  for (Index i = 0; i < n; ++i) {
    const double ri = std::abs(r[i]);
    if (ri == 0.0 && den[i] == 0.0) {
      continue;
    }
    const double q = ri / den[i];
    if (!std::isfinite(q)) {
      return std::numeric_limits<double>::infinity();
    }
    berr = std::max(berr, q);
  }
  return berr;
}

}  // namespace

MultiSolver::MultiSolver(const Numeric& lu, MultiSolveOptions opts)
    : m_lu_(&lu)
    , m_opts_(opts)
    , m_kb_(resolve_block_size(opts.block_size,
                               lu.symbolic() ? lu.symbolic()->pattern().n : 0,
                               /*transpose=*/false))
    , m_kbt_(resolve_block_size(opts.block_size,
                                lu.symbolic() ? lu.symbolic()->pattern().n : 0,
                                /*transpose=*/true))
{
  if (auto p = detail::make_plan(lu)) {
    m_plan_ = std::move(*p);
  }
}

MultiSolver::~MultiSolver() = default;
MultiSolver::MultiSolver(MultiSolver&&) noexcept = default;
MultiSolver& MultiSolver::operator=(MultiSolver&&) noexcept = default;

Index MultiSolver::n() const noexcept
{
  return m_lu_->symbolic() ? m_lu_->symbolic()->pattern().n : 0;
}

std::size_t MultiSolver::memory_bytes() const noexcept
{
  std::size_t bytes = sizeof(MultiSolver)
      + (sizeof(Index)
         * (m_want_.std().capacity() + m_closure_.std().capacity()
            + m_cmark_.std().capacity() + m_unit_ptr_.std().capacity()));
  if (m_plan_) {
    bytes += m_plan_->bytes();
  }
  for (const auto& lane : m_lanes_) {
    bytes += lane->bytes();
  }
  return bytes;
}

Expected<> MultiSolver::refresh()
{
  if (m_plan_ && detail::plan_current(*m_plan_)) {
    return {};
  }
  auto p = detail::make_plan(*m_lu_);
  if (!p) {
    m_plan_.reset();
    return std::unexpected(p.error());
  }
  m_plan_ = std::move(*p);
  return {};
}

std::size_t MultiSolver::prepare_lanes(Index blocks)
{
  std::size_t lanes = 1;
  if (m_opts_.max_threads > 1 && blocks > 1) {
    const auto hw = std::max(1U, std::thread::hardware_concurrency());
    lanes = std::min({static_cast<std::size_t>(m_opts_.max_threads),
                      static_cast<std::size_t>(blocks),
                      static_cast<std::size_t>(hw)});
  }
  while (m_lanes_.size() < lanes) {
    m_lanes_.push_back(std::make_unique<detail::MrhsLane>());
  }
  const Index n = m_plan_->f.n;
  for (std::size_t i = 0; i < lanes; ++i) {
    m_lanes_[i]->reserve(n, std::max(m_kb_, m_kbt_));
  }
  if (lanes > 1 && m_opts_.executor.run == nullptr
      && (!m_pool_ || m_pool_->workers() + 1 < static_cast<int>(lanes)))
  {
    m_pool_ = std::make_unique<detail::LanePool>(static_cast<int>(lanes) - 1);
  }
  return lanes;
}

void MultiSolver::run_lanes(std::size_t lanes,
                            void (*fn)(void*, std::size_t) noexcept,
                            void* ctx)
{
  if (lanes <= 1) {
    fn(ctx, 0);
  } else if (m_opts_.executor.run != nullptr) {
    m_opts_.executor.run(m_opts_.executor.self, lanes, fn, ctx);
  } else {
    m_pool_->run(lanes, fn, ctx);
  }
}

namespace
{
/// The blocks of one call, handed out to the lanes.
struct BlockJob
{
  const detail::MrhsPlan* plan {nullptr};
  std::vector<std::unique_ptr<detail::MrhsLane>>* lanes {nullptr};
  std::atomic<Index> next {0};
  Index blocks {0};
  Index kb {1};
  Index k {0};
};

struct DenseJob : BlockJob
{
  double* b {nullptr};
  Index ld {0};
  bool transpose {false};

  static void run(void* ctx, std::size_t lane) noexcept
  {
    auto& j = *static_cast<DenseJob*>(ctx);
    auto& ws = *(*j.lanes)[lane];
    for (Index blk = j.next.fetch_add(1); blk < j.blocks;
         blk = j.next.fetch_add(1))
    {
      const Index c0 = blk * j.kb;
      const Index kb = std::min(j.kb, j.k - c0);
      detail::dense_block(*j.plan,
                          ws,
                          j.b + (static_cast<std::ptrdiff_t>(c0) * j.ld),
                          kb,
                          j.ld,
                          j.transpose);
    }
  }
};

struct SparseJob : BlockJob
{
  const SparseColumns* rhs {nullptr};
  bool transpose {false};
  detail::SparseOutput out {};

  // sparse_block only appends below the capacity reserved by
  // prepare_lanes, so it cannot throw here
  // NOLINTNEXTLINE(bugprone-exception-escape)
  static void run(void* ctx, std::size_t lane) noexcept
  {
    auto& j = *static_cast<SparseJob*>(ctx);
    auto& ws = *(*j.lanes)[lane];
    for (Index blk = j.next.fetch_add(1); blk < j.blocks;
         blk = j.next.fetch_add(1))
    {
      const Index c0 = blk * j.kb;
      const Index kb = std::min(j.kb, j.k - c0);
      detail::sparse_block(*j.plan, ws, *j.rhs, c0, kb, j.transpose, j.out);
    }
  }
};

struct RefineJob : BlockJob
{
  double* b {nullptr};
  Index ld {0};
  bool transpose {false};
  const Pattern* pattern {nullptr};
  const double* values {nullptr};
  std::int32_t max_iter {0};
  double tol {0.0};
  double* berr_out {nullptr};

  static void run(void* ctx, std::size_t lane) noexcept
  {
    auto& j = *static_cast<RefineJob*>(ctx);
    auto& ws = *(*j.lanes)[lane];
    for (Index blk = j.next.fetch_add(1); blk < j.blocks;
         blk = j.next.fetch_add(1))
    {
      j.block(ws, blk);
    }
  }

  /// One block: solve, then per column the refinement loop of
  /// Numeric::refined_solve (a correction kept only when berr drops,
  /// stop when berr <= tol or when it is not halved).
  void block(detail::MrhsLane& ws, Index blk) const noexcept
  {
    const Index n = plan->f.n;
    const auto nn = static_cast<std::ptrdiff_t>(n);
    const Index c0 = blk * kb;
    const Index cols = std::min(kb, k - c0);
    double* xb = b + (static_cast<std::ptrdiff_t>(c0) * ld);
    double* b0 = ws.b0.data();
    double* r = ws.r.data();
    double* xp = ws.xp.data();
    double* den = ws.den.data();
    for (Index c = 0; c < cols; ++c) {
      std::copy_n(xb + (static_cast<std::ptrdiff_t>(c) * ld),
                  n,
                  b0 + (static_cast<std::ptrdiff_t>(c) * nn));
    }
    detail::dense_block(*plan, ws, xb, cols, ld, transpose);
    std::array<double, detail::k_max_block> best {};
    std::array<bool, detail::k_max_block> active {};
    std::array<std::int32_t, detail::k_max_block> kept {};
    const auto berr_of = [&](Index c)
    {
      return column_berr(*pattern,
                         values,
                         xb + (static_cast<std::ptrdiff_t>(c) * ld),
                         b0 + (static_cast<std::ptrdiff_t>(c) * nn),
                         r + (static_cast<std::ptrdiff_t>(c) * nn),
                         den,
                         transpose);
    };
    bool any = false;
    for (Index c = 0; c < cols; ++c) {
      best[c] = berr_of(c);
      active[c] = best[c] > tol;
      any = any || active[c];
      ws.summary.max_berr_initial =
          std::max(ws.summary.max_berr_initial, best[c]);
    }
    for (std::int32_t it = 0; it < max_iter && any; ++it) {
      for (Index c = 0; c < cols; ++c) {
        if (active[c]) {
          std::copy_n(xb + (static_cast<std::ptrdiff_t>(c) * ld),
                      n,
                      xp + (static_cast<std::ptrdiff_t>(c) * nn));
        } else {
          std::fill_n(r + (static_cast<std::ptrdiff_t>(c) * nn), n, 0.0);
        }
      }
      detail::dense_block(*plan, ws, r, cols, n, transpose);
      any = false;
      for (Index c = 0; c < cols; ++c) {
        if (!active[c]) {
          continue;
        }
        double* xc = xb + (static_cast<std::ptrdiff_t>(c) * ld);
        const double* dc = r + (static_cast<std::ptrdiff_t>(c) * nn);
        for (Index i = 0; i < n; ++i) {
          xc[i] += dc[i];
        }
        const double e = berr_of(c);
        if (!(e < best[c])) {
          std::copy_n(xp + (static_cast<std::ptrdiff_t>(c) * nn),
                      n,
                      xc);  // undo: berr never grows
          active[c] = false;
          continue;
        }
        ++kept[c];
        const bool stagnating = e > 0.5 * best[c];
        best[c] = e;
        active[c] = !stagnating && e > tol;
        any = any || active[c];
      }
    }
    for (Index c = 0; c < cols; ++c) {
      ws.summary.max_berr = std::max(ws.summary.max_berr, best[c]);
      ws.summary.corrections += kept[c];
      ws.summary.columns_refined += kept[c] > 0 ? 1 : 0;
      if (berr_out != nullptr) {
        berr_out[c0 + c] = best[c];
      }
    }
  }
};
}  // namespace

Expected<> MultiSolver::solve(std::span<double> b, Index k, Index ld)
{
  return dense_call(b, k, ld, /*transpose=*/false);
}

Expected<> MultiSolver::solve_transpose(std::span<double> b, Index k, Index ld)
{
  return dense_call(b, k, ld, /*transpose=*/true);
}

Expected<> MultiSolver::dense_call(std::span<double> b,
                                   Index k,
                                   Index ld,
                                   bool transpose)
{
  if (auto r = refresh(); !r) {
    return r;
  }
  const auto ldr = check_dense(b, n(), k, ld);
  if (!ldr) {
    return std::unexpected(ldr.error());
  }
  if (k == 0 || n() == 0) {
    return {};
  }
  const Index kb = transpose ? m_kbt_ : m_kb_;
  DenseJob job;
  job.plan = m_plan_.get();
  job.lanes = &m_lanes_;
  job.blocks = blocks_of(k, kb);
  job.kb = kb;
  job.k = k;
  job.b = b.data();
  job.ld = *ldr;
  job.transpose = transpose;
  const auto lanes = prepare_lanes(job.blocks);
  run_lanes(lanes, &DenseJob::run, &job);
  return {};
}

Expected<RefineSummary> MultiSolver::solve_refined(
    std::span<const double> values,
    std::span<double> b,
    Index k,
    Index ld,
    bool transpose,
    std::span<double> berr)
{
  if (auto r = refresh(); !r) {
    return std::unexpected(r.error());
  }
  const auto& pattern = m_lu_->symbolic()->pattern();
  if (std::cmp_not_equal(values.size(), pattern.nnz())) {
    return std::unexpected(
        invalid("multi-RHS refined solve: wrong value count"));
  }
  if (!berr.empty() && std::cmp_less(berr.size(), k)) {
    return std::unexpected(
        invalid("multi-RHS refined solve: berr needs k entries"));
  }
  if (m_opts_.refine_max_iter < 0 || !(m_opts_.refine_tol >= 0.0)) {
    return std::unexpected(
        invalid("multi-RHS refined solve: refine_max_iter / refine_tol"));
  }
  const auto ldr = check_dense(b, n(), k, ld);
  if (!ldr) {
    return std::unexpected(ldr.error());
  }
  RefineSummary total;
  if (k == 0 || n() == 0) {
    return total;
  }
  const Index kb = transpose ? m_kbt_ : m_kb_;
  RefineJob job;
  job.plan = m_plan_.get();
  job.lanes = &m_lanes_;
  job.blocks = blocks_of(k, kb);
  job.kb = kb;
  job.k = k;
  job.b = b.data();
  job.ld = *ldr;
  job.transpose = transpose;
  job.pattern = &pattern;
  job.values = values.data();
  job.max_iter = m_opts_.refine_max_iter;
  job.tol = m_opts_.refine_tol;
  job.berr_out = berr.empty() ? nullptr : berr.data();
  const auto lanes = prepare_lanes(job.blocks);
  for (std::size_t i = 0; i < lanes; ++i) {
    m_lanes_[i]->reserve_refine(n(), kb);
    m_lanes_[i]->summary = {};
  }
  run_lanes(lanes, &RefineJob::run, &job);
  for (std::size_t i = 0; i < lanes; ++i) {
    const auto& s = m_lanes_[i]->summary;
    total.columns_refined += s.columns_refined;
    total.corrections += s.corrections;
    total.max_berr_initial =
        std::max(total.max_berr_initial, s.max_berr_initial);
    total.max_berr = std::max(total.max_berr, s.max_berr);
  }
  return total;
}

Expected<> MultiSolver::solve_sparse(const SparseColumns& rhs,
                                     std::span<double> x,
                                     Index ld,
                                     bool transpose)
{
  if (auto r = refresh(); !r) {
    return r;
  }
  if (auto r = check_sparse(rhs, n()); !r) {
    return r;
  }
  const auto ldr = check_dense(x, n(), rhs.cols, ld);
  if (!ldr) {
    return std::unexpected(ldr.error());
  }
  if (rhs.cols == 0 || n() == 0) {
    return {};
  }
  const Index kb = transpose ? m_kbt_ : m_kb_;
  SparseJob job;
  job.plan = m_plan_.get();
  job.lanes = &m_lanes_;
  job.blocks = blocks_of(rhs.cols, kb);
  job.kb = kb;
  job.k = rhs.cols;
  job.rhs = &rhs;
  job.transpose = transpose;
  job.out = detail::SparseOutput {.x = x.data(), .ld = *ldr};
  const auto lanes = prepare_lanes(job.blocks);
  run_lanes(lanes, &SparseJob::run, &job);
  return {};
}

Expected<> MultiSolver::selected_entries(const SparseColumns& rhs,
                                         std::span<const Index> rows,
                                         std::span<double> out,
                                         bool transpose)
{
  if (auto r = refresh(); !r) {
    return r;
  }
  if (auto r = check_sparse(rhs, n()); !r) {
    return r;
  }
  const Index nn = n();
  for (const Index i : rows) {
    if (i < 0 || i >= nn) {
      return std::unexpected(invalid(std::format(
          "multi-RHS selected entries: row {} outside [0, {})", i, nn)));
    }
  }
  const auto nw = static_cast<std::size_t>(rows.size());
  if (out.size() < nw * static_cast<std::size_t>(rhs.cols)) {
    return std::unexpected(
        invalid("multi-RHS selected entries: out needs |rows| x cols values"));
  }
  if (rhs.cols == 0 || nw == 0 || nn == 0) {
    return {};
  }
  // the wanted unknowns in pivot order: A: x_{q_k} = cs_k z_k, so
  // unknown v is position qinv[v]; A^T: x_{prow_k} = rs_k y_k
  const auto& plan = *m_plan_;
  const IndexVector<Index>& inv = transpose ? plan.pinv : plan.qinv;
  m_want_.clear();
  m_want_.reserve(static_cast<Index>(nw));
  for (const Index v : rows) {
    m_want_.push_back(inv.empty() ? v : inv[v]);
  }
  if (m_cmark_.size() < nn) {
    m_cmark_.assign(nn, 0);
    m_cstamp_ = 0;
    m_closure_.reserve(nn);
  }
  const Index stamp = detail::next_stamp(m_cmark_, m_cstamp_);
  if (m_lanes_.empty()) {
    m_lanes_.push_back(std::make_unique<detail::MrhsLane>());
  }
  m_lanes_[0]->reserve(nn, std::max(m_kb_, m_kbt_));
  detail::backward_closure(plan,
                           m_want_.std(),
                           transpose,
                           m_cmark_,
                           stamp,
                           m_lanes_[0]->stack,
                           m_closure_);
  const Index kb = transpose ? m_kbt_ : m_kb_;
  SparseJob job;
  job.plan = &plan;
  job.lanes = &m_lanes_;
  job.blocks = blocks_of(rhs.cols, kb);
  job.kb = kb;
  job.k = rhs.cols;
  job.rhs = &rhs;
  job.transpose = transpose;
  job.out = detail::SparseOutput {
      .want = m_want_.data(),
      .nw = static_cast<Index>(nw),
      .out = out.data(),
      .closure = m_closure_.data(),
      .nclosure = m_closure_.size(),
      .cmark = m_cmark_.data(),
      .cstamp = stamp,
  };
  const auto lanes = prepare_lanes(job.blocks);
  run_lanes(lanes, &SparseJob::run, &job);
  return {};
}

Expected<> MultiSolver::selected_inverse_entries(std::span<const Index> cols,
                                                 std::span<const Index> rows,
                                                 std::span<double> out,
                                                 bool transpose)
{
  const auto k = static_cast<Index>(cols.size());
  if (m_unit_ptr_.size() < k + 1) {
    m_unit_ptr_.assign(k + 1, 0);
  }
  for (Index c = 0; c <= k; ++c) {
    m_unit_ptr_[c] = c;
  }
  const SparseColumns rhs {
      .cols = k,
      .col_ptr = std::span<const Index>(m_unit_ptr_.data(),
                                        static_cast<std::size_t>(k) + 1),
      .row_idx = cols,
  };
  return selected_entries(rhs, rows, out, transpose);
}

}  // namespace gtlu
