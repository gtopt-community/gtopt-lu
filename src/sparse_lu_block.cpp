// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_lu_block.cpp
 * @brief     The block path of the builtin sparse LU: quotient-graph
 *            analysis and a block up-looking factorisation with dense
 *            b x b kernels
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Method (written for gtopt-lu from the literature cited here, no code
 * taken from any other solver):
 *
 * - Analysis on the quotient graph.  A matrix whose nonzeros come in
 *   dense blocks of a partition (a bus's three phases, a bus's (θ, V), a
 *   machine's states) is analysed on its quotient (block) graph G/P: one
 *   node per block, an edge where any scalar entry is.  The ordering
 *   (Tarjan's block triangular form, minimum degree inside the blocks)
 *   and the symbolic factorisation then cost O(nnz(A) / b²) instead of
 *   O(nnz(A)), and the scalar fill of the result is the block fill: the
 *   supervariable / indistinguishable-node idea of the minimum-degree
 *   literature (A. George and J. W. H. Liu, "The evolution of the
 *   minimum degree ordering algorithm", SIAM Review 31(1), 1989;
 *   C. Ashcraft, "Compressed graphs and the minimum degree algorithm",
 *   SIAM J. Sci. Comput. 16(6), 1995).
 * - Block factorisation.  A = L U with L unit block lower and U block
 *   upper, computed row by row (up-looking) on the block structure:
 *   L_IK = W_IK D_K^-1, W_IJ -= L_IK U_KJ for the K of the row in
 *   increasing order, D_I = W_II.  The pivot blocks are factored densely
 *   with partial pivoting inside the block and kept as explicit
 *   inverses, so every update is a small dense matrix product (BLAS-3
 *   shaped, b x b x b), the reason dense blocks pay: C. Ashcraft and
 *   R. Grimes, "The influence of relaxed supernode partitions on the
 *   multifrontal method", ACM TOMS 15(4), 1989; J. W. Demmel,
 *   S. C. Eisenstat, J. R. Gilbert, X. S. Li and J. W. H. Liu, "A
 *   supernodal approach to sparse partial pivoting", SIAM J. Matrix
 *   Anal. Appl. 20(3), 1999.
 * - Stability.  Block LU without pivoting across blocks is stable when
 *   the pivot blocks are well conditioned and the growth stays bounded
 *   (J. W. Demmel, N. J. Higham and R. S. Schreiber, "Stability of block
 *   LU factorization", Numer. Linear Algebra Appl. 2(2), 1995; Higham,
 *   Accuracy and Stability of Numerical Algorithms, 2nd ed., ch. 13).
 *   Hence the three tests of every factor: the pivots of each dense block
 *   against its row scale (the row-scale-invariant test of the scalar
 *   path), κ1(D_I) = ‖D_I‖1 ‖D_I^-1‖1 <= `block_cond_limit`, and the
 *   element growth max|U| / max|A| <= `growth_limit`.  A failure hands
 *   the matrix to the scalar threshold factorisation (sparse_lu.cpp),
 *   which pivots across blocks.
 *
 * The kernels are instantiated per block size (2, 3, 4, 6, 8, and a
 * runtime size for a variable partition), so the b x b loops are fully
 * unrolled.  They are written on `double`; the dense helpers take the
 * scalar type as a template parameter so that a complex instantiation
 * (3 x 3 complex Y_abc blocks) is a matter of instantiating them.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <numeric>
#include <utility>

#include "sparse_lu_block.hpp"

#include "dense_block_kernels.hpp"

namespace gtlu::detail
{

namespace
{

/// The largest block of the block path (a partition with a larger
/// block is `invalid`).
constexpr Index k_max_block = 64;

using namespace dense;

// ---------------------------------------------------------------------
// the block up-looking factor and its solves; B = 0: variable sizes
// ---------------------------------------------------------------------

template<int B>
[[nodiscard]] Index size_of(const BlockSymbolic& s, Index i) noexcept
{
  if constexpr (B > 0) {
    return B;
  } else {
    return s.off[i + 1] - s.off[i];
  }
}

template<int B>
Status factor_kernel(const BlockSymbolic& s,
                     BlockNumeric& f,
                     const double* values,
                     Index& index) noexcept
{
  const BuiltinRows& r = s.rows;
  const Index* a_ptr = r.a_ptr.data();
  const Index* a_col = r.a_col.data();
  const Index* l_ptr = r.l_ptr.data();
  const Index* l_col = r.l_col.data();
  const Index* u_ptr = r.u_ptr.data();
  const Index* u_col = r.u_col.data();
  const Index* ent_ptr = s.ent_ptr.data();
  const Index* ent_slot = s.ent_slot.data();
  const Index* ent_off = s.ent_off.data();
  const Index* ent_row = s.ent_row.data();
  const Index* l_off = s.l_off.data();
  const Index* u_off = s.u_off.data();
  const Index* d_off = s.d_off.data();
  double* lv = f.lv.data();
  double* uv = f.uv.data();
  double* dinv = f.dinv.data();
  double* w = f.w.data();
  Index* wpos = f.wpos.data();
  double* amax = f.amax.data();
  double* umax = f.umax.data();
  double a_max = 0.0;
  double u_max = 0.0;
  Index u_arg = 0;
  double row_max = -1.0;
  Index row_arg = -1;
  double pmin = std::numeric_limits<double>::infinity();
  double pmax = 0.0;
  double cmax = 0.0;
  f.growth = -1.0;
  f.row_growth = -1.0;
  f.row_growth_row = -1;
  f.pivot_ratio = -1.0;
  f.max_block_cond = -1.0;
  f.fail_block = -1;
  const auto fail = [&](Index blk, Index col, Status st)
  {
    f.fail_block = blk;
    index = s.scal[s.off[blk] + col];
    return st;
  };
  for (Index i = 0; i < s.nb; ++i) {
    const Index m = size_of<B>(s, i);
    // the dense block row: L part and pivot block in w, the U part
    // straight in its place in uv (wpos: offsets from `w`, the U ones
    // as offsets of uv + u_off marked by the U range of the pattern)
    Index pos = 0;
    for (Index p = l_ptr[i]; p < l_ptr[i + 1]; ++p) {
      wpos[l_col[p]] = pos;
      pos += m * size_of<B>(s, l_col[p]);
    }
    wpos[i] = pos;
    const Index diag_pos = pos;
    pos += m * m;
    double* urow = uv + u_off[u_ptr[i]];
    const Index u_len = u_off[u_ptr[i + 1]] - u_off[u_ptr[i]];
    for (Index q = u_ptr[i]; q < u_ptr[i + 1]; ++q) {
      wpos[u_col[q]] = -1 - (u_off[q] - u_off[u_ptr[i]]);
    }
    std::fill(w, w + pos, 0.0);
    std::fill(urow, urow + u_len, 0.0);
    const auto at_col = [&](Index j) -> double*
    {
      const Index wp = wpos[j];
      return wp >= 0 ? w + wp : urow + (-1 - wp);
    };
    for (Index rr = 0; rr < m; ++rr) {
      amax[rr] = 0.0;
      umax[rr] = 0.0;
    }
    // scatter A's block row; its row maxima on the way
    for (Index t = a_ptr[i]; t < a_ptr[i + 1]; ++t) {
      double* base = at_col(a_col[t]);
      for (Index e = ent_ptr[t]; e < ent_ptr[t + 1]; ++e) {
        const double v = values[ent_slot[e]];
        base[ent_off[e]] = v;
        // written so that a NaN propagates (std::max would drop it)
        if (double& am = amax[ent_row[e]]; !(std::abs(v) <= am)) {
          am = std::abs(v);
        }
      }
    }
    for (Index rr = 0; rr < m; ++rr) {
      if (!std::isfinite(amax[rr])) {
        return fail(i, rr, Status::invalid_value);
      }
    }
    // eliminate by the rows K < I of the pattern, in increasing order
    for (Index p = l_ptr[i]; p < l_ptr[i + 1]; ++p) {
      const Index k = l_col[p];
      const Index mk = size_of<B>(s, k);
      double* lik = lv + l_off[p];
      gemm_set<B, B, B>(lik, w + wpos[k], dinv + d_off[k], m, mk, mk);
      for (Index q = u_ptr[k]; q < u_ptr[k + 1]; ++q) {
        const Index j = u_col[q];
        gemm_sub<B, B, B>(
            at_col(j), lik, uv + u_off[q], m, mk, size_of<B>(s, j));
      }
    }
    // row maxima of the eliminated block row (pivot block + U part)
    for (Index rr = 0; rr < m; ++rr) {
      const double* row = w + diag_pos + (static_cast<std::ptrdiff_t>(rr) * m);
      for (Index c = 0; c < m; ++c) {
        umax[rr] = std::max(umax[rr], std::abs(row[c]));
      }
    }
    {
      Index at = 0;
      for (Index q = u_ptr[i]; q < u_ptr[i + 1]; ++q) {
        const Index cols = size_of<B>(s, u_col[q]);
        for (Index rr = 0; rr < m; ++rr) {
          const double* row =
              urow + at + (static_cast<std::ptrdiff_t>(rr) * cols);
          for (Index c = 0; c < cols; ++c) {
            umax[rr] = std::max(umax[rr], std::abs(row[c]));
          }
        }
        at += m * cols;
      }
    }
    double* scale = f.lu.data() + (std::ptrdiff_t {k_max_block} * k_max_block);
    for (Index rr = 0; rr < m; ++rr) {
      if (!std::isfinite(umax[rr])) {
        return fail(i, rr, Status::growth);  // overflow in the updates
      }
      scale[rr] = std::max(amax[rr], umax[rr]);
      a_max = std::max(a_max, amax[rr]);
      if (umax[rr] > u_max) {
        u_max = umax[rr];
        u_arg = i;
      }
      if (amax[rr] > 0.0) {
        if (const double g = umax[rr] / amax[rr]; g > row_max) {
          row_max = g;
          row_arg = s.scal[s.off[i] + rr];
        }
      }
    }
    // the pivot block: dense LU with partial pivoting, explicit inverse
    double* lu = f.lu.data();
    std::copy(
        w + diag_pos, w + diag_pos + (static_cast<std::ptrdiff_t>(m) * m), lu);
    const DenseWork<double> ws {
        .perm = f.piv.data(),
        .sc = scale + k_max_block,
        .x = scale + (std::ptrdiff_t {2} * k_max_block),
    };
    const auto dr =
        factor_inverse<B>(lu, dinv + d_off[i], scale, f.tol, f.relative, ws, m);
    if (dr.status != Status::ok) {
      return fail(i, std::max<Index>(dr.bad, 0), dr.status);
    }
    cmax = std::max(cmax, dr.cond);
    if (dr.cond > f.cond_limit) {
      f.max_block_cond = cmax;
      return fail(i, 0, Status::tiny_pivot);
    }
    pmin = std::min(pmin, dr.pmin);
    pmax = std::max(pmax, dr.pmax);
  }
  f.growth = a_max > 0.0 ? u_max / a_max : -1.0;
  f.row_growth = row_max;
  f.row_growth_row = row_arg;
  f.max_block_cond = cmax;
  f.pivot_ratio = pmax > 0.0 ? pmin / pmax : -1.0;
  if (f.growth_limit > 0.0 && u_max > f.growth_limit * a_max) {
    return fail(u_arg, 0, Status::growth);
  }
  return Status::ok;
}

template<int B>
void solve_kernel(const BlockSymbolic& s, BlockNumeric& f, double* b) noexcept
{
  const BuiltinRows& r = s.rows;
  double* t = f.t.data();
  const Index* off = s.off.data();
  for (Index k = 0; k < s.n; ++k) {
    t[k] = b[s.scal[k]];
  }
  for (Index i = 0; i < s.nb; ++i) {
    const Index m = size_of<B>(s, i);
    for (Index p = r.l_ptr[i]; p < r.l_ptr[i + 1]; ++p) {
      const Index k = r.l_col[p];
      gemv_sub<B, B>(t + off[i],
                     f.lv.data() + s.l_off[p],
                     t + off[k],
                     m,
                     size_of<B>(s, k));
    }
  }
  for (Index i = s.nb; i-- > 0;) {
    const Index m = size_of<B>(s, i);
    for (Index q = r.u_ptr[i]; q < r.u_ptr[i + 1]; ++q) {
      const Index j = r.u_col[q];
      gemv_sub<B, B>(t + off[i],
                     f.uv.data() + s.u_off[q],
                     t + off[j],
                     m,
                     size_of<B>(s, j));
    }
    gemv_inplace<B>(t + off[i], f.dinv.data() + s.d_off[i], f.lu.data(), m);
  }
  for (Index k = 0; k < s.n; ++k) {
    b[s.scal[k]] = t[k];
  }
}

/// A^T x = b with A = L U' (U' = block upper with the pivot blocks):
/// U'^T z = c forward (z_I = D_I^-T c_I, then c_J -= U_IJ^T z_I), then
/// L^T x = z backward (x_K -= L_IK^T x_I).
template<int B>
void solve_transpose_kernel(const BlockSymbolic& s,
                            BlockNumeric& f,
                            double* b) noexcept
{
  const BuiltinRows& r = s.rows;
  double* t = f.t.data();
  const Index* off = s.off.data();
  for (Index k = 0; k < s.n; ++k) {
    t[k] = b[s.scal[k]];
  }
  for (Index i = 0; i < s.nb; ++i) {
    const Index m = size_of<B>(s, i);
    gemv_t_inplace<B>(t + off[i], f.dinv.data() + s.d_off[i], f.lu.data(), m);
    for (Index q = r.u_ptr[i]; q < r.u_ptr[i + 1]; ++q) {
      const Index j = r.u_col[q];
      gemv_t_sub<B, B>(t + off[j],
                       f.uv.data() + s.u_off[q],
                       t + off[i],
                       m,
                       size_of<B>(s, j));
    }
  }
  for (Index i = s.nb; i-- > 0;) {
    const Index m = size_of<B>(s, i);
    for (Index p = r.l_ptr[i]; p < r.l_ptr[i + 1]; ++p) {
      const Index k = r.l_col[p];
      gemv_t_sub<B, B>(t + off[k],
                       f.lv.data() + s.l_off[p],
                       t + off[i],
                       m,
                       size_of<B>(s, k));
    }
  }
  for (Index k = 0; k < s.n; ++k) {
    b[s.scal[k]] = t[k];
  }
}

/// Run `fn.template operator()<B>()` with B the compile-time block size
/// of `s` (one of the instantiated ones) or 0.
template<class F>
decltype(auto) dispatch(const BlockSymbolic& s, F&& fn)
{
  switch (s.b) {
    case 2:
      return std::forward<F>(fn).template operator()<2>();
    case 3:
      return std::forward<F>(fn).template operator()<3>();
    case 4:
      return std::forward<F>(fn).template operator()<4>();
    case 6:
      return std::forward<F>(fn).template operator()<6>();
    case 8:
      return std::forward<F>(fn).template operator()<8>();
    default:
      return std::forward<F>(fn).template operator()<0>();
  }
}

[[nodiscard]] Index checked_index(std::int64_t v)
{
  if (v > std::numeric_limits<Index>::max()) {
    throw std::bad_alloc();  // offsets past Index: reported as memory
  }
  return static_cast<Index>(v);
}

}  // namespace

Status block_analyze(const Pattern& p,
                     const Options& opts,
                     BlockSymbolic& s,
                     ColumnOrder& fallback,
                     Index& index) noexcept
{
  try {
    const Index n = p.n;
    IndexVector<Index> part;
    if (!opts.block_partition.empty()) {
      for (const Index v : opts.block_partition) {
        part.push_back(v);
      }
    } else {
      const Index b = opts.block_size;
      if (b < 2 || n % b != 0) {
        return Status::invalid;
      }
      for (Index v = 0; v <= n; v += b) {
        part.push_back(v);
      }
    }
    if (part.size() < 1 || part[0] != 0 || part[part.size() - 1] != n) {
      return Status::invalid;
    }
    const Index nb = part.size() - 1;
    IndexVector<Index> blk_of(n, 0);
    Index common = nb > 0 ? part[1] - part[0] : 0;
    Index b_max = 0;
    for (Index k = 0; k < nb; ++k) {
      const Index sz = part[k + 1] - part[k];
      if (sz < 1 || sz > k_max_block) {
        return Status::invalid;
      }
      b_max = std::max(b_max, sz);
      if (sz != common) {
        common = 0;
      }
      for (Index v = part[k]; v < part[k + 1]; ++v) {
        blk_of[v] = k;
      }
    }
    // the quotient pattern Q (block CSC) and, per Q slot, its scalars
    Pattern q;
    q.n = nb;
    q.col_ptr.assign(nb + 1, 0);
    IndexVector<Index> mark(nb, -1);
    IndexVector<Index> slot_of(nb, -1);
    IndexVector<Index> list;
    IndexVector<Index> qslot(p.nnz(), -1);  // scalar slot -> Q slot
    for (Index jb = 0; jb < nb; ++jb) {
      list.clear();
      for (Index c = part[jb]; c < part[jb + 1]; ++c) {
        for (Index e = p.col_ptr[c]; e < p.col_ptr[c + 1]; ++e) {
          const Index ib = blk_of[p.row_idx[e]];
          if (mark[ib] != jb) {
            mark[ib] = jb;
            list.push_back(ib);
          }
        }
      }
      std::ranges::sort(list);
      for (const Index ib : list) {
        slot_of[ib] = q.row_idx.size();
        q.row_idx.push_back(ib);
      }
      q.col_ptr[jb + 1] = q.row_idx.size();
      for (Index c = part[jb]; c < part[jb + 1]; ++c) {
        for (Index e = p.col_ptr[c]; e < p.col_ptr[c + 1]; ++e) {
          qslot[e] = slot_of[blk_of[p.row_idx[e]]];
        }
      }
    }
    const Index nq = q.nnz();
    IndexVector<Index> qe_ptr(nq + 1, 0);
    for (Index e = 0; e < p.nnz(); ++e) {
      ++qe_ptr[qslot[e] + 1];
    }
    for (Index t = 0; t < nq; ++t) {
      qe_ptr[t + 1] += qe_ptr[t];
    }
    IndexVector<Index> qe_slot(p.nnz(), 0);
    IndexVector<Index> qe_off(p.nnz(), 0);
    {
      auto next = qe_ptr;
      for (Index c = 0; c < n; ++c) {
        const Index jb = blk_of[c];
        const Index cs = part[jb + 1] - part[jb];
        for (Index e = p.col_ptr[c]; e < p.col_ptr[c + 1]; ++e) {
          const Index row = p.row_idx[e];
          const Index at = next[qslot[e]]++;
          qe_slot[at] = e;
          qe_off[at] = ((row - part[blk_of[row]]) * cs) + (c - part[jb]);
        }
      }
    }
    // the fill-reducing order of the quotient graph, diagonal blocks kept
    ColumnOrder bo;
    Index bad = -1;
    if (const auto st = column_order_diagonal(q, opts.ordering, bo, bad);
        st != Status::ok)
    {
      index = bad >= 0 ? part[bad] : -1;
      return st;
    }
    IndexVector<Index> pinv(nb, 0);
    for (Index k = 0; k < nb; ++k) {
      pinv[bo.q[k]] = k;
    }
    // B = P Q P^T (block CSC) with its slot -> Q slot map
    Pattern bq;
    bq.n = nb;
    bq.col_ptr.assign(nb + 1, 0);
    bq.row_idx.resize(nq);
    IndexVector<Index> bmap(nq, 0);
    {
      std::vector<std::pair<Index, Index>> col;
      Index at = 0;
      for (Index k = 0; k < nb; ++k) {
        const Index jb = bo.q[k];
        col.clear();
        for (Index t = q.col_ptr[jb]; t < q.col_ptr[jb + 1]; ++t) {
          col.emplace_back(pinv[q.row_idx[t]], t);
        }
        std::ranges::sort(col);
        for (const auto& [row, t] : col) {
          bq.row_idx[at] = row;
          bmap[at] = t;
          ++at;
        }
        bq.col_ptr[k + 1] = at;
      }
    }
    if (const auto st =
            builtin_rows(bq, std::numeric_limits<Index>::max(), s.rows, bad);
        st != Status::ok)
    {
      index = bad >= 0 ? part[bo.q[bad]] : -1;
      return st;
    }
    s.n = n;
    s.nb = nb;
    s.b = common;
    s.b_max = b_max;
    s.perm = bo.q;
    s.btf_blocks = bo.blocks;
    s.btf_largest = bo.largest_block;
    s.off.assign(nb + 1, 0);
    for (Index k = 0; k < nb; ++k) {
      const Index jb = bo.q[k];
      s.off[k + 1] = s.off[k] + (part[jb + 1] - part[jb]);
    }
    s.scal.resize(n);
    for (Index k = 0; k < nb; ++k) {
      const Index jb = bo.q[k];
      for (Index v = 0; v < part[jb + 1] - part[jb]; ++v) {
        s.scal[s.off[k] + v] = part[jb] + v;
      }
    }
    const auto sz = [&](Index k) { return s.off[k + 1] - s.off[k]; };
    // the scalars of every A block, in the block CSR order of `rows`
    const Index na = s.rows.a_col.size();
    s.ent_ptr.assign(na + 1, 0);
    s.ent_slot.resize(p.nnz());
    s.ent_off.resize(p.nnz());
    s.ent_row.resize(p.nnz());
    {
      Index at = 0;
      for (Index t = 0; t < na; ++t) {
        const Index qs = bmap[s.rows.a_pos[t]];
        for (Index e = qe_ptr[qs]; e < qe_ptr[qs + 1]; ++e) {
          s.ent_slot[at] = qe_slot[e];
          s.ent_off[at] = qe_off[e];
          s.ent_row[at] = qe_off[e] / sz(s.rows.a_col[t]);
          ++at;
        }
        s.ent_ptr[t + 1] = at;
      }
    }
    // value offsets and the widest block row
    s.l_off.assign(s.rows.l_col.size() + 1, 0);
    s.u_off.assign(s.rows.u_col.size() + 1, 0);
    s.d_off.assign(nb + 1, 0);
    std::int64_t lo = 0;
    std::int64_t uo = 0;
    std::int64_t dof = 0;
    std::int64_t w_max = 0;
    for (Index i = 0; i < nb; ++i) {
      const std::int64_t m = sz(i);
      std::int64_t width = m;
      for (Index t = s.rows.l_ptr[i]; t < s.rows.l_ptr[i + 1]; ++t) {
        lo += m * sz(s.rows.l_col[t]);
        s.l_off[t + 1] = checked_index(lo);
        width += sz(s.rows.l_col[t]);
      }
      for (Index t = s.rows.u_ptr[i]; t < s.rows.u_ptr[i + 1]; ++t) {
        uo += m * sz(s.rows.u_col[t]);
        s.u_off[t + 1] = checked_index(uo);
        width += sz(s.rows.u_col[t]);
      }
      dof += m * m;
      s.d_off[i + 1] = checked_index(dof);
      w_max = std::max(w_max, m * width);
    }
    s.w_max = checked_index(w_max);
    // the scalar order of the threshold fallback: the block order
    // expanded, the diagonal preferred
    fallback.q = s.scal;
    fallback.prefer = s.scal;
    fallback.blocks = bo.blocks;
    fallback.largest_block = bo.largest_block * b_max;
    return Status::ok;
  } catch (const std::bad_alloc&) {
    return Status::out_of_memory;
  } catch (...) {
    return Status::failed;
  }
}

Status block_create(const BlockSymbolic& s,
                    const Options& opts,
                    BlockNumeric& f) noexcept
{
  try {
    f.lv.assign(s.l_off[s.l_off.size() - 1], 0.0);
    f.uv.assign(s.u_off[s.u_off.size() - 1], 0.0);
    f.dinv.assign(s.d_off[s.d_off.size() - 1], 0.0);
    f.w.assign(std::max<Index>(s.w_max, 1), 0.0);
    f.t.assign(std::max<Index>(s.n, 1), 0.0);
    // one pivot block, then its row scales and the two dense workspaces
    f.lu.assign((k_max_block * k_max_block) + (3 * k_max_block), 0.0);
    f.amax.assign(k_max_block, 0.0);
    f.umax.assign(k_max_block, 0.0);
    f.wpos.assign(std::max<Index>(s.nb, 1), 0);
    f.piv.assign(k_max_block, 0);
    f.tol = opts.pivot_tolerance;
    f.relative = opts.pivot_mode == PivotMode::relative;
    f.growth_limit = opts.growth_limit;
    f.cond_limit = opts.block_cond_limit;
    return Status::ok;
  } catch (const std::bad_alloc&) {
    return Status::out_of_memory;
  } catch (...) {
    return Status::failed;
  }
}

Status block_factor(const BlockSymbolic& s,
                    BlockNumeric& f,
                    const double* values,
                    Index& index) noexcept
{
  return dispatch(s,
                  [&]<int B> -> Status
                  { return factor_kernel<B>(s, f, values, index); });
}

void block_solve(const BlockSymbolic& s, BlockNumeric& f, double* b) noexcept
{
  dispatch(s, [&]<int B> { solve_kernel<B>(s, f, b); });
}

void block_solve_transpose(const BlockSymbolic& s,
                           BlockNumeric& f,
                           double* b) noexcept
{
  dispatch(s, [&]<int B> { solve_transpose_kernel<B>(s, f, b); });
}

std::size_t block_symbolic_bytes(const BlockSymbolic& s) noexcept
{
  return sizeof(s)
      + (sizeof(Index)
         * (s.off.capacity() + s.scal.capacity() + s.perm.capacity()
            + s.rows.a_ptr.capacity() + s.rows.a_col.capacity()
            + s.rows.a_pos.capacity() + s.rows.l_ptr.capacity()
            + s.rows.l_col.capacity() + s.rows.u_ptr.capacity()
            + s.rows.u_col.capacity() + s.ent_ptr.capacity()
            + s.ent_slot.capacity() + s.ent_off.capacity()
            + s.ent_row.capacity() + s.l_off.capacity() + s.u_off.capacity()
            + s.d_off.capacity()));
}

std::size_t block_numeric_bytes(const BlockNumeric& f) noexcept
{
  return sizeof(f)
      + (sizeof(double)
         * (f.lv.capacity() + f.uv.capacity() + f.dinv.capacity()
            + f.w.capacity() + f.t.capacity() + f.lu.capacity()
            + f.amax.capacity() + f.umax.capacity()))
      + (sizeof(Index) * (f.wpos.capacity() + f.piv.capacity()));
}

std::size_t block_fill(const BlockNumeric& f) noexcept
{
  return f.lv.std().size() + f.uv.std().size() + f.dinv.std().size();
}

}  // namespace gtlu::detail
