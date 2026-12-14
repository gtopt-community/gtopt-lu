// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_lu_pivoting.cpp
 * @brief     Threshold partial pivoting, BTF pre-order and equilibration
 *            of the builtin sparse LU
 * @date      Sun Dec 13 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * The pieces of `Pivoting::threshold`, `Ordering::btf` and
 * `Scaling::max` (sparse_lu.hpp).  The factor is the left-looking
 * Gilbert–Peierls LU (J. R. Gilbert and T. Peierls, SIAM J. Sci. Stat.
 * Comput. 9(5), 1988): column k of C = P A Q is the sparse triangular
 * solve L x = A(:, q_k) on the reach of its pattern in the graph of L
 * (a depth-first search), then its pivot by the threshold rule of KLU /
 * UMFPACK.  The result is handed over in the row layout of the static
 * up-looking kernel (sparse_lu.cpp), which then refactors and solves:
 * the fill of a fixed pivot order is the same whichever way it is
 * computed.  The block triangular form is a maximum transversal
 * (I. S. Duff, ACM TOMS 7, 1981) and Tarjan's strongly connected
 * components (SIAM J. Comput. 1, 1972), the order of KLU's BTF step
 * (T. A. Davis and E. Palamadai Natarajan, ACM TOMS 37(3), 2010).
 * Everything is iterative (no recursion: depth n on a chain).
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <new>
#include <set>
#include <utility>
#include <vector>

#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>

namespace gtlu::detail
{

namespace
{

/// natural: q = identity, the diagonal preferred
void natural_order(Index n, ColumnOrder& out)
{
  out.q.resize(n);
  out.prefer.resize(n);
  for (Index k = 0; k < n; ++k) {
    out.q[k] = k;
    out.prefer[k] = k;
  }
  out.blocks = n > 0 ? 1 : 0;
  out.largest_block = n;
}

/// Maximum transversal: col_row[j] = the row matched to column j, by
/// augmenting paths from each column in turn (MC21), each first trying
/// a cheap unmatched row of the column it reaches.  Returns the first
/// column left unmatched (structurally singular), or -1.
Index max_transversal(const Pattern& p, IndexVector<Index>& col_row)
{
  const Index n = p.n;
  const Index* cp = p.col_ptr.data();
  const Index* ri = p.row_idx.data();
  IndexVector<Index> row_col(n, -1);  // row -> matched column
  IndexVector<Index> cheap(n, 0);
  IndexVector<Index> seen(n, -1);  // column visited in search k
  IndexVector<Index> js(n, 0);  // DFS stack: column
  IndexVector<Index> is(n, 0);  // the row taken at that level
  IndexVector<Index> ps(n, 0);  // resume point in the column
  for (Index j = 0; j < n; ++j) {
    cheap[j] = cp[j];
  }
  for (Index k = 0; k < n; ++k) {
    Index head = 0;
    js[0] = k;
    bool found = false;
    while (head >= 0) {
      const Index j = js[head];
      if (seen[j] != k) {
        seen[j] = k;
        Index t = cheap[j];
        for (; t < cp[j + 1]; ++t) {
          if (row_col[ri[t]] < 0) {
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
        const Index jj = row_col[ri[t]];
        if (jj < 0 || seen[jj] == k) {
          continue;
        }
        ps[head] = t + 1;
        is[head] = ri[t];
        js[++head] = jj;
        pushed = true;
        break;
      }
      if (!pushed) {
        --head;
      }
    }
    if (!found) {
      return k;
    }
    for (Index h = head; h >= 0; --h) {
      row_col[is[h]] = js[h];
    }
  }
  col_row.assign(n, -1);
  for (Index i = 0; i < n; ++i) {
    col_row[row_col[i]] = i;
  }
  return -1;
}

/// Tarjan's SCCs of the graph j -> (the column matched to row i) for
/// every a_ij, iteratively; the components come out sinks first, which
/// is the upper block-triangular order.
void btf_blocks(const Pattern& p,
                const IndexVector<Index>& col_row,
                ColumnOrder& out,
                IndexVector<Index>& block_ptr)
{
  block_ptr.clear();
  block_ptr.push_back(0);
  const Index n = p.n;
  const Index* cp = p.col_ptr.data();
  const Index* ri = p.row_idx.data();
  IndexVector<Index> row_col(n, -1);
  for (Index j = 0; j < n; ++j) {
    row_col[col_row[j]] = j;
  }
  IndexVector<Index> num(n, -1);
  IndexVector<Index> low(n, 0);
  IndexVector<Index> call_v(n, 0);
  IndexVector<Index> call_t(n, 0);
  IndexVector<Index> scc(n, 0);
  IndexVector<char> on(n, 0);
  out.q.resize(n);
  out.prefer.resize(n);
  out.blocks = 0;
  out.largest_block = 0;
  Index counter = 0;
  Index sp = 0;  // SCC stack top
  Index pos = 0;  // next output position
  for (Index root = 0; root < n; ++root) {
    if (num[root] >= 0) {
      continue;
    }
    Index head = 0;
    call_v[0] = root;
    call_t[0] = cp[root];
    num[root] = low[root] = counter++;
    scc[sp++] = root;
    on[root] = 1;
    while (head >= 0) {
      const Index v = call_v[head];
      if (const Index t = call_t[head]; t < cp[v + 1]) {
        call_t[head] = t + 1;
        const Index w = row_col[ri[t]];
        if (num[w] < 0) {
          num[w] = low[w] = counter++;
          scc[sp++] = w;
          on[w] = 1;
          ++head;
          call_v[head] = w;
          call_t[head] = cp[w];
        } else if (on[w] != 0) {
          low[v] = std::min(low[v], num[w]);
        }
        continue;
      }
      --head;
      if (head >= 0) {
        const Index u = call_v[head];
        low[u] = std::min(low[u], low[v]);
      }
      if (low[v] == num[v]) {
        const Index start = pos;
        while (true) {
          const Index w = scc[--sp];
          on[w] = 0;
          out.q[pos++] = w;
          if (w == v) {
            break;
          }
        }
        ++out.blocks;
        block_ptr.push_back(pos);
        out.largest_block = std::max(out.largest_block, pos - start);
      }
    }
  }
  for (Index k = 0; k < n; ++k) {
    out.prefer[k] = col_row[out.q[k]];
  }
}

/// Minimum degree (Tinney scheme 2, explicit elimination graph) of the
/// symmetrised pattern of each BTF block of more than two columns, its
/// matched entries on the diagonal: the fill-reducing order inside the
/// blocks (KLU orders them by AMD of A + A^T).  The blocks keep their
/// place; only the columns within a block move.
void order_blocks_md(const Pattern& p,
                     const IndexVector<Index>& col_row,
                     const IndexVector<Index>& block_ptr,
                     ColumnOrder& out)
{
  const Index n = p.n;
  const Index* cp = p.col_ptr.data();
  const Index* ri = p.row_idx.data();
  IndexVector<Index> row_col(n, -1);
  for (Index j = 0; j < n; ++j) {
    row_col[col_row[j]] = j;
  }
  IndexVector<Index> loc(n, -1);  // column -> local node in its block
  std::vector<std::vector<Index>> adj;
  std::vector<Index> perm;
  for (Index b = 0; b + 1 < block_ptr.size(); ++b) {
    const Index lo = block_ptr[b];
    const Index sz = block_ptr[b + 1] - lo;
    if (sz <= 2) {
      continue;
    }
    for (Index t = 0; t < sz; ++t) {
      loc[out.q[lo + t]] = t;
    }
    adj.assign(static_cast<std::size_t>(sz), {});
    for (Index t = 0; t < sz; ++t) {
      const Index j = out.q[lo + t];
      for (Index e = cp[j]; e < cp[j + 1]; ++e) {
        const Index w = row_col[ri[e]];
        const Index lw = loc[w];
        if (lw >= 0 && lw != t) {
          adj[static_cast<std::size_t>(t)].push_back(lw);
          adj[static_cast<std::size_t>(lw)].push_back(t);
        }
      }
    }
    for (auto& a : adj) {
      std::ranges::sort(a);
      const auto [first, last] = std::ranges::unique(a);
      a.erase(first, last);
    }
    // degree buckets via an ordered set of (degree, node)
    std::set<std::pair<Index, Index>> by_deg;
    for (Index t = 0; t < sz; ++t) {
      by_deg.emplace(
          static_cast<Index>(adj[static_cast<std::size_t>(t)].size()), t);
    }
    std::vector<char> gone(static_cast<std::size_t>(sz), 0);
    perm.clear();
    std::vector<Index> nb;
    std::vector<Index> merged;
    while (!by_deg.empty()) {
      const Index v = by_deg.begin()->second;
      by_deg.erase(by_deg.begin());
      gone[static_cast<std::size_t>(v)] = 1;
      perm.push_back(v);
      nb.clear();
      for (const Index a : adj[static_cast<std::size_t>(v)]) {
        if (gone[static_cast<std::size_t>(a)] == 0) {
          nb.push_back(a);
        }
      }
      adj[static_cast<std::size_t>(v)].clear();
      adj[static_cast<std::size_t>(v)].shrink_to_fit();
      // the neighbours become a clique (minus v)
      for (const Index a : nb) {
        auto& aa = adj[static_cast<std::size_t>(a)];
        by_deg.erase({static_cast<Index>(aa.size()), a});
        merged.clear();
        std::ranges::set_union(aa, nb, std::back_inserter(merged));
        aa.clear();
        for (const Index x : merged) {
          if (x != a && x != v && gone[static_cast<std::size_t>(x)] == 0) {
            aa.push_back(x);
          }
        }
        by_deg.emplace(static_cast<Index>(aa.size()), a);
      }
    }
    std::vector<Index> cols(static_cast<std::size_t>(sz));
    for (Index t = 0; t < sz; ++t) {
      cols[static_cast<std::size_t>(t)] =
          out.q[lo + perm[static_cast<std::size_t>(t)]];
    }
    for (Index t = 0; t < sz; ++t) {
      out.q[lo + t] = cols[static_cast<std::size_t>(t)];
      loc[out.q[lo + t]] = -1;
    }
  }
  for (Index k = 0; k < n; ++k) {
    out.prefer[k] = col_row[out.q[k]];
  }
}

}  // namespace

Status column_order(const Pattern& p,
                    Ordering ordering,
                    ColumnOrder& out,
                    Index& index) noexcept
{
  try {
    if (ordering == Ordering::natural) {
      natural_order(p.n, out);
      return Status::ok;
    }
    IndexVector<Index> col_row;
    if (const Index bad = max_transversal(p, col_row); bad >= 0) {
      index = bad;
      return Status::singular;  // structurally: no zero-free diagonal
    }
    IndexVector<Index> block_ptr;
    btf_blocks(p, col_row, out, block_ptr);
    if (ordering == Ordering::btf_md) {
      order_blocks_md(p, col_row, block_ptr, out);
    }
    return Status::ok;
  } catch (const std::bad_alloc&) {
    return Status::out_of_memory;
  } catch (...) {
    return Status::failed;
  }
}

namespace
{
/// 2^-e with |m| in [2^(e-1), 2^e): the power of two that brings `amax`
/// into [1/2, 1); 1 for 0 or a non-finite value.
double pow2_inverse(double amax) noexcept
{
  if (!(amax > 0.0) || !std::isfinite(amax)) {
    return 1.0;
  }
  int e = 0;
  (void)std::frexp(amax, &e);
  return std::ldexp(1.0, -e);
}
}  // namespace

void equilibrate(const Pattern& p,
                 const double* values,
                 double* r,
                 double* c) noexcept
{
  const Index n = p.n;
  const Index* cp = p.col_ptr.data();
  const Index* ri = p.row_idx.data();
  for (Index i = 0; i < n; ++i) {
    r[i] = 0.0;
  }
  for (Index j = 0; j < n; ++j) {
    for (Index t = cp[j]; t < cp[j + 1]; ++t) {
      r[ri[t]] = std::max(r[ri[t]], std::abs(values[t]));
    }
  }
  for (Index i = 0; i < n; ++i) {
    r[i] = pow2_inverse(r[i]);
  }
  for (Index j = 0; j < n; ++j) {
    double m = 0.0;
    for (Index t = cp[j]; t < cp[j + 1]; ++t) {
      m = std::max(m, std::abs(values[t]) * r[ri[t]]);
    }
    c[j] = pow2_inverse(m);
  }
}

namespace
{
/// Room for `need` more entries in a GP column store (doubling).
void reserve_more(IndexVector<Index>& idx,
                  IndexVector<double>& val,
                  Index used,
                  Index need)
{
  if (need <= idx.size() - used) {
    return;
  }
  const auto want = std::max<std::int64_t>(std::int64_t {2} * idx.size(),
                                           std::int64_t {used} + need);
  const auto cap = static_cast<Index>(
      std::min<std::int64_t>(want, std::numeric_limits<Index>::max()));
  if (cap - used < need) {
    throw std::bad_alloc();  // fill beyond the Index offsets
  }
  idx.resize(cap);
  val.resize(cap);
}
}  // namespace

Status threshold_factor(const Pattern& p,
                        const ColumnOrder& order,
                        const double* values,
                        const double* r,
                        const double* c,
                        const ThresholdParams& prm,
                        ThresholdLu& w,
                        BuiltinRows& rows,
                        IndexVector<double>& l,
                        IndexVector<double>& u,
                        IndexVector<double>& d,
                        Index& index) noexcept
{
  try {
    const Index n = p.n;
    const Index nnz = p.nnz();
    if (w.pinv.size() != n) {
      w.prow.assign(n, -1);
      w.pinv.assign(n, -1);
      w.mark.assign(n, -1);
      w.stack.assign(n, 0);
      w.pstack.assign(n, 0);
      w.reach.assign(n, 0);
      w.x.assign(n, 0.0);
      w.lp.assign(n + 1, 0);
      w.up.assign(n + 1, 0);
      w.li.resize(std::max<Index>(nnz, 1));
      w.lx.resize(std::max<Index>(nnz, 1));
      w.ui.resize(std::max<Index>(nnz, 1));
      w.ux.resize(std::max<Index>(nnz, 1));
    }
    std::ranges::fill(w.pinv, -1);
    std::ranges::fill(w.mark, -1);
    d.resize(n);
    const Index* cp = p.col_ptr.data();
    const Index* ri = p.row_idx.data();
    Index* pinv = w.pinv.data();
    Index* mark = w.mark.data();
    Index* stack = w.stack.data();
    Index* pstack = w.pstack.data();
    Index* reach = w.reach.data();
    double* x = w.x.data();
    Index lnz = 0;
    Index unz = 0;
    w.lp[0] = 0;
    w.up[0] = 0;
    w.off_preferred = 0;
    w.growth = -1.0;
    w.row_growth = -1.0;
    w.row_growth_row = -1;
    const auto fail = [&](Index top, Index k, Status st)
    {
      for (Index t = top; t < n; ++t) {
        x[reach[t]] = 0.0;
      }
      index = k;
      return st;
    };
    for (Index k = 0; k < n; ++k) {
      const Index j = order.q[k];
      const double cj = c != nullptr ? c[j] : 1.0;
      // the reach of A(:, j) in the graph of L, topologically ordered in
      // reach[top, n): a pivoted row's L column before the rows it updates
      const Index* lp = w.lp.data();
      const Index* li = w.li.data();
      Index top = n;
      for (Index t = cp[j]; t < cp[j + 1]; ++t) {
        if (mark[ri[t]] == k) {
          continue;
        }
        Index head = 0;
        stack[0] = ri[t];
        while (head >= 0) {
          const Index rr = stack[head];
          const Index pp = pinv[rr];
          if (mark[rr] != k) {
            mark[rr] = k;
            pstack[head] = pp >= 0 ? lp[pp] : 0;
          }
          bool pushed = false;
          if (pp >= 0) {
            const Index end = lp[pp + 1];
            for (Index q = pstack[head]; q < end; ++q) {
              const Index r2 = li[q];
              if (mark[r2] == k) {
                continue;
              }
              pstack[head] = q + 1;
              stack[++head] = r2;
              pushed = true;
              break;
            }
          }
          if (!pushed) {
            --head;
            reach[--top] = rr;
          }
        }
      }
      double amax = 0.0;
      // NaN when A(:, j) holds a NaN / Inf (`invalid_value`); `poison`
      // also catches one made by the elimination (an overflow)
      double poison_a = 0.0;
      for (Index t = cp[j]; t < cp[j + 1]; ++t) {
        const double v = values[t] * (r != nullptr ? r[ri[t]] : 1.0) * cj;
        x[ri[t]] = v;
        amax = std::max(amax, std::abs(v));
        poison_a += v * 0.0;
      }
      double poison = poison_a;
      // x = L \ x on the reach (L unit lower)
      const double* lx = w.lx.data();
      for (Index t = top; t < n; ++t) {
        const Index pp = pinv[reach[t]];
        if (pp < 0) {
          continue;
        }
        const double xr = x[reach[t]];
        if (xr != 0.0) {
          for (Index q = lp[pp]; q < lp[pp + 1]; ++q) {
            x[li[q]] -= lx[q] * xr;
          }
        }
      }
      // the threshold pivot among the rows not yet pivoted
      double xmax = 0.0;
      double umax = 0.0;
      Index imax = -1;
      for (Index t = top; t < n; ++t) {
        const Index rr = reach[t];
        const double v = x[rr];
        poison += v * 0.0;
        const double av = std::abs(v);
        if (pinv[rr] >= 0) {
          umax = std::max(umax, av);
        } else if (imax < 0 || av > xmax) {
          xmax = std::max(xmax, av);
          imax = rr;
        }
      }
      if (std::isnan(poison_a)) {
        return fail(top, k, Status::invalid_value);
      }
      if (imax < 0) {
        return fail(top, k, Status::singular);  // structurally
      }
      Index piv_row = imax;
      if (const Index pref = order.prefer[k]; pref >= 0 && pinv[pref] < 0
          && mark[pref] == k && std::abs(x[pref]) >= prm.u * xmax)
      {
        piv_row = pref;
      }
      // off the preferred row while that row was still free (a row
      // taken by an earlier column is no choice)
      if (const Index pref = order.prefer[k];
          piv_row != pref && (pref < 0 || pinv[pref] < 0))
      {
        ++w.off_preferred;
      }
      const double piv = x[piv_row];
      const double scale =
          prm.relative ? std::max({amax, umax, xmax}) + poison : 1.0;
      if (!std::isfinite(piv) || !(std::abs(piv) > prm.tol * scale)) {
        return fail(top, k, piv == 0.0 ? Status::singular : Status::tiny_pivot);
      }
      reserve_more(w.li, w.lx, lnz, n - top);
      reserve_more(w.ui, w.ux, unz, n - top);
      Index* lio = w.li.data();
      double* lxo = w.lx.data();
      Index* uio = w.ui.data();
      double* uxo = w.ux.data();
      for (Index t = top; t < n; ++t) {
        const Index rr = reach[t];
        const double v = x[rr];
        x[rr] = 0.0;
        if (pinv[rr] >= 0) {
          uio[unz] = pinv[rr];
          uxo[unz] = v;
          ++unz;
        } else if (rr != piv_row) {
          lio[lnz] = rr;
          lxo[lnz] = v / piv;
          ++lnz;
        }
      }
      w.lp[k + 1] = lnz;
      w.up[k + 1] = unz;
      d[k] = piv;
      pinv[piv_row] = k;
      w.prow[k] = piv_row;
    }
    // the static row layout of C = P A Q: A by rows (a_pos = CSC slot of
    // A), L and U by rows, columns ascending (filled in column order)
    auto& a_ptr = rows.a_ptr;
    a_ptr.assign(n + 1, 0);
    for (Index t = 0; t < nnz; ++t) {
      ++a_ptr[pinv[ri[t]] + 1];
    }
    for (Index i = 0; i < n; ++i) {
      a_ptr[i + 1] += a_ptr[i];
    }
    rows.a_col.resize(nnz);
    rows.a_pos.resize(nnz);
    rows.l_ptr.assign(n + 1, 0);
    rows.u_ptr.assign(n + 1, 0);
    for (Index t = 0; t < lnz; ++t) {
      ++rows.l_ptr[pinv[w.li[t]] + 1];
    }
    for (Index t = 0; t < unz; ++t) {
      ++rows.u_ptr[w.ui[t] + 1];
    }
    for (Index i = 0; i < n; ++i) {
      rows.l_ptr[i + 1] += rows.l_ptr[i];
      rows.u_ptr[i + 1] += rows.u_ptr[i];
    }
    rows.l_col.resize(lnz);
    rows.u_col.resize(unz);
    l.resize(lnz);
    u.resize(unz);
    // next free slot per row: in the (zero) stack / pstack / reach
    // workspaces, restored below
    Index* a_next = stack;
    Index* l_next = pstack;
    Index* u_next = reach;
    for (Index i = 0; i < n; ++i) {
      a_next[i] = a_ptr[i];
      l_next[i] = rows.l_ptr[i];
      u_next[i] = rows.u_ptr[i];
    }
    // growth: max|U| / max|A| and the worst row ratio, on the scaled C;
    // x holds the row maxima of |C| (zeroed again below)
    double a_max = 0.0;
    double u_max = 0.0;
    Index u_arg = 0;
    for (Index k = 0; k < n; ++k) {
      const Index j = order.q[k];
      const double cj = c != nullptr ? c[j] : 1.0;
      for (Index t = cp[j]; t < cp[j + 1]; ++t) {
        const Index i = pinv[ri[t]];
        const Index at = a_next[i]++;
        rows.a_col[at] = k;
        rows.a_pos[at] = t;
        const double v =
            std::abs(values[t] * (r != nullptr ? r[ri[t]] : 1.0) * cj);
        x[i] = std::max(x[i], v);
        a_max = std::max(a_max, v);
      }
      for (Index q = w.lp[k]; q < w.lp[k + 1]; ++q) {
        const Index at = l_next[pinv[w.li[q]]]++;
        rows.l_col[at] = k;
        l[at] = w.lx[q];
      }
      for (Index q = w.up[k]; q < w.up[k + 1]; ++q) {
        const Index at = u_next[w.ui[q]]++;
        rows.u_col[at] = k;
        u[at] = w.ux[q];
      }
    }
    for (Index i = 0; i < n; ++i) {
      double u_row = std::abs(d[i]);
      for (Index q = rows.u_ptr[i]; q < rows.u_ptr[i + 1]; ++q) {
        u_row = std::max(u_row, std::abs(u[q]));
      }
      if (u_row > u_max) {
        u_max = u_row;
        u_arg = i;
      }
      if (x[i] > 0.0) {
        if (const double ratio = u_row / x[i]; ratio > w.row_growth) {
          w.row_growth = ratio;
          w.row_growth_row = i;
        }
      }
      x[i] = 0.0;
      stack[i] = 0;
      pstack[i] = 0;
      reach[i] = 0;
    }
    w.growth = a_max > 0.0 ? u_max / a_max : -1.0;
    w.growth_row = u_arg;
    return Status::ok;
  } catch (const std::bad_alloc&) {
    return Status::out_of_memory;
  } catch (...) {
    return Status::failed;
  }
}

}  // namespace gtlu::detail
