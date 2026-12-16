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
#include <utility>
#include <vector>

#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>

#include "sparse_lu_block.hpp"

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

/// Indexed binary min-heap of the nodes of a block by (degree, node):
/// the minimum-degree queue of `order_blocks_md`.  Same order as an
/// ordered set of (degree, node) pairs (lowest degree, then lowest node),
/// in three flat arrays: no allocation per update (the std::set it
/// replaces spent ~20 % of the analysis in its node malloc and
/// rebalancing).
class MdDegreeHeap
{
public:
  void reset(Index n)
  {
    m_deg_.assign(static_cast<std::size_t>(n), 0);
    m_pos_.assign(static_cast<std::size_t>(n), -1);
    m_heap_.clear();
    m_heap_.reserve(static_cast<std::size_t>(n));
  }
  [[nodiscard]] bool empty() const noexcept { return m_heap_.empty(); }
  [[nodiscard]] Index degree(Index t) const noexcept
  {
    return m_deg_[static_cast<std::size_t>(t)];
  }
  [[nodiscard]] const std::vector<Index>& nodes() const noexcept
  {
    return m_heap_;
  }
  void push(Index t, Index deg)
  {
    m_deg_[static_cast<std::size_t>(t)] = deg;
    m_pos_[static_cast<std::size_t>(t)] = static_cast<Index>(m_heap_.size());
    m_heap_.push_back(t);
    up(m_heap_.size() - 1);
  }
  /// Sets the degree of a node in the heap.
  void update(Index t, Index deg)
  {
    const Index old = m_deg_[static_cast<std::size_t>(t)];
    m_deg_[static_cast<std::size_t>(t)] = deg;
    const auto i =
        static_cast<std::size_t>(m_pos_[static_cast<std::size_t>(t)]);
    if (deg < old) {
      up(i);
    } else {
      down(i);
    }
  }
  [[nodiscard]] Index pop()
  {
    const Index t = m_heap_.front();
    m_pos_[static_cast<std::size_t>(t)] = -1;
    const Index last = m_heap_.back();
    m_heap_.pop_back();
    if (!m_heap_.empty()) {
      m_heap_.front() = last;
      m_pos_[static_cast<std::size_t>(last)] = 0;
      down(0);
    }
    return t;
  }
  void clear() noexcept { m_heap_.clear(); }

private:
  [[nodiscard]] bool less(Index a, Index b) const noexcept
  {
    const Index da = m_deg_[static_cast<std::size_t>(a)];
    const Index db = m_deg_[static_cast<std::size_t>(b)];
    return da < db || (da == db && a < b);
  }
  void place(std::size_t i, Index t) noexcept
  {
    m_heap_[i] = t;
    m_pos_[static_cast<std::size_t>(t)] = static_cast<Index>(i);
  }
  void up(std::size_t i) noexcept
  {
    const Index t = m_heap_[i];
    while (i > 0) {
      const std::size_t parent = (i - 1) / 2;
      if (!less(t, m_heap_[parent])) {
        break;
      }
      place(i, m_heap_[parent]);
      i = parent;
    }
    place(i, t);
  }
  void down(std::size_t i) noexcept
  {
    const Index t = m_heap_[i];
    const std::size_t n = m_heap_.size();
    while (true) {
      std::size_t c = (2 * i) + 1;
      if (c >= n) {
        break;
      }
      if (c + 1 < n && less(m_heap_[c + 1], m_heap_[c])) {
        ++c;
      }
      if (!less(m_heap_[c], t)) {
        break;
      }
      place(i, m_heap_[c]);
      i = c;
    }
    place(i, t);
  }

  std::vector<Index> m_deg_ {};
  std::vector<Index> m_pos_ {};
  std::vector<Index> m_heap_ {};
};

/// List operations per (edge + node) · log2(nodes) of a block that the
/// explicit minimum degree of `order_blocks_md` may spend before the
/// rest of the block goes to `amd_graph_order`.  A block with little
/// fill uses a small fraction of it (the exact MD order, unchanged).
constexpr double k_md_work_factor = 8.0;

/// Minimum degree (Tinney scheme 2, explicit elimination graph) of the
/// symmetrised pattern of each BTF block of more than two columns, its
/// matched entries on the diagonal: the fill-reducing order inside the
/// blocks (KLU orders them by AMD of A + A^T).  The blocks keep their
/// place; only the columns within a block move.
///
/// The explicit graph costs O(fill) per elimination: on a block that
/// fills in (a matrix of random rotations, n = 5,000: 166 s; a KKT
/// system) it is cubic.  A work budget of k_md_work_factor · (edges +
/// nodes) · log2(nodes) list operations per block bounds it: past the
/// budget the nodes left are ordered by `amd_graph_order` on the current
/// elimination graph (the cliques formed so far kept).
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
  MdDegreeHeap by_deg;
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
    by_deg.reset(sz);
    for (Index t = 0; t < sz; ++t) {
      by_deg.push(t,
                  static_cast<Index>(adj[static_cast<std::size_t>(t)].size()));
    }
    std::vector<char> gone(static_cast<std::size_t>(sz), 0);
    perm.clear();
    std::vector<Index> nb;
    std::vector<Index> merged;
    double edges = 0.0;
    for (const auto& a : adj) {
      edges += static_cast<double>(a.size());
    }
    const double budget = k_md_work_factor * (edges + static_cast<double>(sz))
        * std::log2(static_cast<double>(sz) + 2.0);
    double work = 0.0;
    while (!by_deg.empty()) {
      if (work > budget) {
        // past the budget: AMD on the elimination graph of the nodes left
        // in (degree, node) order, as the queue would have given them
        std::vector<Index> left = by_deg.nodes();
        std::ranges::sort(left,
                          [&](Index a, Index b)
                          {
                            const Index da = by_deg.degree(a);
                            const Index db = by_deg.degree(b);
                            return da < db || (da == db && a < b);
                          });
        IndexVector<Index> sub(sz, -1);
        for (std::size_t s = 0; s < left.size(); ++s) {
          sub[left[s]] = static_cast<Index>(s);
        }
        std::vector<std::vector<Index>> sadj(left.size());
        for (std::size_t s = 0; s < left.size(); ++s) {
          for (const Index a : adj[static_cast<std::size_t>(left[s])]) {
            if (gone[static_cast<std::size_t>(a)] == 0 && sub[a] >= 0) {
              sadj[s].push_back(sub[a]);
            }
          }
        }
        for (const Index s : amd_graph_order(std::move(sadj))) {
          perm.push_back(left[static_cast<std::size_t>(s)]);
        }
        by_deg.clear();
        break;
      }
      const Index v = by_deg.pop();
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
        merged.clear();
        work += static_cast<double>(aa.size() + nb.size());
        std::ranges::set_union(aa, nb, std::back_inserter(merged));
        aa.clear();
        for (const Index x : merged) {
          if (x != a && x != v && gone[static_cast<std::size_t>(x)] == 0) {
            aa.push_back(x);
          }
        }
        by_deg.update(a, static_cast<Index>(aa.size()));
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

/// The symmetrised graph of the BTF block [lo, lo + sz) of `out.q`, its
/// matched entries on the diagonal: adj[t] the sorted local neighbours
/// of local node t (no self loop).  `loc` maps a column of A to its local
/// node (-1 outside the block) and is left as it was found.
void block_graph(const Pattern& p,
                 const IndexVector<Index>& row_col,
                 const ColumnOrder& out,
                 Index lo,
                 Index sz,
                 IndexVector<Index>& loc,
                 std::vector<std::vector<Index>>& adj)
{
  const Index* cp = p.col_ptr.data();
  const Index* ri = p.row_idx.data();
  for (Index t = 0; t < sz; ++t) {
    loc[out.q[lo + t]] = t;
  }
  adj.assign(static_cast<std::size_t>(sz), {});
  for (Index t = 0; t < sz; ++t) {
    const Index j = out.q[lo + t];
    for (Index e = cp[j]; e < cp[j + 1]; ++e) {
      const Index lw = loc[row_col[ri[e]]];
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
  for (Index t = 0; t < sz; ++t) {
    loc[out.q[lo + t]] = -1;
  }
}

/// `btf_amd`: the BTF blocks of more than two columns in approximate
/// minimum-degree order (`amd_order`) of their symmetrised pattern.
void order_blocks_amd(const Pattern& p,
                      const IndexVector<Index>& col_row,
                      const IndexVector<Index>& block_ptr,
                      ColumnOrder& out)
{
  const Index n = p.n;
  IndexVector<Index> row_col(n, -1);
  for (Index j = 0; j < n; ++j) {
    row_col[col_row[j]] = j;
  }
  IndexVector<Index> loc(n, -1);
  std::vector<std::vector<Index>> adj;
  std::vector<Index> cols;
  for (Index b = 0; b + 1 < block_ptr.size(); ++b) {
    const Index lo = block_ptr[b];
    const Index sz = block_ptr[b + 1] - lo;
    if (sz <= 2) {
      continue;
    }
    block_graph(p, row_col, out, lo, sz, loc, adj);
    const auto perm = amd_graph_order(std::move(adj));
    cols.resize(static_cast<std::size_t>(sz));
    for (Index t = 0; t < sz; ++t) {
      cols[static_cast<std::size_t>(t)] =
          out.q[lo + perm[static_cast<std::size_t>(t)]];
    }
    for (Index t = 0; t < sz; ++t) {
      out.q[lo + t] = cols[static_cast<std::size_t>(t)];
    }
  }
  for (Index k = 0; k < n; ++k) {
    out.prefer[k] = col_row[out.q[k]];
  }
}

}  // namespace

/// Approximate minimum degree on the quotient graph (P. R. Amestoy, T. A.
/// Davis and I. S. Duff, SIAM J. Matrix Anal. Appl. 17(4), 1996), written
/// from the paper: an eliminated node becomes an element (the clique of
/// its neighbours, stored once as a list), so the memory stays O(nnz)
/// instead of the explicit elimination graph's fill.  The degree of a
/// variable i next to the new element p is the paper's bound
///   min(n_left − |i|, d_i + |L_p \ i|, |A_i \ i| + |L_p \ i|
///       + Σ_{e ∈ E_i \ p} |L_e \ L_p|),
/// |L_e \ L_p| by one pass over the variables of L_p; an element with
/// |L_e \ L_p| = 0 is absorbed into p (aggressive absorption).
/// Indistinguishable variables (same element and variable lists) merge
/// into one supervariable of weight |i| and are ordered together.
/// Variables of degree > max(16, 10·sqrt(n)) (dense rows / columns of
/// an LP basis) are taken out first and ordered last.  `adj`: the
/// symmetric graph (sorted, no self loop); returns the elimination
/// order, a permutation of [0, n).
std::vector<Index> amd_graph_order(std::vector<std::vector<Index>> adj)
{
  const auto n = static_cast<Index>(adj.size());
  const auto at = [](Index i) { return static_cast<std::size_t>(i); };
  std::vector<Index> order;
  order.reserve(at(n));
  if (n == 0) {
    return order;
  }
  enum class Kind : std::uint8_t
  {
    variable,
    merged,  ///< in another supervariable
    element,
    absorbed,  ///< an element inside another one
    dense,
  };
  std::vector<Kind> kind(at(n), Kind::variable);
  std::vector<Index> nv(at(n), 1);  // supervariable weight
  std::vector<Index> deg(at(n), 0);  // approximate external degree
  std::vector<std::vector<Index>> elist(at(n));  // variable -> elements
  std::vector<std::vector<Index>>& vlist = adj;  // variable -> variables
  std::vector<std::vector<Index>> lelem(at(n));  // element -> variables
  std::vector<Index> lw(at(n), 0);  // element: Σ nv over its variables
  std::vector<std::vector<Index>> members(at(n));  // merged into i
  // dense nodes: out of the graph, ordered last
  const double sq = std::sqrt(static_cast<double>(n));
  const auto dense_limit = static_cast<std::size_t>(std::max(16.0, 10.0 * sq));
  std::vector<Index> dense;
  for (Index i = 0; i < n; ++i) {
    if (vlist[at(i)].size() > dense_limit) {
      kind[at(i)] = Kind::dense;
      dense.push_back(i);
    }
  }
  Index n_left = n - static_cast<Index>(dense.size());
  // degree buckets: doubly linked lists, head[d]
  std::vector<Index> head(at(n) + 1, -1);
  std::vector<Index> next(at(n), -1);
  std::vector<Index> prev(at(n), -1);
  Index min_deg = 0;
  const auto insert = [&](Index i)
  {
    const Index d = deg[at(i)];
    prev[at(i)] = -1;
    next[at(i)] = head[at(d)];
    if (head[at(d)] >= 0) {
      prev[at(head[at(d)])] = i;
    }
    head[at(d)] = i;
    min_deg = std::min(min_deg, d);
  };
  const auto remove = [&](Index i)
  {
    if (prev[at(i)] >= 0) {
      next[at(prev[at(i)])] = next[at(i)];
    } else {
      head[at(deg[at(i)])] = next[at(i)];
    }
    if (next[at(i)] >= 0) {
      prev[at(next[at(i)])] = prev[at(i)];
    }
  };
  for (Index i = 0; i < n; ++i) {
    if (kind[at(i)] != Kind::variable) {
      continue;
    }
    std::erase_if(vlist[at(i)],
                  [&](Index j) { return kind[at(j)] == Kind::dense; });
    deg[at(i)] = static_cast<Index>(vlist[at(i)].size());
    insert(i);
  }
  // mark[j] == stamp: j is in the new element; wstamp[e] == stamp: w[e]
  // holds |L_e \ L_p| of this step
  std::vector<Index> mark(at(n), -1);
  std::vector<Index> wstamp(at(n), -1);
  std::vector<Index> w(at(n), 0);
  std::vector<std::pair<std::uint64_t, Index>> hashed;
  Index stamp = 0;
  while (n_left > 0) {
    while (head[at(min_deg)] < 0) {
      ++min_deg;
    }
    const Index p = head[at(min_deg)];
    remove(p);
    kind[at(p)] = Kind::element;
    n_left -= nv[at(p)];
    order.push_back(p);
    for (const Index m : members[at(p)]) {
      order.push_back(m);
    }
    members[at(p)] = {};
    ++stamp;
    // L_p = (A_p ∪ ⋃_{e ∈ E_p} L_e) \ p, the elements of E_p absorbed
    auto& lp = lelem[at(p)];
    lp.clear();
    Index lp_w = 0;
    const auto take = [&](Index j)
    {
      if (j != p && kind[at(j)] == Kind::variable && mark[at(j)] != stamp) {
        mark[at(j)] = stamp;
        lp.push_back(j);
        lp_w += nv[at(j)];
      }
    };
    for (const Index j : vlist[at(p)]) {
      take(j);
    }
    for (const Index e : elist[at(p)]) {
      if (kind[at(e)] != Kind::element) {
        continue;
      }
      for (const Index j : lelem[at(e)]) {
        take(j);
      }
      kind[at(e)] = Kind::absorbed;
      lelem[at(e)] = {};
    }
    vlist[at(p)] = {};
    elist[at(p)] = {};
    lw[at(p)] = lp_w;
    // |L_e \ L_p| for the elements next to L_p
    for (const Index i : lp) {
      remove(i);
      for (const Index e : elist[at(i)]) {
        if (kind[at(e)] != Kind::element) {
          continue;
        }
        if (wstamp[at(e)] != stamp) {
          wstamp[at(e)] = stamp;
          w[at(e)] = lw[at(e)];
        }
        w[at(e)] -= nv[at(i)];
      }
    }
    // prune the lists, add p, bound the degrees, hash for supervariables
    hashed.clear();
    for (const Index i : lp) {
      auto& ei = elist[at(i)];
      Index ext = 0;
      std::erase_if(ei,
                    [&](Index e)
                    {
                      if (kind[at(e)] != Kind::element) {
                        return true;
                      }
                      if (w[at(e)] == 0) {  // L_e ⊆ L_p: absorbed
                        kind[at(e)] = Kind::absorbed;
                        lelem[at(e)] = {};
                        return true;
                      }
                      ext += w[at(e)];
                      return false;
                    });
      ei.push_back(p);
      auto& ai = vlist[at(i)];
      Index adeg = 0;
      std::erase_if(
          ai,
          [&](Index j)
          {
            if (kind[at(j)] != Kind::variable || mark[at(j)] == stamp) {
              return true;  // gone, or reached through p
            }
            adeg += nv[at(j)];
            return false;
          });
      const Index rest = lp_w - nv[at(i)];
      deg[at(i)] =
          std::min({n_left - nv[at(i)], deg[at(i)] + rest, adeg + rest + ext});
      std::uint64_t h = 0;
      for (const Index e : ei) {
        h += static_cast<std::uint64_t>(e);
      }
      for (const Index j : ai) {
        h += static_cast<std::uint64_t>(j);
      }
      hashed.emplace_back(h, i);
    }
    // indistinguishable variables: equal hash, then equal sorted lists
    std::ranges::sort(hashed);
    for (std::size_t a = 0; a < hashed.size(); ++a) {
      const Index i = hashed[a].second;
      if (kind[at(i)] != Kind::variable) {
        continue;
      }
      for (std::size_t b = a + 1;
           b < hashed.size() && hashed[b].first == hashed[a].first;
           ++b)
      {
        const Index j = hashed[b].second;
        if (kind[at(j)] != Kind::variable
            || elist[at(i)].size() != elist[at(j)].size()
            || vlist[at(i)].size() != vlist[at(j)].size())
        {
          continue;
        }
        std::ranges::sort(elist[at(i)]);
        std::ranges::sort(elist[at(j)]);
        std::ranges::sort(vlist[at(i)]);
        std::ranges::sort(vlist[at(j)]);
        if (elist[at(i)] != elist[at(j)] || vlist[at(i)] != vlist[at(j)]) {
          continue;
        }
        // j joins i: ordered right after it
        kind[at(j)] = Kind::merged;
        nv[at(i)] += nv[at(j)];
        deg[at(i)] = std::max<Index>(deg[at(i)] - nv[at(j)], 0);
        members[at(i)].push_back(j);
        for (const Index m : members[at(j)]) {
          members[at(i)].push_back(m);
        }
        nv[at(j)] = 0;
        members[at(j)] = {};
        elist[at(j)] = {};
        vlist[at(j)] = {};
      }
    }
    std::erase_if(lp, [&](Index i) { return kind[at(i)] != Kind::variable; });
    for (const Index i : lp) {
      insert(i);
    }
  }
  for (const Index i : dense) {
    order.push_back(i);
  }
  return order;
}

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
    } else if (ordering == Ordering::btf_amd) {
      order_blocks_amd(p, col_row, block_ptr, out);
    }
    return Status::ok;
  } catch (const std::bad_alloc&) {
    return Status::out_of_memory;
  } catch (...) {
    return Status::failed;
  }
}

Status column_order_diagonal(const Pattern& p,
                             Ordering ordering,
                             ColumnOrder& out,
                             Index& index) noexcept
{
  try {
    // the diagonal is the transversal (checked for natural too: the
    // block path pivots on the diagonal blocks)
    IndexVector<Index> col_row(p.n, -1);
    for (Index j = 0; j < p.n; ++j) {
      const auto* first = p.row_idx.data() + p.col_ptr[j];
      const auto* last = p.row_idx.data() + p.col_ptr[j + 1];
      if (!std::binary_search(first, last, j)) {
        index = j;
        return Status::singular;
      }
      col_row[j] = j;
    }
    if (ordering == Ordering::natural) {
      natural_order(p.n, out);
      return Status::ok;
    }
    // Tarjan's components of the graph of A itself: a symmetric block
    // triangular form, the diagonal kept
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
    const bool row_test = prm.row_test && prm.relative;
    if (row_test) {
      // the row maxima of |C| = |R A Cs|, the scale of the row test
      w.rmax.assign(n, 0.0);
      for (Index j = 0; j < n; ++j) {
        const double cj = c != nullptr ? c[j] : 1.0;
        for (Index t = cp[j]; t < cp[j + 1]; ++t) {
          const double v =
              std::abs(values[t] * (r != nullptr ? r[ri[t]] : 1.0) * cj);
          w.rmax[ri[t]] = std::max(w.rmax[ri[t]], v);
        }
      }
    }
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
      // row test: the pivot's own row of C (row-scale invariant);
      // otherwise the column (relative) or 1 (absolute).  The roundoff
      // floor reads the same magnitude as the row test when it is on
      // (a row scaled by 1e-30 keeps its pivots), the column otherwise.
      const double col_mag = std::max({amax, umax, xmax}) + poison;
      const double mag = row_test ? w.rmax[piv_row] + poison : col_mag;
      double scale = 1.0;
      if (row_test || prm.relative) {
        scale = mag;
      }
      if (!std::isfinite(piv) || !(std::abs(piv) > prm.tol * scale)
          || !(std::abs(piv) > k_pivot_roundoff * mag))
      {
        // a pivot that passes against the column of A and its own
        // candidates (tolerance and roundoff floor) fails only by the
        // grown entries of U above it: element growth, not a small
        // pivot.  Column test only: the row test does not read U.
        const double a_mag = std::max(amax, xmax) + poison;
        const bool grown = !row_test && prm.relative && std::isfinite(piv)
            && piv != 0.0 && std::abs(piv) > prm.tol * a_mag
            && std::abs(piv) > k_pivot_roundoff * a_mag;
        Status st = Status::tiny_pivot;
        if (piv == 0.0) {
          st = Status::singular;
        } else if (grown) {
          st = Status::growth;
        }
        return fail(top, k, st);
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
