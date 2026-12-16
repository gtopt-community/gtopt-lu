// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      rect_pattern.cpp
 * @brief     RectPattern: validation, transpose, builder; the colamd
 *            column order, the column elimination tree and postorder
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Everything here is written from the published descriptions (cited at
 * each function); no code of COLAMD, CSparse or SuiteSparseQR was used.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <gtlu/index_type.hpp>
#include <gtlu/index_vector.hpp>
#include <gtlu/rect_pattern.hpp>
#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

namespace
{

[[nodiscard]] Expected<> rect_invalid(std::string msg)
{
  return std::unexpected(Error {
      .status = Status::invalid,
      .col = {},
      .message = std::move(msg),
  });
}

[[nodiscard]] bool iequals_rect(std::string_view a, std::string_view b)
{
  return std::ranges::equal(a,
                            b,
                            [](char x, char y)
                            {
                              const auto lo = [](char c)
                              { return (c >= 'A' && c <= 'Z') ? c + 32 : c; };
                              return lo(x) == lo(y);
                            });
}

}  // namespace

Expected<> validate(const RectPattern& p)
{
  if (p.m < 0 || p.n < 0 || p.m == std::numeric_limits<Index>::max()
      || p.n == std::numeric_limits<Index>::max())
  {
    return rect_invalid(std::format("bad dimensions {} x {}", p.m, p.n));
  }
  if (p.col_ptr.size() != p.n + 1) {
    return rect_invalid(
        std::format("col_ptr has {} entries, expected n + 1 = {}",
                    p.col_ptr.size(),
                    p.n + 1));
  }
  if (p.col_ptr[0] != 0 || p.col_ptr[p.n] != p.nnz()) {
    return rect_invalid("col_ptr[0] != 0 or col_ptr[n] != nnz");
  }
  for (Index j = 0; j < p.n; ++j) {
    if (p.col_ptr[j + 1] < p.col_ptr[j]) {
      return rect_invalid(std::format("col_ptr decreases at column {}", j));
    }
    Index last = -1;
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index i = p.row_idx[q];
      if (i < 0 || i >= p.m || i <= last) {
        return rect_invalid(std::format(
            "column {}: row {} out of range or not strictly increasing", j, i));
      }
      last = i;
    }
  }
  return {};
}

RectPattern to_rect(const Pattern& p)
{
  return RectPattern {
      .m = p.n,
      .n = p.n,
      .col_ptr = p.col_ptr,
      .row_idx = p.row_idx,
  };
}

RectPattern transpose(const RectPattern& p, IndexVector<Index>& map)
{
  RectPattern t;
  t.m = p.n;
  t.n = p.m;
  t.col_ptr.assign(p.m + 1, 0);
  t.row_idx.assign(p.nnz(), 0);
  map.assign(p.nnz(), 0);
  for (const Index i : p.row_idx) {
    ++t.col_ptr[i + 1];
  }
  std::partial_sum(t.col_ptr.begin(), t.col_ptr.end(), t.col_ptr.begin());
  IndexVector<Index> next(p.m);
  for (Index i = 0; i < p.m; ++i) {
    next[i] = t.col_ptr[i];
  }
  // columns of A in increasing order: the rows of A^T come out sorted
  for (Index j = 0; j < p.n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index s = next[p.row_idx[q]]++;
      t.row_idx[s] = j;
      map[q] = s;
    }
  }
  return t;
}

RectPattern RectPatternBuilder::finish(IndexVector<Index>& slot) const
{
  RectPattern p;
  p.m = m_m_;
  p.n = m_n_;
  const Index ne = m_entries_.size();
  const bool in_range =
      m_m_ >= 0 && m_n_ >= 0 && m_m_ < std::numeric_limits<Index>::max()
      && m_n_ < std::numeric_limits<Index>::max()
      && std::ranges::all_of(
          m_entries_,
          [&](const detail::RawEntry& e)
          { return e.row >= 0 && e.row < m_m_ && e.col >= 0 && e.col < m_n_; });
  slot.assign(ne, -1);
  if (!in_range) {
    return p;
  }
  // stable counting sort by row, then by column: (col, row) order
  IndexVector<Index> by_row(ne);
  IndexVector<Index> idx(ne);
  {
    IndexVector<Index> start(m_m_ + 1, 0);
    for (const auto& e : m_entries_) {
      ++start[e.row + 1];
    }
    std::partial_sum(start.begin(), start.end(), start.begin());
    for (Index k = 0; k < ne; ++k) {
      by_row[start[m_entries_[k].row]++] = k;
    }
  }
  {
    IndexVector<Index> start(m_n_ + 1, 0);
    for (const auto& e : m_entries_) {
      ++start[e.col + 1];
    }
    std::partial_sum(start.begin(), start.end(), start.begin());
    for (const Index k : by_row) {
      idx[start[m_entries_[k].col]++] = k;
    }
  }
  p.col_ptr.assign(m_n_ + 1, 0);
  p.row_idx.reserve(ne);
  Index last_row = -1;
  Index last_col = -1;
  for (const Index k : idx) {
    const auto& e = m_entries_[k];
    if (e.row != last_row || e.col != last_col) {
      p.row_idx.push_back(e.row);
      ++p.col_ptr[e.col + 1];
      last_row = e.row;
      last_col = e.col;
    }
    slot[k] = p.row_idx.size() - 1;
  }
  std::partial_sum(p.col_ptr.begin(), p.col_ptr.end(), p.col_ptr.begin());
  return p;
}

std::string_view column_ordering_name(ColumnOrdering o) noexcept
{
  switch (o) {
    case ColumnOrdering::natural:
      return "natural";
    case ColumnOrdering::colamd:
      return "colamd";
  }
  return "unknown";
}

std::optional<ColumnOrdering> parse_column_ordering(
    std::string_view name) noexcept
{
  for (const auto o : {ColumnOrdering::natural, ColumnOrdering::colamd}) {
    if (iequals_rect(name, column_ordering_name(o))) {
      return o;
    }
  }
  return std::nullopt;
}

IndexVector<Index> column_etree(const RectPattern& p,
                                std::span<const Index> perm)
{
  // Liu (SIMAX 11(1), 1990), applied to A^T A through the rows of A: the
  // columns of one row form a clique of A^T A, and linking every column
  // to the previous column of each of its rows gives the same tree.
  // `ancestor` is the path-compressed virtual forest.
  const Index n = p.n;
  IndexVector<Index> parent(n, -1);
  IndexVector<Index> ancestor(n, -1);
  IndexVector<Index> prev(p.m, -1);
  for (Index k = 0; k < n; ++k) {
    const Index col = perm.empty() ? k : perm[static_cast<std::size_t>(k)];
    for (Index q = p.col_ptr[col]; q < p.col_ptr[col + 1]; ++q) {
      const Index i = p.row_idx[q];
      Index j = prev[i];
      while (j != -1 && j < k) {
        const Index up = ancestor[j];
        ancestor[j] = k;
        if (up == -1) {
          parent[j] = k;
          break;
        }
        j = up;
      }
      prev[i] = k;
    }
  }
  return parent;
}

IndexVector<Index> tree_postorder(std::span<const Index> parent)
{
  const auto n = static_cast<Index>(parent.size());
  IndexVector<Index> head(n, -1);
  IndexVector<Index> next(n, -1);
  // children lists in increasing order: push in decreasing order
  for (Index j = n - 1; j >= 0; --j) {
    const Index pj = parent[static_cast<std::size_t>(j)];
    if (pj != -1) {
      next[j] = head[pj];
      head[pj] = j;
    }
  }
  IndexVector<Index> post;
  post.reserve(n);
  IndexVector<Index> stack;
  stack.reserve(n);
  for (Index r = 0; r < n; ++r) {
    if (parent[static_cast<std::size_t>(r)] != -1) {
      continue;
    }
    stack.push_back(r);
    while (!stack.empty()) {
      const Index top = stack[stack.size() - 1];
      const Index c = head[top];
      if (c == -1) {
        stack.resize(stack.size() - 1);
        post.push_back(top);
      } else {
        head[top] = next[c];  // consume the child
        stack.push_back(c);
      }
    }
  }
  return post;
}

IndexVector<Index> colamd_order(const RectPattern& p, const ColamdOptions& o)
{
  // Column approximate minimum degree on the quotient graph of A^T A,
  // written from Davis, Gilbert, Larimore & Ng, ACM TOMS 30(3) 353-376
  // (2004) and the approximate degree of Amestoy, Davis & Duff, SIMAX
  // 17(4) 886-905 (1996).  Rows of A are the initial elements (cliques of
  // A^T A); eliminating column c merges the elements holding c into one
  // new element L_c; the score of a column is an upper bound of its
  // external degree, |L_c \ i| + sum_e |e \ L_c|, capped.  Elements found
  // inside L_c are absorbed (aggressive absorption).  Columns with the
  // same element list are indistinguishable: merged into a supercolumn
  // (weight nv = number of columns), scored once and eliminated together
  // (mass elimination); sizes and degrees count weights.
  const Index m = p.m;
  const Index n = p.n;
  IndexVector<Index> perm;
  perm.reserve(n);
  if (n == 0) {
    return perm;
  }
  // rows of A
  IndexVector<Index> row_ptr(m + 1, 0);
  for (const Index i : p.row_idx) {
    ++row_ptr[i + 1];
  }
  std::partial_sum(row_ptr.begin(), row_ptr.end(), row_ptr.begin());
  IndexVector<Index> row_col(p.nnz());
  {
    IndexVector<Index> nx(m);
    for (Index i = 0; i < m; ++i) {
      nx[i] = row_ptr[i];
    }
    for (Index j = 0; j < n; ++j) {
      for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
        row_col[nx[p.row_idx[q]]++] = j;
      }
    }
  }
  const double inf = std::numeric_limits<double>::infinity();
  const double rlim = o.dense_row < 0
      ? inf
      : std::max(16.0, o.dense_row * std::sqrt(static_cast<double>(n)));
  const double clim = o.dense_col < 0
      ? inf
      : std::max(16.0,
                 o.dense_col * std::sqrt(static_cast<double>(std::min(m, n))));
  IndexVector<char> dense_row(m, 0);
  for (Index i = 0; i < m; ++i) {
    dense_row[i] = static_cast<char>(
        static_cast<double>(row_ptr[i + 1] - row_ptr[i]) > rlim);
  }
  // column class: 0 normal, 1 dense, 2 empty
  IndexVector<char> cls(n, 0);
  Index normal = 0;
  for (Index j = 0; j < n; ++j) {
    Index cnt = 0;
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      cnt += dense_row[p.row_idx[q]] == 0 ? 1 : 0;
    }
    if (cnt == 0) {
      cls[j] = 2;
    } else if (static_cast<double>(cnt) > clim) {
      cls[j] = 1;
    } else {
      ++normal;
    }
  }
  // elements: the sparse rows restricted to the normal columns
  std::vector<std::vector<Index>> elem;
  elem.reserve(static_cast<std::size_t>(m) + static_cast<std::size_t>(n));
  std::vector<std::vector<Index>> adj(static_cast<std::size_t>(n));
  std::vector<char> alive;
  std::vector<Index> esz;  ///< weighted size of a live element
  alive.reserve(elem.capacity());
  esz.reserve(elem.capacity());
  for (Index i = 0; i < m; ++i) {
    if (dense_row[i] != 0) {
      continue;
    }
    std::vector<Index> cols;
    for (Index q = row_ptr[i]; q < row_ptr[i + 1]; ++q) {
      if (cls[row_col[q]] == 0) {
        cols.push_back(row_col[q]);
      }
    }
    if (cols.empty()) {
      continue;
    }
    const auto e = static_cast<Index>(elem.size());
    for (const Index c : cols) {
      adj[static_cast<std::size_t>(c)].push_back(e);
    }
    esz.push_back(static_cast<Index>(cols.size()));
    elem.push_back(std::move(cols));
    alive.push_back(1);
  }
  // scores and degree buckets (doubly linked)
  IndexVector<Index> deg(n, 0);
  IndexVector<Index> head(n + 1, -1);
  IndexVector<Index> nxt(n, -1);
  IndexVector<Index> prv(n, -1);
  IndexVector<char> in_bucket(n, 0);
  const auto insert = [&](Index c, Index d)
  {
    deg[c] = d;
    prv[c] = -1;
    nxt[c] = head[d];
    if (head[d] != -1) {
      prv[head[d]] = c;
    }
    head[d] = c;
    in_bucket[c] = 1;
  };
  const auto remove = [&](Index c)
  {
    if (in_bucket[c] == 0) {
      return;
    }
    in_bucket[c] = 0;
    if (prv[c] != -1) {
      nxt[prv[c]] = nxt[c];
    } else {
      head[deg[c]] = nxt[c];
    }
    if (nxt[c] != -1) {
      prv[nxt[c]] = prv[c];
    }
  };
  // supercolumns: weight, member chain (principal first), merged flag
  IndexVector<Index> nv(n, 1);
  IndexVector<Index> chain_next(n, -1);
  IndexVector<Index> chain_last(n);
  for (Index j = 0; j < n; ++j) {
    chain_last[j] = j;
  }
  IndexVector<char> done(n, 0);
  IndexVector<Index> mark(n, -1);
  std::vector<Index> estamp(elem.size(), -1);
  Index stamp = 0;
  // indistinguishable columns among `cand` (all live, not done): merge
  // them by hashing the element lists (sum of ids mod n) and comparing
  std::vector<std::pair<Index, Index>> hashed;
  const auto detect = [&](const std::vector<Index>& cand)
  {
    if (!o.supercolumns || cand.size() < 2) {
      return;
    }
    hashed.clear();
    for (const Index c : cand) {
      std::uint64_t h = 0;
      for (const Index e : adj[static_cast<std::size_t>(c)]) {
        h += static_cast<std::uint64_t>(e);
      }
      hashed.emplace_back(static_cast<Index>(h % static_cast<std::uint64_t>(n)),
                          c);
    }
    std::ranges::sort(hashed);
    for (std::size_t a = 0; a < hashed.size();) {
      std::size_t b = a + 1;
      while (b < hashed.size() && hashed[b].first == hashed[a].first) {
        ++b;
      }
      for (std::size_t x = a; x + 1 < b; ++x) {
        const Index c1 = hashed[x].second;
        if (done[c1] != 0) {
          continue;
        }
        const auto& a1 = adj[static_cast<std::size_t>(c1)];
        ++stamp;
        if (estamp.size() < elem.size()) {
          estamp.resize(elem.size(), -1);
        }
        for (const Index e : a1) {
          estamp[static_cast<std::size_t>(e)] = stamp;
        }
        for (std::size_t y = x + 1; y < b; ++y) {
          const Index c2 = hashed[y].second;
          const auto& a2 = adj[static_cast<std::size_t>(c2)];
          if (done[c2] != 0 || a2.size() != a1.size()
              || !std::ranges::all_of(
                  a2,
                  [&](Index e)
                  { return estamp[static_cast<std::size_t>(e)] == stamp; }))
          {
            continue;
          }
          // merge c2 into c1: element weights are unchanged
          nv[c1] += nv[c2];
          nv[c2] = 0;
          done[c2] = 1;
          remove(c2);
          chain_next[chain_last[c1]] = c2;
          chain_last[c1] = chain_last[c2];
          std::vector<Index>().swap(adj[static_cast<std::size_t>(c2)]);
        }
      }
      a = b;
    }
  };
  {
    std::vector<Index> all;
    for (Index j = 0; j < n; ++j) {
      if (cls[j] == 0) {
        all.push_back(j);
      }
    }
    detect(all);
  }
  for (Index j = 0; j < n; ++j) {
    if (cls[j] != 0 || done[j] != 0) {
      continue;
    }
    std::int64_t s = 0;
    for (const Index e : adj[static_cast<std::size_t>(j)]) {
      s += esz[static_cast<std::size_t>(e)] - nv[j];
    }
    insert(j, static_cast<Index>(std::min<std::int64_t>(s, normal - 1)));
  }
  std::vector<Index> wstamp;
  std::vector<Index> w;
  std::vector<Index> lp;
  Index min_deg = 0;
  Index left = normal;
  while (left > 0) {
    while (min_deg < n && head[min_deg] == -1) {
      ++min_deg;
    }
    const Index piv = head[min_deg];
    remove(piv);
    done[piv] = 1;
    for (Index c = piv; c != -1; c = chain_next[c]) {
      perm.push_back(c);  // mass elimination of the supercolumn
    }
    left -= nv[piv];
    const Index step = ++stamp;
    // L_p: the union of the elements of piv, which are absorbed
    lp.clear();
    Index lsz = 0;
    for (const Index e : adj[static_cast<std::size_t>(piv)]) {
      const auto ue = static_cast<std::size_t>(e);
      if (alive[ue] == 0) {
        continue;
      }
      for (const Index c : elem[ue]) {
        if (done[c] == 0 && mark[c] != step) {
          mark[c] = step;
          lp.push_back(c);
          lsz += nv[c];
        }
      }
      alive[ue] = 0;
      std::vector<Index>().swap(elem[ue]);
    }
    std::vector<Index>().swap(adj[static_cast<std::size_t>(piv)]);
    if (lp.empty()) {
      continue;
    }
    const auto ep = static_cast<Index>(elem.size());
    elem.push_back(lp);
    alive.push_back(1);
    esz.push_back(lsz);
    // w(e) = |e \ L_p| (weighted) for the elements adjacent to L_p
    if (wstamp.size() < elem.size()) {
      wstamp.resize(elem.size() + static_cast<std::size_t>(n), -1);
      w.resize(wstamp.size(), 0);
    }
    for (const Index c : lp) {
      remove(c);
      for (const Index e : adj[static_cast<std::size_t>(c)]) {
        const auto ue = static_cast<std::size_t>(e);
        if (alive[ue] == 0) {
          continue;
        }
        if (wstamp[ue] != step) {
          wstamp[ue] = step;
          w[ue] = esz[ue];
        }
        w[ue] -= nv[c];
      }
    }
    // prune the element lists (absorb elements inside L_p), add L_p
    std::vector<std::int64_t> ext(lp.size(), 0);
    for (std::size_t t = 0; t < lp.size(); ++t) {
      auto& a = adj[static_cast<std::size_t>(lp[t])];
      std::size_t keep = 0;
      for (const Index e : a) {
        const auto ue = static_cast<std::size_t>(e);
        if (alive[ue] == 0) {
          continue;
        }
        if (w[ue] == 0) {
          alive[ue] = 0;  // e inside L_p: absorbed
          std::vector<Index>().swap(elem[ue]);
          continue;
        }
        ext[t] += w[ue];
        a[keep++] = e;
      }
      a.resize(keep);
      a.push_back(ep);
    }
    detect(lp);
    for (std::size_t t = 0; t < lp.size(); ++t) {
      const Index c = lp[t];
      if (done[c] != 0) {
        continue;  // merged into another supercolumn
      }
      const auto d = std::min<std::int64_t>(
          {static_cast<std::int64_t>(left) - nv[c],
           static_cast<std::int64_t>(deg[c]) + lsz - nv[c],
           static_cast<std::int64_t>(lsz) - nv[c] + ext[t]});
      const auto dd = static_cast<Index>(std::max<std::int64_t>(d, 0));
      insert(c, dd);
      min_deg = std::min(min_deg, dd);
    }
  }
  for (const char want : {char {1}, char {2}}) {
    for (Index j = 0; j < n; ++j) {
      if (cls[j] == want) {
        perm.push_back(j);
      }
    }
  }
  // postorder of the column elimination tree (same fill, better
  // locality, and the GNP counts read the tree in postorder)
  const auto parent = column_etree(p, perm);
  const auto post = tree_postorder(parent);
  IndexVector<Index> out(n);
  for (Index k = 0; k < n; ++k) {
    out[k] = perm[post[k]];
  }
  return out;
}

}  // namespace gtlu
