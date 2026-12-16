// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      band.cpp
 * @brief     Band profile, reverse Cuthill–McKee and Sloan orderings,
 *            symmetric permutation and the band / sparse router
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Orderings written from the papers (see band.hpp for the references):
 *
 * - the pseudo-peripheral node finder of George & Liu (1979): from a
 *   node r, build the rooted level structure; among the nodes of its
 *   last level take one x of least degree; when the level structure of
 *   x is deeper, r = x and repeat, else x (and r) end a pseudo-diameter;
 * - Cuthill & McKee (1969): breadth-first from that node, the unnumbered
 *   neighbours of each node in increasing degree; George (1971): the
 *   reversed sequence has the same bandwidth and an envelope never
 *   larger, usually much smaller;
 * - Sloan (1986), as restated by Kumfert & Pothen (1997): nodes are
 *   inactive, preactive (adjacent to an active / postactive one), active
 *   (in the wavefront) or postactive (numbered); the next node is the
 *   eligible one (preactive or active) of largest priority
 *   P = w_dist · dist(·, end) − w_degree · incr, and every status change
 *   updates the incr term of the neighbours by w_degree.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <queue>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtlu/band.hpp>

#include "band_detail.hpp"

namespace gtlu
{

namespace
{

using std::size_t;

[[nodiscard]] constexpr size_t bsz(Index i) noexcept
{
  return static_cast<size_t>(i);
}

/// O(n + nnz) structural check of a CSC pattern (as `analyze`).
[[nodiscard]] bool band_pattern_ok(const Pattern& p) noexcept
{
  if (p.n < 0 || p.col_ptr.size() != p.n + 1 || p.col_ptr[0] != 0
      || p.col_ptr[p.n] != p.row_idx.size())
  {
    return false;
  }
  for (Index j = 0; j < p.n; ++j) {
    if (p.col_ptr[j] > p.col_ptr[j + 1]) {
      return false;
    }
    Index prev = -1;
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index r = p.row_idx[q];
      if (r <= prev || r >= p.n) {
        return false;
      }
      prev = r;
    }
  }
  return true;
}

/// true when `perm` is a permutation of [0, n); fills `inv` (inv[old] =
/// new).
[[nodiscard]] bool band_invert(ISpan<const Index> perm,
                               Index n,
                               std::vector<Index>& inv)
{
  if (perm.size() != n) {
    return false;
  }
  inv.assign(bsz(n), -1);
  for (Index k = 0; k < n; ++k) {
    const Index old = perm[k];
    if (old < 0 || old >= n || inv[bsz(old)] >= 0) {
      return false;
    }
    inv[bsz(old)] = k;
  }
  return true;
}

/// The band of the pattern with rows / columns renamed by `inv` (empty
/// = identity).
[[nodiscard]] BandProfile band_profile_impl(const Pattern& p,
                                            const std::vector<Index>& inv)
{
  BandProfile out {.n = p.n, .nnz = p.nnz()};
  const auto map = [&inv](Index i) { return inv.empty() ? i : inv[bsz(i)]; };
  // first column of each row (j <= i) and first row of each column
  std::vector<Index> first_col(bsz(p.n));
  std::vector<Index> first_row(bsz(p.n));
  for (Index k = 0; k < p.n; ++k) {
    first_col[bsz(k)] = k;
    first_row[bsz(k)] = k;
  }
  for (Index j0 = 0; j0 < p.n; ++j0) {
    const Index j = map(j0);
    for (Index q = p.col_ptr[j0]; q < p.col_ptr[j0 + 1]; ++q) {
      const Index i = map(p.row_idx[q]);
      if (i > j) {
        out.kl = std::max(out.kl, i - j);
        first_col[bsz(i)] = std::min(first_col[bsz(i)], j);
      } else if (j > i) {
        out.ku = std::max(out.ku, j - i);
        first_row[bsz(j)] = std::min(first_row[bsz(j)], i);
      }
    }
  }
  for (Index k = 0; k < p.n; ++k) {
    out.lower_profile += k - first_col[bsz(k)];
    out.upper_profile += k - first_row[bsz(k)];
  }
  return out;
}

/// The graph of A + Aᵀ without the diagonal, as adjacency lists
/// (xadj / adj, each list sorted, no duplicates).
struct BandGraph
{
  std::vector<Index> xadj {};
  std::vector<Index> adj {};

  [[nodiscard]] Index degree(Index v) const noexcept
  {
    return xadj[bsz(v) + 1] - xadj[bsz(v)];
  }
  [[nodiscard]] std::span<const Index> neighbours(Index v) const noexcept
  {
    return std::span<const Index>(adj).subspan(bsz(xadj[bsz(v)]),
                                               bsz(degree(v)));
  }
};

[[nodiscard]] BandGraph band_graph(const Pattern& p)
{
  const auto n = bsz(p.n);
  std::vector<Index> count(n + 1, 0);
  for (Index j = 0; j < p.n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index i = p.row_idx[q];
      if (i != j) {
        ++count[bsz(i) + 1];
        ++count[bsz(j) + 1];
      }
    }
  }
  for (size_t k = 0; k < n; ++k) {
    count[k + 1] += count[k];
  }
  std::vector<Index> raw(bsz(count[n]));
  std::vector<Index> next(count.begin(), count.end() - 1);
  for (Index j = 0; j < p.n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index i = p.row_idx[q];
      if (i != j) {
        raw[bsz(next[bsz(i)]++)] = j;
        raw[bsz(next[bsz(j)]++)] = i;
      }
    }
  }
  // sort and dedupe each list (an entry and its transpose both present)
  BandGraph g;
  g.xadj.assign(n + 1, 0);
  g.adj.reserve(raw.size());
  for (size_t v = 0; v < n; ++v) {
    const auto first = raw.begin() + count[v];
    const auto last = raw.begin() + count[v + 1];
    std::sort(first, last);
    const auto end = std::unique(first, last);
    g.adj.insert(g.adj.end(), first, end);
    g.xadj[v + 1] = static_cast<Index>(g.adj.size());
  }
  return g;
}

/// Breadth-first level structure rooted at `root` inside the nodes not
/// yet `done`: the nodes in level order (`order`), `level[v]` (-1
/// unreached).  Returns the depth (number of levels).  `level` must be
/// -1 on every node it may reach; the caller resets the nodes in
/// `order` afterwards.
Index band_levels(const BandGraph& g,
                  Index root,
                  const std::vector<std::uint8_t>& done,
                  std::vector<Index>& level,
                  std::vector<Index>& order)
{
  order.clear();
  order.push_back(root);
  level[bsz(root)] = 0;
  Index depth = 1;
  for (size_t head = 0; head < order.size(); ++head) {
    const Index v = order[head];
    for (const Index w : g.neighbours(v)) {
      if (done[bsz(w)] == 0 && level[bsz(w)] < 0) {
        level[bsz(w)] = level[bsz(v)] + 1;
        depth = std::max(depth, level[bsz(w)] + 1);
        order.push_back(w);
      }
    }
  }
  return depth;
}

void band_reset_levels(std::vector<Index>& level,
                       const std::vector<Index>& order)
{
  for (const Index v : order) {
    level[bsz(v)] = -1;
  }
}

/// George–Liu pseudo-peripheral pair of the component of `seed`:
/// {start, other end}.  `level` all -1 on entry and exit.
[[nodiscard]] std::pair<Index, Index> band_pseudo_peripheral(
    const BandGraph& g,
    Index seed,
    const std::vector<std::uint8_t>& done,
    std::vector<Index>& level,
    std::vector<Index>& order)
{
  Index r = seed;
  Index depth = band_levels(g, r, done, level, order);
  for (;;) {
    // the last level, its node of least degree (ties: lowest index)
    Index x = -1;
    for (const Index v : order) {
      if (level[bsz(v)] == depth - 1
          && (x < 0 || g.degree(v) < g.degree(x)
              || (g.degree(v) == g.degree(x) && v < x)))
      {
        x = v;
      }
    }
    band_reset_levels(level, order);
    const Index dx = band_levels(g, x, done, level, order);
    if (dx > depth) {
      r = x;
      depth = dx;
      continue;
    }
    band_reset_levels(level, order);
    return {x, r};
  }
}

}  // namespace

std::int64_t BandProfile::band_cells() const noexcept
{
  if (n <= 0) {
    return 0;
  }
  const auto nn = static_cast<std::int64_t>(n);
  const auto l = static_cast<std::int64_t>(kl);
  const auto u = static_cast<std::int64_t>(ku);
  return (nn * (l + u + 1)) - ((l * (l + 1)) / 2) - ((u * (u + 1)) / 2);
}

double BandProfile::band_density() const noexcept
{
  const std::int64_t cells = band_cells();
  return cells > 0 ? static_cast<double>(nnz) / static_cast<double>(cells)
                   : 0.0;
}

BandProfile band_profile(const Pattern& p)
{
  if (!band_pattern_ok(p)) {
    return BandProfile {.n = -1};
  }
  return band_profile_impl(p, {});
}

BandProfile band_profile(const Pattern& p, ISpan<const Index> perm)
{
  std::vector<Index> inv;
  if (!band_pattern_ok(p) || !band_invert(perm, p.n, inv)) {
    return BandProfile {.n = -1};
  }
  return band_profile_impl(p, inv);
}

std::string_view band_ordering_name(BandOrdering o) noexcept
{
  switch (o) {
    case BandOrdering::natural:
      return "natural";
    case BandOrdering::rcm:
      return "rcm";
    case BandOrdering::sloan:
      return "sloan";
  }
  return "unknown";
}

namespace
{
[[nodiscard]] bool band_iequal(std::string_view a, std::string_view b) noexcept
{
  if (a.size() != b.size()) {
    return false;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    const auto lo = [](char c)
    { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c; };
    if (lo(a[i]) != lo(b[i])) {
      return false;
    }
  }
  return true;
}

template<class E, std::size_t N>
[[nodiscard]] std::optional<E> band_parse(std::string_view name,
                                          const std::array<E, N>& all,
                                          std::string_view (*to_name)(E))
{
  for (const E e : all) {
    if (band_iequal(name, to_name(e))) {
      return e;
    }
  }
  return std::nullopt;
}
}  // namespace

std::optional<BandOrdering> parse_band_ordering(std::string_view name) noexcept
{
  return band_parse(name,
                    std::array {
                        BandOrdering::natural,
                        BandOrdering::rcm,
                        BandOrdering::sloan,
                    },
                    &band_ordering_name);
}

std::string_view band_pivoting_name(BandPivoting p) noexcept
{
  switch (p) {
    case BandPivoting::partial:
      return "partial";
    case BandPivoting::none:
      return "none";
  }
  return "unknown";
}

std::optional<BandPivoting> parse_band_pivoting(std::string_view name) noexcept
{
  return band_parse(name,
                    std::array {
                        BandPivoting::partial,
                        BandPivoting::none,
                    },
                    &band_pivoting_name);
}

std::string_view band_routing_name(BandRouting r) noexcept
{
  switch (r) {
    case BandRouting::off:
      return "off";
    case BandRouting::automatic:
      return "automatic";
    case BandRouting::always:
      return "always";
  }
  return "unknown";
}

std::optional<BandRouting> parse_band_routing(std::string_view name) noexcept
{
  return band_parse(name,
                    std::array {
                        BandRouting::off,
                        BandRouting::automatic,
                        BandRouting::always,
                    },
                    &band_routing_name);
}

std::string_view band_engine_name(BandEngine e) noexcept
{
  switch (e) {
    case BandEngine::band_lu:
      return "band_lu";
    case BandEngine::band_cholesky:
      return "band_cholesky";
    case BandEngine::sparse:
      return "sparse";
    case BandEngine::sparse_ordered:
      return "sparse_ordered";
  }
  return "unknown";
}

IndexVector<Index> rcm_order(const Pattern& p)
{
  if (!band_pattern_ok(p)) {
    return {};
  }
  const BandGraph g = band_graph(p);
  const auto n = bsz(p.n);
  std::vector<std::uint8_t> done(n, 0);
  std::vector<Index> level(n, -1);
  std::vector<Index> scratch;
  std::vector<Index> order;
  order.reserve(n);
  std::vector<Index> nbrs;
  for (Index seed = 0; seed < p.n; ++seed) {
    if (done[bsz(seed)] != 0) {
      continue;
    }
    const Index start =
        band_pseudo_peripheral(g, seed, done, level, scratch).first;
    // Cuthill–McKee: breadth first, neighbours by increasing degree
    size_t head = order.size();
    order.push_back(start);
    done[bsz(start)] = 1;
    for (; head < order.size(); ++head) {
      const Index v = order[head];
      nbrs.clear();
      for (const Index w : g.neighbours(v)) {
        if (done[bsz(w)] == 0) {
          nbrs.push_back(w);
          done[bsz(w)] = 1;
        }
      }
      std::ranges::sort(nbrs,
                        [&g](Index a, Index b)
                        {
                          const Index da = g.degree(a);
                          const Index db = g.degree(b);
                          return da != db ? da < db : a < b;
                        });
      order.insert(order.end(), nbrs.begin(), nbrs.end());
    }
  }
  std::ranges::reverse(order);
  return IndexVector<Index>(std::move(order));
}

IndexVector<Index> sloan_order(const Pattern& p, double w_degree, double w_dist)
{
  if (!band_pattern_ok(p) || !(w_degree > 0.0) || !(w_dist > 0.0)
      || !std::isfinite(w_degree) || !std::isfinite(w_dist))
  {
    return {};
  }
  const BandGraph g = band_graph(p);
  const auto n = bsz(p.n);
  enum class St : std::uint8_t
  {
    inactive,
    preactive,
    active,
    postactive,
  };
  std::vector<St> status(n, St::inactive);
  std::vector<std::uint8_t> done(n, 0);  // per component: numbered comps
  std::vector<Index> level(n, -1);
  std::vector<Index> scratch;
  std::vector<double> prio(n, 0.0);
  std::vector<Index> order;
  order.reserve(n);
  struct Item
  {
    double prio;
    Index node;
    [[nodiscard]] bool operator<(const Item& o) const noexcept
    {
      // max-heap on priority; ties: the lower index first
      return prio != o.prio ? prio < o.prio : node > o.node;
    }
  };
  std::priority_queue<Item> heap;
  const auto bump = [&](Index v)
  {
    prio[bsz(v)] += w_degree;
    heap.push({.prio = prio[bsz(v)], .node = v});
  };
  const auto make_preactive = [&](Index v)
  {
    status[bsz(v)] = St::preactive;
    heap.push({.prio = prio[bsz(v)], .node = v});
  };
  for (Index seed = 0; seed < p.n; ++seed) {
    if (done[bsz(seed)] != 0) {
      continue;
    }
    const auto [start, end] =
        band_pseudo_peripheral(g, seed, done, level, scratch);
    // distances to the end node fix the global term of the priority
    band_levels(g, end, done, level, scratch);
    for (const Index v : scratch) {
      prio[bsz(v)] = (w_dist * static_cast<double>(level[bsz(v)]))
          - (w_degree * static_cast<double>(g.degree(v) + 1));
      done[bsz(v)] = 1;  // the component is handled now
    }
    band_reset_levels(level, scratch);
    heap = {};
    make_preactive(start);
    while (!heap.empty()) {
      const Item top = heap.top();
      heap.pop();
      const Index i = top.node;
      const St si = status[bsz(i)];
      if (si == St::postactive || si == St::inactive
          || top.prio != prio[bsz(i)])
      {
        continue;  // numbered, or a stale heap entry
      }
      if (si == St::preactive) {
        // i enters the wavefront: its neighbours lose one to activate
        for (const Index j : g.neighbours(i)) {
          if (status[bsz(j)] == St::postactive) {
            continue;
          }
          bump(j);
          if (status[bsz(j)] == St::inactive) {
            make_preactive(j);
          }
        }
      }
      order.push_back(i);
      status[bsz(i)] = St::postactive;
      // the preactive neighbours of i become active
      for (const Index j : g.neighbours(i)) {
        if (status[bsz(j)] != St::preactive) {
          continue;
        }
        status[bsz(j)] = St::active;
        bump(j);
        for (const Index k : g.neighbours(j)) {
          if (status[bsz(k)] == St::postactive) {
            continue;
          }
          bump(k);
          if (status[bsz(k)] == St::inactive) {
            make_preactive(k);
          }
        }
      }
    }
  }
  return IndexVector<Index>(std::move(order));
}

IndexVector<Index> band_order(const Pattern& p, BandOrdering ordering)
{
  switch (ordering) {
    case BandOrdering::rcm:
      return rcm_order(p);
    case BandOrdering::sloan:
      return sloan_order(p);
    case BandOrdering::natural:
      break;
  }
  if (!band_pattern_ok(p)) {
    return {};
  }
  IndexVector<Index> id(p.n);
  for (Index k = 0; k < p.n; ++k) {
    id[k] = k;
  }
  return id;
}

PermutedPattern permute_symmetric(const Pattern& p, ISpan<const Index> perm)
{
  std::vector<Index> inv;
  if (!band_pattern_ok(p) || !band_invert(perm, p.n, inv)) {
    return {};
  }
  PermutedPattern out;
  out.pattern.n = p.n;
  out.pattern.col_ptr.assign(p.n + 1, 0);
  out.pattern.row_idx.resize(p.nnz());
  out.slot.assign(p.nnz(), -1);
  // column j of B is column perm[j] of A with its rows renamed by inv
  std::vector<std::pair<Index, Index>> col;  // (new row, old slot)
  Index fill = 0;
  for (Index j = 0; j < p.n; ++j) {
    const Index j0 = perm[j];
    col.clear();
    for (Index q = p.col_ptr[j0]; q < p.col_ptr[j0 + 1]; ++q) {
      col.emplace_back(inv[bsz(p.row_idx[q])], q);
    }
    std::ranges::sort(col);
    for (const auto& [r, q] : col) {
      out.pattern.row_idx[fill] = r;
      out.slot[q] = fill;
      ++fill;
    }
    out.pattern.col_ptr[j + 1] = fill;
  }
  return out;
}

// --------------------------------------------------------------------
// Router
// --------------------------------------------------------------------

namespace
{
/// true when the pattern equals its transpose.
[[nodiscard]] bool band_structurally_symmetric(const Pattern& p)
{
  for (Index j = 0; j < p.n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index i = p.row_idx[q];
      const auto first = p.row_idx.begin() + p.col_ptr[i];
      const auto last = p.row_idx.begin() + p.col_ptr[i + 1];
      if (!std::binary_search(first, last, j)) {
        return false;
      }
    }
  }
  return true;
}

/// The border: up to `max_border` nodes of degree > threshold, highest
/// degree first (ties: lowest index), returned sorted by index.
[[nodiscard]] std::vector<Index> band_border(const Pattern& p,
                                             const BandOptions& opts)
{
  if (opts.max_border == 0 || p.n < 3) {
    return {};
  }
  const BandGraph g = band_graph(p);
  const Index thr = opts.border_min_degree > 0
      ? opts.border_min_degree
      : std::max<Index>(32,
                        static_cast<Index>(std::ceil(
                            4.0 * std::sqrt(static_cast<double>(p.n)))));
  std::vector<Index> cand;
  for (Index v = 0; v < p.n; ++v) {
    if (g.degree(v) > thr) {
      cand.push_back(v);
    }
  }
  std::ranges::sort(cand,
                    [&g](Index a, Index b)
                    {
                      const Index da = g.degree(a);
                      const Index db = g.degree(b);
                      return da != db ? da > db : a < b;
                    });
  // keep at least two interior unknowns
  const Index keep =
      std::min({static_cast<Index>(cand.size()), opts.max_border, p.n - 2});
  cand.resize(bsz(keep));
  std::ranges::sort(cand);
  return cand;
}

/// The pattern of A restricted to `inner` (old ids, in that order).
[[nodiscard]] Pattern band_sub_pattern(const Pattern& p,
                                       const std::vector<Index>& inner)
{
  std::vector<Index> map(bsz(p.n), -1);
  for (size_t k = 0; k < inner.size(); ++k) {
    map[bsz(inner[k])] = static_cast<Index>(k);
  }
  Pattern sub;
  sub.n = static_cast<Index>(inner.size());
  sub.col_ptr.push_back(0);
  std::vector<Index> rows;
  for (const Index j : inner) {
    rows.clear();
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index r = map[bsz(p.row_idx[q])];
      if (r >= 0) {
        rows.push_back(r);
      }
    }
    std::ranges::sort(rows);
    for (const Index r : rows) {
      sub.row_idx.push_back(r);
    }
    sub.col_ptr.push_back(sub.row_idx.size());
  }
  return sub;
}

}  // namespace

Expected<BandSymbolicPtr> analyze_band(const Pattern& pattern,
                                       const BandOptions& opts)
{
  const auto invalid = [](std::string msg)
  {
    return std::unexpected(Error {
        .status = Status::invalid,
        .message = std::move(msg),
    });
  };
  if (!band_pattern_ok(pattern)) {
    return invalid("band: malformed pattern");
  }
  if (opts.max_band < 1 || opts.min_band < 1 || opts.cholesky_min_band < 1
      || !(opts.cholesky_min_density >= 0.0)
      || !(opts.cholesky_min_density <= 1.0) || !(opts.min_density >= 0.0)
      || !(opts.min_density <= 1.0) || opts.max_border < 0
      || opts.border_min_degree < 0 || !(opts.max_envelope_ratio >= 0.0)
      || !std::isfinite(opts.max_envelope_ratio))
  {
    return invalid(
        "band: max_band, min_band or cholesky_min_band < 1, a min density not "
        "in [0, 1] or a "
        "negative "
        "border option");
  }
  if (opts.spd && !band_structurally_symmetric(pattern)) {
    return invalid("band: spd with a structurally unsymmetric pattern");
  }
  // the band options are validated by a throw-away create on n = 0
  if (opts.spd) {
    if (auto c = BandCholesky<double>::create(0, 0, opts.cholesky); !c) {
      return std::unexpected(c.error());
    }
  } else if (auto c = BandLU<double>::create(0, 0, 0, opts.lu); !c) {
    return std::unexpected(c.error());
  }

  auto sym = std::make_shared<BandSymbolic>(BandSymbolic::Key {});
  sym->m_pattern_ = pattern;
  sym->m_opts_ = opts;
  sym->m_before_ = band_profile(pattern);
  sym->m_after_ = sym->m_before_;
  sym->m_engine_ = BandEngine::sparse;
  if (opts.routing != BandRouting::off) {
    // the border out, the rest ordered: perm = [inner ordered, border]
    const std::vector<Index> border = band_border(pattern, opts);
    std::vector<Index> inner;
    inner.reserve(bsz(pattern.n));
    {
      std::vector<std::uint8_t> is_border(bsz(pattern.n), 0);
      for (const Index v : border) {
        is_border[bsz(v)] = 1;
      }
      for (Index v = 0; v < pattern.n; ++v) {
        if (is_border[bsz(v)] == 0) {
          inner.push_back(v);
        }
      }
    }
    const Pattern sub =
        border.empty() ? pattern : band_sub_pattern(pattern, inner);
    const IndexVector<Index> sub_perm = band_order(sub, opts.ordering);
    sym->m_perm_.clear();
    sym->m_perm_.reserve(pattern.n);
    for (const Index k : sub_perm) {
      sym->m_perm_.push_back(inner[bsz(k)]);
    }
    for (const Index v : border) {
      sym->m_perm_.push_back(v);
    }
    sym->m_border_ = static_cast<Index>(border.size());
    sym->m_after_ = band_profile(sub, sub_perm);
    const BandProfile& b = sym->m_after_;
    const Index width = b.kl + b.ku + 1;
    const Index min_band = opts.spd ? opts.cholesky_min_band : opts.min_band;
    const double min_density =
        opts.spd ? opts.cholesky_min_density : opts.min_density;
    const bool take = opts.routing == BandRouting::always
        || (width >= min_band && width <= opts.max_band
            && b.band_density() >= min_density);
    // the envelope of the whole P A Pᵀ (border included)
    const BandProfile full = band_profile(pattern, sym->m_perm_);
    const double envelope =
        static_cast<double>(pattern.n) + static_cast<double>(full.profile());
    if (take) {
      sym->m_engine_ =
          opts.spd ? BandEngine::band_cholesky : BandEngine::band_lu;
    } else if (envelope <= opts.max_envelope_ratio
                   * static_cast<double>(std::max<Index>(1, pattern.nnz())))
    {
      sym->m_engine_ = BandEngine::sparse_ordered;
    }
  }

  if (sym->m_engine_ == BandEngine::sparse) {
    auto sp = analyze(Backend::builtin, pattern, opts.sparse);
    if (!sp) {
      return std::unexpected(sp.error());
    }
    sym->m_sparse_ = std::move(*sp);
    return BandSymbolicPtr {std::move(sym)};
  }
  if (sym->m_engine_ == BandEngine::sparse_ordered) {
    const PermutedPattern pp = permute_symmetric(pattern, sym->m_perm_);
    Options so = opts.sparse;
    so.pivoting = Pivoting::static_order;
    so.threshold_fallback = true;
    so.pivot_perturbation = false;
    so.block_pivot_starts.clear();
    auto sp = analyze(Backend::builtin, pp.pattern, so);
    if (!sp) {
      return std::unexpected(sp.error());
    }
    sym->m_sparse_ = std::move(*sp);
    sym->m_offset_.resize(bsz(pattern.nnz()));
    for (Index q = 0; q < pattern.nnz(); ++q) {
      sym->m_offset_[bsz(q)] = bsz(pp.slot[q]);
    }
    return BandSymbolicPtr {std::move(sym)};
  }

  // where every CSC value of A goes: B's band array, C, D or E
  std::vector<Index> inv;
  if (!band_invert(sym->m_perm_, pattern.n, inv)) {
    return std::unexpected(Error {
        .status = Status::failed,
        .message = "band: the ordering is not a permutation",
    });
  }
  const BandProfile& b = sym->m_after_;
  const Index m = sym->m_border_;
  const Index nb = pattern.n - m;
  const auto lda = bsz(b.kl) + bsz(b.ku) + 1;
  const auto ldc = bsz(b.kl) + 1;
  const bool chol = sym->m_engine_ == BandEngine::band_cholesky;
  using Slot = BandSymbolic::Slot;
  sym->m_slot_.assign(bsz(pattern.nnz()), Slot::skip);
  sym->m_offset_.assign(bsz(pattern.nnz()), 0);
  for (Index j0 = 0; j0 < pattern.n; ++j0) {
    const Index j = inv[bsz(j0)];
    for (Index q = pattern.col_ptr[j0]; q < pattern.col_ptr[j0 + 1]; ++q) {
      const Index i = inv[bsz(pattern.row_idx[q])];
      Slot s = Slot::skip;
      size_t off = 0;
      if (i < nb && j < nb) {
        if (!chol) {
          s = Slot::band;
          off = bsz(b.ku + i - j) + (bsz(j) * lda);
        } else if (i >= j) {
          s = Slot::band;
          off = bsz(i - j) + (bsz(j) * ldc);
        }
      } else if (i < nb) {
        s = Slot::border_col;
        off = bsz(i) + (bsz(j - nb) * bsz(nb));
      } else if (j < nb) {
        s = Slot::border_row;
        off = (bsz(i - nb) * bsz(nb)) + bsz(j);
      } else {
        s = Slot::border_corner;
        off = (bsz(i - nb) * bsz(m)) + bsz(j - nb);
      }
      sym->m_slot_[bsz(q)] = s;
      sym->m_offset_[bsz(q)] = off;
    }
  }
  return BandSymbolicPtr {std::move(sym)};
}

BandNumeric::BandNumeric(BandSymbolicPtr symbolic)
    : m_symbolic_(std::move(symbolic))
{
  if (!m_symbolic_) {
    return;
  }
  const BandSymbolic& s = *m_symbolic_;
  const BandProfile& b = s.after();
  const Index n = s.pattern().n;
  m_m_ = s.border();
  m_nb_ = n - m_m_;
  switch (s.engine()) {
    case BandEngine::band_lu:
      if (auto lu = BandLU<double>::create(m_nb_, b.kl, b.ku, s.options().lu)) {
        m_lu_.emplace(std::move(*lu));
      }
      break;
    case BandEngine::band_cholesky:
      if (auto c =
              BandCholesky<double>::create(m_nb_, b.kl, s.options().cholesky))
      {
        m_chol_.emplace(std::move(*c));
      }
      break;
    case BandEngine::sparse:
      m_sparse_.emplace(s.sparse());
      return;
    case BandEngine::sparse_ordered:
      m_sparse_.emplace(s.sparse());
      m_pvals_.assign(bsz(s.pattern().nnz()), 0.0);
      m_work_.assign(bsz(n), 0.0);
      m_m_ = 0;
      m_nb_ = n;
      return;
  }
  const auto nb = bsz(m_nb_);
  const auto m = bsz(m_m_);
  m_c_.assign(nb * m, 0.0);
  m_d_.assign(m * nb, 0.0);
  m_s_.assign(m * m, 0.0);
  m_spiv_.assign(m, 0);
  m_t_.assign(m, 0.0);
  m_work_.assign(bsz(n), 0.0);
  m_e0_.assign(bsz(n), 0.0);
  m_e1_.assign(bsz(n), 0.0);
  m_e2_.assign(bsz(n), 0.0);
}

BandEngine BandNumeric::engine() const noexcept
{
  return m_symbolic_ ? m_symbolic_->engine() : BandEngine::sparse;
}

namespace
{
[[nodiscard]] Error band_invalid(std::string_view what)
{
  return Error {
      .status = Status::invalid,
      .message = std::format("band numeric: {}", what),
  };
}
}  // namespace

void BandNumeric::band_solve(std::span<double> v, bool transpose) noexcept
{
  // the factor succeeded and the sizes match: the calls cannot fail
  if (m_lu_) {
    [[maybe_unused]] const Expected<> r =
        transpose ? m_lu_->solve_transpose(v) : m_lu_->solve(v);
  } else if (m_chol_) {
    [[maybe_unused]] const Expected<> r =
        m_chol_->solve(v);  // symmetric: B⁻ᵀ = B⁻¹
  }
}

void BandNumeric::bordered_solve(std::span<double> w, bool transpose) noexcept
{
  const auto nb = bsz(m_nb_);
  const auto m = bsz(m_m_);
  const std::span<double> x1 = w.first(nb);
  const std::span<double> x2 = w.subspan(nb, m);
  if (m == 0) {
    band_solve(x1, transpose);
    return;
  }
  // S x = r (or Sᵀ x = r) with the LU of S (Gauss transforms in order)
  const auto dense_solve = [this, m](std::span<double> r, bool tr)
  {
    const double* lu = m_s_.data();
    if (!tr) {
      for (size_t k = 0; k < m; ++k) {
        std::swap(r[k], r[bsz(m_spiv_[k])]);
        for (size_t i = k + 1; i < m; ++i) {
          r[i] -= lu[(i * m) + k] * r[k];
        }
      }
      for (size_t k = m; k-- > 0;) {
        for (size_t j = k + 1; j < m; ++j) {
          r[k] -= lu[(k * m) + j] * r[j];
        }
        r[k] /= lu[(k * m) + k];
      }
    } else {
      for (size_t k = 0; k < m; ++k) {
        for (size_t i = 0; i < k; ++i) {
          r[k] -= lu[(i * m) + k] * r[i];
        }
        r[k] /= lu[(k * m) + k];
      }
      for (size_t k = m; k-- > 0;) {
        for (size_t i = k + 1; i < m; ++i) {
          r[k] -= lu[(i * m) + k] * r[i];
        }
        std::swap(r[k], r[bsz(m_spiv_[k])]);
      }
    }
  };
  const double* wmat = m_c_.data();  // W = B⁻¹ C, column-major
  const double* d = m_d_.data();  // D, row-major
  if (!transpose) {
    // y = B⁻¹ b1; S x2 = b2 − D y; x1 = y − W x2
    band_solve(x1, /*transpose=*/false);
    for (size_t r = 0; r < m; ++r) {
      double s = 0.0;
      for (size_t j = 0; j < nb; ++j) {
        s += d[(r * nb) + j] * x1[j];
      }
      x2[r] -= s;
    }
    dense_solve(x2, /*tr=*/false);
    for (size_t c = 0; c < m; ++c) {
      const double t = x2[c];
      for (size_t i = 0; i < nb; ++i) {
        x1[i] -= wmat[(c * nb) + i] * t;
      }
    }
  } else {
    // Sᵀ x2 = b2 − Wᵀ b1; x1 = B⁻ᵀ (b1 − Dᵀ x2)
    for (size_t c = 0; c < m; ++c) {
      double s = 0.0;
      for (size_t i = 0; i < nb; ++i) {
        s += wmat[(c * nb) + i] * x1[i];
      }
      x2[c] -= s;
    }
    dense_solve(x2, /*tr=*/true);
    for (size_t r = 0; r < m; ++r) {
      const double t = x2[r];
      for (size_t j = 0; j < nb; ++j) {
        x1[j] -= d[(r * nb) + j] * t;
      }
    }
    band_solve(x1, /*transpose=*/true);
  }
}

Expected<> BandNumeric::factor(std::span<const double> values)
{
  m_factored_ = false;
  if (!m_symbolic_ || (!m_lu_ && !m_chol_ && !m_sparse_)) {
    return std::unexpected(band_invalid("no analysis (or out of memory)"));
  }
  const BandSymbolic& s = *m_symbolic_;
  if (std::cmp_not_equal(values.size(), s.pattern().nnz())) {
    return std::unexpected(band_invalid("wrong value count"));
  }
  if (m_sparse_) {
    std::span<const double> v = values;
    if (s.engine() == BandEngine::sparse_ordered) {
      const auto& off = s.value_offsets();
      for (size_t q = 0; q < values.size(); ++q) {
        m_pvals_[off[q]] = values[q];
      }
      v = m_pvals_;
    }
    auto r = m_sparse_->factor(v);
    if (!r && r.error().col.has_value()
        && s.engine() == BandEngine::sparse_ordered)
    {
      r.error().col =
          MaybeIdx<LuColTag>::from_raw(s.perm()[r.error().col.value_of()]);
    }
    m_factored_ = r.has_value();
    return r;
  }
  using Slot = BandSymbolic::Slot;
  const auto& slot = s.value_slots();
  const auto& off = s.value_offsets();
  const std::span<double> a = m_lu_ ? m_lu_->a() : m_chol_->a();
  std::ranges::fill(a, 0.0);
  std::ranges::fill(m_c_, 0.0);
  std::ranges::fill(m_d_, 0.0);
  std::ranges::fill(m_s_, 0.0);
  for (size_t q = 0; q < values.size(); ++q) {
    switch (slot[q]) {
      case Slot::band:
        a[off[q]] += values[q];
        break;
      case Slot::border_col:
        m_c_[off[q]] += values[q];
        break;
      case Slot::border_row:
        m_d_[off[q]] += values[q];
        break;
      case Slot::border_corner:
        m_s_[off[q]] += values[q];
        break;
      case Slot::skip:
        break;
    }
  }
  const auto in_a = [&s](Index k)
  { return MaybeIdx<LuColTag>::from_raw(s.perm()[k]); };
  auto r = m_lu_ ? m_lu_->factor() : m_chol_->factor();
  if (!r) {
    if (r.error().col.has_value()) {
      r.error().col = in_a(r.error().col.value_of());
    }
    return r;
  }
  const auto nb = bsz(m_nb_);
  const auto m = bsz(m_m_);
  if (m > 0) {
    // W = B⁻¹ C, column by column; S = E − D W
    for (size_t c = 0; c < m; ++c) {
      band_solve(std::span<double>(m_c_).subspan(c * nb, nb),
                 /*transpose=*/false);
    }
    double smax = 0.0;
    for (size_t i = 0; i < m; ++i) {
      for (size_t c = 0; c < m; ++c) {
        double dw = 0.0;
        for (size_t j = 0; j < nb; ++j) {
          dw += m_d_[(i * nb) + j] * m_c_[(c * nb) + j];
        }
        m_s_[(i * m) + c] -= dw;
        smax = std::max(smax, std::abs(m_s_[(i * m) + c]));
      }
    }
    // LU of S with partial pivoting (Golub & Van Loan Alg. 3.4.1),
    // interchanges applied to the whole rows
    for (size_t k = 0; k < m; ++k) {
      size_t p = k;
      for (size_t i = k + 1; i < m; ++i) {
        if (std::abs(m_s_[(i * m) + k]) > std::abs(m_s_[(p * m) + k])) {
          p = i;
        }
      }
      m_spiv_[k] = static_cast<Index>(p);
      const double piv = m_s_[(p * m) + k];
      if (!std::isfinite(piv) || piv == 0.0
          || std::abs(piv) <= 1e3 * std::numeric_limits<double>::epsilon()
                  * smax * static_cast<double>(m))
      {
        return std::unexpected(Error {
            .status = Status::singular,
            .col = in_a(m_nb_ + static_cast<Index>(k)),
            .message = std::format(
                "band numeric: singular border Schur complement at {}", k),
        });
      }
      if (p != k) {
        for (size_t j = 0; j < m; ++j) {
          std::swap(m_s_[(k * m) + j], m_s_[(p * m) + j]);
        }
      }
      for (size_t i = k + 1; i < m; ++i) {
        const double l = m_s_[(i * m) + k] / piv;
        m_s_[(i * m) + k] = l;
        for (size_t j = k + 1; j < m; ++j) {
          m_s_[(i * m) + j] -= l * m_s_[(k * m) + j];
        }
      }
    }
  }
  m_factored_ = true;
  return {};
}

Expected<> BandNumeric::solve(std::span<double> rhs)
{
  if (!m_factored_ || !m_symbolic_
      || std::cmp_not_equal(rhs.size(), m_symbolic_->pattern().n))
  {
    return std::unexpected(band_invalid("solve before a factor / wrong size"));
  }
  if (m_sparse_ && m_pvals_.empty()) {
    return m_sparse_->solve(rhs);
  }
  // (P A Pᵀ) y = P b, x = Pᵀ y
  const auto& perm = m_symbolic_->perm();
  for (Index k = 0; k < perm.size(); ++k) {
    m_work_[bsz(k)] = rhs[bsz(perm[k])];
  }
  if (m_sparse_) {
    if (auto r = m_sparse_->solve(m_work_); !r) {
      return r;
    }
  } else {
    bordered_solve(m_work_, /*transpose=*/false);
  }
  for (Index k = 0; k < perm.size(); ++k) {
    rhs[bsz(perm[k])] = m_work_[bsz(k)];
  }
  return {};
}

Expected<> BandNumeric::solve_transpose(std::span<double> rhs)
{
  if (!m_factored_ || !m_symbolic_
      || std::cmp_not_equal(rhs.size(), m_symbolic_->pattern().n))
  {
    return std::unexpected(band_invalid("solve before a factor / wrong size"));
  }
  if (m_sparse_ && m_pvals_.empty()) {
    return m_sparse_->solve_transpose(rhs);
  }
  // (P A Pᵀ)ᵀ = P Aᵀ Pᵀ: the same permutation
  const auto& perm = m_symbolic_->perm();
  for (Index k = 0; k < perm.size(); ++k) {
    m_work_[bsz(k)] = rhs[bsz(perm[k])];
  }
  if (m_sparse_) {
    if (auto r = m_sparse_->solve_transpose(m_work_); !r) {
      return r;
    }
  } else {
    bordered_solve(m_work_, /*transpose=*/true);
  }
  for (Index k = 0; k < perm.size(); ++k) {
    rhs[bsz(perm[k])] = m_work_[bsz(k)];
  }
  return {};
}

Expected<double> BandNumeric::condest(std::span<const double> values)
{
  if (!m_factored_ || !m_symbolic_) {
    return std::unexpected(band_invalid("condest before a factor"));
  }
  if (m_sparse_) {
    if (m_pvals_.empty()) {
      return m_sparse_->condest(values);
    }
    if (std::cmp_not_equal(values.size(), m_pvals_.size())) {
      return std::unexpected(band_invalid("condest with a wrong value count"));
    }
    // κ1 of P A Pᵀ = κ1 of A; the values of the last factor
    const auto& off = m_symbolic_->value_offsets();
    for (size_t q = 0; q < values.size(); ++q) {
      m_pvals_[off[q]] = values[q];
    }
    return m_sparse_->condest(m_pvals_);
  }
  const Pattern& p = m_symbolic_->pattern();
  if (std::cmp_not_equal(values.size(), p.nnz())) {
    return std::unexpected(band_invalid("condest with a wrong value count"));
  }
  // ‖A‖1 from the CSC values; ‖A⁻¹‖1 by Hager–Higham on the bordered
  // solves of P A Pᵀ (κ1 is invariant under the permutation)
  double anorm = 0.0;
  for (Index j = 0; j < p.n; ++j) {
    double sum = 0.0;
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      sum += std::abs(values[bsz(q)]);
    }
    anorm = std::max(anorm, sum);
  }
  const auto solve_a = [this](std::span<double> v)
  { bordered_solve(v, /*transpose=*/false); };
  const auto solve_t = [this](std::span<double> v)
  { bordered_solve(v, /*transpose=*/true); };
  const double est =
      band_detail::hager_higham<double>(m_e0_, m_e1_, m_e2_, solve_a, solve_t);
  return anorm * est;
}

BandStats BandNumeric::stats() const noexcept
{
  if (m_lu_) {
    return m_lu_->stats();
  }
  if (m_chol_) {
    return m_chol_->stats();
  }
  BandStats out;
  if (m_sparse_) {
    const NumericStats& s = m_sparse_->stats();
    out.factors = s.factors + s.refactors;
    out.solves = s.solves;
    out.last_growth = s.last_growth;
    out.last_pivot_ratio = s.last_pivot_ratio;
    out.last_interchanges = s.last_off_preferred;
    out.last_condest = s.last_condest;
  }
  return out;
}

std::size_t BandNumeric::fill_nnz() const noexcept
{
  if (m_sparse_) {
    return m_sparse_->fill_nnz();
  }
  std::size_t cells = m_c_.size() + m_d_.size() + m_s_.size();
  if (m_lu_) {
    cells += bsz(m_lu_->n()) * (bsz(m_lu_->kl()) + bsz(m_lu_->ku_factor()) + 1);
  }
  if (m_chol_) {
    cells += bsz(m_chol_->n()) * (bsz(m_chol_->kd()) + 1);
  }
  return cells;
}

std::size_t BandNumeric::memory_bytes() const noexcept
{
  std::size_t bytes =
      ((m_work_.capacity() + m_pvals_.capacity() + m_c_.capacity()
        + m_d_.capacity() + m_s_.capacity() + m_t_.capacity() + m_e0_.capacity()
        + m_e1_.capacity() + m_e2_.capacity())
       * sizeof(double))
      + (m_spiv_.capacity() * sizeof(Index));
  if (m_lu_) {
    bytes += m_lu_->memory_bytes();
  }
  if (m_chol_) {
    bytes += m_chol_->memory_bytes();
  }
  if (m_sparse_) {
    bytes += m_sparse_->memory_bytes();
  }
  return bytes;
}

}  // namespace gtlu
