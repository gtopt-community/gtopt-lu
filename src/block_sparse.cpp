// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      block_sparse.cpp
 * @brief     BSR input, block-size detection and quotient graphs
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

#include <gtlu/block_sparse.hpp>
#include <gtlu/sparse_lu_backend.hpp>

#include "sparse_lu_block.hpp"

namespace gtlu
{

namespace
{

[[nodiscard]] bool block_pattern_ok(const BlockPattern& bp)
{
  if (bp.nb < 0 || bp.b < 1 || bp.col_ptr.size() != bp.nb + 1
      || bp.col_ptr[0] != 0 || bp.col_ptr[bp.nb] != bp.row_idx.size())
  {
    return false;
  }
  const std::int64_t n = std::int64_t {bp.nb} * bp.b;
  const std::int64_t nnz = std::int64_t {bp.row_idx.size()} * bp.b * bp.b;
  if (n >= std::numeric_limits<Index>::max()
      || nnz > std::numeric_limits<Index>::max())
  {
    return false;
  }
  for (Index j = 0; j < bp.nb; ++j) {
    if (bp.col_ptr[j + 1] < bp.col_ptr[j]) {
      return false;
    }
    for (Index t = bp.col_ptr[j]; t < bp.col_ptr[j + 1]; ++t) {
      const Index i = bp.row_idx[t];
      if (i < 0 || i >= bp.nb || (t > bp.col_ptr[j] && i <= bp.row_idx[t - 1]))
      {
        return false;
      }
    }
  }
  return true;
}

}  // namespace

Pattern expand(const BlockPattern& bp, IndexVector<Index>& slot)
{
  slot.clear();
  Pattern p;
  if (!block_pattern_ok(bp)) {
    return p;
  }
  const Index b = bp.b;
  p.n = bp.nb * b;
  p.col_ptr.assign(p.n + 1, 0);
  p.row_idx.resize(bp.nnzb() * b * b);
  slot.assign(bp.nnzb() * b * b, -1);
  Index at = 0;
  for (Index jb = 0; jb < bp.nb; ++jb) {
    for (Index c = 0; c < b; ++c) {
      for (Index t = bp.col_ptr[jb]; t < bp.col_ptr[jb + 1]; ++t) {
        const Index ib = bp.row_idx[t];
        for (Index r = 0; r < b; ++r) {
          p.row_idx[at] = (ib * b) + r;
          slot[(t * b * b) + (r * b) + c] = at;
          ++at;
        }
      }
      p.col_ptr[(jb * b) + c + 1] = at;
    }
  }
  return p;
}

Expected<SymbolicPtr> analyze(Backend backend,
                              const BlockPattern& bp,
                              Options opts)
{
  IndexVector<Index> slot;
  auto p = expand(bp, slot);
  if (opts.block_size == 0 && opts.block_partition.empty() && bp.b > 1) {
    opts.block_size = bp.b;
  }
  return analyze(backend, std::move(p), opts);
}

Index detect_block_size(const Pattern& p,
                        std::span<const Index> candidates,
                        double min_density)
{
  static constexpr std::array<Index, 5> k_default {8, 6, 4, 3, 2};
  const std::span<const Index> cand =
      candidates.empty() ? std::span<const Index> {k_default} : candidates;
  const Index n = p.n;
  if (n <= 0 || p.col_ptr.size() != n + 1) {
    return 1;
  }
  Index best = 1;
  IndexVector<Index> count;
  IndexVector<Index> touched;
  for (const Index b : cand) {
    if (b <= best || b < 2 || n % b != 0) {
      continue;
    }
    const Index nb = n / b;
    bool ok = true;
    count.assign(nb, 0);
    for (Index jb = 0; jb < nb && ok; ++jb) {
      touched.clear();
      for (Index c = jb * b; c < (jb + 1) * b; ++c) {
        for (Index e = p.col_ptr[c]; e < p.col_ptr[c + 1]; ++e) {
          const Index ib = p.row_idx[e] / b;
          if (count[ib]++ == 0) {
            touched.push_back(ib);
          }
        }
      }
      for (const Index ib : touched) {
        if (static_cast<double>(count[ib])
            < min_density * static_cast<double>(b * b))
        {
          ok = false;
        }
        count[ib] = 0;
      }
    }
    if (ok) {
      best = b;
    }
  }
  return best;
}

Pattern quotient_pattern(const Pattern& p, std::span<const Index> partition)
{
  Pattern q;
  const Index n = p.n;
  if (partition.size() < 2 || partition.front() != 0 || partition.back() != n
      || p.col_ptr.size() != n + 1)
  {
    return q;
  }
  const auto nb = static_cast<Index>(partition.size() - 1);
  IndexVector<Index> blk_of(n, 0);
  for (Index k = 0; k < nb; ++k) {
    const auto lo = partition[static_cast<std::size_t>(k)];
    const auto hi = partition[static_cast<std::size_t>(k) + 1];
    if (hi <= lo) {
      return q;
    }
    for (Index v = lo; v < hi; ++v) {
      blk_of[v] = k;
    }
  }
  q.n = nb;
  q.col_ptr.assign(nb + 1, 0);
  IndexVector<Index> mark(nb, -1);
  IndexVector<Index> list;
  for (Index jb = 0; jb < nb; ++jb) {
    list.clear();
    const auto lo = partition[static_cast<std::size_t>(jb)];
    const auto hi = partition[static_cast<std::size_t>(jb) + 1];
    for (Index c = lo; c < hi; ++c) {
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
      q.row_idx.push_back(ib);
    }
    q.col_ptr[jb + 1] = q.row_idx.size();
  }
  return q;
}

std::vector<Index> block_fill_order(const Pattern& p,
                                    std::span<const Index> partition,
                                    Ordering ordering)
{
  std::vector<Index> perm;
  const auto q = quotient_pattern(p, partition);
  if (q.col_ptr.empty()) {
    return perm;
  }
  detail::ColumnOrder bo;
  Index bad = -1;
  if (detail::column_order_diagonal(q, ordering, bo, bad) != Status::ok) {
    return perm;
  }
  perm.reserve(static_cast<std::size_t>(p.n));
  for (Index k = 0; k < q.n; ++k) {
    const auto jb = static_cast<std::size_t>(bo.q[k]);
    for (Index v = partition[jb]; v < partition[jb + 1]; ++v) {
      perm.push_back(v);
    }
  }
  return perm;
}

std::vector<Index> uniform_partition(Index n, Index b)
{
  std::vector<Index> part;
  if (b < 1 || n < 0 || n % b != 0) {
    return part;
  }
  for (Index v = 0; v <= n; v += b) {
    part.push_back(v);
  }
  return part;
}

}  // namespace gtlu
