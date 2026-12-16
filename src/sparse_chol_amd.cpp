// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_chol_amd.cpp
 * @brief     Approximate minimum degree ordering of a symmetric pattern
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Written from the description of the method in
 *
 *   P. R. Amestoy, T. A. Davis and I. S. Duff, "An approximate minimum
 *   degree ordering algorithm", SIAM J. Matrix Anal. Appl. 17(4),
 *   886-905, 1996;
 *   A. George and J. W. H. Liu, "The evolution of the minimum degree
 *   ordering algorithm", SIAM Review 31(1), 1-19, 1989;
 *
 * and implemented here from scratch (no code of the AMD package, which
 * is under another licence, was read or translated).  The elimination is
 * simulated on the quotient graph: an eliminated variable p becomes an
 * element whose variable list L_p is the clique it creates, so the
 * storage never grows beyond the original graph plus one list per live
 * element.  The pieces of the paper, in the names used below:
 *
 * - variables keep two adjacency lists, E_i (adjacent elements) and A_i
 *   (adjacent variables not yet covered by an element);
 * - element absorption: the elements adjacent to p are contained in L_p
 *   and die when p is eliminated;
 * - |L_e \ L_p| for every element e adjacent to L_p in one pass over
 *   the E_i of the variables of L_p (w(e) = |L_e| − Σ nv(i));
 * - aggressive absorption: an element with w(e) = 0 lies inside L_p;
 * - approximate external degree
 *     d_i = min(n_left − nv_i, d_i(old) + |L_p \ i|,
 *               |A_i| + |L_p \ i| + Σ_{e ∈ E_i \ p} |L_e \ L_p|),
 *   all sizes weighted by the supervariable sizes nv;
 * - supervariables: variables of L_p with the same E_i and A_i
 *   (indistinguishable, found by a hash and then compared) are merged
 *   and from then on ordered together;
 * - mass elimination: a variable whose only neighbour is the element p
 *   is eliminated together with p;
 * - dense rows: a row with more than max(16, alpha·sqrt(n)) entries is
 *   left out of the graph and ordered last.
 *
 * The degree lists are the usual doubly linked buckets, so a pivot is
 * found in O(1) amortised.  Adjacency lists are std::vectors (clarity
 * over the in-place compaction of the paper; analysis time only).
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <gtlu/sparse_chol.hpp>

namespace gtlu::chol
{

namespace
{

constexpr std::size_t uz(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

enum class NodeState : std::uint8_t
{
  variable,  ///< a principal variable not eliminated yet
  element,  ///< eliminated, its element alive
  dead,  ///< an absorbed element, or a variable eliminated by mass
  merged,  ///< a non-principal variable of a supervariable
  dense,  ///< postponed, ordered last
};

/// The degree buckets: head[d] -> doubly linked list of the variables of
/// approximate degree d.
class DegreeLists
{
public:
  explicit DegreeLists(Index n)
      : m_head_(uz(n) + 1, -1)
      , m_next_(uz(n), -1)
      , m_prev_(uz(n), -1)
      , m_deg_(uz(n), 0)
  {
  }

  void insert(Index i, Index d)
  {
    d = std::clamp<Index>(d, 0, static_cast<Index>(m_head_.size()) - 1);
    m_deg_[uz(i)] = d;
    const Index h = m_head_[uz(d)];
    m_next_[uz(i)] = h;
    m_prev_[uz(i)] = -1;
    if (h >= 0) {
      m_prev_[uz(h)] = i;
    }
    m_head_[uz(d)] = i;
    m_min_ = std::min(m_min_, d);
  }

  void remove(Index i)
  {
    const Index nx = m_next_[uz(i)];
    const Index pv = m_prev_[uz(i)];
    if (nx >= 0) {
      m_prev_[uz(nx)] = pv;
    }
    if (pv >= 0) {
      m_next_[uz(pv)] = nx;
    } else {
      m_head_[uz(m_deg_[uz(i)])] = nx;
    }
    m_next_[uz(i)] = m_prev_[uz(i)] = -1;
  }

  /// A variable of the smallest degree (-1 when empty).
  [[nodiscard]] Index pop_min()
  {
    const auto top = static_cast<Index>(m_head_.size());
    while (m_min_ < top && m_head_[uz(m_min_)] < 0) {
      ++m_min_;
    }
    if (m_min_ >= top) {
      return -1;
    }
    const Index i = m_head_[uz(m_min_)];
    remove(i);
    return i;
  }

  [[nodiscard]] Index degree(Index i) const { return m_deg_[uz(i)]; }

private:
  std::vector<Index> m_head_;
  std::vector<Index> m_next_;
  std::vector<Index> m_prev_;
  std::vector<Index> m_deg_;
  Index m_min_ {0};
};

class Amd
{
public:
  Amd(const Pattern& p, double dense_alpha)
      : m_n_(p.n)
      , m_adj_(uz(p.n))
      , m_elem_(uz(p.n))
      , m_list_(uz(p.n))
      , m_state_(uz(p.n), NodeState::variable)
      , m_nv_(uz(p.n), 1)
      , m_esize_(uz(p.n), 0)
      , m_mark_(uz(p.n), 0)
      , m_w_(uz(p.n), -1)
      , m_member_next_(uz(p.n), -1)
      , m_member_last_(uz(p.n), -1)
      , m_buckets_(p.n)
  {
    // the adjacency of A + A^T without the diagonal
    for (Index j = 0; j < m_n_; ++j) {
      for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
        const Index i = p.row_idx[q];
        if (i != j) {
          m_adj_[uz(i)].push_back(j);
          m_adj_[uz(j)].push_back(i);
        }
      }
    }
    for (Index i = 0; i < m_n_; ++i) {
      auto& a = m_adj_[uz(i)];
      std::ranges::sort(a);
      const auto [first, last] = std::ranges::unique(a);
      a.erase(first, last);
      m_member_last_[uz(i)] = i;
    }
    const double threshold = dense_alpha < 0.0
        ? static_cast<double>(m_n_)
        : std::max(16.0, dense_alpha * std::sqrt(static_cast<double>(m_n_)));
    for (Index i = 0; i < m_n_; ++i) {
      if (static_cast<double>(m_adj_[uz(i)].size()) > threshold) {
        m_state_[uz(i)] = NodeState::dense;
        ++m_dense_;
      }
    }
    m_left_ = m_n_ - m_dense_;
    for (Index i = 0; i < m_n_; ++i) {
      if (m_state_[uz(i)] != NodeState::variable) {
        continue;
      }
      auto& a = m_adj_[uz(i)];
      std::erase_if(
          a, [&](Index v) { return m_state_[uz(v)] != NodeState::variable; });
      m_buckets_.insert(i, static_cast<Index>(a.size()));
    }
  }

  [[nodiscard]] std::vector<Index> run()
  {
    m_order_.reserve(uz(m_n_));
    while (m_left_ > 0) {
      const Index p = m_buckets_.pop_min();
      if (p < 0) {
        break;  // cannot happen: m_left_ counts the bucketed weight
      }
      eliminate(p);
    }
    for (Index i = 0; i < m_n_; ++i) {
      if (m_state_[uz(i)] == NodeState::dense) {
        m_order_.push_back(i);
      }
    }
    return std::move(m_order_);
  }

  [[nodiscard]] Index dense_count() const noexcept { return m_dense_; }

private:
  [[nodiscard]] bool is_var(Index v) const
  {
    return m_state_[uz(v)] == NodeState::variable;
  }

  /// p and the variables merged into it, into the order
  void emit(Index p)
  {
    for (Index v = p; v >= 0; v = m_member_next_[uz(v)]) {
      m_order_.push_back(v);
    }
  }

  void merge_into(Index i, Index j)
  {
    m_nv_[uz(i)] += m_nv_[uz(j)];
    m_nv_[uz(j)] = 0;
    m_state_[uz(j)] = NodeState::merged;
    m_member_next_[uz(m_member_last_[uz(i)])] = j;
    m_member_last_[uz(i)] = m_member_last_[uz(j)];
    std::vector<Index> {}.swap(m_adj_[uz(j)]);
    std::vector<Index> {}.swap(m_elem_[uz(j)]);
  }

  void eliminate(Index p)
  {
    ++m_tag_;
    m_mark_[uz(p)] = m_tag_;
    // L_p = (A_p ∪ ⋃_{e ∈ E_p} L_e) \ {p}; the elements of E_p die
    std::vector<Index> lp;
    for (const Index e : m_elem_[uz(p)]) {
      if (m_state_[uz(e)] != NodeState::element) {
        continue;
      }
      for (const Index v : m_list_[uz(e)]) {
        if (is_var(v) && m_mark_[uz(v)] != m_tag_) {
          m_mark_[uz(v)] = m_tag_;
          lp.push_back(v);
        }
      }
      m_state_[uz(e)] = NodeState::dead;
      std::vector<Index> {}.swap(m_list_[uz(e)]);
    }
    for (const Index v : m_adj_[uz(p)]) {
      if (is_var(v) && m_mark_[uz(v)] != m_tag_) {
        m_mark_[uz(v)] = m_tag_;
        lp.push_back(v);
      }
    }
    std::vector<Index> {}.swap(m_adj_[uz(p)]);
    std::vector<Index> {}.swap(m_elem_[uz(p)]);
    m_state_[uz(p)] = NodeState::element;
    emit(p);
    m_left_ -= m_nv_[uz(p)];

    Index lp_weight = 0;
    for (const Index i : lp) {
      lp_weight += m_nv_[uz(i)];
      m_buckets_.remove(i);
      // E_i := (E_i \ E_p) ∪ {p}: the absorbed elements are dead
      auto& ei = m_elem_[uz(i)];
      std::erase_if(
          ei, [&](Index e) { return m_state_[uz(e)] != NodeState::element; });
      ei.push_back(p);
      // A_i := A_i \ (L_p ∪ {p}): those edges are now covered by p
      std::erase_if(m_adj_[uz(i)],
                    [&](Index v)
                    { return !is_var(v) || m_mark_[uz(v)] == m_tag_; });
    }
    m_esize_[uz(p)] = lp_weight;

    // w(e) = |L_e \ L_p| for every element e met through L_p
    std::vector<Index> touched;
    for (const Index i : lp) {
      for (const Index e : m_elem_[uz(i)]) {
        if (e == p) {
          continue;
        }
        if (m_w_[uz(e)] < 0) {
          m_w_[uz(e)] = m_esize_[uz(e)];
          touched.push_back(e);
        }
        m_w_[uz(e)] -= m_nv_[uz(i)];
      }
    }
    // aggressive absorption: L_e inside L_p
    for (const Index e : touched) {
      if (m_w_[uz(e)] <= 0) {
        m_state_[uz(e)] = NodeState::dead;
        std::vector<Index> {}.swap(m_list_[uz(e)]);
      }
    }

    detect_supervariables(lp);

    // the approximate external degrees, and mass elimination
    std::vector<Index> keep;
    keep.reserve(lp.size());
    for (const Index i : lp) {
      if (!is_var(i)) {
        continue;  // merged into another variable of L_p
      }
      auto& ei = m_elem_[uz(i)];
      std::erase_if(
          ei, [&](Index e) { return m_state_[uz(e)] != NodeState::element; });
      const Index nvi = m_nv_[uz(i)];
      if (ei.size() == 1 && m_adj_[uz(i)].empty()) {
        // only p around: i is eliminated with p (mass elimination)
        m_state_[uz(i)] = NodeState::dead;
        emit(i);
        m_left_ -= nvi;
        m_esize_[uz(p)] -= nvi;
        std::vector<Index> {}.swap(ei);
        continue;
      }
      Index ext = 0;
      for (const Index e : ei) {
        if (e != p) {
          ext += m_w_[uz(e)];
        }
      }
      for (const Index v : m_adj_[uz(i)]) {
        ext += m_nv_[uz(v)];
      }
      keep.push_back(i);
      m_pending_deg_.push_back(ext);
    }
    const Index lp_rest = m_esize_[uz(p)];
    for (std::size_t t = 0; t < keep.size(); ++t) {
      const Index i = keep[t];
      const Index nvi = m_nv_[uz(i)];
      Index d = m_pending_deg_[t] + (lp_rest - nvi);
      d = std::min(d, m_buckets_.degree(i) + (lp_rest - nvi));
      d = std::min(d, m_left_ - nvi);
      m_buckets_.insert(i, std::max<Index>(d, 0));
    }
    m_pending_deg_.clear();
    for (const Index e : touched) {
      m_w_[uz(e)] = -1;
    }
    m_list_[uz(p)] = std::move(keep);
  }

  /// Merge the indistinguishable variables of L_p (same E_i, same A_i).
  void detect_supervariables(const std::vector<Index>& lp)
  {
    if (lp.size() < 2) {
      return;
    }
    std::vector<std::pair<std::uint64_t, Index>> keyed;
    keyed.reserve(lp.size());
    for (const Index i : lp) {
      auto& ei = m_elem_[uz(i)];
      std::erase_if(
          ei, [&](Index e) { return m_state_[uz(e)] != NodeState::element; });
      std::ranges::sort(ei);
      std::ranges::sort(m_adj_[uz(i)]);
      std::uint64_t h = (static_cast<std::uint64_t>(ei.size()) << 32U)
          ^ static_cast<std::uint64_t>(m_adj_[uz(i)].size());
      for (const Index e : ei) {
        h += static_cast<std::uint64_t>(e) * 0x9E3779B97F4A7C15ULL;
      }
      for (const Index v : m_adj_[uz(i)]) {
        h += static_cast<std::uint64_t>(v) * 0xC2B2AE3D27D4EB4FULL;
      }
      keyed.emplace_back(h, i);
    }
    std::ranges::sort(keyed);
    for (std::size_t a = 0; a < keyed.size();) {
      std::size_t b = a + 1;
      while (b < keyed.size() && keyed[b].first == keyed[a].first) {
        ++b;
      }
      for (std::size_t s = a; s < b; ++s) {
        const Index i = keyed[s].second;
        if (!is_var(i)) {
          continue;
        }
        for (std::size_t t = s + 1; t < b; ++t) {
          const Index j = keyed[t].second;
          if (is_var(j) && m_elem_[uz(i)] == m_elem_[uz(j)]
              && m_adj_[uz(i)] == m_adj_[uz(j)])
          {
            merge_into(i, j);
          }
        }
      }
      a = b;
    }
  }

  Index m_n_;
  std::vector<std::vector<Index>> m_adj_;  ///< A_i
  std::vector<std::vector<Index>> m_elem_;  ///< E_i
  std::vector<std::vector<Index>> m_list_;  ///< L_e
  std::vector<NodeState> m_state_;
  std::vector<Index> m_nv_;  ///< supervariable sizes
  std::vector<Index> m_esize_;  ///< |L_e|, weighted
  std::vector<Index> m_mark_;
  std::vector<Index> m_w_;  ///< |L_e \ L_p| (-1: not met)
  std::vector<Index> m_member_next_;  ///< chain of a supervariable
  std::vector<Index> m_member_last_;
  std::vector<Index> m_pending_deg_;
  std::vector<Index> m_order_;
  DegreeLists m_buckets_;
  Index m_tag_ {0};
  Index m_left_ {0};
  Index m_dense_ {0};
};

}  // namespace

std::vector<Index> amd_order(const Pattern& full,
                             double dense_alpha,
                             Index* dense)
{
  Amd amd(full, dense_alpha);
  auto order = amd.run();
  if (dense != nullptr) {
    *dense = amd.dense_count();
  }
  return order;
}

}  // namespace gtlu::chol
