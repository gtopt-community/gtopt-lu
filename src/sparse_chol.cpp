// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_chol.cpp
 * @brief     Sparse symmetric factorisations L L^T and L D L^T: analysis
 *            (ordering, elimination tree, column counts, pattern of L),
 *            up-looking numeric factor, solves, refinement, condest
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Written from the textbook descriptions, no code of another library:
 *
 * - J. W. H. Liu, "The role of elimination trees in sparse
 *   factorization", SIAM J. Matrix Anal. Appl. 11(1), 134-172, 1990:
 *   the elimination tree by path compression, its postorder, and the
 *   row structure of L as the row subtrees of the tree;
 * - A. George and J. W. H. Liu, "Computer Solution of Large Sparse
 *   Positive Definite Systems", Prentice-Hall, 1981: the symbolic
 *   factor, the operation count;
 * - T. A. Davis, "Direct Methods for Sparse Linear Systems", SIAM,
 *   2006, chapter 4 (used as a description of the up-looking method);
 * - R. J. Vanderbei, "Symmetric quasidefinite matrices", SIAM J. Optim.
 *   5(1), 100-113, 1995: L D L^T of a quasi-definite matrix exists for
 *   every symmetric order;
 * - A. Altman and J. Gondzio, "Regularized symmetric indefinite systems
 *   in interior point methods for linear and quadratic optimization",
 *   Optim. Methods Softw. 11-12, 275-302, 1999: primal-dual
 *   regularisation;
 * - N. J. Higham, "FORTRAN codes for estimating the one-norm of a real
 *   or complex matrix", ACM TOMS 14(4), 381-396, 1988 (condest);
 * - M. Arioli, J. W. Demmel and I. S. Duff, "Solving sparse linear
 *   systems with sparse backward error", SIAM J. Matrix Anal. Appl.
 *   10(2), 165-190, 1989 (refinement stopping rule).
 *
 * Layout.  C = P A P^T is kept as its upper triangle by columns (column
 * k = row k of the lower triangle), each entry carrying the CSC slot of
 * A it comes from, so a factor reads the caller's values in place.  The
 * row patterns of L (strictly lower part, ascending) are stored by the
 * analysis: row k of the up-looking factor is a sparse triangular solve
 * L(0:k-1, 0:k-1) y = C(0:k-1, k) whose nonzeros are exactly that row
 * pattern, and ascending order is a topological order of it (every
 * update of y_i comes from a column j < i).  L is in CSC, the diagonal
 * first, the rows ascending; column i is filled one row at a time as
 * the rows k > i are factored (`next[i]`).
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtlu/sparse_chol.hpp>

#include "sparse_chol_internal.hpp"
#include "sparse_internal.hpp"

namespace gtlu::chol
{

namespace
{

constexpr std::size_t uz(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

[[nodiscard]] char ascii_lower(char c) noexcept
{
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

[[nodiscard]] bool iequals(std::string_view a, std::string_view b) noexcept
{
  return std::ranges::equal(
      a, b, [](char x, char y) { return ascii_lower(x) == ascii_lower(y); });
}

[[nodiscard]] Error make_error(Status s, Index col, std::string what)
{
  const auto c = MaybeIdx<LuColTag>::from_raw(col);
  return Error {
      .status = s,
      .col = c,
      .message = std::format(
          "sparse Cholesky: {}{}",
          what,
          c ? std::format(" at column {}", c.value_of()) : std::string {}),
  };
}

}  // namespace

Error make_chol_error(Status s, Index col, std::string what)
{
  return make_error(s, col, std::move(what));
}

std::string_view triangle_name(Triangle t) noexcept
{
  switch (t) {
    case Triangle::lower:
      return "lower";
    case Triangle::upper:
      return "upper";
  }
  return "?";
}

std::string_view factorization_name(Factorization f) noexcept
{
  switch (f) {
    case Factorization::llt:
      return "llt";
    case Factorization::ldlt:
      return "ldlt";
  }
  return "?";
}

std::string_view ordering_name(Ordering o) noexcept
{
  switch (o) {
    case Ordering::natural:
      return "natural";
    case Ordering::amd:
      return "amd";
    case Ordering::given:
      return "given";
  }
  return "?";
}

std::string_view regularization_name(Regularization r) noexcept
{
  switch (r) {
    case Regularization::none:
      return "none";
    case Regularization::dynamic:
      return "dynamic";
    case Regularization::static_shift:
      return "static_shift";
  }
  return "?";
}

std::string_view pivoting_name(SymmetricPivoting p) noexcept
{
  switch (p) {
    case SymmetricPivoting::automatic:
      return "automatic";
    case SymmetricPivoting::none:
      return "none";
    case SymmetricPivoting::bunch_kaufman:
      return "bunch_kaufman";
    case SymmetricPivoting::rook:
      return "rook";
  }
  return "?";
}

std::optional<SymmetricPivoting> parse_pivoting(std::string_view name) noexcept
{
  for (const auto p : {SymmetricPivoting::automatic,
                       SymmetricPivoting::none,
                       SymmetricPivoting::bunch_kaufman,
                       SymmetricPivoting::rook})
  {
    if (iequals(name, pivoting_name(p))) {
      return p;
    }
  }
  return std::nullopt;
}

std::optional<Factorization> parse_factorization(std::string_view name) noexcept
{
  for (const auto f : {Factorization::llt, Factorization::ldlt}) {
    if (iequals(name, factorization_name(f))) {
      return f;
    }
  }
  return std::nullopt;
}

std::optional<Ordering> parse_ordering(std::string_view name) noexcept
{
  for (const auto o : {Ordering::natural, Ordering::amd, Ordering::given}) {
    if (iequals(name, ordering_name(o))) {
      return o;
    }
  }
  return std::nullopt;
}

std::optional<Regularization> parse_regularization(
    std::string_view name) noexcept
{
  for (const auto r : {Regularization::none,
                       Regularization::dynamic,
                       Regularization::static_shift})
  {
    if (iequals(name, regularization_name(r))) {
      return r;
    }
  }
  return std::nullopt;
}

// ---------------------------------------------------------------------
// Symbolic
// ---------------------------------------------------------------------

Symbolic::Symbolic(std::unique_ptr<const Data> data) noexcept
    : m_data_(std::move(data))
{
}

Symbolic::~Symbolic() = default;

Index Symbolic::n() const noexcept
{
  return m_data_->n;
}
const Pattern& Symbolic::pattern() const noexcept
{
  return m_data_->pattern;
}
const Options& Symbolic::options() const noexcept
{
  return m_data_->opts;
}
std::span<const Index> Symbolic::perm() const noexcept
{
  return m_data_->perm;
}
std::span<const Index> Symbolic::etree() const noexcept
{
  return m_data_->parent;
}
std::span<const Index> Symbolic::col_counts() const noexcept
{
  return m_data_->colcount;
}
std::size_t Symbolic::nnz_l() const noexcept
{
  return m_data_->li.size();
}
double Symbolic::flops() const noexcept
{
  return m_data_->flops;
}
Index Symbolic::dense_rows() const noexcept
{
  return m_data_->dense;
}
SymmetricPivoting Symbolic::pivoting() const noexcept
{
  return m_data_->pivoting;
}
Index Symbolic::supernodes() const noexcept
{
  return m_data_->nsnodes;
}

std::size_t Symbolic::memory_bytes() const noexcept
{
  const auto& d = *m_data_;
  const std::size_t idx = d.perm.capacity() + d.pinv.capacity()
      + d.cp.capacity() + d.ci.capacity() + d.csrc.capacity()
      + d.parent.capacity() + d.colcount.capacity() + d.lp.capacity()
      + d.li.capacity() + d.rp.capacity() + d.rj.capacity() + d.snode.capacity()
      + d.snode_first.capacity() + d.snode_parent.capacity() + d.fcp.capacity()
      + d.fci.capacity() + d.fsrc.capacity();
  return sizeof(Data) + (idx * sizeof(Index));
}

namespace
{

/// Why `opts` is unusable for an n x n pattern, or "".
std::string options_defect(const Options& o, Index n)
{
  if (o.factorization != Factorization::llt
      && o.factorization != Factorization::ldlt)
  {
    return "unknown factorization";
  }
  if (o.triangle != Triangle::lower && o.triangle != Triangle::upper) {
    return "unknown triangle";
  }
  if (o.ordering == Ordering::given) {
    if (std::cmp_not_equal(o.permutation.size(), n)) {
      return std::format("permutation has {} entries, expected n = {}",
                         o.permutation.size(),
                         n);
    }
    std::vector<char> seen(uz(n), 0);
    for (const Index v : o.permutation) {
      if (v < 0 || v >= n || seen[uz(v)] != 0) {
        return std::format("permutation is not a permutation of [0, {})", n);
      }
      seen[uz(v)] = 1;
    }
  } else if (o.ordering == Ordering::natural || o.ordering == Ordering::amd) {
    if (!o.permutation.empty()) {
      return "permutation given without ordering = given";
    }
  } else {
    return "unknown ordering";
  }
  if (!std::isfinite(o.dense_alpha)) {
    return "dense_alpha must be finite";
  }
  if (!std::isfinite(o.pivot_tolerance) || o.pivot_tolerance < 0.0
      || o.pivot_tolerance >= 1.0)
  {
    return std::format("pivot_tolerance must be in [0, 1) (got {})",
                       o.pivot_tolerance);
  }
  if (o.regularization != Regularization::none
      && o.regularization != Regularization::dynamic
      && o.regularization != Regularization::static_shift)
  {
    return "unknown regularization";
  }
  switch (o.pivoting) {
    case SymmetricPivoting::automatic:
    case SymmetricPivoting::none:
      break;
    case SymmetricPivoting::bunch_kaufman:
    case SymmetricPivoting::rook:
      if (o.factorization != Factorization::ldlt) {
        return "symmetric pivoting needs factorization = ldlt";
      }
      break;
    default:
      return "unknown pivoting";
  }
  if (!std::isfinite(o.pivot_threshold) || o.pivot_threshold <= 0.0
      || o.pivot_threshold >= 1.0)
  {
    return std::format("pivot_threshold must be in (0, 1) (got {})",
                       o.pivot_threshold);
  }
  if (o.allow_zero_pivots && o.factorization != Factorization::ldlt) {
    return "allow_zero_pivots needs factorization = ldlt";
  }
  if (o.regularization != Regularization::none) {
    if (o.factorization != Factorization::ldlt) {
      return "regularization needs factorization = ldlt";
    }
    if (!std::isfinite(o.delta) || o.delta <= 0.0) {
      return std::format("delta must be finite and > 0 (got {})", o.delta);
    }
    if (o.refine_max_iter < 1 && !o.caller_refines) {
      return "regularization perturbs A: needs refine_max_iter >= 1 or "
             "caller_refines";
    }
  }
  if (!o.pivot_signs.empty()) {
    if (o.factorization != Factorization::ldlt) {
      return "pivot_signs need factorization = ldlt";
    }
    if (std::cmp_not_equal(o.pivot_signs.size(), n)) {
      return std::format("pivot_signs has {} entries, expected n = {}",
                         o.pivot_signs.size(),
                         n);
    }
    if (std::ranges::any_of(o.pivot_signs,
                            [](std::int8_t s) { return s < -1 || s > 1; }))
    {
      return "pivot_signs must be -1, 0 or +1";
    }
  }
  if (o.refine_max_iter < 0) {
    return "refine_max_iter must be >= 0";
  }
  if (!std::isfinite(o.refine_tol) || o.refine_tol < 0.0) {
    return "refine_tol must be finite and >= 0";
  }
  return {};
}

/// The first entry outside `t`, as "column j: row i", or "".
std::string triangle_defect(const Pattern& p, Triangle t)
{
  for (Index j = 0; j < p.n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index i = p.row_idx[q];
      if ((t == Triangle::lower && i < j) || (t == Triangle::upper && i > j)) {
        return std::format("column {}: row {} is outside the {} triangle",
                           j,
                           i,
                           triangle_name(t));
      }
    }
  }
  return {};
}

/// C = P A P^T upper by columns, rows ascending, with the source slots.
void build_c(const Pattern& p, Symbolic::Data& d)
{
  const Index n = p.n;
  d.cp.assign(uz(n) + 1, 0);
  for (Index j = 0; j < n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index a = d.pinv[uz(p.row_idx[q])];
      const Index b = d.pinv[uz(j)];
      ++d.cp[uz(std::max(a, b)) + 1];
    }
  }
  std::partial_sum(d.cp.begin(), d.cp.end(), d.cp.begin());
  const auto nnz = uz(p.nnz());
  d.ci.assign(nnz, 0);
  d.csrc.assign(nnz, 0);
  std::vector<Index> next(d.cp.begin(), d.cp.end() - 1);
  for (Index j = 0; j < n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index a = d.pinv[uz(p.row_idx[q])];
      const Index b = d.pinv[uz(j)];
      const Index col = std::max(a, b);
      const Index t = next[uz(col)]++;
      d.ci[uz(t)] = std::min(a, b);
      d.csrc[uz(t)] = q;
    }
  }
  // sort every column by row, carrying the source slot
  std::vector<std::pair<Index, Index>> tmp;
  for (Index k = 0; k < n; ++k) {
    const auto lo = uz(d.cp[uz(k)]);
    const auto hi = uz(d.cp[uz(k) + 1]);
    tmp.clear();
    for (auto t = lo; t < hi; ++t) {
      tmp.emplace_back(d.ci[t], d.csrc[t]);
    }
    std::ranges::sort(tmp);
    for (auto t = lo; t < hi; ++t) {
      d.ci[t] = tmp[t - lo].first;
      d.csrc[t] = tmp[t - lo].second;
    }
  }
}

/// Liu's elimination tree of C (upper by columns), path compression.
void build_etree(Symbolic::Data& d)
{
  const Index n = d.n;
  d.parent.assign(uz(n), -1);
  std::vector<Index> ancestor(uz(n), -1);
  for (Index k = 0; k < n; ++k) {
    for (Index t = d.cp[uz(k)]; t < d.cp[uz(k) + 1]; ++t) {
      Index i = d.ci[uz(t)];
      while (i >= 0 && i < k) {
        const Index up = ancestor[uz(i)];
        ancestor[uz(i)] = k;
        if (up < 0) {
          d.parent[uz(i)] = k;
        }
        i = up;
      }
    }
  }
}

/// A postorder of the forest `parent` (children in ascending order),
/// iterative: post[t] = the t-th node.
std::vector<Index> postorder(const std::vector<Index>& parent)
{
  const auto n = static_cast<Index>(parent.size());
  std::vector<Index> head(uz(n), -1);
  std::vector<Index> next(uz(n), -1);
  for (Index j = n - 1; j >= 0; --j) {  // children lists, ascending
    const Index pj = parent[uz(j)];
    if (pj >= 0) {
      next[uz(j)] = head[uz(pj)];
      head[uz(pj)] = j;
    }
  }
  std::vector<Index> post;
  post.reserve(uz(n));
  std::vector<Index> stack;
  for (Index r = 0; r < n; ++r) {
    if (parent[uz(r)] >= 0) {
      continue;
    }
    stack.push_back(r);
    while (!stack.empty()) {
      const Index v = stack.back();
      const Index c = head[uz(v)];
      if (c < 0) {
        stack.pop_back();
        post.push_back(v);
      } else {
        head[uz(v)] = next[uz(c)];  // consume the child
        stack.push_back(c);
      }
    }
  }
  return post;
}

/// Row patterns of L by the row subtrees of the etree, then the column
/// counts, the pattern of L and the operation count.
void build_factor_pattern(Symbolic::Data& d)
{
  const Index n = d.n;
  std::vector<Index> mark(uz(n), -1);
  d.rp.assign(uz(n) + 1, 0);
  d.rj.clear();
  d.colcount.assign(uz(n), 1);
  std::vector<Index> row;
  for (Index k = 0; k < n; ++k) {
    row.clear();
    mark[uz(k)] = k;
    for (Index t = d.cp[uz(k)]; t < d.cp[uz(k) + 1]; ++t) {
      // walk up from i to the marked part of the row subtree of k
      for (Index i = d.ci[uz(t)]; i >= 0 && mark[uz(i)] != k;
           i = d.parent[uz(i)])
      {
        mark[uz(i)] = k;
        row.push_back(i);
      }
    }
    std::ranges::sort(row);
    for (const Index i : row) {
      ++d.colcount[uz(i)];
      d.rj.push_back(i);
    }
    d.rp[uz(k) + 1] = static_cast<Index>(d.rj.size());
  }
  d.lp.assign(uz(n) + 1, 0);
  for (Index k = 0; k < n; ++k) {
    d.lp[uz(k) + 1] = d.lp[uz(k)] + d.colcount[uz(k)];
  }
  d.li.assign(uz(d.lp[uz(n)]), 0);
  std::vector<Index> next(uz(n), 0);
  for (Index k = 0; k < n; ++k) {
    d.li[uz(d.lp[uz(k)])] = k;  // the diagonal first
    next[uz(k)] = d.lp[uz(k)] + 1;
  }
  for (Index k = 0; k < n; ++k) {
    for (Index t = d.rp[uz(k)]; t < d.rp[uz(k) + 1]; ++t) {
      const Index i = d.rj[uz(t)];
      d.li[uz(next[uz(i)]++)] = k;
    }
  }
  double flops = 0.0;
  for (const Index c : d.colcount) {
    const auto cd = static_cast<double>(c);
    flops += (cd - 1.0) * (cd + 2.0) / 2.0;
  }
  d.flops = flops;
}

/// Fundamental supernodes of the postordered etree: k + 1 joins the
/// supernode of k when it is k's parent, k is its only child and
/// colcount[k] = colcount[k + 1] + 1 (Liu, Ng and Peyton, SIAM J.
/// Matrix Anal. Appl. 14(1), 1993).
void build_supernodes(Symbolic::Data& d)
{
  const Index n = d.n;
  std::vector<Index> nchild(uz(n), 0);
  for (Index k = 0; k < n; ++k) {
    if (d.parent[uz(k)] >= 0) {
      ++nchild[uz(d.parent[uz(k)])];
    }
  }
  d.snode.assign(uz(n), 0);
  d.snode_first.clear();
  Index s = -1;
  for (Index k = 0; k < n; ++k) {
    const bool chain = k > 0 && d.parent[uz(k) - 1] == k && nchild[uz(k)] == 1
        && d.colcount[uz(k) - 1] == d.colcount[uz(k)] + 1;
    if (!chain) {
      ++s;
      d.snode_first.push_back(k);
    }
    d.snode[uz(k)] = s;
  }
  d.nsnodes = s + 1;
  d.snode_parent.assign(uz(d.nsnodes), -1);
  for (Index t = 0; t < d.nsnodes; ++t) {
    const Index last = (t + 1 < d.nsnodes ? d.snode_first[uz(t) + 1] : n) - 1;
    const Index up = d.parent[uz(last)];
    d.snode_parent[uz(t)] = up >= 0 ? d.snode[uz(up)] : -1;
  }
}

/// Both triangles of C = P A P^T by columns, rows ascending (for the
/// Schur-complement columns of the symmetric pivoting).
void build_full_c(const Pattern& p, Symbolic::Data& d)
{
  const Index n = p.n;
  d.fcp.assign(uz(n) + 1, 0);
  for (Index j = 0; j < n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index i = p.row_idx[q];
      ++d.fcp[uz(d.pinv[uz(j)]) + 1];
      if (i != j) {
        ++d.fcp[uz(d.pinv[uz(i)]) + 1];
      }
    }
  }
  std::partial_sum(d.fcp.begin(), d.fcp.end(), d.fcp.begin());
  d.fci.assign(uz(d.fcp[uz(n)]), 0);
  d.fsrc.assign(uz(d.fcp[uz(n)]), 0);
  std::vector<Index> next(d.fcp.begin(), d.fcp.end() - 1);
  const auto put = [&](Index col, Index row, Index q)
  {
    const Index t = next[uz(col)]++;
    d.fci[uz(t)] = row;
    d.fsrc[uz(t)] = q;
  };
  for (Index j = 0; j < n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index i = p.row_idx[q];
      put(d.pinv[uz(j)], d.pinv[uz(i)], q);
      if (i != j) {
        put(d.pinv[uz(i)], d.pinv[uz(j)], q);
      }
    }
  }
}

void set_perm(Symbolic::Data& d, std::vector<Index> perm)
{
  d.perm = std::move(perm);
  d.pinv.assign(uz(d.n), 0);
  for (Index k = 0; k < d.n; ++k) {
    d.pinv[uz(d.perm[uz(k)])] = k;
  }
}

}  // namespace

Expected<SymbolicPtr> analyze(Pattern pattern, const Options& opts)
{
  if (const auto why = detail::csc_pattern_defect(pattern); !why.empty()) {
    return std::unexpected(
        make_error(Status::invalid, -1, "malformed CSC pattern: " + why));
  }
  if (const auto why = options_defect(opts, pattern.n); !why.empty()) {
    return std::unexpected(make_error(Status::invalid, -1, why));
  }
  if (const auto why = triangle_defect(pattern, opts.triangle); !why.empty()) {
    return std::unexpected(make_error(Status::invalid, -1, why));
  }
  try {
    auto d = std::make_unique<Symbolic::Data>();
    d->n = pattern.n;
    d->opts = opts;
    std::vector<Index> perm(uz(pattern.n));
    switch (opts.ordering) {
      case Ordering::natural:
        std::ranges::iota(perm, 0);
        break;
      case Ordering::given:
        perm = opts.permutation;
        break;
      case Ordering::amd:
        perm = amd_order(pattern, opts.dense_alpha, &d->dense);
        break;
    }
    set_perm(*d, std::move(perm));
    build_c(pattern, *d);
    build_etree(*d);
    if (opts.ordering == Ordering::amd) {
      // a postorder of the etree: the same fill, contiguous subtrees
      const auto post = postorder(d->parent);
      std::vector<Index> composed(uz(d->n));
      for (Index k = 0; k < d->n; ++k) {
        composed[uz(k)] = d->perm[uz(post[uz(k)])];
      }
      set_perm(*d, std::move(composed));
      build_c(pattern, *d);
      build_etree(*d);
    }
    build_factor_pattern(*d);
    build_supernodes(*d);
    d->pivoting = SymmetricPivoting::none;
    if (opts.factorization == Factorization::ldlt) {
      if (opts.pivoting == SymmetricPivoting::automatic) {
        d->pivoting = opts.regularization != Regularization::none
                || !opts.pivot_signs.empty()
            ? SymmetricPivoting::none
            : SymmetricPivoting::rook;
      } else {
        d->pivoting = opts.pivoting;
      }
    }
    if (d->pivoting != SymmetricPivoting::none) {
      build_full_c(pattern, *d);
    }
    d->pattern = std::move(pattern);
    return std::make_shared<const Symbolic>(std::move(d));
  } catch (const std::bad_alloc&) {
    return std::unexpected(make_error(Status::out_of_memory, -1, "analyze"));
  }
}

// ---------------------------------------------------------------------
// Numeric
// ---------------------------------------------------------------------

namespace
{

using Clock = std::chrono::steady_clock;

double since(Clock::time_point t0)
{
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

Error no_symbolic()
{
  return make_error(Status::invalid, -1, "no symbolic analysis");
}

/// r = b − A x, den = |A||x| + |b| for the symmetric A of one triangle;
/// returns berr (as `gtlu::backward_error`).  No allocation.
double sym_residual_berr(const Pattern& p,
                         const double* v,
                         const double* x,
                         const double* b,
                         double* r,
                         double* den) noexcept
{
  const Index n = p.n;
  for (Index i = 0; i < n; ++i) {
    r[i] = b[i];
    den[i] = std::abs(b[i]);
  }
  for (Index j = 0; j < n; ++j) {
    const double xj = x[j];
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index i = p.row_idx[q];
      const double a = v[q];
      r[i] -= a * xj;
      den[i] += std::abs(a) * std::abs(xj);
      if (i != j) {
        r[j] -= a * x[i];
        den[j] += std::abs(a) * std::abs(x[i]);
      }
    }
  }
  constexpr double inf = std::numeric_limits<double>::infinity();
  double berr = 0.0;
  for (Index i = 0; i < n; ++i) {
    const double ri = std::abs(r[i]);
    if (ri == 0.0 && den[i] == 0.0) {
      continue;
    }
    const double q = ri / den[i];
    if (!std::isfinite(q)) {
      return inf;
    }
    berr = std::max(berr, q);
  }
  return berr;
}

}  // namespace

Numeric::Numeric(SymbolicPtr symbolic)
    : m_symbolic_(std::move(symbolic))
{
  if (!m_symbolic_) {
    return;
  }
  const auto& d = m_symbolic_->data();
  m_lx_.assign(d.li.size(), 0.0);
  if (d.opts.factorization == Factorization::ldlt) {
    m_d_.assign(uz(d.n), 0.0);
  }
  if (d.pivoting != SymmetricPivoting::none) {
    m_lx_.clear();
    m_piv_ = std::make_unique<Pivoted>();
    return;
  }
  m_x_.assign(uz(d.n), 0.0);
  m_next_.assign(uz(d.n), 0);
}

Numeric::~Numeric() = default;
Numeric::Numeric(Numeric&&) noexcept = default;
Numeric& Numeric::operator=(Numeric&&) noexcept = default;

Expected<> Numeric::factor(std::span<const double> values)
{
  auto r = run_factor(values);
  ++m_stats_.factors;
  return r;
}

Expected<> Numeric::refactor(std::span<const double> values)
{
  auto r = run_factor(values);
  ++m_stats_.refactors;
  return r;
}

Expected<> Numeric::run_factor(std::span<const double> values)
{
  m_factored_ = false;
  if (!m_symbolic_) {
    return std::unexpected(no_symbolic());
  }
  const auto& s = m_symbolic_->data();
  const auto& o = s.opts;
  if (std::cmp_not_equal(values.size(), s.pattern.nnz())) {
    return std::unexpected(
        make_error(Status::invalid,
                   -1,
                   std::format("{} values for a pattern of {} entries",
                               values.size(),
                               s.pattern.nnz())));
  }
  if (m_piv_) {
    return run_pivoted(values);
  }
  const auto t0 = Clock::now();
  const Index n = s.n;
  // max|A| and the finiteness of every value
  double amax = 0.0;
  for (Index j = 0; j < n; ++j) {
    for (Index q = s.pattern.col_ptr[j]; q < s.pattern.col_ptr[j + 1]; ++q) {
      const double a = values[uz(q)];
      if (!std::isfinite(a)) {
        return std::unexpected(
            make_error(Status::invalid_value, j, "NaN or Inf value"));
      }
      amax = std::max(amax, std::abs(a));
    }
  }
  const bool ldlt = o.factorization == Factorization::ldlt;
  const double delta = o.delta * amax;
  const double tiny = o.pivot_tolerance * amax;
  const bool shift = o.regularization == Regularization::static_shift;
  const bool regularize = o.regularization != Regularization::none;
  const auto sign_of = [&](Index k) -> double
  {
    return o.pivot_signs.empty()
        ? 0.0
        : static_cast<double>(o.pivot_signs[uz(s.perm[uz(k)])]);
  };

  const double* v = values.data();
  const Index* cp = s.cp.data();
  const Index* ci = s.ci.data();
  const Index* csrc = s.csrc.data();
  const Index* lp = s.lp.data();
  const Index* li = s.li.data();
  const Index* rp = s.rp.data();
  const Index* rj = s.rj.data();
  double* lx = m_lx_.data();
  double* dd = m_d_.data();
  double* x = m_x_.data();
  Index* next = m_next_.data();

  std::int32_t regularized = 0;
  double max_pert = 0.0;
  Index pos = 0;
  Index neg = 0;
  double pmin = std::numeric_limits<double>::infinity();
  double pmax = 0.0;

  const auto fail = [&](Status st, Index k, std::string what) -> Expected<>
  {
    std::fill_n(x, n, 0.0);
    return std::unexpected(make_error(st, s.perm[uz(k)], std::move(what)));
  };

  for (Index k = 0; k < n; ++k) {
    // scatter column k of C: rows < k into x, the diagonal into d
    double d = 0.0;
    for (Index t = cp[k]; t < cp[k + 1]; ++t) {
      const Index i = ci[t];
      if (i == k) {
        d = v[csrc[t]];
      } else {
        x[i] = v[csrc[t]];
      }
    }
    const double akk = d;
    if (ldlt) {
      // the largest partial sum of d (its roundoff magnitude)
      double dmag = std::abs(d);
      for (Index t = rp[k]; t < rp[k + 1]; ++t) {
        const Index i = rj[t];
        const double yi = x[i];
        x[i] = 0.0;
        const Index end = next[i];
        for (Index q = lp[i] + 1; q < end; ++q) {
          x[li[q]] -= lx[q] * yi;
        }
        const double lki = yi / dd[i];
        d -= lki * yi;
        dmag = std::max(dmag, std::abs(d));
        lx[end] = lki;
        next[i] = end + 1;
      }
      const double sk = sign_of(k);
      if (shift) {
        d += sk * delta;
      }
      if (!std::isfinite(d)) {
        return fail(Status::tiny_pivot, k, "non-finite pivot");
      }
      const bool noise = std::abs(d) <= k_roundoff * dmag;
      if (regularize) {
        const bool bad =
            noise || (sk != 0.0 ? sk * d <= delta : std::abs(d) <= delta);
        if (bad) {
          double sgn = sk;
          if (sgn == 0.0) {
            sgn = std::signbit(d) ? -1.0 : 1.0;
          }
          const double nd = sgn * delta;
          max_pert = std::max(max_pert, std::abs(nd - d));
          d = nd;
          ++regularized;
        }
        if (shift) {
          max_pert = std::max(max_pert, std::abs(sk) * delta);
        }
      } else if (d == 0.0) {
        return fail(Status::singular, k, "zero pivot");
      } else if (std::abs(d) <= tiny || noise) {
        return fail(Status::tiny_pivot,
                    k,
                    noise ? "pivot at the roundoff floor (cancellation)"
                          : "pivot below the tolerance");
      }
      dd[k] = d;
      lx[lp[k]] = 1.0;
      (d > 0.0 ? pos : neg) += 1;
      pmin = std::min(pmin, std::abs(d));
      pmax = std::max(pmax, std::abs(d));
    } else {
      for (Index t = rp[k]; t < rp[k + 1]; ++t) {
        const Index i = rj[t];
        const double lki = x[i] / lx[lp[i]];
        x[i] = 0.0;
        const Index end = next[i];
        for (Index q = lp[i] + 1; q < end; ++q) {
          x[li[q]] -= lx[q] * lki;
        }
        d -= lki * lki;
        lx[end] = lki;
        next[i] = end + 1;
      }
      // d <= tol·a_kk, and the roundoff floor: d = a_kk − Σ l², every
      // partial sum at most a_kk, so d <= k_roundoff·a_kk is noise (at
      // tol 0 it used to pass any d > 0); NaN included
      if (!(d > std::max(o.pivot_tolerance, k_roundoff) * akk)
          || !std::isfinite(d))
      {
        return fail(Status::not_positive_definite,
                    k,
                    std::format("matrix not positive definite (pivot {:.3e}, "
                                "a_kk {:.3e})",
                                d,
                                akk));
      }
      lx[lp[k]] = std::sqrt(d);
      ++pos;
      pmin = std::min(pmin, d);
      pmax = std::max(pmax, d);
    }
    next[k] = lp[k] + 1;
  }
  m_factored_ = true;
  m_stats_.last_regularized = regularized;
  m_stats_.regularized += regularized;
  m_stats_.last_max_perturbation = max_pert;
  m_stats_.last_delta = regularize ? delta : 0.0;
  m_stats_.last_positive = pos;
  m_stats_.last_negative = neg;
  m_stats_.last_zero = 0;
  m_stats_.last_nnz_l = m_lx_.size();
  m_stats_.last_pivot_ratio = n > 0 && pmax > 0.0 ? pmin / pmax : -1.0;
  if (o.profile) {
    m_stats_.factor_seconds += since(t0);
  }
  return {};
}

void Numeric::raw_solve(std::span<double> rhs) noexcept
{
  if (m_piv_) {
    pivoted_solve(rhs);
    ++m_stats_.solves;
    return;
  }
  const auto& s = m_symbolic_->data();
  const Index n = s.n;
  const Index* lp = s.lp.data();
  const Index* li = s.li.data();
  const double* lx = m_lx_.data();
  double* w = m_x_.data();
  const bool ldlt = s.opts.factorization == Factorization::ldlt;
  for (Index k = 0; k < n; ++k) {
    w[k] = rhs[uz(s.perm[uz(k)])];
  }
  // L y = P b
  for (Index j = 0; j < n; ++j) {
    double wj = w[j];
    if (!ldlt) {
      wj /= lx[lp[j]];
      w[j] = wj;
    }
    for (Index q = lp[j] + 1; q < lp[j + 1]; ++q) {
      w[li[q]] -= lx[q] * wj;
    }
  }
  if (ldlt) {
    for (Index j = 0; j < n; ++j) {
      w[j] /= m_d_[uz(j)];
    }
  }
  // L^T z = y
  for (Index j = n - 1; j >= 0; --j) {
    double wj = w[j];
    for (Index q = lp[j] + 1; q < lp[j + 1]; ++q) {
      wj -= lx[q] * w[li[q]];
    }
    w[j] = ldlt ? wj : wj / lx[lp[j]];
  }
  for (Index k = 0; k < n; ++k) {
    rhs[uz(s.perm[uz(k)])] = w[k];
    w[k] = 0.0;  // the factor's workspace stays all zero
  }
  ++m_stats_.solves;
}

Expected<> Numeric::solve(std::span<double> rhs)
{
  if (!m_symbolic_) {
    return std::unexpected(no_symbolic());
  }
  if (!m_factored_) {
    return std::unexpected(make_error(Status::invalid,
                                      -1,
                                      "solve before a "
                                      "successful factor"));
  }
  if (std::cmp_not_equal(rhs.size(), m_symbolic_->n())) {
    return std::unexpected(make_error(
        Status::invalid,
        -1,
        std::format(
            "rhs of size {}, expected {}", rhs.size(), m_symbolic_->n())));
  }
  const auto t0 = Clock::now();
  raw_solve(rhs);
  if (m_symbolic_->options().profile) {
    m_stats_.solve_seconds += since(t0);
  }
  return {};
}

Expected<> Numeric::solve(std::span<const double> values, std::span<double> rhs)
{
  if (!m_symbolic_
      || std::cmp_not_equal(values.size(), m_symbolic_->pattern().nnz()))
  {
    return std::unexpected(make_error(
        Status::invalid, -1, "refined solve with a wrong value count"));
  }
  const auto& sym = *m_symbolic_;
  const auto max_iter = sym.options().refine_max_iter;
  if (max_iter <= 0 || !m_factored_ || std::cmp_not_equal(rhs.size(), sym.n()))
  {
    return solve(rhs);  // off, or its error
  }
  const auto n = uz(sym.n());
  if (m_ref_b_.size() != n) {
    m_ref_b_.assign(n, 0.0);
    m_ref_r_.assign(n, 0.0);
    m_ref_den_.assign(n, 0.0);
    m_ref_x_.assign(n, 0.0);
  }
  std::ranges::copy(rhs, m_ref_b_.begin());
  if (auto r = solve(rhs); !r) {
    return r;
  }
  const auto& p = sym.pattern();
  const auto berr_of = [&]
  {
    return sym_residual_berr(p,
                             values.data(),
                             rhs.data(),
                             m_ref_b_.data(),
                             m_ref_r_.data(),
                             m_ref_den_.data());
  };
  double best = berr_of();
  ++m_stats_.refined_solves;
  m_stats_.last_berr_initial = best;
  std::int32_t steps = 0;
  const double tol = sym.options().refine_tol;
  while (steps < max_iter && best > tol) {
    std::ranges::copy(rhs, m_ref_x_.begin());
    raw_solve(m_ref_r_);
    for (std::size_t i = 0; i < n; ++i) {
      rhs[i] += m_ref_r_[i];
    }
    ++steps;
    const double berr = berr_of();
    if (!(berr < best)) {
      std::ranges::copy(m_ref_x_, rhs.begin());  // no progress: undo
      break;
    }
    const bool stagnating = berr > 0.5 * best;
    best = berr;
    if (stagnating) {
      break;
    }
  }
  m_stats_.refine_steps += steps;
  m_stats_.last_refine_steps = steps;
  m_stats_.last_berr = best;
  return {};
}

Expected<double> Numeric::condest(std::span<const double> values)
{
  if (!m_symbolic_
      || std::cmp_not_equal(values.size(), m_symbolic_->pattern().nnz()))
  {
    return std::unexpected(
        make_error(Status::invalid, -1, "condest with a wrong value count"));
  }
  if (!m_factored_) {
    return std::unexpected(
        make_error(Status::invalid, -1, "condest before a factor"));
  }
  const auto& p = m_symbolic_->pattern();
  const auto n = uz(p.n);
  if (n == 0) {
    m_stats_.last_condest = 0.0;
    return 0.0;
  }
  // ‖A‖1 of the symmetric A: column sums over both triangles
  std::vector<double> colsum(n, 0.0);
  for (Index j = 0; j < p.n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index i = p.row_idx[q];
      const double a = std::abs(values[uz(q)]);
      colsum[uz(j)] += a;
      if (i != j) {
        colsum[uz(i)] += a;
      }
    }
  }
  const double anorm = std::ranges::max(colsum);
  const auto norm1 = [](const std::vector<double>& w)
  {
    double s = 0.0;
    for (const double t : w) {
      s += std::abs(t);
    }
    return s;
  };
  const auto sign_of = [](double t) { return t >= 0.0 ? 1.0 : -1.0; };
  // Hager's method refined by Higham (LAPACK dlacn2) on A^-1 = A^-T
  std::vector<double> x(n, 1.0 / static_cast<double>(n));
  std::vector<double> sgn(n, 0.0);
  std::vector<double>& z = colsum;  // reused as the dual vector
  const auto argmax = [&]
  {
    std::size_t j = 0;
    for (std::size_t i = 1; i < n; ++i) {
      if (std::abs(z[i]) > std::abs(z[j])) {
        j = i;
      }
    }
    return j;
  };
  raw_solve(x);
  double est = norm1(x);
  for (std::size_t i = 0; i < n; ++i) {
    sgn[i] = z[i] = sign_of(x[i]);
  }
  if (n > 1) {
    raw_solve(z);
    std::size_t j = argmax();
    constexpr int k_max_iter = 5;
    for (int iter = 2; iter <= k_max_iter; ++iter) {
      std::ranges::fill(x, 0.0);
      x[j] = 1.0;
      raw_solve(x);
      const double e = norm1(x);
      bool same = true;
      for (std::size_t i = 0; i < n; ++i) {
        same = same && sign_of(x[i]) == sgn[i];
      }
      if (same || !(e > est)) {
        est = std::max(est, e);
        break;
      }
      est = e;
      for (std::size_t i = 0; i < n; ++i) {
        sgn[i] = z[i] = sign_of(x[i]);
      }
      raw_solve(z);
      const std::size_t jlast = j;
      j = argmax();
      if (std::abs(z[jlast]) == std::abs(z[j])) {
        break;
      }
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    const double sign = (i % 2 == 0) ? 1.0 : -1.0;
    x[i] = sign
        * (1.0
           + (static_cast<double>(i)
              / static_cast<double>(std::max<std::size_t>(n - 1, 1))));
  }
  raw_solve(x);
  est = std::max(est, 2.0 * norm1(x) / (3.0 * static_cast<double>(n)));
  const double kappa = anorm * est;
  m_stats_.last_condest = kappa;
  return kappa;
}

std::size_t Numeric::memory_bytes() const noexcept
{
  return sizeof(*this)
      + (sizeof(double)
         * (m_lx_.capacity() + m_d_.capacity() + m_x_.capacity()
            + m_ref_b_.capacity() + m_ref_r_.capacity() + m_ref_den_.capacity()
            + m_ref_x_.capacity()))
      + (sizeof(Index) * m_next_.capacity()) + (m_piv_ ? m_piv_->bytes() : 0);
}

std::size_t Numeric::fill_nnz() const noexcept
{
  return m_factored_ ? m_stats_.last_nnz_l : 0;
}

// ---------------------------------------------------------------------
// Free functions
// ---------------------------------------------------------------------

void multiply(const Pattern& p,
              Triangle /*triangle*/,
              std::span<const double> values,
              std::span<const double> x,
              std::span<double> y) noexcept
{
  std::ranges::fill(y, 0.0);
  for (Index j = 0; j < p.n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index i = p.row_idx[q];
      const double a = values[uz(q)];
      y[uz(i)] += a * x[uz(j)];
      if (i != j) {
        y[uz(j)] += a * x[uz(i)];
      }
    }
  }
}

std::vector<std::int8_t> kkt_pivot_signs(Index n,
                                         Index n_primal,
                                         int primal_sign)
{
  if (n < 0 || n_primal < 0 || n_primal > n
      || (primal_sign != 1 && primal_sign != -1))
  {
    return {};
  }
  const auto sp = static_cast<std::int8_t>(primal_sign);
  std::vector<std::int8_t> s(static_cast<std::size_t>(n),
                             static_cast<std::int8_t>(-sp));
  std::fill_n(s.begin(), static_cast<std::size_t>(n_primal), sp);
  return s;
}

std::vector<std::int8_t> kkt_pivot_signs_from_diagonal(
    const Pattern& p, std::span<const double> values)
{
  const auto n = static_cast<std::size_t>(p.n);
  if (p.col_ptr.size() != p.n + 1
      || values.size() != static_cast<std::size_t>(p.nnz()))
  {
    return {};
  }
  std::vector<double> diag(n, 0.0);
  for (Index j = 0; j < p.n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      if (p.row_idx[q] == j) {
        diag[static_cast<std::size_t>(j)] +=
            values[static_cast<std::size_t>(q)];
      }
    }
  }
  std::size_t npos = 0;
  std::size_t nneg = 0;
  for (const double d : diag) {
    npos += d > 0.0 ? 1 : 0;
    nneg += d < 0.0 ? 1 : 0;
  }
  const std::int8_t zero_sign = nneg > npos ? 1 : -1;
  std::vector<std::int8_t> s(n);
  for (std::size_t j = 0; j < n; ++j) {
    if (diag[j] > 0.0) {
      s[j] = 1;
    } else if (diag[j] < 0.0) {
      s[j] = -1;
    } else {
      s[j] = zero_sign;
    }
  }
  return s;
}

Options kkt_options(std::vector<std::int8_t> signs)
{
  return {
      .factorization = Factorization::ldlt,
      .ordering = Ordering::amd,
      .pivoting = SymmetricPivoting::none,
      .regularization = Regularization::dynamic,
      .delta = 1e-10,
      .pivot_signs = std::move(signs),
      .refine_max_iter = 10,
  };
}

std::optional<double> backward_error(const Pattern& p,
                                     Triangle /*triangle*/,
                                     std::span<const double> values,
                                     std::span<const double> x,
                                     std::span<const double> b)
{
  const auto n = uz(std::max<Index>(p.n, 0));
  if (p.col_ptr.size() != p.n + 1 || std::cmp_not_equal(values.size(), p.nnz())
      || x.size() != n || b.size() != n)
  {
    return std::nullopt;
  }
  std::vector<double> r(n, 0.0);
  std::vector<double> den(n, 0.0);
  return sym_residual_berr(
      p, values.data(), x.data(), b.data(), r.data(), den.data());
}

Pattern triangle_of(const Pattern& full,
                    Triangle triangle,
                    IndexVector<Index>& kept)
{
  Pattern out;
  out.n = full.n;
  kept.clear();
  out.col_ptr.push_back(0);
  for (Index j = 0; j < full.n; ++j) {
    for (Index q = full.col_ptr[j]; q < full.col_ptr[j + 1]; ++q) {
      const Index i = full.row_idx[q];
      if (triangle == Triangle::lower ? i >= j : i <= j) {
        out.row_idx.push_back(i);
        kept.push_back(q);
      }
    }
    out.col_ptr.push_back(out.row_idx.size());
  }
  return out;
}

}  // namespace gtlu::chol
