// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_qr.cpp
 * @brief     Sparse QR: symbolic analysis (column etree, Gilbert-Ng-Peyton
 *            row counts, R and V structures), left-looking Householder
 *            and row-wise Givens kernels, least-squares / minimum-norm /
 *            seminormal solves, rank handling, condest(R)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Written from the literature only (no code of SuiteSparseQR, CSparse,
 * CXSparse, COLAMD or Eigen was read or translated):
 *
 * - Björck, "Numerical Methods for Least Squares Problems", SIAM 1996:
 *   Householder QR (§2.3), seminormal equations and their correction
 *   (§2.8, §6.6), minimum-norm solutions via QR of A^T (§1.3, §2.7).
 * - George & Heath, LAA 34 (1980) 69-83: row-wise Givens into the static
 *   structure of R = the Cholesky factor of A^T A.
 * - George & Ng, "On row and column orderings for sparse least squares
 *   problems", SINUM 20(2) 1983, and Davis, "Direct Methods for Sparse
 *   Linear Systems", SIAM 2006, ch. 5 (the text): the row-merge view of
 *   Householder QR, live rows moving up the column elimination tree,
 *   fictitious rows for structurally rank-deficient columns.
 * - Gilbert, Ng & Peyton, "An efficient algorithm to compute row and
 *   column counts for sparse Cholesky factorization", SIMAX 15(4) 1994,
 *   including its A^T A variant (row cliques, no A^T A formed).
 * - Heath, SISC 3(2) 1982: rank-deficient columns, Givens merge of the
 *   dead rows.
 * - Higham, ACM TOMS 14(4) 1988 (Hager's 1-norm estimator), for
 *   condest(R).
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <numeric>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <gtlu/index_type.hpp>
#include <gtlu/index_vector.hpp>
#include <gtlu/rect_pattern.hpp>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_qr.hpp>

namespace gtlu
{

namespace
{

using QrClock = std::chrono::steady_clock;
constexpr double k_qr_eps = std::numeric_limits<double>::epsilon();

[[nodiscard]] std::unexpected<Error> qr_error(Status s,
                                              std::string msg,
                                              Index col = -1)
{
  return std::unexpected(Error {
      .status = s,
      .col = MaybeIdx<LuColTag>::from_raw(col),
      .message = std::move(msg),
  });
}

[[nodiscard]] std::size_t qr_ux(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

template<class T>
[[nodiscard]] std::size_t vec_bytes(const IndexVector<T>& v) noexcept
{
  return qr_ux(v.size()) * sizeof(T);
}

/// ||v||_2 without overflow (scaled sum of squares, LAPACK dnrm2 idea)
[[nodiscard]] double qr_norm2(std::span<const double> v) noexcept
{
  double scale = 0.0;
  for (const double a : v) {
    scale = std::max(scale, std::abs(a));
  }
  if (scale == 0.0 || !std::isfinite(scale)) {
    return scale;
  }
  double s = 0.0;
  for (const double a : v) {
    const double t = a / scale;
    s += t * t;
  }
  return scale * std::sqrt(s);
}

}  // namespace

std::string_view qr_kernel_name(QrKernel k) noexcept
{
  switch (k) {
    case QrKernel::householder:
      return "householder";
    case QrKernel::givens:
      return "givens";
  }
  return "unknown";
}

std::string_view qr_rank_policy_name(QrRankPolicy p) noexcept
{
  switch (p) {
    case QrRankPolicy::report:
      return "report";
    case QrRankPolicy::basic:
      return "basic";
  }
  return "unknown";
}

// ---------------------------------------------------------------------
// symbolic
// ---------------------------------------------------------------------

struct QrSymbolic::Data
{
  RectPattern pattern;
  QrOptions opts;
  bool transposed {false};
  Index mi {0};  ///< rows of M
  Index ni {0};  ///< columns of M
  IndexVector<Index> col_perm;
  /// M by columns (permuted): rows of M and the user value slot
  IndexVector<Index> c_ptr, c_row, c_slot;
  /// M by rows: permuted column k and user slot, k ascending per row
  IndexVector<Index> r_ptr, r_k, r_slot;
  /// rows of M sorted by leftmost column (Givens processing order)
  IndexVector<Index> row_order;
  IndexVector<Index> parent;
  IndexVector<Index> counts;  ///< GNP row counts of R
  /// R by rows (CSR, diagonal first) and by columns (CSC, diagonal
  /// last) with the CSR slot of every CSC entry
  IndexVector<Index> rr_ptr, rr_col;
  IndexVector<Index> rc_ptr, rc_row, rc_csr;
  /// Householder: pivot row of column k, V by columns (pivot first)
  IndexVector<Index> piv;
  IndexVector<Index> v_ptr, v_row;
  Index m2 {0};  ///< mi + fictitious rows
  Index nfict {0};
};

QrSymbolic::QrSymbolic(std::unique_ptr<const Data> d) noexcept
    : m_d_(std::move(d))
{
}
QrSymbolic::~QrSymbolic() = default;

const RectPattern& QrSymbolic::pattern() const noexcept
{
  return m_d_->pattern;
}
const QrOptions& QrSymbolic::options() const noexcept
{
  return m_d_->opts;
}
bool QrSymbolic::transposed() const noexcept
{
  return m_d_->transposed;
}
Index QrSymbolic::mi() const noexcept
{
  return m_d_->mi;
}
Index QrSymbolic::ni() const noexcept
{
  return m_d_->ni;
}
std::span<const Index> QrSymbolic::col_perm() const noexcept
{
  return m_d_->col_perm.std();
}
std::span<const Index> QrSymbolic::etree() const noexcept
{
  return m_d_->parent.std();
}
std::span<const Index> QrSymbolic::r_row_counts() const noexcept
{
  return m_d_->counts.std();
}
std::span<const Index> QrSymbolic::r_row_ptr() const noexcept
{
  return m_d_->rr_ptr.std();
}
std::span<const Index> QrSymbolic::r_cols() const noexcept
{
  return m_d_->rr_col.std();
}
Index QrSymbolic::nnz_r() const noexcept
{
  return m_d_->rr_col.size();
}
Index QrSymbolic::nnz_v() const noexcept
{
  return m_d_->v_row.size();
}
Index QrSymbolic::fictitious_rows() const noexcept
{
  return m_d_->nfict;
}
std::size_t QrSymbolic::memory_bytes() const noexcept
{
  const auto& d = *m_d_;
  return sizeof(Data) + vec_bytes(d.pattern.col_ptr)
      + vec_bytes(d.pattern.row_idx) + vec_bytes(d.col_perm)
      + vec_bytes(d.c_ptr) + vec_bytes(d.c_row) + vec_bytes(d.c_slot)
      + vec_bytes(d.r_ptr) + vec_bytes(d.r_k) + vec_bytes(d.r_slot)
      + vec_bytes(d.row_order) + vec_bytes(d.parent) + vec_bytes(d.counts)
      + vec_bytes(d.rr_ptr) + vec_bytes(d.rr_col) + vec_bytes(d.rc_ptr)
      + vec_bytes(d.rc_row) + vec_bytes(d.rc_csr) + vec_bytes(d.piv)
      + vec_bytes(d.v_ptr) + vec_bytes(d.v_row);
}

namespace
{

/// Row counts of R = column counts of the Cholesky factor of M^T M, from
/// the rows of M (Gilbert, Ng & Peyton 1994, A^T A form).  Row k of R is
/// column k of L; it holds the j with k in the row subtree T_j, and T_j is
/// the union of the etree paths from the leftmost column f_i of every row
/// i holding column j up to j.  Each T_j adds +1 on its leaves (found in
/// postorder with the first-descendant test), -1 on the least common
/// ancestor of consecutive leaves (disjoint-set find) and -1 on
/// parent(j); the counts are the subtree sums of those weights.
[[nodiscard]] IndexVector<Index> gnp_row_counts(const QrSymbolic::Data& d)
{
  const Index n = d.ni;
  const auto& parent = d.parent;
  const auto post = tree_postorder(parent.std());
  IndexVector<Index> pos(n);
  for (Index t = 0; t < n; ++t) {
    pos[post[t]] = t;
  }
  // first[j]: smallest postorder number in the subtree of j
  IndexVector<Index> first(n, -1);
  for (Index t = 0; t < n; ++t) {
    for (Index j = post[t]; j != -1 && first[j] == -1; j = parent[j]) {
      first[j] = t;
    }
  }
  // rows grouped by their leftmost column
  IndexVector<Index> head(n, -1);
  IndexVector<Index> next(d.mi, -1);
  for (Index i = d.mi - 1; i >= 0; --i) {
    if (d.r_ptr[i] < d.r_ptr[i + 1]) {
      const Index f = d.r_k[d.r_ptr[i]];
      next[i] = head[f];
      head[f] = i;
    }
  }
  IndexVector<Index> delta(n, 0);
  IndexVector<Index> maxpost(n, -1);
  IndexVector<Index> prevleaf(n, -1);
  IndexVector<Index> anc(n);
  std::ranges::iota(anc, Index {0});
  const auto find = [&](Index x)
  {
    Index r = x;
    while (anc[r] != r) {
      r = anc[r];
    }
    while (anc[x] != r) {  // path compression
      const Index up = anc[x];
      anc[x] = r;
      x = up;
    }
    return r;
  };
  const auto candidate = [&](Index leaf, Index j)
  {
    if (first[leaf] > maxpost[j]) {
      ++delta[leaf];
      if (prevleaf[j] != -1) {
        --delta[find(prevleaf[j])];
      }
      prevleaf[j] = leaf;
    }
    maxpost[j] = pos[leaf];
  };
  for (Index t = 0; t < n; ++t) {
    const Index jn = post[t];
    for (Index i = head[jn]; i != -1; i = next[i]) {
      for (Index q = d.r_ptr[i]; q < d.r_ptr[i + 1]; ++q) {
        const Index j = d.r_k[q];
        if (j != jn) {
          candidate(jn, j);
        }
      }
    }
    candidate(jn, jn);  // the diagonal: jn is always in T_jn
    if (parent[jn] != -1) {
      anc[jn] = parent[jn];
    }
  }
  for (Index j = 0; j < n; ++j) {
    if (parent[j] != -1) {
      --delta[parent[j]];
    }
  }
  for (Index t = 0; t < n; ++t) {
    const Index j = post[t];
    if (parent[j] != -1) {
      delta[parent[j]] += delta[j];
    }
  }
  return delta;
}

/// The structure of R by rows: struct(R_k) = {k} U (rows of M whose
/// leftmost column is k) U (struct(R_c) \ {c}, c a child of k): the
/// column-structure recurrence of the Cholesky factor of M^T M (Liu
/// 1990) with the cliques of the rows of M in place of M^T M.  Children
/// precede their parent in the natural order (parent[c] > c).
void r_structure(QrSymbolic::Data& d)
{
  const Index n = d.ni;
  d.rr_ptr.assign(n + 1, 0);
  for (Index k = 0; k < n; ++k) {
    d.rr_ptr[k + 1] = d.rr_ptr[k] + d.counts[k];
  }
  d.rr_col.assign(d.rr_ptr[n], 0);
  IndexVector<Index> head(n, -1);
  IndexVector<Index> next(std::max(d.mi, n), -1);
  for (Index i = d.mi - 1; i >= 0; --i) {
    if (d.r_ptr[i] < d.r_ptr[i + 1]) {
      const Index f = d.r_k[d.r_ptr[i]];
      next[i] = head[f];
      head[f] = i;
    }
  }
  IndexVector<Index> chead(n, -1);
  IndexVector<Index> cnext(n, -1);
  for (Index c = n - 1; c >= 0; --c) {
    if (d.parent[c] != -1) {
      cnext[c] = chead[d.parent[c]];
      chead[d.parent[c]] = c;
    }
  }
  IndexVector<Index> mark(n, -1);
  IndexVector<Index> fill(n, 0);
  for (Index k = 0; k < n; ++k) {
    const Index base = d.rr_ptr[k];
    Index len = 0;
    const auto add = [&](Index j)
    {
      if (mark[j] != k) {
        mark[j] = k;
        // more than the GNP count: a bug, caught by the caller's check
        if (len < d.counts[k]) {
          d.rr_col[base + len] = j;
        }
        ++len;
      }
    };
    add(k);
    for (Index i = head[k]; i != -1; i = next[i]) {
      for (Index q = d.r_ptr[i]; q < d.r_ptr[i + 1]; ++q) {
        add(d.r_k[q]);
      }
    }
    for (Index c = chead[k]; c != -1; c = cnext[c]) {
      for (Index t = d.rr_ptr[c] + 1; t < d.rr_ptr[c] + fill[c]; ++t) {
        add(d.rr_col[t]);
      }
    }
    fill[k] = len;
    const Index used = std::min(len, d.counts[k]);
    std::sort(d.rr_col.begin() + base, d.rr_col.begin() + base + used);
  }
  for (Index k = 0; k < n; ++k) {
    if (fill[k] != d.counts[k]) {
      d.counts[k] = -1;  // signals the mismatch
    }
  }
  // CSC of R with the CSR slot of each entry
  d.rc_ptr.assign(n + 1, 0);
  for (const Index j : d.rr_col) {
    ++d.rc_ptr[j + 1];
  }
  std::partial_sum(d.rc_ptr.begin(), d.rc_ptr.end(), d.rc_ptr.begin());
  d.rc_row.assign(d.rr_col.size(), 0);
  d.rc_csr.assign(d.rr_col.size(), 0);
  IndexVector<Index> nx(n);
  for (Index j = 0; j < n; ++j) {
    nx[j] = d.rc_ptr[j];
  }
  for (Index k = 0; k < n; ++k) {
    for (Index t = d.rr_ptr[k]; t < d.rr_ptr[k + 1]; ++t) {
      const Index s = nx[d.rr_col[t]]++;
      d.rc_row[s] = k;
      d.rc_csr[s] = t;
    }
  }
}

/// The Householder structure: live(k) = rows whose leftmost column is k
/// U (live(c) \ {pivot(c)}, c a child of k); the smallest live row is
/// the pivot row of k (row k of R lives there), an empty live set gets a
/// fictitious row.  V_k = live(k), pivot first.
void v_structure(QrSymbolic::Data& d)
{
  const Index n = d.ni;
  IndexVector<Index> head(n, -1);
  IndexVector<Index> next(std::max(d.mi, Index {1}), -1);
  for (Index i = d.mi - 1; i >= 0; --i) {
    if (d.r_ptr[i] < d.r_ptr[i + 1]) {
      const Index f = d.r_k[d.r_ptr[i]];
      next[i] = head[f];
      head[f] = i;
    }
  }
  IndexVector<Index> chead(n, -1);
  IndexVector<Index> cnext(n, -1);
  for (Index c = n - 1; c >= 0; --c) {
    if (d.parent[c] != -1) {
      cnext[c] = chead[d.parent[c]];
      chead[d.parent[c]] = c;
    }
  }
  d.piv.assign(n, -1);
  d.v_ptr.assign(n + 1, 0);
  d.v_row.clear();
  d.v_row.reserve(d.r_k.size() + n);
  d.nfict = 0;
  std::vector<Index> live;
  for (Index k = 0; k < n; ++k) {
    live.clear();
    for (Index i = head[k]; i != -1; i = next[i]) {
      live.push_back(i);
    }
    for (Index c = chead[k]; c != -1; c = cnext[c]) {
      for (Index t = d.v_ptr[c] + 1; t < d.v_ptr[c + 1]; ++t) {
        live.push_back(d.v_row[t]);
      }
    }
    Index p = -1;
    if (live.empty()) {
      p = d.mi + d.nfict++;
    } else {
      const auto it = std::ranges::min_element(live);
      p = *it;
      live.erase(it);
      std::ranges::sort(live);
    }
    d.piv[k] = p;
    d.v_row.push_back(p);
    for (const Index i : live) {
      d.v_row.push_back(i);
    }
    d.v_ptr[k + 1] = d.v_row.size();
  }
  d.m2 = d.mi + d.nfict;
}

}  // namespace

Expected<QrSymbolicPtr> analyze_qr(RectPattern pattern, const QrOptions& opts)
{
  if (auto ok = validate(pattern); !ok) {
    return std::unexpected(ok.error());
  }
  if (opts.csne_steps < 0 || opts.csne_steps > 8) {
    return qr_error(Status::invalid, "csne_steps must be in [0, 8]");
  }
  if (!std::isfinite(opts.csne_limit) || opts.csne_limit <= 0.0) {
    return qr_error(Status::invalid, "csne_limit must be finite and > 0");
  }
  if (std::isnan(opts.rank_tolerance)) {
    return qr_error(Status::invalid, "rank_tolerance is NaN");
  }
  if (std::isnan(opts.colamd.dense_row) || std::isnan(opts.colamd.dense_col)) {
    return qr_error(Status::invalid, "colamd dense thresholds are NaN");
  }
  auto d = std::make_unique<QrSymbolic::Data>();
  d->opts = opts;
  d->transposed = pattern.m < pattern.n;
  // the factored M (before the column order): A, or A^T for a wide A
  RectPattern base;
  IndexVector<Index> slot_of;  // slot of base -> user slot
  if (d->transposed) {
    IndexVector<Index> map;
    base = transpose(pattern, map);
    slot_of.assign(map.size(), 0);
    for (Index q = 0; q < map.size(); ++q) {
      slot_of[map[q]] = q;
    }
  } else {
    base = pattern;
    slot_of.resize(pattern.nnz());
    std::ranges::iota(slot_of, Index {0});
  }
  d->mi = base.m;
  d->ni = base.n;
  const Index mi = d->mi;
  const Index ni = d->ni;
  if (opts.ordering == ColumnOrdering::colamd) {
    d->col_perm = colamd_order(base, opts.colamd);
  } else {
    d->col_perm.resize(ni);
    std::ranges::iota(d->col_perm, Index {0});
  }
  // M by columns
  d->c_ptr.assign(ni + 1, 0);
  d->c_row.reserve(base.nnz());
  d->c_slot.reserve(base.nnz());
  for (Index k = 0; k < ni; ++k) {
    const Index col = d->col_perm[k];
    for (Index q = base.col_ptr[col]; q < base.col_ptr[col + 1]; ++q) {
      d->c_row.push_back(base.row_idx[q]);
      d->c_slot.push_back(slot_of[q]);
    }
    d->c_ptr[k + 1] = d->c_row.size();
  }
  // M by rows, k ascending
  d->r_ptr.assign(mi + 1, 0);
  for (const Index i : d->c_row) {
    ++d->r_ptr[i + 1];
  }
  std::partial_sum(d->r_ptr.begin(), d->r_ptr.end(), d->r_ptr.begin());
  d->r_k.assign(d->c_row.size(), 0);
  d->r_slot.assign(d->c_row.size(), 0);
  {
    IndexVector<Index> nx(mi);
    for (Index i = 0; i < mi; ++i) {
      nx[i] = d->r_ptr[i];
    }
    for (Index k = 0; k < ni; ++k) {
      for (Index q = d->c_ptr[k]; q < d->c_ptr[k + 1]; ++q) {
        const Index s = nx[d->c_row[q]]++;
        d->r_k[s] = k;
        d->r_slot[s] = d->c_slot[q];
      }
    }
  }
  // rows by leftmost column (stable), empty rows last
  d->row_order.resize(mi);
  std::ranges::iota(d->row_order, Index {0});
  std::ranges::stable_sort(d->row_order,
                           [&](Index a, Index b)
                           {
                             const auto lead = [&](Index i)
                             {
                               return d->r_ptr[i] < d->r_ptr[i + 1]
                                   ? d->r_k[d->r_ptr[i]]
                                   : std::numeric_limits<Index>::max();
                             };
                             return lead(a) < lead(b);
                           });
  d->parent = column_etree(base, d->col_perm.std());
  d->counts = gnp_row_counts(*d);
  r_structure(*d);
  if (std::ranges::any_of(d->counts, [](Index c) { return c < 0; })) {
    return qr_error(Status::failed,
                    "internal: R structure and GNP row counts disagree");
  }
  if (opts.kernel == QrKernel::householder) {
    v_structure(*d);
  } else {
    d->m2 = mi;
  }
  d->pattern = std::move(pattern);
  return std::make_shared<const QrSymbolic>(std::move(d));
}

// ---------------------------------------------------------------------
// numeric
// ---------------------------------------------------------------------

struct QrNumeric::Impl
{
  struct Rot
  {
    Index keep;  ///< live row k
    Index dead;  ///< dead row d
    double c;
    double s;
  };

  QrSymbolicPtr sym;
  const QrSymbolic::Data* d {nullptr};
  bool factored {false};
  Index rank {0};
  QrStats stats {};
  double condest {-1.0};
  IndexVector<double> a;  ///< copy of A's values
  IndexVector<double> r;  ///< R values (CSR order)
  IndexVector<double> rt;  ///< reduced R (rank deficient)
  IndexVector<double> v;  ///< Householder vectors
  IndexVector<double> beta;
  IndexVector<double> x;  ///< dense work (m2 or ni)
  IndexVector<char> dead;
  IndexVector<Index> dead_user;
  std::vector<Rot> rots;
  bool merged {false};  ///< rt holds the merged triangle
  double dropped2 {0.0};  ///< squared norm of the dropped entries
  // solve workspaces
  IndexVector<double> y, z, w, res, atr;

  explicit Impl(QrSymbolicPtr s)
      : sym(std::move(s))
      , d(&sym->data())
  {
    const Index nnz = d->pattern.nnz();
    a.assign(nnz, 0.0);
    r.assign(d->rr_col.size(), 0.0);
    v.assign(d->v_row.size(), 0.0);
    beta.assign(d->ni, 0.0);
    x.assign(std::max(d->m2, d->ni), 0.0);
    dead.assign(d->ni, 0);
    dead_user.reserve(d->ni);
    y.assign(std::max(d->m2, d->ni), 0.0);
    z.assign(d->ni, 0.0);
    w.assign(d->ni, 0.0);
    res.assign(std::max(d->pattern.m, d->pattern.n), 0.0);
    atr.assign(std::max(d->pattern.m, d->pattern.n), 0.0);
    stats.nnz_a = nnz;
    stats.nnz_r = d->rr_col.size();
    stats.nnz_v = d->v_row.size();
    stats.fictitious_rows = d->nfict;
  }

  [[nodiscard]] const IndexVector<double>& tri() const noexcept
  {
    return merged ? rt : r;
  }

  /// Left-looking Householder.  A column whose live part has norm <=
  /// `tol` is dead: no reflection (H_k = I, Heath 1982; Davis, ACM TOMS
  /// 38(1) 2011, Sec. 2.3), so it does not use up a direction of the
  /// orthogonal complement that a later column may need; its pivot row
  /// keeps its entries as row k of R and its tiny sub-pivot entries are
  /// dropped (a perturbation below the rank tolerance).
  void householder_factor(double tol)
  {
    const Index ni = d->ni;
    Index nvec = 0;
    for (Index k = 0; k < ni; ++k) {
      for (Index q = d->c_ptr[k]; q < d->c_ptr[k + 1]; ++q) {
        x[d->c_row[q]] = a[d->c_slot[q]];
      }
      // the reflections of the rows j < k of column k of R, in order
      for (Index t = d->rc_ptr[k]; t < d->rc_ptr[k + 1]; ++t) {
        const Index j = d->rc_row[t];
        if (j == k) {
          break;
        }
        if (beta[j] != 0.0) {
          double tau = 0.0;
          for (Index s = d->v_ptr[j]; s < d->v_ptr[j + 1]; ++s) {
            tau += v[s] * x[d->v_row[s]];
          }
          tau *= beta[j];
          for (Index s = d->v_ptr[j]; s < d->v_ptr[j + 1]; ++s) {
            x[d->v_row[s]] -= tau * v[s];
          }
        }
        r[d->rc_csr[t]] = x[d->piv[j]];
        x[d->piv[j]] = 0.0;
      }
      // the reflection of column k over its live rows
      const Index s0 = d->v_ptr[k];
      const Index s1 = d->v_ptr[k + 1];
      const double alpha = x[d->v_row[s0]];
      double scale = 0.0;
      for (Index s = s0 + 1; s < s1; ++s) {
        scale = std::max(scale, std::abs(x[d->v_row[s]]));
      }
      double rkk = alpha;
      double norm = 0.0;
      if (scale != 0.0) {
        scale = std::max(scale, std::abs(alpha));
        double ss = 0.0;
        for (Index s = s0; s < s1; ++s) {
          const double t = x[d->v_row[s]] / scale;
          ss += t * t;
        }
        norm = scale * std::sqrt(ss);
      }
      if (scale == 0.0 || !(norm > tol)) {
        // nothing below the pivot, or a dead column: H_k = I
        if (scale != 0.0) {
          for (Index s = s0 + 1; s < s1; ++s) {
            dropped2 += x[d->v_row[s]] * x[d->v_row[s]];
          }
        }
        beta[k] = 0.0;
        v[s0] = 1.0;
        for (Index s = s0 + 1; s < s1; ++s) {
          v[s] = 0.0;
        }
      } else {
        rkk = alpha >= 0.0 ? -norm : norm;
        const double v0 = alpha - rkk;
        v[s0] = 1.0;
        for (Index s = s0 + 1; s < s1; ++s) {
          v[s] = x[d->v_row[s]] / v0;
        }
        beta[k] = -v0 / rkk;
        ++nvec;
      }
      r[d->rr_ptr[k]] = rkk;
      for (Index s = s0; s < s1; ++s) {
        x[d->v_row[s]] = 0.0;
      }
    }
    stats.householder_vectors = nvec;
  }

  void givens_factor()
  {
    std::ranges::fill(r, 0.0);
    std::int64_t nrot = 0;
    for (const Index i : d->row_order) {
      const Index q0 = d->r_ptr[i];
      const Index q1 = d->r_ptr[i + 1];
      if (q0 == q1) {
        continue;
      }
      for (Index q = q0; q < q1; ++q) {
        x[d->r_k[q]] = a[d->r_slot[q]];
      }
      Index hi = d->r_k[q1 - 1];
      for (Index k = d->r_k[q0]; k != -1 && k <= hi; k = d->parent[k]) {
        const double xb = x[k];
        if (xb == 0.0) {
          continue;
        }
        const Index t0 = d->rr_ptr[k];
        const Index t1 = d->rr_ptr[k + 1];
        const double ra = r[t0];
        const double h = std::hypot(ra, xb);
        const double c = ra / h;
        const double s = xb / h;
        for (Index t = t0; t < t1; ++t) {
          const Index j = d->rr_col[t];
          const double rv = r[t];
          const double xv = x[j];
          r[t] = (c * rv) + (s * xv);
          x[j] = (c * xv) - (s * rv);
        }
        r[t0] = h;
        x[k] = 0.0;
        hi = std::max(hi, d->rr_col[t1 - 1]);
        ++nrot;
      }
    }
    stats.rotations = nrot;
  }

  /// Rank and, when deficient, the reduced triangle `rt` (Heath 1982):
  /// every row of R whose diagonal is <= tol, in column order, is
  /// rotated by Givens into the rows below it (logged in `rots`), dead
  /// rows included: a dead row that receives a significant entry on its
  /// diagonal is revived, so the rank is decided after the merge and does
  /// not depend on which of two dependent columns came first.  The dead
  /// diagonal itself (<= tol) is dropped.
  void rank_and_merge(double tol)
  {
    const Index ni = d->ni;
    rots.clear();
    bool any_dead = false;
    for (Index k = 0; k < ni; ++k) {
      any_dead = any_dead || !(std::abs(r[d->rr_ptr[k]]) > tol);
    }
    if (any_dead) {
      if (rt.size() != r.size()) {
        rt.assign(r.size(), 0.0);
      }
      std::ranges::copy(r, rt.begin());
      for (Index dd = 0; dd < ni; ++dd) {
        const Index t0 = d->rr_ptr[dd];
        const Index t1 = d->rr_ptr[dd + 1];
        if (std::abs(rt[t0]) > tol) {
          continue;  // live, or revived by an earlier merge
        }
        dropped2 += rt[t0] * rt[t0];
        bool nonzero = false;
        for (Index t = t0 + 1; t < t1; ++t) {
          x[d->rr_col[t]] = rt[t];
          nonzero = nonzero || rt[t] != 0.0;
        }
        for (Index t = t0; t < t1; ++t) {
          rt[t] = 0.0;
        }
        if (!nonzero) {
          continue;
        }
        Index hi = d->rr_col[t1 - 1];
        for (Index k = d->parent[dd]; k != -1 && k <= hi; k = d->parent[k]) {
          const double xb = x[k];
          if (xb == 0.0) {
            continue;
          }
          const Index u0 = d->rr_ptr[k];
          const Index u1 = d->rr_ptr[k + 1];
          const double ra = rt[u0];
          const double h = std::hypot(ra, xb);
          const double c = ra / h;
          const double sn = xb / h;
          for (Index t = u0; t < u1; ++t) {
            const Index j = d->rr_col[t];
            const double rv = rt[t];
            const double xv = x[j];
            rt[t] = (c * rv) + (sn * xv);
            x[j] = (c * xv) - (sn * rv);
          }
          rt[u0] = h;
          x[k] = 0.0;
          hi = std::max(hi, d->rr_col[u1 - 1]);
          rots.push_back({
              .keep = k,
              .dead = dd,
              .c = c,
              .s = sn,
          });
        }
      }
    }
    merged = any_dead;
    const auto& t = any_dead ? rt : r;
    rank = 0;
    dead_user.clear();
    double dmin = std::numeric_limits<double>::infinity();
    double dmax = 0.0;
    for (Index k = 0; k < ni; ++k) {
      const double rkk = std::abs(t[d->rr_ptr[k]]);
      const bool is_dead = !(rkk > tol);
      dead[k] = static_cast<char>(is_dead);
      if (is_dead) {
        dead_user.push_back(d->col_perm[k]);
      } else {
        ++rank;
        dmin = std::min(dmin, rkk);
        dmax = std::max(dmax, rkk);
      }
    }
    stats.rank = rank;
    stats.dead_columns = ni - rank;
    stats.r_diag_min = rank > 0 ? dmin : 0.0;
    stats.r_diag_max = dmax;
    stats.rotations += static_cast<std::int64_t>(rots.size());
    stats.dropped_norm = std::sqrt(dropped2);
  }

  /// z := R^-1 z on the live triangle (dead entries -> 0)
  void back_solve(IndexVector<double>& zz) const
  {
    const auto& t = tri();
    for (Index k = d->ni - 1; k >= 0; --k) {
      if (dead[k] != 0) {
        zz[k] = 0.0;
        continue;
      }
      double s = zz[k];
      for (Index u = d->rr_ptr[k] + 1; u < d->rr_ptr[k + 1]; ++u) {
        const Index j = d->rr_col[u];
        if (dead[j] == 0) {
          s -= t[u] * zz[j];
        }
      }
      zz[k] = s / t[d->rr_ptr[k]];
    }
  }

  /// z := R^-T z on the live triangle (dead entries -> 0)
  void forward_solve(IndexVector<double>& zz) const
  {
    const auto& t = tri();
    for (Index k = 0; k < d->ni; ++k) {
      if (dead[k] != 0) {
        zz[k] = 0.0;
        continue;
      }
      const double zk = zz[k] / t[d->rr_ptr[k]];
      zz[k] = zk;
      for (Index u = d->rr_ptr[k] + 1; u < d->rr_ptr[k + 1]; ++u) {
        const Index j = d->rr_col[u];
        if (dead[j] == 0) {
          zz[j] -= t[u] * zk;
        }
      }
    }
  }

  void apply_h(IndexVector<double>& yy, Index k) const
  {
    if (beta[k] == 0.0) {
      return;
    }
    double tau = 0.0;
    for (Index s = d->v_ptr[k]; s < d->v_ptr[k + 1]; ++s) {
      tau += v[s] * yy[d->v_row[s]];
    }
    tau *= beta[k];
    for (Index s = d->v_ptr[k]; s < d->v_ptr[k + 1]; ++s) {
      yy[d->v_row[s]] -= tau * v[s];
    }
  }

  /// out (size ni, k-space) = M^T in (in: rows of M)
  void mt_times(std::span<const double> in, IndexVector<double>& out) const
  {
    for (Index k = 0; k < d->ni; ++k) {
      double s = 0.0;
      for (Index q = d->c_ptr[k]; q < d->c_ptr[k + 1]; ++q) {
        s += a[d->c_slot[q]] * in[qr_ux(d->c_row[q])];
      }
      out[k] = s;
    }
  }

  /// out (rows of M) = M zz (zz in k-space)
  void m_times(const IndexVector<double>& zz, std::span<double> out) const
  {
    std::ranges::fill(out, 0.0);
    for (Index k = 0; k < d->ni; ++k) {
      const double zk = zz[k];
      if (zk == 0.0) {
        continue;
      }
      for (Index q = d->c_ptr[k]; q < d->c_ptr[k + 1]; ++q) {
        out[qr_ux(d->c_row[q])] += a[d->c_slot[q]] * zk;
      }
    }
  }

  /// res = b - A x (user dimensions, size m), atr = A^T res (size n);
  /// returns the two norms
  std::pair<double, double> residuals(std::span<const double> b,
                                      std::span<const double> xu)
  {
    const auto& p = d->pattern;
    for (Index i = 0; i < p.m; ++i) {
      res[i] = b[qr_ux(i)];
    }
    for (Index j = 0; j < p.n; ++j) {
      const double xj = xu[qr_ux(j)];
      for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
        res[p.row_idx[q]] -= a[q] * xj;
      }
    }
    for (Index j = 0; j < p.n; ++j) {
      double s = 0.0;
      for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
        s += a[q] * res[p.row_idx[q]];
      }
      atr[j] = s;
    }
    return {
        qr_norm2(std::span<const double>(res.data(), qr_ux(p.m))),
        qr_norm2(std::span<const double>(atr.data(), qr_ux(p.n))),
    };
  }

  [[nodiscard]] double estimate_condest()
  {
    // Hager's method with Higham's refinements (ACM TOMS 14(4), 1988,
    // Algorithm 4.1 / LAPACK dlacn2), on the live triangle
    const Index n = d->ni;
    if (rank == 0) {
      return 0.0;
    }
    const auto& t = tri();
    double norm_r = 0.0;
    {
      std::ranges::fill(w, 0.0);
      for (Index k = 0; k < n; ++k) {
        if (dead[k] != 0) {
          continue;
        }
        for (Index u = d->rr_ptr[k]; u < d->rr_ptr[k + 1]; ++u) {
          const Index j = d->rr_col[u];
          if (dead[j] == 0) {
            w[j] += std::abs(t[u]);
          }
        }
      }
      for (Index j = 0; j < n; ++j) {
        norm_r = std::max(norm_r, w[j]);
      }
    }
    const auto live_norm1 = [&](const IndexVector<double>& u)
    {
      double s = 0.0;
      for (Index k = 0; k < n; ++k) {
        if (dead[k] == 0) {
          s += std::abs(u[k]);
        }
      }
      return s;
    };
    double est = 0.0;
    Index prev_j = -1;
    for (int iter = 0; iter < 5; ++iter) {
      // z = x: ones / rank first, then e_{prev_j}
      for (Index k = 0; k < n; ++k) {
        if (dead[k] != 0) {
          z[k] = 0.0;
        } else if (prev_j == -1) {
          z[k] = 1.0 / static_cast<double>(rank);
        } else {
          z[k] = k == prev_j ? 1.0 : 0.0;
        }
      }
      back_solve(z);  // z = R^-1 x
      const double e = live_norm1(z);
      if (iter > 0 && e <= est) {
        break;
      }
      est = e;
      for (Index k = 0; k < n; ++k) {
        if (dead[k] != 0) {
          w[k] = 0.0;
        } else {
          w[k] = z[k] >= 0.0 ? 1.0 : -1.0;
        }
      }
      forward_solve(w);  // w = R^-T sign(z)
      Index jmax = -1;
      double wmax = -1.0;
      for (Index k = 0; k < n; ++k) {
        if (dead[k] == 0 && std::abs(w[k]) > wmax) {
          wmax = std::abs(w[k]);
          jmax = k;
        }
      }
      // converged: the same column again, or no ascent (w^T x)
      if (iter > 0 && (jmax == prev_j || wmax <= w[prev_j])) {
        break;
      }
      prev_j = jmax;
    }
    // Higham's alternative vector
    Index tcount = 0;
    for (Index k = 0; k < n; ++k) {
      if (dead[k] != 0) {
        z[k] = 0.0;
        continue;
      }
      const double sgn = (tcount % 2 == 0) ? 1.0 : -1.0;
      z[k] = sgn
          * (1.0
             + (rank > 1 ? static_cast<double>(tcount)
                        / static_cast<double>(rank - 1)
                         : 0.0));
      ++tcount;
    }
    back_solve(z);
    const double alt = 2.0 * live_norm1(z) / (3.0 * static_cast<double>(rank));
    est = std::max(est, alt);
    return est * norm_r;
  }
};

QrNumeric::QrNumeric(QrSymbolicPtr symbolic)
    : m_(symbolic ? std::make_unique<Impl>(std::move(symbolic)) : nullptr)
{
}
QrNumeric::~QrNumeric() = default;
QrNumeric::QrNumeric(QrNumeric&&) noexcept = default;
QrNumeric& QrNumeric::operator=(QrNumeric&&) noexcept = default;

Expected<> QrNumeric::factor(std::span<const double> values)
{
  if (!m_) {
    return qr_error(Status::invalid, "QrNumeric without a symbolic");
  }
  auto& im = *m_;
  const auto& d = *im.d;
  if (values.size() != qr_ux(d.pattern.nnz())) {
    return qr_error(Status::invalid,
                    std::format("values has {} entries, the pattern {}",
                                values.size(),
                                d.pattern.nnz()));
  }
  im.factored = false;
  im.condest = -1.0;
  const bool prof = d.opts.profile;
  const auto t0 = prof ? QrClock::now() : QrClock::time_point {};
  for (std::size_t q = 0; q < values.size(); ++q) {
    if (!std::isfinite(values[q])) {
      Index col = 0;
      while (std::cmp_less_equal(d.pattern.col_ptr[col + 1], q)) {
        ++col;
      }
      return qr_error(Status::invalid_value,
                      std::format("non-finite value in column {}", col),
                      col);
    }
  }
  std::ranges::copy(values, im.a.begin());
  // max column norm of M (columns of A, or rows of A when wide)
  double cmax = 0.0;
  for (Index k = 0; k < d.ni; ++k) {
    double scale = 0.0;
    for (Index q = d.c_ptr[k]; q < d.c_ptr[k + 1]; ++q) {
      scale = std::max(scale, std::abs(im.a[d.c_slot[q]]));
    }
    if (scale == 0.0) {
      continue;
    }
    double ss = 0.0;
    for (Index q = d.c_ptr[k]; q < d.c_ptr[k + 1]; ++q) {
      const double t = im.a[d.c_slot[q]] / scale;
      ss += t * t;
    }
    cmax = std::max(cmax, scale * std::sqrt(ss));
  }
  im.stats.max_col_norm = cmax;
  const double tol = d.opts.rank_tolerance < 0.0
      ? 20.0 * static_cast<double>(d.mi + d.ni) * k_qr_eps * cmax
      : d.opts.rank_tolerance;
  im.stats.rank_tolerance = tol;
  im.stats.rotations = 0;
  if (d.opts.kernel == QrKernel::householder) {
    im.dropped2 = 0.0;
    im.householder_factor(tol);
  } else {
    im.dropped2 = 0.0;
    im.givens_factor();
  }
  im.rank_and_merge(tol);
  im.factored = true;
  ++im.stats.factors;
  if (prof) {
    im.stats.factor_seconds +=
        std::chrono::duration<double>(QrClock::now() - t0).count();
  }
  return {};
}

namespace
{

[[nodiscard]] Expected<> check_solve_args(const QrSymbolic::Data& d,
                                          bool factored,
                                          Index rank,
                                          std::span<const double> b,
                                          std::span<double> x,
                                          std::span<const Index> dead_user)
{
  if (!factored) {
    return qr_error(Status::invalid, "solve before a successful factor");
  }
  if (b.size() != qr_ux(d.pattern.m) || x.size() != qr_ux(d.pattern.n)) {
    return qr_error(Status::invalid,
                    std::format("b must have m = {} and x n = {} entries",
                                d.pattern.m,
                                d.pattern.n));
  }
  if (rank < d.ni && d.opts.rank_policy == QrRankPolicy::report) {
    return qr_error(
        Status::singular,
        std::format("rank deficient: estimated rank {} of {} ({} {})",
                    rank,
                    d.ni,
                    d.transposed ? "dependent row" : "dependent column",
                    dead_user.empty() ? -1 : dead_user.front()),
        d.transposed || dead_user.empty() ? -1 : dead_user.front());
  }
  return {};
}

}  // namespace

Expected<LsqReport> QrNumeric::solve(std::span<const double> b,
                                     std::span<double> x)
{
  if (!m_) {
    return qr_error(Status::invalid, "QrNumeric without a symbolic");
  }
  auto& im = *m_;
  const auto& d = *im.d;
  if (d.opts.kernel != QrKernel::householder) {
    return solve_csne(b, x);
  }
  if (auto ok =
          check_solve_args(d, im.factored, im.rank, b, x, im.dead_user.std());
      !ok)
  {
    return std::unexpected(ok.error());
  }
  const bool prof = d.opts.profile;
  const auto t0 = prof ? QrClock::now() : QrClock::time_point {};
  auto& y = im.y;
  auto& z = im.z;
  if (!d.transposed) {
    // c = Q^T b; rows of M are rows of A
    for (Index i = 0; i < d.m2; ++i) {
      y[i] = i < d.mi ? b[qr_ux(i)] : 0.0;
    }
    for (Index k = 0; k < d.ni; ++k) {
      im.apply_h(y, k);
    }
    for (Index k = 0; k < d.ni; ++k) {
      z[k] = y[d.piv[k]];
    }
    for (const auto& g : im.rots) {
      const double zk = z[g.keep];
      const double zd = z[g.dead];
      z[g.keep] = (g.c * zk) + (g.s * zd);
      z[g.dead] = (g.c * zd) - (g.s * zk);
    }
    im.back_solve(z);
    for (Index k = 0; k < d.ni; ++k) {
      x[qr_ux(d.col_perm[k])] = z[k];
    }
  } else {
    // A x = b, M = A^T P: R^T z = P^T b, x = Q [z; 0]
    for (Index k = 0; k < d.ni; ++k) {
      z[k] = b[qr_ux(d.col_perm[k])];
    }
    im.forward_solve(z);
    std::fill(y.begin(), y.begin() + d.m2, 0.0);
    for (Index k = 0; k < d.ni; ++k) {
      y[d.piv[k]] = z[k];
    }
    for (const auto& g : std::views::reverse(im.rots)) {
      const double uk = y[d.piv[g.keep]];
      const double ud = y[d.piv[g.dead]];
      y[d.piv[g.keep]] = (g.c * uk) - (g.s * ud);
      y[d.piv[g.dead]] = (g.s * uk) + (g.c * ud);
    }
    for (Index k = d.ni - 1; k >= 0; --k) {
      im.apply_h(y, k);
    }
    for (Index i = 0; i < d.mi; ++i) {
      x[qr_ux(i)] = y[i];
    }
  }
  LsqReport rep;
  rep.rank = im.rank;
  rep.used_q = true;
  rep.accurate = true;
  rep.kappa = im.condest;
  const auto [rn, nr] = im.residuals(b, x);
  rep.residual_norm = rn;
  rep.normal_residual = nr;
  ++im.stats.solves;
  if (prof) {
    im.stats.solve_seconds +=
        std::chrono::duration<double>(QrClock::now() - t0).count();
  }
  return rep;
}

Expected<LsqReport> QrNumeric::solve_csne(std::span<const double> b,
                                          std::span<double> x)
{
  if (!m_) {
    return qr_error(Status::invalid, "QrNumeric without a symbolic");
  }
  auto& im = *m_;
  const auto& d = *im.d;
  if (auto ok =
          check_solve_args(d, im.factored, im.rank, b, x, im.dead_user.std());
      !ok)
  {
    return std::unexpected(ok.error());
  }
  const bool prof = d.opts.profile;
  const auto t0 = prof ? QrClock::now() : QrClock::time_point {};
  auto& z = im.z;
  auto& w = im.w;
  const auto xs = [&](Index k) -> double& { return x[qr_ux(d.col_perm[k])]; };
  LsqReport rep;
  rep.rank = im.rank;
  rep.used_q = false;
  double corr = 0.0;
  if (!d.transposed) {
    // R^T R z = M^T b, then z += (R^T R)^-1 M^T (b - M z)
    im.mt_times(b, z);
    im.forward_solve(z);
    im.back_solve(z);
    for (Index k = 0; k < d.ni; ++k) {
      xs(k) = z[k];
    }
    for (std::int32_t step = 0; step < d.opts.csne_steps; ++step) {
      (void)im.residuals(b, x);
      for (Index k = 0; k < d.ni; ++k) {
        w[k] = im.atr[d.col_perm[k]];
      }
      im.forward_solve(w);
      im.back_solve(w);
      double dn = 0.0;
      double xn = 0.0;
      for (Index k = 0; k < d.ni; ++k) {
        z[k] += w[k];
        xs(k) = z[k];
        dn = std::max(dn, std::abs(w[k]));
        xn = std::max(xn, std::abs(z[k]));
      }
      corr = xn > 0.0 ? dn / xn : dn;
      ++rep.refine_steps;
    }
  } else {
    // minimum norm, seminormal equations of the second kind: x = M z,
    // R^T R z = P^T b; corrections on the residual of the kept rows
    for (Index k = 0; k < d.ni; ++k) {
      z[k] = b[qr_ux(d.col_perm[k])];
    }
    im.forward_solve(z);
    im.back_solve(z);
    im.m_times(z, x);
    for (std::int32_t step = 0; step < d.opts.csne_steps; ++step) {
      (void)im.residuals(b, x);
      for (Index k = 0; k < d.ni; ++k) {
        w[k] = im.res[d.col_perm[k]];
      }
      im.forward_solve(w);
      im.back_solve(w);
      for (Index k = 0; k < d.ni; ++k) {
        z[k] += w[k];
      }
      // x = M z, and the size of the change M w
      double dn = 0.0;
      double xn = 0.0;
      im.m_times(w, std::span<double>(im.y.data(), qr_ux(d.mi)));
      im.m_times(z, x);
      for (Index i = 0; i < d.mi; ++i) {
        dn = std::max(dn, std::abs(im.y[i]));
        xn = std::max(xn, std::abs(x[qr_ux(i)]));
      }
      corr = xn > 0.0 ? dn / xn : dn;
      ++rep.refine_steps;
    }
  }
  if (im.condest < 0.0) {
    im.condest = im.estimate_condest();
    im.stats.last_condest = im.condest;
  }
  rep.kappa = im.condest;
  rep.correction = corr;
  // Björck (1987): each correction contracts the error by about
  // c u κ^2, so the corrected solution is as accurate as a stable solve
  // while u κ^2 stays well below 1; the correction size is reported
  rep.accurate = k_qr_eps * im.condest * im.condest <= d.opts.csne_limit;
  const auto [rn, nr] = im.residuals(b, x);
  rep.residual_norm = rn;
  rep.normal_residual = nr;
  ++im.stats.solves;
  ++im.stats.csne_solves;
  if (prof) {
    im.stats.solve_seconds +=
        std::chrono::duration<double>(QrClock::now() - t0).count();
  }
  return rep;
}

Expected<double> QrNumeric::condest()
{
  if (!m_ || !m_->factored) {
    return qr_error(Status::invalid, "condest before a successful factor");
  }
  if (m_->condest < 0.0) {
    m_->condest = m_->estimate_condest();
    m_->stats.last_condest = m_->condest;
  }
  return m_->condest;
}

bool QrNumeric::factored() const noexcept
{
  return m_ && m_->factored;
}
Index QrNumeric::rank() const noexcept
{
  return m_ ? m_->rank : 0;
}
std::span<const Index> QrNumeric::dead_columns() const noexcept
{
  return m_ ? m_->dead_user.std() : std::span<const Index> {};
}
std::span<const double> QrNumeric::r_values() const noexcept
{
  return m_ ? m_->r.std() : std::span<const double> {};
}

Expected<> QrNumeric::apply_q(std::span<double> y, bool transpose)
{
  if (!m_ || !m_->factored) {
    return qr_error(Status::invalid, "apply_q before a successful factor");
  }
  const auto& d = *m_->d;
  if (d.opts.kernel != QrKernel::householder) {
    return qr_error(Status::unavailable, "the givens kernel keeps no Q");
  }
  if (y.size() != qr_ux(d.m2)) {
    return qr_error(Status::invalid,
                    std::format("y must have {} entries", d.m2));
  }
  auto& t = m_->y;
  std::ranges::copy(y, t.begin());
  if (transpose) {
    for (Index k = 0; k < d.ni; ++k) {
      m_->apply_h(t, k);
    }
  } else {
    for (Index k = d.ni - 1; k >= 0; --k) {
      m_->apply_h(t, k);
    }
  }
  std::copy(t.begin(), t.begin() + d.m2, y.begin());
  return {};
}

const QrStats& QrNumeric::stats() const noexcept
{
  static const QrStats none {};
  return m_ ? m_->stats : none;
}

std::size_t QrNumeric::memory_bytes() const noexcept
{
  if (!m_) {
    return 0;
  }
  const auto& im = *m_;
  return sizeof(Impl) + vec_bytes(im.a) + vec_bytes(im.r) + vec_bytes(im.rt)
      + vec_bytes(im.v) + vec_bytes(im.beta) + vec_bytes(im.x)
      + vec_bytes(im.dead) + vec_bytes(im.dead_user) + vec_bytes(im.y)
      + vec_bytes(im.z) + vec_bytes(im.w) + vec_bytes(im.res)
      + vec_bytes(im.atr) + (im.rots.capacity() * sizeof(Impl::Rot));
}

const QrSymbolicPtr& QrNumeric::symbolic() const noexcept
{
  static const QrSymbolicPtr none {};
  return m_ ? m_->sym : none;
}

}  // namespace gtlu
