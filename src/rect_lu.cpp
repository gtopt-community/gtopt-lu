// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      rect_lu.cpp
 * @brief     Rectangular sparse LU with column rejection (rank, basis,
 *            null space) and Peters-Wilkinson least squares
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Written from Gilbert & Peierls (SISSC 9(5), 1988: the depth-first
 * reach of a sparse right-hand side through L gives the topological order
 * of the triangular solve), Peters & Wilkinson (Comput. J. 13(3), 1970)
 * and Björck (1996, §2.5.2).  No code of any other library was used.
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
#include <span>
#include <utility>
#include <vector>

#include <gtlu/index_type.hpp>
#include <gtlu/index_vector.hpp>
#include <gtlu/rect_lu.hpp>
#include <gtlu/rect_pattern.hpp>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_qr.hpp>

namespace gtlu
{

namespace
{

using RluClock = std::chrono::steady_clock;

[[nodiscard]] std::unexpected<Error> rlu_error(Status s,
                                               std::string msg,
                                               Index col = -1)
{
  return std::unexpected(Error {
      .status = s,
      .col = MaybeIdx<LuColTag>::from_raw(col),
      .message = std::move(msg),
  });
}

[[nodiscard]] std::size_t rlu_ux(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

template<class T>
[[nodiscard]] std::size_t rlu_bytes(const IndexVector<T>& v) noexcept
{
  return rlu_ux(v.size()) * sizeof(T);
}

[[nodiscard]] double rlu_norm2(std::span<const double> v) noexcept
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

Expected<RectLuSymbolicPtr> analyze_rect_lu(RectPattern pattern,
                                            const RectLuOptions& opts,
                                            std::span<const Index> priority)
{
  if (auto ok = validate(pattern); !ok) {
    return std::unexpected(ok.error());
  }
  if (std::isnan(opts.threshold_u) || opts.threshold_u <= 0.0
      || opts.threshold_u > 1.0)
  {
    return rlu_error(Status::invalid, "threshold_u must be in (0, 1]");
  }
  if (std::isnan(opts.rank_tolerance)) {
    return rlu_error(Status::invalid, "rank_tolerance is NaN");
  }
  if (opts.refine_steps < 0 || opts.refine_steps > 8) {
    return rlu_error(Status::invalid, "refine_steps must be in [0, 8]");
  }
  IndexVector<Index> order;
  if (!priority.empty()) {
    if (opts.ordering != ColumnOrdering::natural
        || priority.size() != rlu_ux(pattern.n))
    {
      return rlu_error(Status::invalid,
                       "priority needs the natural ordering and n entries");
    }
    IndexVector<char> seen(pattern.n, 0);
    for (const Index j : priority) {
      if (j < 0 || j >= pattern.n || seen[j] != 0) {
        return rlu_error(Status::invalid, "priority is not a permutation");
      }
      seen[j] = 1;
      order.push_back(j);
    }
  } else if (opts.ordering == ColumnOrdering::colamd) {
    order = colamd_order(pattern, opts.colamd);
  } else {
    order.resize(pattern.n);
    std::ranges::iota(order, Index {0});
  }
  return std::make_shared<const RectLuSymbolic>(
      std::move(pattern), opts, std::move(order));
}

struct RectLuNumeric::Impl
{
  RectLuSymbolicPtr sym;
  bool factored {false};
  RectLuStats stats {};
  IndexVector<double> a;
  IndexVector<Index> row_count;  ///< entries per row of A
  // pivots
  IndexVector<Index> pinv;  ///< row -> pivot position, -1 none
  IndexVector<Index> prow;  ///< pivot position -> row
  IndexVector<Index> basis;  ///< pivot position -> column of A
  IndexVector<Index> nonbasic;
  // L by columns (pivot positions), user rows, unit diagonal implicit
  IndexVector<Index> l_ptr, l_row;
  IndexVector<double> l_val;
  // U columns: one per visited column, positions (pivot indices) and
  // values; an accepted column ends with its diagonal
  IndexVector<Index> u_ptr, u_pos;
  IndexVector<double> u_val;
  IndexVector<Index> ucol_of_pivot, ucol_of_rejected;
  // work
  IndexVector<double> x;
  IndexVector<Index> mark;
  IndexVector<Index> touched, reach, stack, stack_pos;
  IndexVector<Index> visited;  ///< pivot positions met by the reach
  Index stamp {0};

  explicit Impl(RectLuSymbolicPtr s)
      : sym(std::move(s))
  {
    const auto& p = sym->pattern();
    a.assign(p.nnz(), 0.0);
    row_count.assign(p.m, 0);
    for (const Index i : p.row_idx) {
      ++row_count[i];
    }
    pinv.assign(p.m, -1);
    x.assign(p.m, 0.0);
    mark.assign(p.m, -1);
  }

  /// reach of column j through L: the pivot positions whose rows are hit,
  /// in topological order (reach is filled in reverse postorder)
  void dfs_reach(Index j)
  {
    const auto& p = sym->pattern();
    reach.clear();
    const Index r = prow.size();
    if (stack_pos.size() < r) {
      stack_pos.resize(r, 0);
    }
    ++stamp;  // `visited` (pivot positions) and `mark` (rows) share it
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index t0 = pinv[p.row_idx[q]];
      if (t0 < 0 || visited[t0] == stamp) {
        continue;
      }
      stack.clear();
      stack.push_back(t0);
      visited[t0] = stamp;
      stack_pos[t0] = l_ptr[t0];
      while (!stack.empty()) {
        const Index t = stack[stack.size() - 1];
        bool pushed = false;
        while (stack_pos[t] < l_ptr[t + 1]) {
          const Index c = pinv[l_row[stack_pos[t]++]];
          if (c >= 0 && visited[c] != stamp) {
            visited[c] = stamp;
            stack_pos[c] = l_ptr[c];
            stack.push_back(c);
            pushed = true;
            break;
          }
        }
        if (!pushed) {
          stack.resize(stack.size() - 1);
          reach.push_back(t);  // postorder
        }
      }
    }
    std::ranges::reverse(reach);
  }

  Expected<> run(std::span<const double> values)
  {
    const auto& p = sym->pattern();
    const auto& o = sym->options();
    const double tol_rel = o.rank_tolerance < 0.0
        ? std::cbrt(std::numeric_limits<double>::epsilon()
                    * std::numeric_limits<double>::epsilon())
        : o.rank_tolerance;
    std::ranges::copy(values, a.begin());
    std::ranges::fill(pinv, Index {-1});
    prow.clear();
    basis.clear();
    nonbasic.clear();
    l_ptr.clear();
    l_ptr.push_back(0);
    l_row.clear();
    l_val.clear();
    u_ptr.clear();
    u_ptr.push_back(0);
    u_pos.clear();
    u_val.clear();
    ucol_of_pivot.clear();
    ucol_of_rejected.clear();
    visited.assign(std::max(std::min(p.m, p.n), Index {1}), 0);
    double amax = 0.0;
    for (const double v : a) {
      amax = std::max(amax, std::abs(v));
    }
    double umax = 0.0;
    double min_ratio = std::numeric_limits<double>::infinity();
    const Index rmax = std::min(p.m, p.n);
    for (const Index j : sym->order()) {
      // the triangular solve L s = a_j, rows of A
      if (!prow.empty()) {
        dfs_reach(j);
      } else {
        reach.clear();
      }
      touched.clear();
      ++stamp;
      const auto touch = [&](Index i)
      {
        if (mark[i] != stamp) {
          mark[i] = stamp;
          touched.push_back(i);
        }
      };
      double cnorm = 0.0;
      for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
        x[p.row_idx[q]] = a[q];
        touch(p.row_idx[q]);
        cnorm = std::max(cnorm, std::abs(a[q]));
      }
      for (const Index t : reach) {
        const double ut = x[prow[t]];
        if (ut == 0.0) {
          continue;
        }
        for (Index s = l_ptr[t]; s < l_ptr[t + 1]; ++s) {
          x[l_row[s]] -= l_val[s] * ut;
          touch(l_row[s]);
        }
      }
      // u (on the pivots) into U, s on the free rows
      for (const Index t : reach) {
        const double ut = x[prow[t]];
        if (ut != 0.0) {
          u_pos.push_back(t);
          u_val.push_back(ut);
          umax = std::max(umax, std::abs(ut));
        }
      }
      double smax = 0.0;
      for (const Index i : touched) {
        if (pinv[i] < 0) {
          smax = std::max(smax, std::abs(x[i]));
        }
      }
      const bool full = prow.size() >= rmax;
      if (full || cnorm == 0.0 || !(smax > tol_rel * cnorm)) {
        ucol_of_rejected.push_back(u_ptr.size() - 1);
        nonbasic.push_back(j);
      } else {
        // threshold partial pivoting, sparsest row among the candidates
        Index pr = -1;
        for (const Index i : touched) {
          if (pinv[i] >= 0 || std::abs(x[i]) < o.threshold_u * smax) {
            continue;
          }
          if (pr == -1 || row_count[i] < row_count[pr]
              || (row_count[i] == row_count[pr]
                  && std::abs(x[i]) > std::abs(x[pr])))
          {
            pr = i;
          }
        }
        const Index k = prow.size();
        const double piv = x[pr];
        pinv[pr] = k;
        prow.push_back(pr);
        basis.push_back(j);
        for (const Index i : touched) {
          if (pinv[i] < 0 && x[i] != 0.0) {
            l_row.push_back(i);
            l_val.push_back(x[i] / piv);
          }
        }
        l_ptr.push_back(l_row.size());
        u_pos.push_back(k);
        u_val.push_back(piv);
        umax = std::max(umax, std::abs(piv));
        min_ratio = std::min(min_ratio, std::abs(piv) / cnorm);
        ucol_of_pivot.push_back(u_ptr.size() - 1);
      }
      u_ptr.push_back(u_pos.size());
      for (const Index i : touched) {
        x[i] = 0.0;
      }
    }
    stats.rank = prow.size();
    stats.rejected = nonbasic.size();
    stats.nnz_l = l_row.size();
    stats.nnz_u = u_pos.size();
    stats.growth = amax > 0.0 ? umax / amax : 1.0;
    stats.min_pivot_ratio = stats.rank > 0 ? min_ratio : -1.0;
    return {};
  }

  /// z (size r, dense) := U1^-1 z
  void u1_solve(IndexVector<double>& z) const
  {
    for (Index k = prow.size() - 1; k >= 0; --k) {
      const Index c = ucol_of_pivot[k];
      const Index e = u_ptr[c + 1] - 1;  // the diagonal
      if (z[k] == 0.0) {
        continue;
      }
      const double zk = z[k] / u_val[e];
      z[k] = zk;
      for (Index s = u_ptr[c]; s < e; ++s) {
        z[u_pos[s]] -= u_val[s] * zk;
      }
    }
  }
};

RectLuNumeric::RectLuNumeric(RectLuSymbolicPtr symbolic)
    : m_(symbolic ? std::make_unique<Impl>(std::move(symbolic)) : nullptr)
{
}
RectLuNumeric::~RectLuNumeric() = default;
RectLuNumeric::RectLuNumeric(RectLuNumeric&&) noexcept = default;
RectLuNumeric& RectLuNumeric::operator=(RectLuNumeric&&) noexcept = default;

Expected<> RectLuNumeric::factor(std::span<const double> values)
{
  if (!m_) {
    return rlu_error(Status::invalid, "RectLuNumeric without a symbolic");
  }
  const auto& p = m_->sym->pattern();
  if (values.size() != rlu_ux(p.nnz())) {
    return rlu_error(
        Status::invalid,
        std::format(
            "values has {} entries, the pattern {}", values.size(), p.nnz()));
  }
  for (Index j = 0; j < p.n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      if (!std::isfinite(values[rlu_ux(q)])) {
        return rlu_error(Status::invalid_value,
                         std::format("non-finite value in column {}", j),
                         j);
      }
    }
  }
  m_->factored = false;
  const bool prof = m_->sym->options().profile;
  const auto t0 = prof ? RluClock::now() : RluClock::time_point {};
  if (auto ok = m_->run(values); !ok) {
    return ok;
  }
  m_->factored = true;
  ++m_->stats.factors;
  if (prof) {
    m_->stats.factor_seconds +=
        std::chrono::duration<double>(RluClock::now() - t0).count();
  }
  return {};
}

bool RectLuNumeric::factored() const noexcept
{
  return m_ && m_->factored;
}
Index RectLuNumeric::rank() const noexcept
{
  return m_ ? m_->prow.size() : 0;
}
std::span<const Index> RectLuNumeric::basis_columns() const noexcept
{
  return m_ ? m_->basis.std() : std::span<const Index> {};
}
std::span<const Index> RectLuNumeric::nonbasic_columns() const noexcept
{
  return m_ ? m_->nonbasic.std() : std::span<const Index> {};
}
std::span<const Index> RectLuNumeric::pivot_rows() const noexcept
{
  return m_ ? m_->prow.std() : std::span<const Index> {};
}
const RectLuStats& RectLuNumeric::stats() const noexcept
{
  static const RectLuStats none {};
  return m_ ? m_->stats : none;
}

Expected<SparseColumns> RectLuNumeric::null_space() const
{
  if (!factored()) {
    return rlu_error(Status::invalid, "null_space before a factor");
  }
  const auto& im = *m_;
  const Index n = im.sym->pattern().n;
  const Index r = im.prow.size();
  SparseColumns out;
  out.rows = n;
  out.cols = im.nonbasic.size();
  out.col_ptr.push_back(0);
  IndexVector<double> z(std::max(r, Index {1}), 0.0);
  std::vector<std::pair<Index, double>> col;
  for (Index t = 0; t < out.cols; ++t) {
    const Index c = im.ucol_of_rejected[t];
    for (Index s = im.u_ptr[c]; s < im.u_ptr[c + 1]; ++s) {
      z[im.u_pos[s]] = im.u_val[s];
    }
    im.u1_solve(z);
    col.clear();
    col.emplace_back(im.nonbasic[t], 1.0);
    for (Index k = 0; k < r; ++k) {
      if (z[k] != 0.0) {
        col.emplace_back(im.basis[k], -z[k]);
        z[k] = 0.0;
      }
    }
    std::ranges::sort(col);
    for (const auto& [i, v] : col) {
      out.row_idx.push_back(i);
      out.values.push_back(v);
    }
    out.col_ptr.push_back(out.row_idx.size());
  }
  return out;
}

Expected<LsqReport> RectLuNumeric::least_squares(std::span<const double> b,
                                                 std::span<double> x)
{
  if (!factored()) {
    return rlu_error(Status::invalid, "least_squares before a factor");
  }
  auto& im = *m_;
  const auto& p = im.sym->pattern();
  if (b.size() != rlu_ux(p.m) || x.size() != rlu_ux(p.n)) {
    return rlu_error(
        Status::invalid,
        std::format("b must have m = {} and x n = {} entries", p.m, p.n));
  }
  const Index r = im.prow.size();
  LsqReport rep;
  rep.rank = r;
  std::ranges::fill(x, 0.0);
  if (r == 0) {
    return rep;
  }
  // L by rows: (pivot position, value), the unit diagonal included
  IndexVector<Index> lr_ptr(p.m + 1, 0);
  for (Index k = 0; k < r; ++k) {
    ++lr_ptr[im.prow[k] + 1];
  }
  for (const Index i : im.l_row) {
    ++lr_ptr[i + 1];
  }
  std::partial_sum(lr_ptr.begin(), lr_ptr.end(), lr_ptr.begin());
  IndexVector<Index> lr_k(lr_ptr[p.m]);
  IndexVector<double> lr_v(lr_ptr[p.m]);
  {
    IndexVector<Index> nx(p.m);
    for (Index i = 0; i < p.m; ++i) {
      nx[i] = lr_ptr[i];
    }
    for (Index k = 0; k < r; ++k) {
      const Index s = nx[im.prow[k]]++;
      lr_k[s] = k;
      lr_v[s] = 1.0;
      for (Index q = im.l_ptr[k]; q < im.l_ptr[k + 1]; ++q) {
        const Index t = nx[im.l_row[q]]++;
        lr_k[t] = k;
        lr_v[t] = im.l_val[q];
      }
    }
  }
  // L^T L by row outer products
  RawPatternBuilder pb(r);
  std::vector<double> contrib;
  for (Index i = 0; i < p.m; ++i) {
    for (Index s = lr_ptr[i]; s < lr_ptr[i + 1]; ++s) {
      for (Index t = lr_ptr[i]; t < lr_ptr[i + 1]; ++t) {
        pb.add(lr_k[s], lr_k[t]);
        contrib.push_back(lr_v[s] * lr_v[t]);
      }
    }
  }
  IndexVector<Index> slot;
  auto gram = pb.finish(slot);
  std::vector<double> gv(rlu_ux(gram.nnz()), 0.0);
  for (Index e = 0; e < slot.size(); ++e) {
    gv[rlu_ux(slot[e])] += contrib[rlu_ux(e)];
  }
  auto gsym = analyze(Backend::builtin, std::move(gram), Options {});
  if (!gsym) {
    return std::unexpected(gsym.error());
  }
  Numeric gnum(*gsym);
  if (auto ok = gnum.factor(gv); !ok) {
    return std::unexpected(ok.error());
  }
  IndexVector<double> rhs(p.m, 0.0);
  IndexVector<double> c(r, 0.0);
  IndexVector<double> dx(p.n, 0.0);
  const auto one_solve = [&](const IndexVector<double>& bb,
                             IndexVector<double>& out) -> Expected<>
  {
    std::ranges::fill(c, 0.0);
    for (Index i = 0; i < p.m; ++i) {
      for (Index s = lr_ptr[i]; s < lr_ptr[i + 1]; ++s) {
        c[lr_k[s]] += lr_v[s] * bb[i];
      }
    }
    if (auto ok = gnum.solve(c.std()); !ok) {
      return ok;
    }
    im.u1_solve(c);
    std::ranges::fill(out, 0.0);
    for (Index k = 0; k < r; ++k) {
      out[im.basis[k]] = c[k];
    }
    return {};
  };
  for (Index i = 0; i < p.m; ++i) {
    rhs[i] = b[rlu_ux(i)];
  }
  if (auto ok = one_solve(rhs, dx); !ok) {
    return std::unexpected(ok.error());
  }
  std::ranges::copy(dx, x.begin());
  const auto residual = [&]
  {
    for (Index i = 0; i < p.m; ++i) {
      rhs[i] = b[rlu_ux(i)];
    }
    for (Index j = 0; j < p.n; ++j) {
      for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
        rhs[p.row_idx[q]] -= im.a[q] * x[rlu_ux(j)];
      }
    }
  };
  for (std::int32_t step = 0; step < im.sym->options().refine_steps; ++step) {
    residual();
    if (auto ok = one_solve(rhs, dx); !ok) {
      return std::unexpected(ok.error());
    }
    double dn = 0.0;
    double xn = 0.0;
    for (Index j = 0; j < p.n; ++j) {
      x[rlu_ux(j)] += dx[j];
      dn = std::max(dn, std::abs(dx[j]));
      xn = std::max(xn, std::abs(x[rlu_ux(j)]));
    }
    rep.correction = xn > 0.0 ? dn / xn : dn;
    ++rep.refine_steps;
  }
  residual();
  rep.residual_norm = rlu_norm2(rhs.std());
  IndexVector<double> atr(p.n, 0.0);
  for (Index j = 0; j < p.n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      atr[j] += im.a[q] * rhs[p.row_idx[q]];
    }
  }
  rep.normal_residual = rlu_norm2(atr.std());
  if (auto k = gnum.condest(gv); k) {
    rep.kappa = *k;
  }
  rep.accurate = true;
  return rep;
}

std::size_t RectLuNumeric::memory_bytes() const noexcept
{
  if (!m_) {
    return 0;
  }
  const auto& im = *m_;
  return sizeof(Impl) + rlu_bytes(im.a) + rlu_bytes(im.row_count)
      + rlu_bytes(im.pinv) + rlu_bytes(im.prow) + rlu_bytes(im.basis)
      + rlu_bytes(im.nonbasic) + rlu_bytes(im.l_ptr) + rlu_bytes(im.l_row)
      + rlu_bytes(im.l_val) + rlu_bytes(im.u_ptr) + rlu_bytes(im.u_pos)
      + rlu_bytes(im.u_val) + rlu_bytes(im.ucol_of_pivot)
      + rlu_bytes(im.ucol_of_rejected) + rlu_bytes(im.x) + rlu_bytes(im.mark)
      + rlu_bytes(im.visited);
}

}  // namespace gtlu
