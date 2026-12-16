// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      low_rank.cpp
 * @brief     Sherman–Morrison–Woodbury solves of A + U V^T on A's factors
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Written from the literature (no code taken from any other solver):
 * Woodbury 1950 and Hager, SIAM Review 31(2), 1989 for the identity and
 * its numerical use; Alsaç, Stott and Tinney, IEEE PAS-102(5), 1983 for
 * the compensation view of a branch outage; Wood and Wollenberg (ch. 11)
 * for the LODF; Skeel, Math. Comp. 35, 1980 for the componentwise
 * condition behind the singularity test; Hager 1984 / Higham, ACM TOMS
 * 14, 1988 for the 1-norm estimate; Oettli and Prager 1964 for the
 * backward error.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include <gtlu/low_rank.hpp>
#include <gtlu/multi_rhs.hpp>
#include <gtlu/sparse_lu.hpp>

#include "multi_rhs_detail.hpp"

namespace gtlu
{

namespace
{
/// Entry (i, j) of a row-major r x r capacitance-size array.
[[nodiscard]] constexpr std::size_t cidx(Index i, Index j, Index r) noexcept
{
  return (static_cast<std::size_t>(i) * static_cast<std::size_t>(r))
      + static_cast<std::size_t>(j);
}
constexpr std::size_t k_cap2 = static_cast<std::size_t>(k_max_update_rank)
    * static_cast<std::size_t>(k_max_update_rank);

constexpr double k_inf = std::numeric_limits<double>::infinity();

[[nodiscard]] Error lr_error(Status st, std::string message)
{
  return Error {.status = st, .message = std::move(message)};
}

[[nodiscard]] std::ptrdiff_t at(Index i, Index c, Index n) noexcept
{
  return static_cast<std::ptrdiff_t>(i)
      + (static_cast<std::ptrdiff_t>(c) * static_cast<std::ptrdiff_t>(n));
}

/// op(A)^-1 for the r columns of `x` (n x r, in place), through the
/// sparse right-hand-side path when the columns are mostly zero (a
/// branch incidence vector: 2 entries), else the dense block.
void solve_columns(const detail::MrhsPlan& plan,
                   detail::MrhsLane& lane,
                   std::vector<double>& x,
                   Index r,
                   bool transpose)
{
  const Index n = plan.f.n;
  Index nnz = 0;
  for (const double v : x) {
    nnz += v != 0.0 ? 1 : 0;
  }
  if (static_cast<std::int64_t>(nnz) * 8 > static_cast<std::int64_t>(n) * r) {
    detail::dense_block(plan, lane, x.data(), r, n, transpose);
    return;
  }
  lane.in_ptr.clear();
  lane.in_row.clear();
  lane.in_val.clear();
  lane.in_ptr.push_back(0);
  for (Index c = 0; c < r; ++c) {
    for (Index i = 0; i < n; ++i) {
      const double v = x[static_cast<std::size_t>(at(i, c, n))];
      if (v != 0.0) {
        lane.in_row.push_back(i);
        lane.in_val.push_back(v);
      }
    }
    lane.in_ptr.push_back(lane.in_row.size());
  }
  const SparseColumns rhs {
      .cols = r,
      .col_ptr = std::span<const Index>(lane.in_ptr.data(),
                                        static_cast<std::size_t>(r) + 1),
      .row_idx = std::span<const Index>(
          lane.in_row.data(), static_cast<std::size_t>(lane.in_row.size())),
      .values = lane.in_val,
  };
  detail::sparse_block(plan,
                       lane,
                       rhs,
                       0,
                       r,
                       transpose,
                       detail::SparseOutput {.x = x.data(), .ld = n});
}

}  // namespace

LowRankUpdate::LowRankUpdate() noexcept = default;
LowRankUpdate::LowRankUpdate(LowRankUpdate&&) noexcept = default;
LowRankUpdate& LowRankUpdate::operator=(LowRankUpdate&&) noexcept = default;
LowRankUpdate::~LowRankUpdate() = default;

Expected<LowRankUpdate> MultiSolver::prepare_update(std::span<const double> u,
                                                    std::span<const double> v,
                                                    Index r) const
{
  return prepare_update(u, v, r, LowRankOptions {});
}

Expected<LowRankUpdate> MultiSolver::prepare_update(
    std::span<const double> u,
    std::span<const double> v,
    Index r,
    const LowRankOptions& opts) const
{
  LowRankUpdate up;
  if (auto ok = prepare_update_into(up, u, v, r, opts); !ok) {
    return std::unexpected(ok.error());
  }
  return up;
}

Expected<> MultiSolver::prepare_update_into(LowRankUpdate& up,
                                            std::span<const double> u,
                                            std::span<const double> v,
                                            Index r,
                                            const LowRankOptions& opts) const
{
  const Index n = this->n();
  const auto nr = static_cast<std::size_t>(std::max<Index>(n, 0))
      * static_cast<std::size_t>(std::max<Index>(r, 0));
  if (r < 1 || r > k_max_update_rank || u.size() < nr || v.size() < nr) {
    return std::unexpected(lr_error(
        Status::invalid,
        std::format("low-rank update: rank {} (1..{}) with U, V of n x r "
                    "({} values) needed",
                    r,
                    k_max_update_rank,
                    nr)));
  }
  for (std::size_t i = 0; i < nr; ++i) {
    if (!std::isfinite(u[i]) || !std::isfinite(v[i])) {
      return std::unexpected(lr_error(
          Status::invalid_value, "low-rank update: a NaN / Inf in U or V"));
    }
  }
  try {
    up.m_u_.assign(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(nr));
    up.m_v_.assign(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(nr));
  } catch (const std::bad_alloc&) {
    return std::unexpected(
        lr_error(Status::out_of_memory, "low-rank update: U, V copies"));
  }
  return finish_update(up, r, opts);
}

Expected<> MultiSolver::finish_update(LowRankUpdate& up,
                                      Index r,
                                      const LowRankOptions& opts) const
{
  up.m_plan_.reset();  // invalid until complete
  if (!m_plan_ || !detail::plan_current(*m_plan_)) {
    return std::unexpected(lr_error(
        Status::invalid,
        "low-rank update: the solver's factors are missing or stale (factor, "
        "then build the MultiSolver or call one of its solves)"));
  }
  const Index n = m_plan_->f.n;
  if (!(opts.singular_tol >= 0.0) || !std::isfinite(opts.singular_tol)
      || opts.refine_steps < 0
      || (!opts.values.empty()
          && std::cmp_not_equal(opts.values.size(),
                                m_lu_->symbolic()->pattern().nnz())))
  {
    return std::unexpected(lr_error(
        Status::invalid,
        "low-rank update: singular_tol must be finite >= 0, refine_steps >= "
        "0, values empty or nnz long"));
  }
  const auto nr = static_cast<std::size_t>(n) * static_cast<std::size_t>(r);
  try {
    up.m_z_.assign(up.m_u_.begin(), up.m_u_.end());
    up.m_y_.clear();  // A^-T V: on the first transpose solve
    if (!up.m_lane_) {
      up.m_lane_ = std::make_unique<detail::MrhsLane>();
    }
    up.m_lane_->reserve(n, detail::block_width_for(r));
    up.m_lane_->in_ptr.reserve(r + 1);
    up.m_lane_->in_row.reserve(static_cast<Index>(nr));
    up.m_lane_->in_val.reserve(nr);
    up.m_b_.resize(static_cast<std::size_t>(n));
    if (!opts.values.empty()) {
      up.m_r0_.resize(static_cast<std::size_t>(n));
      up.m_den_.resize(static_cast<std::size_t>(n));
      up.m_xp_.resize(static_cast<std::size_t>(n));
    }
  } catch (const std::bad_alloc&) {
    return std::unexpected(
        lr_error(Status::out_of_memory, "low-rank update: workspace"));
  }
  up.m_generation_ = m_plan_->generation;
  up.m_n_ = n;
  up.m_r_ = r;
  up.m_opts_ = opts;
  // Z = A^-1 U (r solves, one traversal)
  solve_columns(*m_plan_, *up.m_lane_, up.m_z_, r, /*transpose=*/false);
  // C = I + V^T Z and the magnitudes it is computed from, S = I + |V|^T|Z|
  std::array<double, k_cap2> c {};
  std::array<double, k_cap2> s {};
  for (Index i = 0; i < r; ++i) {
    for (Index j = 0; j < r; ++j) {
      double acc = i == j ? 1.0 : 0.0;
      double mag = i == j ? 1.0 : 0.0;
      for (Index k = 0; k < n; ++k) {
        const double vk = up.m_v_[static_cast<std::size_t>(at(k, i, n))];
        const double zk = up.m_z_[static_cast<std::size_t>(at(k, j, n))];
        acc += vk * zk;
        mag += std::abs(vk) * std::abs(zk);
      }
      c[cidx(i, j, r)] = acc;
      s[cidx(i, j, r)] = mag;
    }
  }
  // ‖C‖1 before the LU overwrites it
  double c_norm1 = 0.0;
  for (Index j = 0; j < r; ++j) {
    double col = 0.0;
    for (Index i = 0; i < r; ++i) {
      col += std::abs(c[cidx(i, j, r)]);
    }
    c_norm1 = std::max(c_norm1, col);
  }
  // LU with partial pivoting of C (row-major, in place)
  auto& lu = up.m_lu_;
  lu = c;
  bool singular = false;
  for (Index k = 0; k < r; ++k) {
    Index p = k;
    for (Index i = k + 1; i < r; ++i) {
      if (std::abs(lu[cidx(i, k, r)]) > std::abs(lu[cidx(p, k, r)])) {
        p = i;
      }
    }
    up.m_piv_[static_cast<std::size_t>(k)] = p;
    if (p != k) {
      for (Index j = 0; j < r; ++j) {
        std::swap(lu[cidx(k, j, r)], lu[cidx(p, j, r)]);
      }
    }
    const double piv = lu[cidx(k, k, r)];
    if (piv == 0.0 || !std::isfinite(piv)) {
      singular = true;
      break;
    }
    for (Index i = k + 1; i < r; ++i) {
      const double m = lu[cidx(i, k, r)] / piv;
      lu[cidx(i, k, r)] = m;
      for (Index j = k + 1; j < r; ++j) {
        lu[cidx(i, j, r)] -= m * lu[cidx(k, j, r)];
      }
    }
  }
  if (singular) {
    up.m_status_ = Status::singular;
    up.m_rcond_ = 0.0;
    up.m_cond_ = k_inf;
    up.m_plan_ = m_plan_;
    return {};
  }
  // C^-1 column by column, then Skeel's ‖ |C^-1| S ‖_inf and κ1(C)
  for (Index j = 0; j < r; ++j) {
    std::array<double, k_max_update_rank> e {};
    e[static_cast<std::size_t>(j)] = 1.0;
    up.c_solve(e.data(), /*transpose=*/false);
    for (Index i = 0; i < r; ++i) {
      up.m_cinv_[cidx(i, j, r)] = e[static_cast<std::size_t>(i)];
    }
  }
  double skeel = 0.0;
  double cinv_norm1 = 0.0;
  for (Index i = 0; i < r; ++i) {
    double row = 0.0;
    for (Index j = 0; j < r; ++j) {
      double acc = 0.0;
      for (Index k = 0; k < r; ++k) {
        acc += std::abs(up.m_cinv_[cidx(i, k, r)]) * s[cidx(k, j, r)];
      }
      row += acc;
    }
    skeel = std::max(skeel, row);
  }
  for (Index j = 0; j < r; ++j) {
    double col = 0.0;
    for (Index i = 0; i < r; ++i) {
      col += std::abs(up.m_cinv_[cidx(i, j, r)]);
    }
    cinv_norm1 = std::max(cinv_norm1, col);
  }
  up.m_rcond_ = std::isfinite(skeel) && skeel > 0.0 ? 1.0 / skeel : 0.0;
  up.m_cond_ = c_norm1 * cinv_norm1;
  if (!std::isfinite(up.m_cond_)) {
    up.m_cond_ = k_inf;
  }
  up.m_status_ =
      up.m_rcond_ <= opts.singular_tol ? Status::singular : Status::ok;
  up.m_plan_ = m_plan_;
  return {};
}

Expected<LowRankUpdate> Numeric::prepare_update(std::span<const double> u,
                                                std::span<const double> v,
                                                Index r) const
{
  return prepare_update(u, v, r, LowRankOptions {});
}

Expected<LowRankUpdate> Numeric::prepare_update(
    std::span<const double> u,
    std::span<const double> v,
    Index r,
    const LowRankOptions& opts) const
{
  const MultiSolver solver(*this);
  return solver.prepare_update(u, v, r, opts);
}

void LowRankUpdate::c_solve(double* t, bool transpose) const noexcept
{
  const Index r = m_r_;
  const auto& lu = m_lu_;
  const auto el = [&](Index i, Index j) { return lu[cidx(i, j, r)]; };
  if (!transpose) {
    // P C = L U: t = P t, L y = t, U s = y
    for (Index k = 0; k < r; ++k) {
      std::swap(t[k], t[m_piv_[static_cast<std::size_t>(k)]]);
    }
    for (Index i = 1; i < r; ++i) {
      for (Index j = 0; j < i; ++j) {
        t[i] -= el(i, j) * t[j];
      }
    }
    for (Index i = r; i-- > 0;) {
      for (Index j = i + 1; j < r; ++j) {
        t[i] -= el(i, j) * t[j];
      }
      t[i] /= el(i, i);
    }
    return;
  }
  // C^T = U^T L^T P: U^T y = t, L^T w = y, s = P^T w
  for (Index i = 0; i < r; ++i) {
    for (Index j = 0; j < i; ++j) {
      t[i] -= el(j, i) * t[j];
    }
    t[i] /= el(i, i);
  }
  for (Index i = r; i-- > 0;) {
    for (Index j = i + 1; j < r; ++j) {
      t[i] -= el(j, i) * t[j];
    }
  }
  for (Index k = r; k-- > 0;) {
    std::swap(t[k], t[m_piv_[static_cast<std::size_t>(k)]]);
  }
}

Expected<> LowRankUpdate::check_current() const
{
  if (!m_plan_) {
    return std::unexpected(
        lr_error(Status::invalid, "low-rank update: moved-from"));
  }
  if (!detail::plan_current(*m_plan_) || m_plan_->generation != m_generation_) {
    return std::unexpected(lr_error(
        Status::invalid,
        "low-rank update: the base LU was refactored since prepare_update "
        "(stale)"));
  }
  if (m_status_ != Status::ok) {
    return std::unexpected(lr_error(
        m_status_,
        std::format("low-rank update: A + U V^T is singular to working "
                    "precision (capacitance rcond {:.3g} <= {:.3g}, cond1 "
                    "{:.3g}); an outage that islands the network",
                    m_rcond_,
                    m_opts_.singular_tol,
                    m_cond_)));
  }
  return {};
}

void LowRankUpdate::apply_correction(const double* x0,
                                     double* x,
                                     bool transpose) const noexcept
{
  // A: x = x0 − Z C^-1 (V^T x0);  A^T: x = y0 − Y C^-T (U^T y0)
  const Index n = m_n_;
  const Index r = m_r_;
  const std::vector<double>& w = transpose ? m_u_ : m_v_;
  const std::vector<double>& z = transpose ? m_y_ : m_z_;
  std::array<double, k_max_update_rank> t {};
  for (Index c = 0; c < r; ++c) {
    double acc = 0.0;
    const double* wc = w.data() + at(0, c, n);
    for (Index i = 0; i < n; ++i) {
      acc += wc[i] * x0[i];
    }
    t[static_cast<std::size_t>(c)] = acc;
  }
  c_solve(t.data(), transpose);
  for (Index i = 0; i < n; ++i) {
    double acc = x0[i];
    for (Index c = 0; c < r; ++c) {
      acc -= z[static_cast<std::size_t>(at(i, c, n))]
          * t[static_cast<std::size_t>(c)];
    }
    x[i] = acc;
  }
}

Expected<> LowRankUpdate::ensure_transpose()
{
  if (!m_y_.empty()) {
    return {};
  }
  try {
    m_y_ = m_v_;
    solve_columns(*m_plan_, *m_lane_, m_y_, m_r_, /*transpose=*/true);
  } catch (const std::bad_alloc&) {
    m_y_.clear();
    return std::unexpected(
        lr_error(Status::out_of_memory, "low-rank update: A^-T V workspace"));
  }
  return {};
}

namespace
{
/// berr of x for op(A + U V^T) x = b: r = b − op(A) x − W (Y^T x) with
/// (W, Y) = (U, V) for A and (V, U) for A^T; den = |op(A)||x| +
/// |W|(|Y|^T|x|) + |b|; max_i |r_i| / den_i (Oettli–Prager on the bound
/// |A'| <= |A| + |U||V|^T).
double update_berr(const Pattern& p,
                   const double* a,
                   const std::vector<double>& wm,
                   const std::vector<double>& ym,
                   Index rank,
                   const double* x,
                   const double* b,
                   double* r,
                   double* den,
                   bool transpose) noexcept
{
  const Index n = p.n;
  const Index* col_ptr = p.col_ptr.data();
  const Index* row_idx = p.row_idx.data();
  if (transpose) {
    for (Index j = 0; j < n; ++j) {
      double acc = b[j];
      double mag = std::abs(b[j]);
      for (Index q = col_ptr[j]; q < col_ptr[j + 1]; ++q) {
        const double xi = x[row_idx[q]];
        acc -= a[q] * xi;
        mag += std::abs(a[q]) * std::abs(xi);
      }
      r[j] = acc;
      den[j] = mag;
    }
  } else {
    for (Index i = 0; i < n; ++i) {
      r[i] = b[i];
      den[i] = std::abs(b[i]);
    }
    for (Index j = 0; j < n; ++j) {
      const double xj = x[j];
      for (Index q = col_ptr[j]; q < col_ptr[j + 1]; ++q) {
        r[row_idx[q]] -= a[q] * xj;
        den[row_idx[q]] += std::abs(a[q]) * std::abs(xj);
      }
    }
  }
  for (Index c = 0; c < rank; ++c) {
    const double* yc = ym.data() + at(0, c, n);
    const double* wc = wm.data() + at(0, c, n);
    double t = 0.0;
    double tm = 0.0;
    for (Index i = 0; i < n; ++i) {
      t += yc[i] * x[i];
      tm += std::abs(yc[i]) * std::abs(x[i]);
    }
    for (Index i = 0; i < n; ++i) {
      r[i] -= wc[i] * t;
      den[i] += std::abs(wc[i]) * tm;
    }
  }
  double berr = 0.0;
  for (Index i = 0; i < n; ++i) {
    const double ri = std::abs(r[i]);
    if (ri == 0.0 && den[i] == 0.0) {
      continue;
    }
    const double q = ri / den[i];
    if (!std::isfinite(q)) {
      return k_inf;
    }
    berr = std::max(berr, q);
  }
  return berr;
}
}  // namespace

Expected<UpdateSolveInfo> LowRankUpdate::solve(std::span<const double> b,
                                               std::span<double> x)
{
  return solve_impl(b, x, /*transpose=*/false);
}

Expected<UpdateSolveInfo> LowRankUpdate::solve_transpose(
    std::span<const double> b, std::span<double> x)
{
  return solve_impl(b, x, /*transpose=*/true);
}

Expected<UpdateSolveInfo> LowRankUpdate::solve_impl(std::span<const double> b,
                                                    std::span<double> x,
                                                    bool transpose)
{
  if (auto ok = check_current(); !ok) {
    return std::unexpected(ok.error());
  }
  const Index n = m_n_;
  if (std::cmp_less(b.size(), n) || std::cmp_less(x.size(), n)) {
    return std::unexpected(
        lr_error(Status::invalid, "low-rank update: b and x need n values"));
  }
  if (transpose) {
    if (auto ok = ensure_transpose(); !ok) {
      return std::unexpected(ok.error());
    }
  }
  const auto& plan = *m_plan_;
  // b may alias x: keep a copy
  std::copy_n(b.data(), n, m_b_.data());
  const double* bb = m_b_.data();
  double* xx = x.data();
  const auto plain = [&](double* v)
  {
    detail::dense_block(plan, *m_lane_, v, 1, n, transpose);
    apply_correction(v, v, transpose);
  };
  std::copy_n(bb, n, xx);
  plain(xx);
  UpdateSolveInfo info;
  if (m_opts_.values.empty()) {
    return info;
  }
  const auto& p = plan.lu->symbolic()->pattern();
  const std::vector<double>& wm = transpose ? m_v_ : m_u_;
  const std::vector<double>& ym = transpose ? m_u_ : m_v_;
  const auto berr_of = [&]
  {
    return update_berr(p,
                       m_opts_.values.data(),
                       wm,
                       ym,
                       m_r_,
                       xx,
                       bb,
                       m_r0_.data(),
                       m_den_.data(),
                       transpose);
  };
  double best = berr_of();
  info.berr_initial = best;
  for (std::int32_t it = 0; it < m_opts_.refine_steps; ++it) {
    if (!(best > 0.0)) {
      break;
    }
    std::copy_n(xx, n, m_xp_.data());
    plain(m_r0_.data());  // the correction A'^-1 r, in place
    for (Index i = 0; i < n; ++i) {
      xx[i] += m_r0_[static_cast<std::size_t>(i)];
    }
    const double e = berr_of();
    if (!(e < best)) {
      std::copy_n(m_xp_.data(), n, xx);  // undo: berr never grows
      break;
    }
    best = e;
    ++info.refine_steps;
  }
  info.berr = best;
  return info;
}

Expected<> LowRankUpdate::solve_from_base(std::span<const double> x0,
                                          std::span<double> x) const
{
  if (auto ok = check_current(); !ok) {
    return ok;
  }
  if (std::cmp_less(x0.size(), m_n_) || std::cmp_less(x.size(), m_n_)) {
    return std::unexpected(
        lr_error(Status::invalid, "low-rank update: x0 and x need n values"));
  }
  apply_correction(x0.data(), x.data(), /*transpose=*/false);
  return {};
}

Expected<> LowRankUpdate::solve_transpose_from_base(std::span<const double> y0,
                                                    std::span<double> x)
{
  if (auto ok = check_current(); !ok) {
    return ok;
  }
  if (std::cmp_less(y0.size(), m_n_) || std::cmp_less(x.size(), m_n_)) {
    return std::unexpected(
        lr_error(Status::invalid, "low-rank update: y0 and x need n values"));
  }
  if (auto ok = ensure_transpose(); !ok) {
    return ok;
  }
  apply_correction(y0.data(), x.data(), /*transpose=*/true);
  return {};
}

Expected<double> LowRankUpdate::condest()
{
  if (m_status_ == Status::singular && m_plan_) {
    return k_inf;
  }
  if (auto ok = check_current(); !ok) {
    return std::unexpected(ok.error());
  }
  if (m_opts_.values.empty()) {
    return std::unexpected(
        lr_error(Status::invalid,
                 "low-rank update: condest needs LowRankOptions::values"));
  }
  if (auto ok = ensure_transpose(); !ok) {
    return std::unexpected(ok.error());
  }
  const Index n = m_n_;
  if (n == 0) {
    return 0.0;
  }
  const auto& p = m_plan_->lu->symbolic()->pattern();
  const double* a = m_opts_.values.data();
  // ‖A + U V^T‖1: columns j with V(j, :) = 0 are A's; the others are
  // assembled densely (U V(j, :)^T + A(:, j)), O(n r) each
  double anorm = 0.0;
  std::vector<double> col(static_cast<std::size_t>(n), 0.0);
  for (Index j = 0; j < n; ++j) {
    bool touched = false;
    for (Index c = 0; c < m_r_; ++c) {
      touched = touched || m_v_[static_cast<std::size_t>(at(j, c, n))] != 0.0;
    }
    double sum = 0.0;
    if (!touched) {
      for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
        sum += std::abs(a[q]);
      }
    } else {
      std::ranges::fill(col, 0.0);
      for (Index c = 0; c < m_r_; ++c) {
        const double vj = m_v_[static_cast<std::size_t>(at(j, c, n))];
        for (Index i = 0; i < n; ++i) {
          col[static_cast<std::size_t>(i)] +=
              m_u_[static_cast<std::size_t>(at(i, c, n))] * vj;
        }
      }
      for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
        col[static_cast<std::size_t>(p.row_idx[q])] += a[q];
      }
      for (const double v : col) {
        sum += std::abs(v);
      }
    }
    anorm = std::max(anorm, sum);
  }
  // Hager's method as refined by Higham on A'^-1 (plain update solves)
  const auto& plan = *m_plan_;
  const auto apply = [&](std::vector<double>& v, bool transpose)
  {
    detail::dense_block(plan, *m_lane_, v.data(), 1, n, transpose);
    apply_correction(v.data(), v.data(), transpose);
  };
  const auto norm1 = [](const std::vector<double>& v)
  {
    double s = 0.0;
    for (const double e : v) {
      s += std::abs(e);
    }
    return s;
  };
  std::vector<double> x(static_cast<std::size_t>(n),
                        1.0 / static_cast<double>(n));
  apply(x, false);
  double est = norm1(x);
  std::vector<double> xi(static_cast<std::size_t>(n), 0.0);
  auto jlast = static_cast<std::size_t>(n);
  for (int it = 0; it < 5; ++it) {
    for (std::size_t i = 0; i < xi.size(); ++i) {
      xi[i] = x[i] >= 0.0 ? 1.0 : -1.0;
    }
    apply(xi, true);
    std::size_t j = 0;
    for (std::size_t i = 1; i < xi.size(); ++i) {
      if (std::abs(xi[i]) > std::abs(xi[j])) {
        j = i;
      }
    }
    if (j == jlast) {
      break;
    }
    jlast = j;
    std::ranges::fill(x, 0.0);
    x[j] = 1.0;
    apply(x, false);
    const double e = norm1(x);
    if (!(e > est)) {
      est = std::max(est, e);
      break;
    }
    est = e;
  }
  // Higham's alternating-sign vector guards against a poor first guess
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double mag = 1.0
        + (n > 1 ? static_cast<double>(i) / static_cast<double>(n - 1) : 0.0);
    x[i] = (i % 2 == 0) ? mag : -mag;
  }
  apply(x, false);
  est = std::max(est, 2.0 * norm1(x) / (3.0 * static_cast<double>(n)));
  return anorm * est;
}

// --------------------------------------------------------------------
// DC network helpers
// --------------------------------------------------------------------

namespace
{
[[nodiscard]] Expected<> check_branches(std::span<const DcBranch> br, Index n)
{
  for (const auto& b : br) {
    if (b.from < -1 || b.from >= n || b.to < -1 || b.to >= n || (b.from == b.to)
        || !std::isfinite(b.b))
    {
      return std::unexpected(lr_error(
          Status::invalid,
          std::format("DC branch ({}, {}, b {}): ends in [-1, {}), distinct, "
                      "finite b",
                      b.from,
                      b.to,
                      b.b,
                      n)));
    }
  }
  return {};
}

[[nodiscard]] Expected<> check_ids(std::span<const Index> ids, Index m)
{
  for (const Index i : ids) {
    if (i < 0 || i >= m) {
      return std::unexpected(
          lr_error(Status::invalid,
                   std::format("DC branch index {} outside [0, {})", i, m)));
    }
  }
  return {};
}

/// The distinct ends (>= 0) of the listed branches and slot_of[bus].
void ends_of(std::span<const DcBranch> br,
             std::span<const Index> ids,
             std::vector<Index>& ends,
             std::vector<Index>& slot_of)
{
  for (const Index l : ids) {
    for (const Index e : {br[static_cast<std::size_t>(l)].from,
                          br[static_cast<std::size_t>(l)].to})
    {
      if (e >= 0 && slot_of[static_cast<std::size_t>(e)] < 0) {
        slot_of[static_cast<std::size_t>(e)] = static_cast<Index>(ends.size());
        ends.push_back(e);
      }
    }
  }
}
}  // namespace

Expected<> prepare_branch_outage_into(const MultiSolver& b_solver,
                                      std::span<const DcBranch> out,
                                      LowRankUpdate& into,
                                      const LowRankOptions& opts)
{
  const Index n = b_solver.n();
  const auto r = static_cast<Index>(out.size());
  if (r < 1 || r > k_max_update_rank) {
    return std::unexpected(lr_error(
        Status::invalid,
        std::format("branch outage: 1..{} branches", k_max_update_rank)));
  }
  if (auto ok = check_branches(out, n); !ok) {
    return ok;
  }
  const auto nr = static_cast<std::size_t>(n) * static_cast<std::size_t>(r);
  try {
    into.m_u_.assign(nr, 0.0);
    into.m_v_.assign(nr, 0.0);
  } catch (const std::bad_alloc&) {
    return std::unexpected(
        lr_error(Status::out_of_memory, "branch outage: U, V"));
  }
  for (Index c = 0; c < r; ++c) {
    const auto& br = out[static_cast<std::size_t>(c)];
    // a = e_from − e_to; B' = B − b a a^T: U = −b a, V = a
    if (br.from >= 0) {
      into.m_v_[static_cast<std::size_t>(at(br.from, c, n))] = 1.0;
      into.m_u_[static_cast<std::size_t>(at(br.from, c, n))] = -br.b;
    }
    if (br.to >= 0) {
      into.m_v_[static_cast<std::size_t>(at(br.to, c, n))] = -1.0;
      into.m_u_[static_cast<std::size_t>(at(br.to, c, n))] = br.b;
    }
  }
  return b_solver.finish_update(into, r, opts);
}

Expected<LowRankUpdate> prepare_branch_outage(const MultiSolver& b_solver,
                                              std::span<const DcBranch> out,
                                              const LowRankOptions& opts)
{
  LowRankUpdate up;
  if (auto ok = prepare_branch_outage_into(b_solver, out, up, opts); !ok) {
    return std::unexpected(ok.error());
  }
  return up;
}

Expected<> lodf(MultiSolver& b_solver,
                std::span<const DcBranch> branches,
                std::span<const Index> outaged,
                std::span<const Index> monitored,
                std::span<double> out,
                std::span<std::uint8_t> islanded,
                std::span<double> rcond,
                double singular_tol)
{
  const Index n = b_solver.n();
  const auto m = static_cast<Index>(branches.size());
  const auto no = outaged.size();
  const auto nm = monitored.size();
  if (auto ok = check_branches(branches, n); !ok) {
    return ok;
  }
  if (auto ok = check_ids(outaged, m); !ok) {
    return ok;
  }
  if (auto ok = check_ids(monitored, m); !ok) {
    return ok;
  }
  if (out.size() < no * nm || islanded.size() < no
      || (!rcond.empty() && rcond.size() < no) || !(singular_tol >= 0.0))
  {
    return std::unexpected(lr_error(
        Status::invalid,
        "lodf: out needs |monitored| x |outaged|, islanded |outaged| values"));
  }
  if (no == 0) {
    return {};
  }
  std::vector<Index> ends;
  std::vector<Index> slot_of(static_cast<std::size_t>(n), -1);
  ends_of(branches, monitored, ends, slot_of);
  ends_of(branches, outaged, ends, slot_of);
  // the right-hand sides a_l
  std::vector<Index> cp {0};
  std::vector<Index> ri;
  std::vector<double> rv;
  for (const Index l : outaged) {
    const auto& br = branches[static_cast<std::size_t>(l)];
    if (br.from >= 0) {
      ri.push_back(br.from);
      rv.push_back(1.0);
    }
    if (br.to >= 0) {
      ri.push_back(br.to);
      rv.push_back(-1.0);
    }
    cp.push_back(static_cast<Index>(ri.size()));
  }
  const SparseColumns rhs {
      .cols = static_cast<Index>(no),
      .col_ptr = cp,
      .row_idx = ri,
      .values = rv,
  };
  const std::size_t ne = ends.size();
  std::vector<double> z(ne * no, 0.0);
  if (ne > 0) {
    if (auto ok = b_solver.selected_entries(rhs, ends, z); !ok) {
      return ok;
    }
  }
  const auto zat = [&](Index bus, std::size_t c)
  {
    return bus < 0
        ? 0.0
        : z[(c * ne)
            + static_cast<std::size_t>(slot_of[static_cast<std::size_t>(bus)])];
  };
  for (std::size_t c = 0; c < no; ++c) {
    const Index l = outaged[c];
    const auto& bl = branches[static_cast<std::size_t>(l)];
    const double zf = zat(bl.from, c);
    const double zt = zat(bl.to, c);
    const double phi = bl.b * (zf - zt);
    const double den = 1.0 - phi;
    const double mag = 1.0 + (std::abs(bl.b) * (std::abs(zf) + std::abs(zt)));
    const double rc = std::abs(den) / mag;
    const bool isl = !(rc > singular_tol);
    islanded[c] = isl ? 1 : 0;
    if (!rcond.empty()) {
      rcond[c] = rc;
    }
    for (std::size_t k = 0; k < nm; ++k) {
      const Index mm = monitored[k];
      double& o = out[(c * nm) + k];
      if (isl) {
        o = std::numeric_limits<double>::quiet_NaN();
      } else if (mm == l) {
        o = -1.0;
      } else {
        const auto& bm = branches[static_cast<std::size_t>(mm)];
        o = bm.b * (zat(bm.from, c) - zat(bm.to, c)) / den;
      }
    }
  }
  return {};
}

Expected<> ptdf(MultiSolver& b_solver,
                std::span<const DcBranch> branches,
                std::span<const Index> monitored,
                std::span<double> out)
{
  const Index n = b_solver.n();
  const auto m = static_cast<Index>(branches.size());
  const auto nm = monitored.size();
  if (auto ok = check_branches(branches, n); !ok) {
    return ok;
  }
  if (auto ok = check_ids(monitored, m); !ok) {
    return ok;
  }
  if (out.size() < nm * static_cast<std::size_t>(n)) {
    return std::unexpected(
        lr_error(Status::invalid, "ptdf: out needs |monitored| x n values"));
  }
  std::vector<Index> ends;
  std::vector<Index> slot_of(static_cast<std::size_t>(n), -1);
  ends_of(branches, monitored, ends, slot_of);
  const std::size_t ne = ends.size();
  std::vector<double> z(ne * static_cast<std::size_t>(n), 0.0);
  std::vector<Index> cols(static_cast<std::size_t>(n));
  for (Index k = 0; k < n; ++k) {
    cols[static_cast<std::size_t>(k)] = k;
  }
  if (ne > 0) {
    if (auto ok = b_solver.selected_inverse_entries(cols, ends, z); !ok) {
      return ok;
    }
  }
  for (Index k = 0; k < n; ++k) {
    const auto kk = static_cast<std::size_t>(k);
    const auto zat = [&](Index bus)
    {
      return bus < 0 ? 0.0
                     : z[(kk * ne)
                         + static_cast<std::size_t>(
                             slot_of[static_cast<std::size_t>(bus)])];
    };
    for (std::size_t t = 0; t < nm; ++t) {
      const auto& bm = branches[static_cast<std::size_t>(monitored[t])];
      out[(kk * nm) + t] = bm.b * (zat(bm.from) - zat(bm.to));
    }
  }
  return {};
}

}  // namespace gtlu
