// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_ldlt_pivot.cpp
 * @brief     Sparse L D L^T with symmetric 1x1 / 2x2 pivoting
 *            (Bunch–Kaufman and rook) and delayed pivots
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Written from the papers, no code of MA57, MUMPS, PARDISO, CHOLMOD or
 * LAPACK sytrf:
 *
 * - J. R. Bunch and L. Kaufman, "Some stable methods for calculating
 *   inertia and solving symmetric linear systems", Math. Comp. 31(137),
 *   163-179, 1977: the pivot tests with alpha;
 * - C. Ashcraft, R. G. Grimes and J. G. Lewis, "Accurate symmetric
 *   indefinite linear equation solvers", SIAM J. Matrix Anal. Appl.
 *   20(2), 513-561, 1998: rook (bounded Bunch–Kaufman) pivoting;
 * - I. S. Duff and J. K. Reid, "The multifrontal solution of indefinite
 *   sparse symmetric linear equations", ACM TOMS 9(3), 302-325, 1983:
 *   the pivot restricted to the candidate's front, a failing one
 *   delayed to the parent front.
 *
 * Method.  The analysis (sparse_chol.cpp) gives a fill-reducing order,
 * its etree and the fundamental supernodes.  The factor is left-looking
 * on a queue of pending nodes in that order: the Schur-complement column
 * of the head node k,
 *
 *   S(:, k) = A(:, k) − Σ_{blocks b pivoted} L(:, b) D_b L(k, b)^T,
 *
 * is formed over the pending rows only (the row of k in L is a linked
 * list through the slots of L), then judged:
 *
 * - Bunch–Kaufman: lambda = max_{i≠k} |s_ik| at row r.  1x1 on k when
 *   |s_kk| >= alpha·lambda or |s_kk|·sigma >= alpha·lambda² (sigma =
 *   max_{i≠r} |s_ir|, column r formed the same way), 1x1 on r when
 *   |s_rr| >= alpha·sigma, else the 2x2 block (k, r).
 * - rook: from (i, r) = (k, argmax), take 1x1 on r when |s_rr| >=
 *   alpha·sigma_r, the 2x2 (i, r) when |s_ir| is the largest entry of
 *   column r too, else move to (r, argmax of column r); lambda grows
 *   strictly, so the walk ends.  |L| <= 1 / alpha.
 *
 * A pivot that needs a node outside the window of k (its supernode;
 * a root supernode: every pending node) is not taken: k is delayed to
 * the parent supernode (its window grows, it is queued before the
 * parent's first column).  At a root everything is in the window, so
 * Bunch–Kaufman always finds a pivot and the factor ends.  The pattern
 * of L is therefore dynamic: L is stored by columns in pivot order and
 * grows as needed (the vectors keep their capacity, so a later factor of
 * the same pattern allocates nothing unless its fill is larger).
 *
 * Cost: forming S(:, k) walks every column of L that row k touches,
 * also its entries above k's pivot (already eliminated rows, skipped),
 * so the flops are up to ~2x those of the static kernel; a multifrontal
 * or supernodal version would remove that (see the README).
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include <gtlu/sparse_chol.hpp>

#include "sparse_chol_internal.hpp"

namespace gtlu::chol
{

namespace
{

constexpr std::size_t uz(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

/// One dense Schur-complement column: its values over the pending rows,
/// the list of those rows, and the stamp that marks them.
struct Column
{
  std::vector<double>* x {nullptr};
  std::vector<Index>* pat {nullptr};
  std::vector<Index>* mark {nullptr};
  Index stamp {-1};
  Index node {-1};
  /// the largest partial sum of the diagonal entry S(node, node) (its
  /// roundoff magnitude, `k_roundoff`)
  double dmag {0.0};

  [[nodiscard]] bool has(Index i) const { return (*mark)[uz(i)] == stamp; }
  [[nodiscard]] double at(Index i) const { return has(i) ? (*x)[uz(i)] : 0.0; }
};

/// Zero the column's values and empty its pattern (the workspaces stay
/// all zero between columns).
void clear_column(const Column& col)
{
  for (const Index i : *col.pat) {
    (*col.x)[uz(i)] = 0.0;
  }
  col.pat->clear();
}

/// max_{i ≠ c} |x_i| and its row (-1 when the column is empty).
std::pair<double, Index> off_max(const Column& col)
{
  double best = 0.0;
  Index at = -1;
  for (const Index i : *col.pat) {
    if (i == col.node) {
      continue;
    }
    const double a = std::abs((*col.x)[uz(i)]);
    if (a > best) {
      best = a;
      at = i;
    }
  }
  return {best, at};
}

}  // namespace

std::size_t Numeric::Pivoted::bytes() const noexcept
{
  const std::size_t dbl = d1.capacity() + doff.capacity() + dinv1.capacity()
      + dinvoff.capacity() + lx.capacity() + x1.capacity() + x2.capacity()
      + rowval.capacity() + w.capacity();
  const std::size_t idx = piv.capacity() + colstart.capacity() + li.capacity()
      + colpos.capacity() + rownext.capacity() + rowhead.capacity()
      + pat1.capacity() + pat2.capacity() + mark1.capacity() + mark2.capacity()
      + blkmark.capacity() + qnext.capacity() + qprev.capacity()
      + cur_snode.capacity();
  return sizeof(*this) + (dbl * sizeof(double)) + (idx * sizeof(Index))
      + blk.capacity() + pending.capacity();
}

Expected<> Numeric::run_pivoted(std::span<const double> values)
{
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();
  const auto& s = m_symbolic_->data();
  const auto& o = s.opts;
  const Index n = s.n;
  auto& f = *m_piv_;
  const auto un = uz(n);

  // first factor: the workspaces (later factors reuse them)
  if (f.x1.size() != un) {
    f.x1.assign(un, 0.0);
    f.x2.assign(un, 0.0);
    f.rowval.assign(un, 0.0);
    f.w.assign(un, 0.0);
    f.mark1.assign(un, -1);
    f.mark2.assign(un, -1);
    f.blkmark.assign(un, -1);
    f.pat1.reserve(un);
    f.pat2.reserve(un);
    f.rowhead.assign(un, -1);
    f.pending.assign(un, 0);
    f.qnext.assign(un, -1);
    f.qprev.assign(un, -1);
    f.cur_snode.assign(un, -1);
    f.piv.reserve(un);
    f.blk.reserve(un);
    f.d1.reserve(un);
    f.doff.reserve(un);
    f.dinv1.reserve(un);
    f.dinvoff.reserve(un);
    f.colstart.reserve(un + 1);
    const std::size_t guess = s.li.size() + (s.li.size() / 4) + un;
    f.li.reserve(guess);
    f.lx.reserve(guess);
    f.colpos.reserve(guess);
    f.rownext.reserve(guess);
  }

  double amax = 0.0;
  for (Index j = 0; j < n; ++j) {
    for (Index q = s.pattern.col_ptr[j]; q < s.pattern.col_ptr[j + 1]; ++q) {
      const double a = values[uz(q)];
      if (!std::isfinite(a)) {
        return std::unexpected(
            make_chol_error(Status::invalid_value, j, "NaN or Inf value"));
      }
      amax = std::max(amax, std::abs(a));
    }
  }
  const double alpha = o.pivot_threshold;
  const double tiny = o.pivot_tolerance * amax;
  const bool rook = s.pivoting == SymmetricPivoting::rook;
  const double delta = o.delta * amax;
  const bool shift = o.regularization == Regularization::static_shift;
  const bool regularize = o.regularization != Regularization::none;
  const auto sign_of = [&](Index k) -> double
  {
    return o.pivot_signs.empty()
        ? 0.0
        : static_cast<double>(o.pivot_signs[uz(s.perm[uz(k)])]);
  };
  std::int32_t regularized = 0;
  double max_pert = 0.0;

  f.piv.clear();
  f.blk.clear();
  f.d1.clear();
  f.doff.clear();
  f.dinv1.clear();
  f.dinvoff.clear();
  f.colstart.clear();
  f.colstart.push_back(0);
  f.li.clear();
  f.lx.clear();
  f.colpos.clear();
  f.rownext.clear();
  std::ranges::fill(f.rowhead, -1);
  std::ranges::fill(f.pending, 1);
  Index head = n > 0 ? 0 : -1;
  Index tail = n - 1;
  for (Index k = 0; k < n; ++k) {
    f.qnext[uz(k)] = k + 1 < n ? k + 1 : -1;
    f.qprev[uz(k)] = k - 1;
    const Index sn = s.snode[uz(k)];
    f.cur_snode[uz(k)] = s.snode_parent[uz(sn)] < 0 ? -1 : sn;
  }
  if (f.blkmark.size() == un
      && f.stamp > std::numeric_limits<Index>::max() - (8 * (n + 8)))
  {
    std::ranges::fill(f.mark1, -1);
    std::ranges::fill(f.mark2, -1);
    std::ranges::fill(f.blkmark, -1);
    f.stamp = 0;
  }

  const auto unlink = [&](Index k)
  {
    const Index nx = f.qnext[uz(k)];
    const Index pv = f.qprev[uz(k)];
    (pv >= 0 ? f.qnext[uz(pv)] : head) = nx;
    (nx >= 0 ? f.qprev[uz(nx)] : tail) = pv;
    f.qnext[uz(k)] = f.qprev[uz(k)] = -1;
  };
  const auto insert_before = [&](Index k, Index at)
  {
    if (at < 0) {  // at the tail
      f.qprev[uz(k)] = tail;
      f.qnext[uz(k)] = -1;
      (tail >= 0 ? f.qnext[uz(tail)] : head) = k;
      tail = k;
      return;
    }
    const Index pv = f.qprev[uz(at)];
    f.qprev[uz(k)] = pv;
    f.qnext[uz(k)] = at;
    f.qprev[uz(at)] = k;
    (pv >= 0 ? f.qnext[uz(pv)] : head) = k;
  };

  double gmax = 0.0;
  double lmax = 0.0;
  Column ca {.x = &f.x1, .pat = &f.pat1, .mark = &f.mark1};
  Column cb {.x = &f.x2, .pat = &f.pat2, .mark = &f.mark2};

  // S(:, c) over the pending rows into `col`
  const auto form = [&](Column& col, Index c)
  {
    col.stamp = ++f.stamp;
    col.node = c;
    col.dmag = 0.0;
    auto& x = *col.x;
    auto& mark = *col.mark;
    auto& pat = *col.pat;
    pat.clear();
    const auto add = [&](Index i, double v)
    {
      if (mark[uz(i)] != col.stamp) {
        mark[uz(i)] = col.stamp;
        pat.push_back(i);
        x[uz(i)] = v;
      } else {
        x[uz(i)] += v;
      }
      if (i == c) {
        col.dmag = std::max(col.dmag, std::abs(x[uz(i)]));
      }
    };
    for (Index t = s.fcp[uz(c)]; t < s.fcp[uz(c) + 1]; ++t) {
      const Index i = s.fci[uz(t)];
      if (f.pending[uz(i)] != 0) {
        add(i, values[uz(s.fsrc[uz(t)])]);
      }
    }
    // static_shift: S of A + delta·max|A|·diag(s), only s_c != 0 moves
    if (shift && sign_of(c) != 0.0) {
      add(c, sign_of(c) * delta);
    }
    for (Index sl = f.rowhead[uz(c)]; sl >= 0; sl = f.rownext[uz(sl)]) {
      f.rowval[uz(f.colpos[uz(sl)])] = f.lx[uz(sl)];
    }
    const Index bst = ++f.stamp;
    const auto axpy = [&](Index p, double w)
    {
      if (w == 0.0) {
        return;
      }
      for (Index q = f.colstart[uz(p)]; q < f.colstart[uz(p) + 1]; ++q) {
        const Index i = f.li[uz(q)];
        if (f.pending[uz(i)] != 0) {
          add(i, -f.lx[uz(q)] * w);
        }
      }
    };
    for (Index sl = f.rowhead[uz(c)]; sl >= 0; sl = f.rownext[uz(sl)]) {
      const Index p = f.colpos[uz(sl)];
      const Index pb = f.blk[uz(p)] == 3 ? p - 1 : p;
      if (f.blkmark[uz(pb)] == bst) {
        continue;
      }
      f.blkmark[uz(pb)] = bst;
      if (f.blk[uz(pb)] == 1) {
        axpy(pb, f.rowval[uz(pb)] * f.d1[uz(pb)]);
      } else {
        const double a = f.rowval[uz(pb)];
        const double b = f.rowval[uz(pb) + 1];
        axpy(pb, (f.d1[uz(pb)] * a) + (f.doff[uz(pb)] * b));
        axpy(pb + 1, (f.doff[uz(pb)] * a) + (f.d1[uz(pb) + 1] * b));
      }
    }
    for (Index sl = f.rowhead[uz(c)]; sl >= 0; sl = f.rownext[uz(sl)]) {
      f.rowval[uz(f.colpos[uz(sl)])] = 0.0;
    }
    for (const Index i : pat) {
      gmax = std::max(gmax, std::abs(x[uz(i)]));
    }
  };

  Index npos = 0;
  Index nneg = 0;
  Index nzero = 0;
  std::int32_t n2x2 = 0;
  std::int32_t ndelay = 0;
  double pmin = std::numeric_limits<double>::infinity();
  double pmax = 0.0;

  const auto push_slot = [&](Index row, double v, Index p)
  {
    const auto sl = static_cast<Index>(f.li.size());
    f.li.push_back(row);
    f.lx.push_back(v);
    f.colpos.push_back(p);
    f.rownext.push_back(f.rowhead[uz(row)]);
    f.rowhead[uz(row)] = sl;
    lmax = std::max(lmax, std::abs(v));
  };
  const auto retire = [&](Index c)
  {
    f.pending[uz(c)] = 0;
    unlink(c);
  };

  const auto fail = [&](Status st, Index node, std::string what) -> Expected<>
  {
    clear_column(ca);
    clear_column(cb);
    m_stats_.last_growth = amax > 0.0 ? gmax / amax : -1.0;
    return std::unexpected(
        make_chol_error(st, s.perm[uz(node)], std::move(what)));
  };

  // a 1x1 pivot on col.node
  const auto pivot1 = [&](const Column& col) -> Expected<>
  {
    const Index c = col.node;
    double d = col.at(c);
    const bool noise = std::abs(d) <= k_roundoff * col.dmag;
    if (shift) {
      max_pert = std::max(max_pert, std::abs(sign_of(c)) * delta);
    }
    if (regularize) {
      // dynamic regularisation (also the safety net of static_shift): a
      // pivot at the roundoff floor, or on the wrong side of +-delta,
      // becomes s·delta·max|A| (s = pivot_signs, else the sign of d)
      const double sk = sign_of(c);
      if (noise || (sk != 0.0 ? sk * d <= delta : std::abs(d) <= delta)) {
        double sgn = sk;
        if (sgn == 0.0) {
          sgn = std::signbit(d) ? -1.0 : 1.0;
        }
        max_pert = std::max(max_pert, std::abs((sgn * delta) - d));
        d = sgn * delta;
        ++regularized;
      }
    }
    const auto p = static_cast<Index>(f.piv.size());
    f.piv.push_back(c);
    f.blk.push_back(1);
    f.d1.push_back(d);
    f.doff.push_back(0.0);
    double dinv = 0.0;
    if (d == 0.0 || std::abs(d) <= tiny || (noise && !regularize)) {
      if (!o.allow_zero_pivots) {
        if (d == 0.0) {
          return fail(Status::singular, c, "zero pivot (singular matrix)");
        }
        return fail(Status::tiny_pivot,
                    c,
                    noise ? "pivot at the roundoff floor (cancellation)"
                          : "pivot below the tolerance");
      }
      ++nzero;  // solved as 0: L(:, p) stays empty
    } else {
      dinv = 1.0 / d;
      (d > 0.0 ? npos : nneg) += 1;
      pmin = std::min(pmin, std::abs(d));
      pmax = std::max(pmax, std::abs(d));
      for (const Index i : *col.pat) {
        if (i != c) {
          const double l = (*col.x)[uz(i)] * dinv;
          if (l != 0.0) {
            push_slot(i, l, p);
          }
        }
      }
    }
    f.dinv1.push_back(dinv);
    f.dinvoff.push_back(0.0);
    f.colstart.push_back(static_cast<Index>(f.li.size()));
    retire(c);
    return {};
  };

  // a 2x2 pivot on (u.node, v.node)
  const auto pivot2 = [&](const Column& u, const Column& v) -> Expected<>
  {
    const Index c1 = u.node;
    const Index c2 = v.node;
    const double a = u.at(c1);
    const double b = u.at(c2);
    const double c = v.at(c2);
    const double det = (a * c) - (b * b);
    if (!std::isfinite(det) || det == 0.0
        || std::abs(det) <= tiny * std::max(std::abs(b), tiny)
        || std::abs(det) <= k_roundoff * std::max(std::abs(a * c), b * b))
    {
      // a numerically singular block: with a regularisation or zero
      // pivots allowed, k alone as a 1x1 (regularised or n0 when it is
      // noise too); the partner stays pending
      if (std::isfinite(det) && (regularize || o.allow_zero_pivots)) {
        return pivot1(u);
      }
      return fail(Status::singular, c1, "singular 2x2 pivot");
    }
    const double i11 = c / det;
    const double i12 = -b / det;
    const double i22 = a / det;
    const auto p = static_cast<Index>(f.piv.size());
    f.piv.push_back(c1);
    f.piv.push_back(c2);
    f.blk.push_back(2);
    f.blk.push_back(3);
    f.d1.push_back(a);
    f.d1.push_back(c);
    f.doff.push_back(b);
    f.doff.push_back(0.0);
    f.dinv1.push_back(i11);
    f.dinv1.push_back(i22);
    f.dinvoff.push_back(i12);
    f.dinvoff.push_back(0.0);
    // [l1 l2] = [s_i1 s_i2] D^-1 over the union of the two patterns
    for (int which = 0; which < 2; ++which) {
      const auto emit = [&](Index i)
      {
        if (i == c1 || i == c2) {
          return;
        }
        const double s1 = u.at(i);
        const double s2 = v.at(i);
        const double l =
            which == 0 ? (s1 * i11) + (s2 * i12) : (s1 * i12) + (s2 * i22);
        if (l != 0.0) {
          push_slot(i, l, p + which);
        }
      };
      for (const Index i : *u.pat) {
        emit(i);
      }
      for (const Index i : *v.pat) {
        if (!u.has(i)) {
          emit(i);
        }
      }
      f.colstart.push_back(static_cast<Index>(f.li.size()));
    }
    if (det < 0.0) {
      ++npos;
      ++nneg;
    } else {
      (a + c > 0.0 ? npos : nneg) += 2;
    }
    // the block's eigenvalue moduli bound its contribution to the ratio
    const double tr = std::abs(a) + std::abs(c) + (2.0 * std::abs(b));
    pmax = std::max(pmax, tr);
    pmin = std::min(pmin, std::abs(det) / std::max(tr, tiny));
    ++n2x2;
    retire(c1);
    retire(c2);
    return {};
  };

  const auto in_window = [&](Index k, Index r)
  {
    return f.cur_snode[uz(k)] < 0 || f.cur_snode[uz(r)] == f.cur_snode[uz(k)];
  };

  const auto delay = [&](Index k)
  {
    ++ndelay;
    const Index sn = f.cur_snode[uz(k)];  // >= 0: a root never delays
    const Index up = s.snode_parent[uz(sn)];
    const Index target = (up < 0 || s.snode_parent[uz(up)] < 0) ? -1 : up;
    // queue it before the first pending node of the target window
    Index at = up >= 0 ? s.snode_first[uz(up)] : -1;
    if (at >= 0 && (f.pending[uz(at)] == 0 || f.cur_snode[uz(at)] != target)) {
      at = f.qnext[uz(k)];
      while (at >= 0 && f.cur_snode[uz(at)] != target) {
        at = f.qnext[uz(at)];
      }
    }
    unlink(k);
    f.cur_snode[uz(k)] = target;
    insert_before(k, at);
  };

  while (head >= 0) {
    const Index k = head;
    form(ca, k);
    const auto [lambda, r] = off_max(ca);
    const double akk = std::abs(ca.at(k));
    Expected<> st {};
    if (r < 0 || akk >= alpha * lambda) {
      st = pivot1(ca);
    } else if (!rook) {
      form(cb, r);
      const double sigma = off_max(cb).first;
      if (akk * sigma >= alpha * lambda * lambda) {
        st = pivot1(ca);
      } else if (!in_window(k, r)) {
        delay(k);
      } else if (std::abs(cb.at(r)) >= alpha * sigma) {
        st = pivot1(cb);
      } else {
        st = pivot2(ca, cb);
      }
    } else {
      // rook: (cur, cand) walk with lambda strictly increasing
      Column* cur = &ca;
      Column* cand = &cb;
      double lam = lambda;
      Index next = r;
      for (Index guard = 0;; ++guard) {
        if (!in_window(k, next) || guard > n) {
          delay(k);
          break;
        }
        form(*cand, next);
        const auto [sigma, r2] = off_max(*cand);
        if (std::abs(cand->at(next)) >= alpha * sigma) {
          st = pivot1(*cand);
          break;
        }
        if (sigma <= lam) {
          st = pivot2(*cur, *cand);
          break;
        }
        clear_column(*cur);
        std::swap(cur, cand);
        lam = sigma;
        next = r2;
      }
    }
    clear_column(ca);
    clear_column(cb);
    if (!st) {
      return st;
    }
  }

  m_factored_ = true;
  m_stats_.last_positive = npos;
  m_stats_.last_negative = nneg;
  m_stats_.last_zero = nzero;
  m_stats_.last_two_by_two = n2x2;
  m_stats_.two_by_two += n2x2;
  m_stats_.last_delayed = ndelay;
  m_stats_.delayed += ndelay;
  m_stats_.last_growth = amax > 0.0 ? gmax / amax : -1.0;
  m_stats_.last_max_l = lmax;
  m_stats_.last_regularized = regularized;
  m_stats_.regularized += regularized;
  m_stats_.last_max_perturbation = max_pert;
  m_stats_.last_delta = regularize ? delta : 0.0;
  m_stats_.last_pivot_ratio = pmax > 0.0 ? pmin / pmax : -1.0;
  m_stats_.last_nnz_l = f.li.size() + un;
  if (o.profile) {
    m_stats_.factor_seconds +=
        std::chrono::duration<double>(Clock::now() - t0).count();
  }
  return {};
}

void Numeric::pivoted_solve(std::span<double> rhs) noexcept
{
  const auto& s = m_symbolic_->data();
  auto& f = *m_piv_;
  const Index n = s.n;
  double* w = f.w.data();
  for (Index t = 0; t < n; ++t) {
    w[t] = rhs[uz(s.perm[uz(t)])];
  }
  const auto np = static_cast<Index>(f.piv.size());
  const auto col_sub = [&](Index p, double y)
  {
    for (Index q = f.colstart[uz(p)]; q < f.colstart[uz(p) + 1]; ++q) {
      w[f.li[uz(q)]] -= f.lx[uz(q)] * y;
    }
  };
  const auto col_dot = [&](Index p)
  {
    double acc = 0.0;
    for (Index q = f.colstart[uz(p)]; q < f.colstart[uz(p) + 1]; ++q) {
      acc += f.lx[uz(q)] * w[f.li[uz(q)]];
    }
    return acc;
  };
  // L y = P b, in pivot order
  for (Index p = 0; p < np; ++p) {
    col_sub(p, w[f.piv[uz(p)]]);
  }
  // D z = y
  for (Index p = 0; p < np; ++p) {
    const Index j = f.piv[uz(p)];
    if (f.blk[uz(p)] == 1) {
      w[j] *= f.dinv1[uz(p)];
    } else if (f.blk[uz(p)] == 2) {
      const Index j2 = f.piv[uz(p) + 1];
      const double y1 = w[j];
      const double y2 = w[j2];
      w[j] = (f.dinv1[uz(p)] * y1) + (f.dinvoff[uz(p)] * y2);
      w[j2] = (f.dinvoff[uz(p)] * y1) + (f.dinv1[uz(p) + 1] * y2);
    }
  }
  // L^T x = z, in reverse pivot order
  for (Index p = np - 1; p >= 0; --p) {
    w[f.piv[uz(p)]] -= col_dot(p);
  }
  for (Index t = 0; t < n; ++t) {
    rhs[uz(s.perm[uz(t)])] = w[t];
  }
}

}  // namespace gtlu::chol
