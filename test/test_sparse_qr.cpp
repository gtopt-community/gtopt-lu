// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_qr.cpp
 * @brief     Sparse QR: structure (column etree, GNP counts, R pattern
 *            against brute force), A P = Q R, orthogonality, the two
 *            kernels, small exact cases, Läuchli, rank deficiency, wide
 *            minimum-norm systems, colamd, condest, API errors, threads
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/rect_pattern.hpp>
#include <gtlu/sparse_qr.hpp>

#include "lsq_cases.hpp"

using namespace gtlu;

namespace sparse_qr_test
{
namespace
{

/// The value of an optional the test REQUIREs (throws when empty: doctest
/// reports it as a failure)
template<class T>
[[nodiscard]] const T& req(const std::optional<T>& o)
{
  if (!o) {
    throw std::runtime_error("required value missing");
  }
  return *o;
}

constexpr double k_eps = std::numeric_limits<double>::epsilon();

std::size_t ux(Index i)
{
  return static_cast<std::size_t>(i);
}

using gtlu_lsq::Rect;

/// Dense boolean A^T A of the permuted columns and its symbolic Cholesky
/// (brute force): parent and the row structures of R.
struct Brute
{
  std::vector<Index> parent;
  std::vector<std::vector<Index>> rows;  ///< struct(R_k), ascending
};

Brute brute(const Rect& a, std::span<const Index> perm)
{
  const Index n = a.n;
  std::vector<Index> inv(ux(n));
  for (Index k = 0; k < n; ++k) {
    inv[ux(perm[ux(k)])] = k;
  }
  std::vector<std::vector<char>> m(ux(n), std::vector<char>(ux(n), 0));
  std::vector<std::vector<Index>> rows_of_a(ux(a.m));
  for (const auto& e : a.entries) {
    rows_of_a[ux(e.row)].push_back(inv[ux(e.col)]);
  }
  for (const auto& r : rows_of_a) {
    for (const Index c1 : r) {
      for (const Index c2 : r) {
        m[ux(c1)][ux(c2)] = 1;
      }
    }
  }
  for (Index k = 0; k < n; ++k) {
    m[ux(k)][ux(k)] = 1;
  }
  // symbolic Cholesky: column k of L gets column j's structure below k
  // for every j < k with L_kj != 0
  Brute b;
  b.parent.assign(ux(n), -1);
  b.rows.assign(ux(n), {});
  for (Index k = 0; k < n; ++k) {
    for (Index i = k; i < n; ++i) {
      if (m[ux(i)][ux(k)] != 0) {
        b.rows[ux(k)].push_back(i);
      }
    }
    for (const Index i : b.rows[ux(k)]) {
      for (const Index j : b.rows[ux(k)]) {
        m[ux(i)][ux(j)] = 1;  // fill
      }
    }
    if (b.rows[ux(k)].size() > 1) {
      b.parent[ux(k)] = b.rows[ux(k)][1];
    }
  }
  return b;
}

QrOptions opts(QrKernel k, ColumnOrdering o)
{
  QrOptions q;
  q.kernel = k;
  q.ordering = o;
  return q;
}

std::vector<double> random_vec(std::size_t n, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> v(n);
  for (auto& x : v) {
    x = u(rng);
  }
  return v;
}

}  // namespace

TEST_CASE("sparse QR: line fit, the textbook 3 x 2 case")
{
  // x = argmin ||A x - b||, A = [1 0; 1 1; 1 2], b = [6 0 0]: x = (5, -3)
  Rect a;
  a.m = 3;
  a.n = 2;
  a.entries = {
      {.row = 0, .col = 0, .value = 1.0},
      {.row = 1, .col = 0, .value = 1.0},
      {.row = 2, .col = 0, .value = 1.0},
      {.row = 1, .col = 1, .value = 1.0},
      {.row = 2, .col = 1, .value = 2.0},
  };
  gtlu_lsq::finish(a);
  const std::vector<double> b {6.0, 0.0, 0.0};
  for (const auto k : {QrKernel::householder, QrKernel::givens}) {
    for (const auto o : {ColumnOrdering::natural, ColumnOrdering::colamd}) {
      CAPTURE(qr_kernel_name(k));
      CAPTURE(column_ordering_name(o));
      auto sym = analyze_qr(a.pattern, opts(k, o));
      REQUIRE(sym.has_value());
      QrNumeric num(*sym);
      REQUIRE(num.factor(a.values).has_value());
      CHECK(num.rank() == 2);
      std::vector<double> x(2);
      auto rep = num.solve(b, x);
      REQUIRE(rep.has_value());
      CHECK(x[0] == doctest::Approx(5.0).epsilon(1e-14));
      CHECK(x[1] == doctest::Approx(-3.0).epsilon(1e-14));
      CHECK(rep->residual_norm == doctest::Approx(std::sqrt(6.0)));
      CHECK(rep->normal_residual <= 1e-13);
      CHECK(rep->used_q == (k == QrKernel::householder));
      CHECK(rep->accurate);
    }
  }
}

TEST_CASE("sparse QR: structure equals brute-force symbolic A^T A")
{
  for (std::uint32_t seed = 1; seed <= 12; ++seed) {
    const Index n = 8 + static_cast<Index>(seed * 3);
    const Index m = n + static_cast<Index>(seed % 5) + 2;
    auto a = gtlu_lsq::random_tall(m, n, 3, seed);
    if (seed % 3 == 0) {
      a = gtlu_lsq::zero_column(a, n / 2);  // a structurally empty column
    }
    for (const auto o : {ColumnOrdering::natural, ColumnOrdering::colamd}) {
      CAPTURE(seed);
      CAPTURE(column_ordering_name(o));
      auto sym = analyze_qr(a.pattern, opts(QrKernel::householder, o));
      REQUIRE(sym.has_value());
      const auto& s = **sym;
      const auto perm = s.col_perm();
      // a permutation
      std::vector<Index> sorted(perm.begin(), perm.end());
      std::ranges::sort(sorted);
      for (Index k = 0; k < n; ++k) {
        CHECK(sorted[ux(k)] == k);
      }
      const auto br = brute(a, perm);
      const auto et = s.etree();
      const auto cnt = s.r_row_counts();
      const auto rp = s.r_row_ptr();
      const auto rc = s.r_cols();
      for (Index k = 0; k < n; ++k) {
        CHECK(et[ux(k)] == br.parent[ux(k)]);
        CHECK(cnt[ux(k)] == static_cast<Index>(br.rows[ux(k)].size()));
        const std::vector<Index> row(rc.begin() + rp[ux(k)],
                                     rc.begin() + rp[ux(k) + 1]);
        CHECK(row == br.rows[ux(k)]);
      }
      CHECK(s.fictitious_rows() == (seed % 3 == 0 ? 1 : 0));
    }
  }
}

TEST_CASE("sparse QR: A P = Q R, Q orthogonal, kernels agree on |R|")
{
  for (std::uint32_t seed = 1; seed <= 8; ++seed) {
    const Index n = 15 + static_cast<Index>(seed);
    const Index m = 2 * n;
    const auto a = gtlu_lsq::random_tall(m, n, 4, seed);
    auto hs = analyze_qr(a.pattern,
                         opts(QrKernel::householder, ColumnOrdering::colamd));
    auto gs =
        analyze_qr(a.pattern, opts(QrKernel::givens, ColumnOrdering::colamd));
    REQUIRE(hs.has_value());
    REQUIRE(gs.has_value());
    QrNumeric h(*hs);
    QrNumeric g(*gs);
    REQUIRE(h.factor(a.values).has_value());
    REQUIRE(g.factor(a.values).has_value());
    const auto& s = **hs;
    const Index m2 = s.mi() + s.fictitious_rows();
    const auto rp = s.r_row_ptr();
    const auto rc = s.r_cols();
    const auto rv = h.r_values();
    const auto gv = g.r_values();
    // column k of A P equals Q applied to column k of R (rows at the
    // pivot rows); the pivot rows are recovered as Q^T (A P e_k)
    double worst = 0.0;
    const double af = gtlu_lsq::fro(a);
    for (Index k = 0; k < n; ++k) {
      std::vector<double> col(ux(m2), 0.0);
      const Index j = s.col_perm()[ux(k)];
      for (Index q = a.pattern.col_ptr[j]; q < a.pattern.col_ptr[j + 1]; ++q) {
        col[ux(a.pattern.row_idx[q])] = a.values[ux(q)];
      }
      auto qt = col;
      REQUIRE(h.apply_q(qt, true).has_value());
      // ||Q^T a_k|| = ||a_k|| and the R column holds all of it
      double rcol = 0.0;
      for (Index i = 0; i < n; ++i) {
        for (Index t = rp[ux(i)]; t < rp[ux(i) + 1]; ++t) {
          if (rc[ux(t)] == k) {
            rcol += rv[ux(t)] * rv[ux(t)];
          }
        }
      }
      CHECK(std::sqrt(rcol)
            == doctest::Approx(gtlu_lsq::norm2(col)).epsilon(1e-12));
      // round trip Q (Q^T y) = y
      auto back = qt;
      REQUIRE(h.apply_q(back, false).has_value());
      for (Index i = 0; i < m2; ++i) {
        worst = std::max(worst, std::abs(back[ux(i)] - col[ux(i)]));
      }
    }
    CHECK(worst <= 1e2 * k_eps * af);
    // Householder and Givens R agree up to the sign of each row
    for (Index k = 0; k < n; ++k) {
      const double sgn =
          (rv[ux(rp[ux(k)])] >= 0.0) == (gv[ux(rp[ux(k)])] >= 0.0) ? 1.0 : -1.0;
      for (Index t = rp[ux(k)]; t < rp[ux(k) + 1]; ++t) {
        CHECK(rv[ux(t)] * sgn
              == doctest::Approx(gv[ux(t)]).epsilon(1e-10).scale(af));
      }
    }
    CHECK(h.stats().householder_vectors > 0);
    CHECK(g.stats().rotations > 0);
    CHECK(h.stats().nnz_r == s.nnz_r());
  }
}

TEST_CASE("sparse QR: least squares against the dense SVD reference")
{
  for (std::uint32_t seed = 1; seed <= 6; ++seed) {
    const auto a = gtlu_lsq::random_tall(60, 25, 4, seed);
    const auto svd = gtlu_lsq::dense_svd(a, 200);
    REQUIRE(svd.has_value());
    const auto b = random_vec(60, seed + 100);
    const auto xref = req(svd).pinv_solve(b);
    for (const auto k : {QrKernel::householder, QrKernel::givens}) {
      auto sym = analyze_qr(a.pattern, opts(k, ColumnOrdering::colamd));
      REQUIRE(sym.has_value());
      QrNumeric num(*sym);
      REQUIRE(num.factor(a.values).has_value());
      std::vector<double> x(25);
      auto rep = num.solve(b, x);
      REQUIRE(rep.has_value());
      CHECK(gtlu_lsq::rel_err(x, xref) <= 1e3 * k_eps * req(svd).kappa());
      CHECK(rep->normal_residual
            <= 1e3 * k_eps * gtlu_lsq::fro(a) * rep->residual_norm);
      // condest(R) = κ1(R): within [κ2 / n, n κ2]
      auto ce = num.condest();
      REQUIRE(ce.has_value());
      CHECK(ce.value_or(0.0) >= req(svd).kappa() / 25.0);
      CHECK(ce.value_or(0.0) <= req(svd).kappa() * 25.0);
    }
  }
}

TEST_CASE("sparse QR: Läuchli, normal equations fail and QR does not")
{
  const Index n = 6;
  for (const double delta : {1e-4, 1e-6, 1e-8, 1e-10}) {
    CAPTURE(delta);
    const auto a = gtlu_lsq::lauchli(n, delta);
    std::vector<double> xt(ux(n));
    for (Index j = 0; j < n; ++j) {
      xt[ux(j)] = 1.0 + (0.1 * j);
    }
    const auto b = gtlu_lsq::apply(a, xt);  // consistent
    const double kappa =
        std::sqrt(static_cast<double>(n) + (delta * delta)) / delta;
    auto qr = gtlu_lsq::solve_route(a, b, gtlu_lsq::Route::qr);
    REQUIRE(qr.ok);
    CHECK(gtlu_lsq::rel_err(qr.x, xt) <= 1e2 * k_eps * kappa);
    auto ne = gtlu_lsq::solve_route(a, b, gtlu_lsq::Route::normal_lu);
    // fl(1 + δ^2) = 1 once δ^2 < eps: A^T A is the singular all-ones
    // matrix (and its LU pivots fail the 1e-12 relative test before
    // that); otherwise the error grows like eps κ^2
    if (ne.ok) {
      CHECK(gtlu_lsq::rel_err(ne.x, xt) > 10.0 * gtlu_lsq::rel_err(qr.x, xt));
    } else {
      CHECK(delta * delta <= 1e-12);
    }
    // CSNE flags itself once u κ^2 > csne_limit
    auto cs = gtlu_lsq::solve_route(a, b, gtlu_lsq::Route::csne);
    REQUIRE(cs.ok);
    CHECK(cs.accurate == (k_eps * kappa * kappa <= 0.1));
    if (cs.accurate) {
      CHECK(gtlu_lsq::rel_err(cs.x, xt) <= 1e3 * k_eps * kappa);
    }
  }
}

TEST_CASE("sparse QR: rank-deficient A is reported, never solved silently")
{
  const auto base = gtlu_lsq::random_tall(40, 12, 4, 7);
  const auto dup = gtlu_lsq::duplicate_column(base, 2, 9);
  const auto zero = gtlu_lsq::zero_column(base, 5);
  const auto b = random_vec(40, 3);
  for (const auto* a : {&dup, &zero}) {
    const auto svd = gtlu_lsq::dense_svd(*a, 100);
    REQUIRE(svd.has_value());
    REQUIRE(req(svd).rank() == 11);
    for (const auto k : {QrKernel::householder, QrKernel::givens}) {
      for (const auto o : {ColumnOrdering::natural, ColumnOrdering::colamd}) {
        CAPTURE(a->name);
        CAPTURE(qr_kernel_name(k));
        auto qo = opts(k, o);
        auto sym = analyze_qr(a->pattern, qo);
        REQUIRE(sym.has_value());
        QrNumeric num(*sym);
        REQUIRE(num.factor(a->values).has_value());
        CHECK(num.rank() == 11);
        CHECK(num.dead_columns().size() == 1);
        std::vector<double> x(12);
        auto rep = num.solve(b, x);
        REQUIRE_FALSE(rep.has_value());
        CHECK(rep.error().status == Status::singular);
        // basic solution: the least-squares residual of the SVD
        qo.rank_policy = QrRankPolicy::basic;
        auto sym2 = analyze_qr(a->pattern, qo);
        REQUIRE(sym2.has_value());
        QrNumeric nb(*sym2);
        REQUIRE(nb.factor(a->values).has_value());
        auto rb = nb.solve(b, x);
        REQUIRE(rb.has_value());
        CHECK(rb->rank == 11);
        CHECK(x[ux(nb.dead_columns()[0])] == 0.0);
        const auto xr = req(svd).pinv_solve(b);
        auto ar = gtlu_lsq::apply(*a, xr);
        double rref = 0.0;
        for (std::size_t i = 0; i < b.size(); ++i) {
          rref += (b[i] - ar[i]) * (b[i] - ar[i]);
        }
        CHECK(rb->residual_norm
              == doctest::Approx(std::sqrt(rref)).epsilon(1e-10));
        CHECK(rb->normal_residual <= (1e-10 * rb->residual_norm) + 1e-12);
      }
    }
  }
}

TEST_CASE("sparse QR: wide systems give the minimum-norm solution")
{
  for (std::uint32_t seed = 1; seed <= 5; ++seed) {
    const auto t = gtlu_lsq::random_tall(50, 30, 4, seed);
    const auto a = gtlu_lsq::transposed(t);  // 30 x 50
    const auto svd = gtlu_lsq::dense_svd(a, 100);
    REQUIRE(svd.has_value());
    REQUIRE(req(svd).rank() == 30);
    const auto b = random_vec(30, seed + 7);
    const auto xref = req(svd).pinv_solve(b);
    for (const auto k : {QrKernel::householder, QrKernel::givens}) {
      CAPTURE(qr_kernel_name(k));
      auto sym = analyze_qr(a.pattern, opts(k, ColumnOrdering::colamd));
      REQUIRE(sym.has_value());
      CHECK((*sym)->transposed());
      QrNumeric num(*sym);
      REQUIRE(num.factor(a.values).has_value());
      std::vector<double> x(50);
      auto rep = num.solve(b, x);
      REQUIRE(rep.has_value());
      CHECK(rep->residual_norm
            <= 1e3 * k_eps * gtlu_lsq::norm2(b) * req(svd).kappa());
      CHECK(gtlu_lsq::rel_err(x, xref) <= 1e3 * k_eps * req(svd).kappa());
      // x ⊥ null(A): x is in range(A^T), so A^+ A x = x
      const auto px = req(svd).pinv_solve(gtlu_lsq::apply(a, x));
      CHECK(gtlu_lsq::rel_err(px, x) <= 1e3 * k_eps * req(svd).kappa());
    }
  }
  // a dependent row: consistent b, basic policy = the minimum-norm
  // solution of the independent rows = A^+ b
  auto t = gtlu_lsq::random_tall(40, 20, 4, 9);
  auto a = gtlu_lsq::transposed(gtlu_lsq::duplicate_column(t, 3, 11));
  std::vector<double> xt = random_vec(40, 5);
  const auto b = gtlu_lsq::apply(a, xt);
  const auto svd = gtlu_lsq::dense_svd(a, 100);
  REQUIRE(svd.has_value());
  CHECK(req(svd).rank() == 19);
  for (const auto k : {QrKernel::householder, QrKernel::givens}) {
    auto qo = opts(k, ColumnOrdering::colamd);
    qo.rank_policy = QrRankPolicy::basic;
    auto sym = analyze_qr(a.pattern, qo);
    REQUIRE(sym.has_value());
    QrNumeric num(*sym);
    REQUIRE(num.factor(a.values).has_value());
    CHECK(num.rank() == 19);
    std::vector<double> x(40);
    auto rep = num.solve(b, x);
    REQUIRE(rep.has_value());
    CHECK(rep->rank == 19);
    CHECK(gtlu_lsq::rel_err(x, req(svd).pinv_solve(b)) <= 1e-10);
    CHECK(rep->residual_norm <= 1e-10 * gtlu_lsq::norm2(b));
  }
}

TEST_CASE("sparse QR: colamd cuts the fill of meshed-grid Jacobians")
{
  const auto g = gtlu_lsq::synthetic_grid(400, 200, 3);
  for (const auto& a : {gtlu_lsq::se_jacobian(g),
                        gtlu_lsq::incidence(g),
                        gtlu_lsq::random_tall(600, 400, 3, 2)})
  {
    auto nat = analyze_qr(a.pattern,
                          opts(QrKernel::householder, ColumnOrdering::natural));
    auto col = analyze_qr(a.pattern,
                          opts(QrKernel::householder, ColumnOrdering::colamd));
    REQUIRE(nat.has_value());
    REQUIRE(col.has_value());
    MESSAGE(a.name << ": nnz(R) natural " << (*nat)->nnz_r() << ", colamd "
                   << (*col)->nnz_r() << ", nnz(A) " << a.pattern.nnz());
    CHECK((*col)->nnz_r() <= (*nat)->nnz_r());
    QrNumeric num(*col);
    REQUIRE(num.factor(a.values).has_value());
    CHECK(num.rank() == a.n);
  }
}

TEST_CASE("sparse QR: colamd supercolumns keep the order quality")
{
  // a column duplicated many times (identical patterns), stacked rows of
  // an SE Jacobian (identical columns after the first eliminations) and
  // a random matrix (no supercolumns)
  const auto g = gtlu_lsq::synthetic_grid(300, 150, 5);
  auto dup = gtlu_lsq::random_tall(400, 120, 3, 4);
  for (Index k = 0; k < 20; ++k) {
    dup = gtlu_lsq::duplicate_column(dup, 3, 10 + k);
  }
  for (const auto& a : {gtlu_lsq::se_jacobian(g),
                        gtlu_lsq::incidence(g),
                        gtlu_lsq::random_tall(600, 400, 3, 2),
                        dup})
  {
    CAPTURE(a.name);
    QrOptions with = opts(QrKernel::givens, ColumnOrdering::colamd);
    with.colamd.supercolumns = true;
    QrOptions without = with;
    without.colamd.supercolumns = false;
    // the order is a permutation either way
    for (const bool sc : {true, false}) {
      ColamdOptions co;
      co.supercolumns = sc;
      const auto perm = colamd_order(a.pattern, co);
      REQUIRE(perm.size() == a.n);
      std::vector<char> seen(static_cast<std::size_t>(a.n), 0);
      for (const Index j : perm) {
        REQUIRE(j >= 0);
        REQUIRE(j < a.n);
        CHECK(seen[static_cast<std::size_t>(j)] == 0);
        seen[static_cast<std::size_t>(j)] = 1;
      }
    }
    auto s1 = analyze_qr(a.pattern, with);
    auto s0 = analyze_qr(a.pattern, without);
    REQUIRE(s1.has_value());
    REQUIRE(s0.has_value());
    MESSAGE(a.name << ": nnz(R) supercolumns " << (*s1)->nnz_r()
                   << ", single columns " << (*s0)->nnz_r());
    // mass elimination changes ties only: the fill stays close
    CHECK(static_cast<double>((*s1)->nnz_r())
          <= 1.25 * static_cast<double>((*s0)->nnz_r()));
    QrNumeric num(*s1);
    REQUIRE(num.factor(a.values).has_value());
  }
}

TEST_CASE("sparse QR: API errors and option validation")
{
  RectPattern bad;
  bad.m = 2;
  bad.n = 1;
  bad.col_ptr = {0, 2};
  bad.row_idx = {1, 0};  // not increasing
  CHECK(analyze_qr(bad).error().status == Status::invalid);
  const auto a = gtlu_lsq::random_tall(10, 4, 3, 1);
  QrOptions o;
  o.csne_steps = 9;
  CHECK_FALSE(analyze_qr(a.pattern, o).has_value());
  o = {};
  o.csne_limit = 0.0;
  CHECK_FALSE(analyze_qr(a.pattern, o).has_value());
  o = {};
  o.rank_tolerance = std::numeric_limits<double>::quiet_NaN();
  CHECK_FALSE(analyze_qr(a.pattern, o).has_value());
  auto sym = analyze_qr(a.pattern);
  REQUIRE(sym.has_value());
  QrNumeric num(*sym);
  std::vector<double> x(4);
  std::vector<double> b(10, 1.0);
  CHECK(num.solve(b, x).error().status == Status::invalid);
  CHECK_FALSE(num.condest().has_value());
  std::vector<double> short_values(3);
  CHECK(num.factor(short_values).error().status == Status::invalid);
  auto nan_values = a.values;
  nan_values[2] = std::numeric_limits<double>::quiet_NaN();
  CHECK(num.factor(nan_values).error().status == Status::invalid_value);
  REQUIRE(num.factor(a.values).has_value());
  std::vector<double> bad_b(9);
  CHECK(num.solve(bad_b, x).error().status == Status::invalid);
  auto gs =
      analyze_qr(a.pattern, opts(QrKernel::givens, ColumnOrdering::colamd));
  REQUIRE(gs.has_value());
  QrNumeric g(*gs);
  REQUIRE(g.factor(a.values).has_value());
  std::vector<double> y(10);
  CHECK(g.apply_q(y, true).error().status == Status::unavailable);
  QrNumeric moved(std::move(g));
  CHECK(moved.factored());
  // empty and degenerate shapes
  RectPattern empty;
  empty.m = 3;
  empty.n = 0;
  empty.col_ptr = {0};
  auto es = analyze_qr(empty);
  REQUIRE(es.has_value());
  QrNumeric en(*es);
  REQUIRE(en.factor(std::vector<double> {}).has_value());
  std::vector<double> ex;
  std::vector<double> eb(3, 1.0);
  auto er = en.solve(eb, ex);
  REQUIRE(er.has_value());
  CHECK(er->residual_norm == doctest::Approx(std::sqrt(3.0)));
  CHECK(qr_kernel_name(QrKernel::givens) == "givens");
  CHECK(qr_rank_policy_name(QrRankPolicy::basic) == "basic");
  CHECK(parse_column_ordering("COLAMD") == ColumnOrdering::colamd);
  CHECK_FALSE(parse_column_ordering("amd").has_value());
}

TEST_CASE("sparse QR: no allocation-sized surprises, refactor reuses")
{
  // factor twice with new values: same structure, same memory
  const auto a = gtlu_lsq::random_tall(80, 30, 4, 4);
  auto sym = analyze_qr(a.pattern);
  REQUIRE(sym.has_value());
  QrNumeric num(*sym);
  REQUIRE(num.factor(a.values).has_value());
  const auto bytes = num.memory_bytes();
  const auto b2 = gtlu_lsq::perturbed(a, 1e-3, 2);
  REQUIRE(num.factor(b2.values).has_value());
  CHECK(num.memory_bytes() == bytes);
  CHECK(num.stats().factors == 2);
}

TEST_CASE("sparse QR: threads share one Symbolic")
{
  const auto g = gtlu_lsq::synthetic_grid(300, 120, 5);
  const auto a = gtlu_lsq::se_jacobian(g);
  for (const auto k : {QrKernel::householder, QrKernel::givens}) {
    auto sym = analyze_qr(a.pattern, opts(k, ColumnOrdering::colamd));
    REQUIRE(sym.has_value());
    constexpr int threads = 8;
    std::vector<std::vector<double>> xs(threads);
    std::vector<int> ok(threads, 0);
    const auto work = [&](int t)
    {
      const auto at =
          gtlu_lsq::perturbed(a, 1e-3, static_cast<std::uint32_t>(t % 2));
      const auto b = random_vec(ux(a.m), 11);
      QrNumeric num(*sym);
      std::vector<double> x(ux(a.n));
      for (int rep = 0; rep < 3; ++rep) {
        if (!num.factor(at.values) || !num.solve(b, x)) {
          return;
        }
      }
      xs[static_cast<std::size_t>(t)] = x;
      ok[static_cast<std::size_t>(t)] = 1;
    };
    {
      std::vector<std::jthread> pool;
      pool.reserve(static_cast<std::size_t>(threads));
      for (int t = 0; t < threads; ++t) {
        pool.emplace_back(work, t);
      }
    }
    for (int t = 0; t < threads; ++t) {
      CHECK(ok[static_cast<std::size_t>(t)] == 1);
      // deterministic: same values, same bits
      CHECK(xs[static_cast<std::size_t>(t)]
            == xs[static_cast<std::size_t>(t % 2)]);
    }
  }
}

}  // namespace sparse_qr_test
