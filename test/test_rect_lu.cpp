// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_rect_lu.cpp
 * @brief     Rectangular sparse LU: rank against the SVD, basis
 *            selection, null space, Peters-Wilkinson least squares, LP
 *            constraint matrices (opt-in real data)
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/rect_lu.hpp>
#include <gtlu/rect_pattern.hpp>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_qr.hpp>

#include "lsq_cases.hpp"

using namespace gtlu;

namespace rect_lu_test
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

/// B (m x k) C (k x n), sparse factors: rank k (generically).
Rect low_rank(Index m, Index n, Index k, std::uint32_t seed)
{
  const auto b = gtlu_lsq::random_tall(m, k, 3, seed);
  const auto c = gtlu_lsq::random_tall(n, k, 3, seed + 50);
  // A = B C^T
  std::vector<double> dense(ux(m) * ux(n), 0.0);
  for (const auto& eb : b.entries) {
    for (const auto& ec : c.entries) {
      if (eb.col == ec.col) {
        dense[(ux(eb.row) * ux(n)) + ux(ec.row)] += eb.value * ec.value;
      }
    }
  }
  Rect a;
  a.name = "low_rank";
  a.m = m;
  a.n = n;
  for (Index i = 0; i < m; ++i) {
    for (Index j = 0; j < n; ++j) {
      const double v = dense[(ux(i) * ux(n)) + ux(j)];
      if (v != 0.0) {
        a.entries.push_back({.row = i, .col = j, .value = v});
      }
    }
  }
  gtlu_lsq::finish(a);
  return a;
}

struct Factored
{
  RectLuSymbolicPtr sym;
  RectLuNumeric num;
};

Factored factor(const Rect& a, ColumnOrdering o = ColumnOrdering::natural)
{
  RectLuOptions opts;
  opts.ordering = o;
  auto sym = analyze_rect_lu(a.pattern, opts);
  REQUIRE(sym.has_value());
  RectLuNumeric num(*sym);
  REQUIRE(num.factor(a.values).has_value());
  return {.sym = *sym, .num = std::move(num)};
}

/// max |A N| / (||A||_F max|N|)
double null_residual(const Rect& a, const SparseColumns& nsp)
{
  double worst = 0.0;
  double nmax = 0.0;
  for (Index t = 0; t < nsp.cols; ++t) {
    std::vector<double> col(ux(a.n), 0.0);
    for (Index q = nsp.col_ptr[t]; q < nsp.col_ptr[t + 1]; ++q) {
      col[ux(nsp.row_idx[q])] = nsp.values[q];
      nmax = std::max(nmax, std::abs(nsp.values[q]));
    }
    for (const double v : gtlu_lsq::apply(a, col)) {
      worst = std::max(worst, std::abs(v));
    }
  }
  const double den = gtlu_lsq::fro(a) * std::max(nmax, 1.0);
  return den > 0.0 ? worst / den : worst;
}

/// The SVD rank when the spectrum has a clear gap at it (sigma_r /
/// sigma_{r+1} > 1e6), else -1 (no reference).
Index clear_rank(const gtlu_lsq::Svd& s)
{
  const Index r = s.rank();
  if (std::cmp_less(r, s.sigma.size())) {
    const double next = s.sigma[ux(r)];
    if (r > 0 && next > 0.0 && s.sigma[ux(r - 1)] / next < 1e6) {
      return -1;
    }
  }
  return r;
}

/// A with its columns in a random order (seeded)
Rect permute_columns(const Rect& a, std::uint32_t seed)
{
  std::vector<Index> perm(ux(a.n));
  std::ranges::iota(perm, Index {0});
  std::mt19937 rng(seed);
  std::ranges::shuffle(perm, rng);
  Rect b = a;
  b.name = a.name + "+perm";
  for (auto& e : b.entries) {
    e.col = perm[ux(e.col)];
  }
  gtlu_lsq::finish(b);
  return b;
}

struct QrRank
{
  Index rank {-1};
  double tol {0.0};
  double r_diag_min {0.0};
};

/// The QR rank of A
QrRank qr_rank_full(const Rect& a,
                    QrKernel kernel,
                    ColumnOrdering ordering,
                    bool supercolumns)
{
  QrOptions o;
  o.kernel = kernel;
  o.ordering = ordering;
  o.colamd.supercolumns = supercolumns;
  o.rank_policy = QrRankPolicy::basic;
  auto sym = analyze_qr(a.pattern, o);
  if (!sym) {
    return {.rank = -2};
  }
  QrNumeric num(*sym);
  if (!num.factor(a.values)) {
    return {.rank = -3};
  }
  return {.rank = num.rank(),
          .tol = num.stats().rank_tolerance,
          .r_diag_min = num.stats().r_diag_min};
}

Index qr_rank_of(const Rect& a,
                 QrKernel kernel,
                 ColumnOrdering ordering,
                 bool supercolumns)
{
  QrOptions o;
  o.kernel = kernel;
  o.ordering = ordering;
  o.colamd.supercolumns = supercolumns;
  o.rank_policy = QrRankPolicy::basic;
  auto sym = analyze_qr(a.pattern, o);
  if (!sym) {
    return -2;
  }
  QrNumeric num(*sym);
  if (!num.factor(a.values)) {
    return -3;
  }
  return num.rank();
}

/// Factor B = A(:, cols) (square) with the builtin LU: condest, or +inf
/// when singular.
double basis_condest(const Rect& a, std::span<const Index> cols)
{
  Rect b;
  b.m = a.m;
  b.n = static_cast<Index>(cols.size());
  for (Index k = 0; k < b.n; ++k) {
    const Index j = cols[ux(k)];
    for (Index q = a.pattern.col_ptr[j]; q < a.pattern.col_ptr[j + 1]; ++q) {
      b.entries.push_back(
          {.row = a.pattern.row_idx[q], .col = k, .value = a.values[ux(q)]});
    }
  }
  gtlu_lsq::finish(b);
  if (b.m != b.n) {
    return std::numeric_limits<double>::infinity();
  }
  Pattern p;
  p.n = b.n;
  p.col_ptr = b.pattern.col_ptr;
  p.row_idx = b.pattern.row_idx;
  Options o;
  o.pivoting = Pivoting::threshold;
  auto sym = analyze(Backend::builtin, p, o);
  if (!sym) {
    return std::numeric_limits<double>::infinity();
  }
  Numeric num(*sym);
  if (!num.factor(b.values)) {
    return std::numeric_limits<double>::infinity();
  }
  return num.condest(b.values).value_or(
      std::numeric_limits<double>::infinity());
}

}  // namespace

TEST_CASE("rect LU: small exact case, rank 2 of 3 x 4")
{
  // rows: r2 = r0 + r1
  Rect a;
  a.m = 3;
  a.n = 4;
  a.entries = {
      {.row = 0, .col = 0, .value = 1.0},
      {.row = 0, .col = 1, .value = 2.0},
      {.row = 1, .col = 1, .value = 1.0},
      {.row = 1, .col = 3, .value = 1.0},
      {.row = 2, .col = 0, .value = 1.0},
      {.row = 2, .col = 1, .value = 3.0},
      {.row = 2, .col = 3, .value = 1.0},
  };
  gtlu_lsq::finish(a);
  auto f = factor(a);
  CHECK(f.num.rank() == 2);
  CHECK(f.num.basis_columns().size() == 2);
  CHECK(f.num.nonbasic_columns().size() == 2);
  auto nsp = f.num.null_space();
  REQUIRE(nsp.has_value());
  CHECK(nsp->cols == 2);
  CHECK(null_residual(a, *nsp) <= 4.0 * k_eps);
  CHECK(f.num.stats().rank == 2);
  CHECK(f.num.stats().growth > 0.0);
}

TEST_CASE("rect LU: numerical rank against the SVD, every shape")
{
  struct Case
  {
    Rect a;
    Index rank;
  };
  std::vector<Case> cases;
  for (std::uint32_t s = 1; s <= 4; ++s) {
    cases.push_back({.a = gtlu_lsq::random_tall(60, 30, 4, s), .rank = 30});
    cases.push_back(
        {.a = gtlu_lsq::transposed(gtlu_lsq::random_tall(50, 25, 4, s)),
         .rank = 25});
    cases.push_back({.a = low_rank(40, 30, 7 + static_cast<Index>(s), s),
                     .rank = 7 + static_cast<Index>(s)});
    cases.push_back(
        {.a = gtlu_lsq::transposed(low_rank(45, 25, 5, s + 9)), .rank = 5});
    cases.push_back({.a = gtlu_lsq::duplicate_column(
                         gtlu_lsq::random_tall(50, 20, 3, s), 1, 7),
                     .rank = 19});
  }
  for (const auto& c : cases) {
    const auto svd = gtlu_lsq::dense_svd(c.a, 200);
    REQUIRE(svd.has_value());
    const Index ref = clear_rank(req(svd));
    CAPTURE(c.a.name);
    CAPTURE(c.a.m);
    CAPTURE(c.a.n);
    REQUIRE(ref == c.rank);
    for (const auto o : {ColumnOrdering::natural, ColumnOrdering::colamd}) {
      auto f = factor(c.a, o);
      CHECK(f.num.rank() == ref);
      auto nsp = f.num.null_space();
      REQUIRE(nsp.has_value());
      CHECK(nsp->cols == c.a.n - ref);
      CHECK(null_residual(c.a, *nsp) <= 1e-9);
      // the basis columns are independent: A(:, basis) has full column
      // rank (QR of the selection)
      Rect sel;
      sel.m = c.a.m;
      sel.n = f.num.rank();
      for (Index k = 0; k < sel.n; ++k) {
        const Index j = f.num.basis_columns()[ux(k)];
        for (Index q = c.a.pattern.col_ptr[j]; q < c.a.pattern.col_ptr[j + 1];
             ++q)
        {
          sel.entries.push_back({.row = c.a.pattern.row_idx[q],
                                 .col = k,
                                 .value = c.a.values[ux(q)]});
        }
      }
      gtlu_lsq::finish(sel);
      const auto ss = gtlu_lsq::dense_svd(sel, 200);
      REQUIRE(ss.has_value());
      CHECK(req(ss).rank() == sel.n);
    }
  }
}

TEST_CASE("rect LU: Peters-Wilkinson least squares against the SVD")
{
  for (std::uint32_t s = 1; s <= 5; ++s) {
    const auto a = gtlu_lsq::random_tall(80, 30, 4, s);
    const auto svd = gtlu_lsq::dense_svd(a, 200);
    REQUIRE(svd.has_value());
    std::mt19937 rng(s);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> b(80);
    for (auto& v : b) {
      v = u(rng);
    }
    auto f = factor(a, ColumnOrdering::colamd);
    std::vector<double> x(30);
    auto rep = f.num.least_squares(b, x);
    REQUIRE(rep.has_value());
    CHECK(rep->rank == 30);
    CHECK(gtlu_lsq::rel_err(x, req(svd).pinv_solve(b))
          <= 1e3 * k_eps * req(svd).kappa() * req(svd).kappa());
    CHECK(rep->normal_residual
          <= 1e-10 * gtlu_lsq::fro(a) * rep->residual_norm);
  }
  // rank deficient: the basic solution reaches the minimum residual
  const auto a =
      gtlu_lsq::duplicate_column(gtlu_lsq::random_tall(60, 20, 4, 3), 2, 5);
  std::vector<double> b(60, 1.0);
  auto f = factor(a);
  std::vector<double> x(20);
  auto rep = f.num.least_squares(b, x);
  REQUIRE(rep.has_value());
  CHECK(rep->rank == 19);
  const auto svd = gtlu_lsq::dense_svd(a, 100);
  REQUIRE(svd.has_value());
  const auto ax = gtlu_lsq::apply(a, req(svd).pinv_solve(b));
  double rref = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    rref += (b[i] - ax[i]) * (b[i] - ax[i]);
  }
  CHECK(rep->residual_norm == doctest::Approx(std::sqrt(rref)).epsilon(1e-9));
}

TEST_CASE("rect LU: priority order and API errors")
{
  const auto a = gtlu_lsq::random_tall(20, 10, 3, 2);
  // [A | I]: with the slacks last, the structural columns are taken first
  Rect ai = a;
  ai.n = a.n + a.m;
  for (Index i = 0; i < a.m; ++i) {
    ai.entries.push_back({.row = i, .col = a.n + i, .value = 1.0});
  }
  gtlu_lsq::finish(ai);
  auto f = factor(ai);
  CHECK(f.num.rank() == 20);
  const auto basis = f.num.basis_columns();
  CHECK(std::ranges::count_if(basis, [&](Index j) { return j < a.n; }) == 10);
  CHECK(basis_condest(ai, basis) < 1e8);
  // a reversed priority picks the slacks: B = I
  std::vector<Index> prio(ux(ai.n));
  for (Index j = 0; j < ai.n; ++j) {
    prio[ux(j)] = ai.n - 1 - j;
  }
  auto sym = analyze_rect_lu(ai.pattern, {}, prio);
  REQUIRE(sym.has_value());
  RectLuNumeric num(*sym);
  REQUIRE(num.factor(ai.values).has_value());
  CHECK(std::ranges::all_of(num.basis_columns(),
                            [&](Index j) { return j >= a.n; }));
  // errors
  RectLuOptions bad;
  bad.threshold_u = 0.0;
  CHECK_FALSE(analyze_rect_lu(a.pattern, bad).has_value());
  bad = {};
  bad.refine_steps = 9;
  CHECK_FALSE(analyze_rect_lu(a.pattern, bad).has_value());
  std::vector<Index> notperm(ux(a.n), 0);
  CHECK_FALSE(analyze_rect_lu(a.pattern, {}, notperm).has_value());
  auto s2 = analyze_rect_lu(a.pattern);
  REQUIRE(s2.has_value());
  RectLuNumeric n2(*s2);
  CHECK_FALSE(n2.null_space().has_value());
  auto vals = a.values;
  vals[0] = std::numeric_limits<double>::infinity();
  CHECK(n2.factor(vals).error().status == Status::invalid_value);
  std::vector<double> x(3);
  std::vector<double> b(20);
  REQUIRE(n2.factor(a.values).has_value());
  CHECK(n2.least_squares(b, x).error().status == Status::invalid);
}

TEST_CASE("QR: the rank does not depend on the column order")
{
  // rank-deficient cases, tall and wide; every random column order, both
  // kernels and both orderings must give the SVD rank (dead columns get
  // no reflection, and dead rows are merged before the rank is read)
  std::vector<Rect> cases;
  for (std::uint32_t s = 1; s <= 3; ++s) {
    cases.push_back(low_rank(40, 30, 7 + static_cast<Index>(s), s));
    cases.push_back(gtlu_lsq::transposed(low_rank(45, 25, 5, s + 9)));
    cases.push_back(
        gtlu_lsq::duplicate_column(gtlu_lsq::random_tall(50, 20, 3, s), 1, 7));
    cases.push_back(gtlu_lsq::transposed(gtlu_lsq::duplicate_column(
        gtlu_lsq::random_tall(60, 30, 3, s + 20), 2, 9)));
    // square and nearly square, sparse: small live sets, where a
    // reflection spent on a dead column is missed by a later one
    auto sq = gtlu_lsq::random_tall(30, 30, 2, s + 40);
    sq = gtlu_lsq::duplicate_column(sq, 0, 5);
    sq = gtlu_lsq::duplicate_column(sq, 11, 12);
    cases.push_back(sq);
    cases.push_back(gtlu_lsq::transposed(sq));
    cases.push_back(gtlu_lsq::transposed(gtlu_lsq::duplicate_column(
        gtlu_lsq::random_tall(26, 24, 2, s + 60), 3, 4)));
  }
  int misses = 0;
  int trials = 0;
  for (const auto& a0 : cases) {
    const auto svd = gtlu_lsq::dense_svd(a0, 200);
    REQUIRE(svd.has_value());
    const Index ref = clear_rank(req(svd));
    REQUIRE(ref >= 0);
    for (std::uint32_t seed = 0; seed < 8; ++seed) {
      const auto a = seed == 0 ? a0 : permute_columns(a0, seed);
      for (const auto k : {QrKernel::householder, QrKernel::givens}) {
        for (const auto o : {ColumnOrdering::natural, ColumnOrdering::colamd}) {
          for (const bool sc : {false, true}) {
            ++trials;
            CAPTURE(a.name);
            CAPTURE(a.m);
            CAPTURE(a.n);
            CAPTURE(seed);
            CAPTURE(qr_kernel_name(k));
            CAPTURE(column_ordering_name(o));
            CAPTURE(sc);
            const auto q = qr_rank_full(a, k, o, sc);
            if (q.rank == ref) {
              continue;
            }
            // the documented exception (no column pivoting): a dependent
            // column whose r_kk is roundoff amplified by the conditioning
            // of the leading columns, above tol (up to 136 tol measured,
            // square row-duplicated sparse cases, Householder + colamd);
            // never a lost rank, and the rect LU rank stays exact
            ++misses;
            CHECK(q.rank == ref + 1);
            CHECK(q.r_diag_min <= 1e3 * q.tol);
            CHECK(factor(a, ColumnOrdering::colamd).num.rank() == ref);
            CHECK(k == QrKernel::householder);
          }
        }
      }
    }
  }
  MESSAGE("QR rank != SVD rank in " << misses << " of " << trials
                                    << " (case, order, kernel) trials");
  // rare: under 2 % of the trials
  CHECK(misses * 50 <= trials);
}

TEST_CASE("rect LU + QR: LP constraint matrices (opt-in real data)")
{
  // opt-in: GTLU_REAL_MATRICES_DIR = the extraction staging dir (its
  // src/lp/*.mps and basis/<case>/raw/*_records.json); the data stay
  // outside the repository
  const char* env = std::getenv("GTLU_REAL_MATRICES_DIR");
  if (env == nullptr || *env == '\0' || !std::filesystem::is_directory(env)) {
    MESSAGE("GTLU_REAL_MATRICES_DIR not set: LP matrices skipped");
    return;
  }
  const std::filesystem::path dir = std::filesystem::path(env) / "src" / "lp";
  const std::vector<std::pair<std::string, std::string>> lps {
      {"uc_small", "mip_uc_small"},
      {"ieee_24b_tep", "mip_ieee_24b_tep"},
      {"ieee_9b", "cuopt_barrier_interior_ieee_9b"},
      {"uc_daily_breaks", "mip_uc_daily_breaks"},
      {"ieee_14b", "cuopt_barrier_interior_ieee_14b"},
  };
  for (const auto& [name, basis_case] : lps) {
    const auto file = dir / (name + ".mps");
    if (!std::filesystem::exists(file)) {
      MESSAGE(name << ": not present, skipped");
      continue;
    }
    CAPTURE(name);
    // [A | I]: wide, rank m; basis selection = a crash
    const auto ai = gtlu_lsq::lp_from_mps(file, /*slacks=*/true);
    REQUIRE(ai.has_value());
    auto f = factor(*ai);
    CHECK(f.num.rank() == ai->m);
    const auto basis = f.num.basis_columns();
    const double kb = basis_condest(*ai, basis);
    CHECK(kb < 1e12);
    // the optimal basis of the same LP (HiGHS, the staging dir), the
    // reference of a good basis
    double kopt = -1.0;
    const auto opt_file = std::filesystem::path(env) / "basis" / basis_case
        / "raw" / (basis_case + "_optimal.mtx");
    if (const auto bo = gtlu_lsq::read_mtx(opt_file); bo && bo->m == ai->m) {
      std::vector<Index> all(ux(bo->n));
      for (Index j = 0; j < bo->n; ++j) {
        all[ux(j)] = j;
      }
      kopt = basis_condest(*bo, all);
    }
    const auto structural = std::ranges::count_if(
        basis, [&](Index j) { return j < ai->n - ai->m; });
    // [A]: rank, null space, minimum-norm solution of A x = A x_t
    const auto a = gtlu_lsq::lp_from_mps(file, /*slacks=*/false);
    REQUIRE(a.has_value());
    auto fa = factor(*a, ColumnOrdering::colamd);
    const Index r = fa.num.rank();
    auto nsp = fa.num.null_space();
    REQUIRE(nsp.has_value());
    CHECK(nsp->cols == a->n - r);
    CHECK(null_residual(*a, *nsp) <= 1e-8);
    Index svd_rank = -1;
    if (std::max(a->m, a->n) <= 700) {
      const auto svd = gtlu_lsq::dense_svd(*a, 700);
      REQUIRE(svd.has_value());
      svd_rank = clear_rank(req(svd));
      if (svd_rank >= 0) {
        CHECK(r == svd_rank);
      }
    }
    std::vector<double> xt(ux(a->n));
    // NOLINTNEXTLINE(bugprone-random-generator-seed): reproducible
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (auto& v : xt) {
      v = u(rng);
    }
    const auto b = gtlu_lsq::apply(*a, xt);
    QrOptions qo;
    qo.rank_policy = QrRankPolicy::basic;
    double min_norm_res = -1.0;
    auto qs = analyze_qr(a->pattern, qo);
    REQUIRE(qs.has_value());
    QrNumeric qn(*qs);
    REQUIRE(qn.factor(a->values).has_value());
    const Index qr_rank = qn.rank();
    CHECK(qr_rank == r);
    // the QR rank in any column order, with and without supercolumns
    if (svd_rank >= 0) {
      for (std::uint32_t seed = 0; seed < 6; ++seed) {
        const auto ap = seed == 0 ? *a : permute_columns(*a, seed);
        for (const auto k : {QrKernel::householder, QrKernel::givens}) {
          for (const bool sc : {false, true}) {
            CAPTURE(seed);
            CAPTURE(qr_kernel_name(k));
            CAPTURE(sc);
            CHECK(qr_rank_of(ap, k, ColumnOrdering::colamd, sc) == svd_rank);
          }
        }
      }
    }
    if (a->m < a->n) {
      std::vector<double> x(ux(a->n));
      auto rep = qn.solve(b, x);
      REQUIRE(rep.has_value());
      min_norm_res = rep->residual_norm / gtlu_lsq::norm2(b);
      CHECK(min_norm_res <= 1e-8);
      // minimum norm: never longer than the x_t that generated b
      CHECK(gtlu_lsq::norm2(x) <= gtlu_lsq::norm2(xt) * (1.0 + 1e-10));
    }
    MESSAGE(name << ": [A|I] " << ai->m << " x " << ai->n << " basis "
                 << structural << " structural, condest(B) " << kb
                 << " (optimal basis " << kopt << ")"
                 << "; [A] rank LU " << r << " QR " << qr_rank << " SVD "
                 << svd_rank << ", null space " << nsp->cols
                 << " cols, min-norm rel residual " << min_norm_res);
  }
}

}  // namespace rect_lu_test
