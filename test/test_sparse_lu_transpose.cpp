// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_transpose.cpp
 * @brief     Numeric::solve_transpose: A^T x = b on the factors of A
 *
 * Every available backend that has the transpose solve (builtin always;
 * KLU / SuperLU when built): random nonsymmetric sparse matrices of
 * several sizes and patterns against the residual bound
 * ||A^T x - b||_inf <= c eps ||A||_1 ||x||_inf, the adjoint identity
 * b^T (A^-1 c) = (A^-T b)^T c, permuted (zero-diagonal) matrices for the
 * pivoting backends, a symmetric permutation and a fill-heavy arrow for
 * the builtin static order, the call-order errors, fixed memory, and
 * concurrent transpose solves on per-thread Numerics of one Symbolic.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

using namespace gtlu;
namespace sparse_lu_transpose_test
{
using namespace gtlu;

namespace
{

constexpr double k_eps = std::numeric_limits<double>::epsilon();
/// c of the residual bound c·eps·||A||_1·||x||_inf (the c·eps convention
/// of the roundoff floors).  Measured (2026-12-09, builtin / KLU /
/// SuperLU, g++-15): the random diagonally dominant set peaks at 7.55,
/// so c = 1e2 is ~13x that.  The pivoting backends on the permuted
/// (zero-diagonal) matrices are measured against their forward solve
/// instead (see there).
constexpr double k_c = 1e2;

constexpr std::size_t ux(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

/// A square sparse matrix kept dense (row-major) for the reference
/// products and in CSC for the LU.
struct Mat
{
  Index n {0};
  std::vector<double> dense {};
  Pattern pattern {};
  std::vector<double> values {};
};

Mat from_dense(Index n, std::vector<double> dense)
{
  Mat m {.n = n, .dense = std::move(dense)};
  m.pattern.n = n;
  m.pattern.col_ptr.push_back(0);
  for (Index c = 0; c < n; ++c) {
    for (Index r = 0; r < n; ++r) {
      const double v = m.dense[(ux(r) * ux(n)) + ux(c)];
      if (v != 0.0) {
        m.pattern.row_idx.push_back(r);
        m.values.push_back(v);
      }
    }
    m.pattern.col_ptr.push_back(m.pattern.row_idx.size());
  }
  return m;
}

enum class Shape : std::uint8_t
{
  random,  ///< uniform density
  banded,  ///< bandwidth 3, nonsymmetric
  arrow,  ///< dense last row and column (no fill in the static order)
  arrow_up,  ///< dense first row and column (fills L and U completely)
};

/// Nonsymmetric, diagonally dominant by rows (static pivots pass).
Mat make(Index n, Shape shape, double density, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  const auto nn = ux(n);
  std::vector<double> a(nn * nn, 0.0);
  for (std::size_t r = 0; r < nn; ++r) {
    for (std::size_t c = 0; c < nn; ++c) {
      if (r == c) {
        continue;
      }
      bool on = false;
      switch (shape) {
        case Shape::random:
          on = unit(rng) < density;
          break;
        case Shape::banded:
          on = (c > r ? c - r : r - c) <= 3 && unit(rng) < 0.8;
          break;
        case Shape::arrow:
          on = r == nn - 1 || c == nn - 1;
          break;
        case Shape::arrow_up:
          on = r == 0 || c == 0;
          break;
      }
      if (on) {
        a[(r * nn) + c] = val(rng);
      }
    }
  }
  for (std::size_t r = 0; r < nn; ++r) {
    double off = 0.0;
    for (std::size_t c = 0; c < nn; ++c) {
      off += std::abs(a[(r * nn) + c]);
    }
    a[(r * nn) + r] = (1.0 + off) * (unit(rng) < 0.5 ? -1.0 : 1.0);
  }
  return from_dense(n, std::move(a));
}

/// P A Q: rows by `rp`, columns by `cp` (the dense reference follows).
Mat permute(const Mat& m,
            const std::vector<Index>& rp,
            const std::vector<Index>& cp)
{
  const auto nn = ux(m.n);
  std::vector<double> a(nn * nn, 0.0);
  for (std::size_t r = 0; r < nn; ++r) {
    for (std::size_t c = 0; c < nn; ++c) {
      a[(r * nn) + c] = m.dense[(ux(rp[r]) * nn) + ux(cp[c])];
    }
  }
  return from_dense(m.n, std::move(a));
}

std::vector<double> random_vec(Index n, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  std::vector<double> v(ux(n));
  for (auto& x : v) {
    x = val(rng);
  }
  return v;
}

double norm_inf(const std::vector<double>& v)
{
  double m = 0.0;
  for (const double x : v) {
    m = std::max(m, std::abs(x));
  }
  return m;
}

/// ||A||_1 (the inf-norm of A^T)
double norm1(const Mat& m)
{
  const auto nn = ux(m.n);
  double best = 0.0;
  for (std::size_t c = 0; c < nn; ++c) {
    double s = 0.0;
    for (std::size_t r = 0; r < nn; ++r) {
      s += std::abs(m.dense[(r * nn) + c]);
    }
    best = std::max(best, s);
  }
  return best;
}

/// ||A^T x - b||_inf / (eps ||A||_1 ||x||_inf)
double transpose_ratio(const Mat& m,
                       const std::vector<double>& x,
                       const std::vector<double>& b)
{
  const auto nn = ux(m.n);
  double res = 0.0;
  for (std::size_t c = 0; c < nn; ++c) {
    double acc = -b[c];
    for (std::size_t r = 0; r < nn; ++r) {
      acc += m.dense[(r * nn) + c] * x[r];
    }
    res = std::max(res, std::abs(acc));
  }
  const double scale = k_eps * norm1(m) * norm_inf(x);
  return scale > 0.0 ? res / scale : res;
}

/// ||A x - b||_inf / (eps ||A||_inf ||x||_inf): the forward solve's
/// backward error, the reference of a pivoting factorization's growth
double forward_ratio(const Mat& m,
                     const std::vector<double>& x,
                     const std::vector<double>& b)
{
  const auto nn = ux(m.n);
  double res = 0.0;
  double norm = 0.0;
  for (std::size_t r = 0; r < nn; ++r) {
    double acc = -b[r];
    double row = 0.0;
    for (std::size_t c = 0; c < nn; ++c) {
      acc += m.dense[(r * nn) + c] * x[c];
      row += std::abs(m.dense[(r * nn) + c]);
    }
    res = std::max(res, std::abs(acc));
    norm = std::max(norm, row);
  }
  const double scale = k_eps * norm * norm_inf(x);
  return scale > 0.0 ? res / scale : res;
}

double dot(const std::vector<double>& a, const std::vector<double>& b)
{
  return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}

/// The backends with a transpose solve available in this build.
std::vector<Backend> transpose_backends()
{
  std::vector<Backend> out {Backend::builtin};
  for (const auto b : {Backend::klu, Backend::superlu}) {
    if (is_available(b)) {
      out.push_back(b);
    }
  }
  return out;
}

/// Factor `m` with `b`, solve A^T x = rhs: the residual ratio.
double check_transpose(Backend b, const Mat& m, std::uint32_t seed)
{
  auto sym = analyze(b, m.pattern);
  REQUIRE_MESSAGE(sym.has_value(),
                  (sym ? std::string {} : std::string {sym.error().message}));
  Numeric num(*sym);
  auto f = num.factor(m.values);
  REQUIRE_MESSAGE(f.has_value(),
                  (f ? std::string {} : std::string {f.error().message}));
  const auto rhs = random_vec(m.n, seed);
  auto x = rhs;
  const auto st = num.solve_transpose(x);
  REQUIRE_MESSAGE(st.has_value(),
                  (st ? std::string {} : std::string {st.error().message}));
  const double ratio = transpose_ratio(m, x, rhs);
  CHECK(ratio <= k_c);
  return ratio;
}

/// Factor `m` with `b`: {transpose ratio, forward ratio} of one
/// factorization (same rhs seed for both solves).
std::pair<double, double> both_ratios(Backend b,
                                      const Mat& m,
                                      std::uint32_t seed)
{
  auto sym = analyze(b, m.pattern);
  REQUIRE_MESSAGE(sym.has_value(),
                  (sym ? std::string {} : std::string {sym.error().message}));
  Numeric num(*sym);
  auto f = num.factor(m.values);
  REQUIRE_MESSAGE(f.has_value(),
                  (f ? std::string {} : std::string {f.error().message}));
  const auto rhs = random_vec(m.n, seed);
  auto xt = rhs;
  REQUIRE(num.solve_transpose(xt).has_value());
  auto xf = rhs;
  REQUIRE(num.solve(xf).has_value());
  return {transpose_ratio(m, xt, rhs), forward_ratio(m, xf, rhs)};
}

}  // namespace

TEST_CASE("sparse LU transpose: random nonsymmetric matrices")  // NOLINT
{
  double worst = 0.0;
  for (const auto b : transpose_backends()) {
    CAPTURE(backend_name(b));
    std::uint32_t seed = 1;
    for (const Index n : {1, 2, 5, 20, 100, 400}) {
      for (const auto shape :
           {Shape::random, Shape::banded, Shape::arrow, Shape::arrow_up})
      {
        for (const double density : {0.02, 0.1, 0.4}) {
          if (shape != Shape::random && density != 0.1) {
            continue;  // the structured shapes ignore the density
          }
          CAPTURE(n);
          CAPTURE(static_cast<int>(shape));
          CAPTURE(density);
          const auto m = make(n, shape, density, seed);
          worst = std::max(worst, check_transpose(b, m, seed + 1000));
          ++seed;
        }
      }
    }
  }
  MESSAGE("largest ||A^T x - b|| / (eps ||A||_1 ||x||): ", worst);
}

TEST_CASE("sparse LU transpose: the adjoint identity")  // NOLINT
{
  // x_t = A^-T b, y = A^-1 c: b^T y = b^T A^-1 c = x_t^T c
  for (const auto b : transpose_backends()) {
    CAPTURE(backend_name(b));
    for (const Index n : {3, 50, 300}) {
      CAPTURE(n);
      const auto m =
          make(n, Shape::random, 0.05, 7U + static_cast<std::uint32_t>(n));
      auto sym = analyze(b, m.pattern);
      REQUIRE(sym.has_value());
      Numeric num(*sym);
      REQUIRE(num.factor(m.values).has_value());
      const auto bv = random_vec(n, 11);
      const auto cv = random_vec(n, 12);
      auto xt = bv;
      REQUIRE(num.solve_transpose(xt).has_value());
      auto y = cv;
      REQUIRE(num.solve(y).has_value());
      const double lhs = dot(bv, y);
      const double rhs = dot(xt, cv);
      const double scale =
          std::max(1.0, norm_inf(xt) * norm_inf(cv) * static_cast<double>(n));
      CHECK(std::abs(lhs - rhs) <= k_c * k_eps * scale);
      // and the defining one: x_t^T (A y) = (A^T x_t)^T y = b^T y
      std::vector<double> ay(ux(n), 0.0);
      for (std::size_t r = 0; r < ux(n); ++r) {
        for (std::size_t c = 0; c < ux(n); ++c) {
          ay[r] += m.dense[(r * ux(n)) + c] * y[c];
        }
      }
      CHECK(std::abs(dot(xt, ay) - dot(bv, y)) <= k_c * k_eps * scale);
    }
  }
}

TEST_CASE("sparse LU transpose: permuted and pivot-ordered matrices")  // NOLINT
{
  const Index n = 60;
  const auto base = make(n, Shape::random, 0.08, 99);
  std::vector<Index> perm(ux(n));
  std::ranges::iota(perm, Index {0});
  std::mt19937 rng(5);  // NOLINT(bugprone-random-generator-seed) reproducible
  std::ranges::shuffle(perm, rng);
  std::vector<Index> ident(ux(n));
  std::ranges::iota(ident, Index {0});

  SUBCASE("builtin: a symmetric permutation P A P^T (diagonal kept)")
  {
    const auto m = permute(base, perm, perm);
    CHECK(check_transpose(Backend::builtin, m, 3) <= k_c);
  }
  SUBCASE("builtin: an arrow pointing up fills L and U completely")
  {
    const auto m = make(40, Shape::arrow_up, 0.0, 17);
    auto sym = analyze(Backend::builtin, m.pattern);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(m.values).has_value());
    CHECK(num.fill_nnz() == 40U * 40U);
    CHECK(check_transpose(Backend::builtin, m, 4) <= k_c);
  }
  SUBCASE("pivoting backends: a row permutation (zero diagonal)")
  {
    // P A has zeros on the diagonal: the static order refuses it, KLU /
    // SuperLU pivot, and their transpose solve undoes both permutations.
    // Threshold pivoting (KLU tol 1e-3, SuperLU diag_pivot_thresh) lets
    // the factors grow, so the absolute ratio is not bounded by c: the
    // forward solve of the same factors has it too (measured: KLU
    // transpose / forward 1761 / 1729 and 80412 / 15423, SuperLU 743 /
    // 1552 and 326 / 72).  The transpose solve must be as backward stable
    // as the forward one up to c.
    std::vector<Index> shift(ux(n));
    for (Index i = 0; i < n; ++i) {
      shift[ux(i)] = (i + 7) % n;
    }
    const auto m = permute(base, shift, ident);
    for (const auto b : transpose_backends()) {
      if (b == Backend::builtin) {
        continue;
      }
      CAPTURE(backend_name(b));
      const auto mc = permute(base, perm, ident);
      for (const auto& [mat, seed] : {std::pair {&m, 5U}, std::pair {&mc, 6U}})
      {
        const auto [tr, fr] = both_ratios(b, *mat, seed);
        MESSAGE(backend_name(b),
                " seed ",
                seed,
                ": transpose ratio ",
                tr,
                ", forward ratio ",
                fr);
        CHECK(tr <= k_c * std::max(1.0, fr));
      }
    }
  }
}

TEST_CASE("sparse LU transpose: call order, refactor and memory")  // NOLINT
{
  const auto m = make(30, Shape::random, 0.1, 21);
  auto sym = analyze(Backend::builtin, m.pattern);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  std::vector<double> x(30, 1.0);
  // before a factor, and a wrong size: invalid, nothing touched
  const auto before = num.solve_transpose(x);
  REQUIRE_FALSE(before.has_value());
  CHECK(before.error().status == Status::invalid);
  REQUIRE(num.factor(m.values).has_value());
  std::vector<double> short_rhs(29, 1.0);
  const auto wrong = num.solve_transpose(short_rhs);
  REQUIRE_FALSE(wrong.has_value());
  CHECK(wrong.error().status == Status::invalid);
  CHECK(std::ranges::all_of(short_rhs, [](double v) { return v == 1.0; }));

  // counted as a solve; the memory stays fixed
  const auto bytes = num.memory_bytes();
  const auto solves = num.stats().solves;
  REQUIRE(num.solve_transpose(x).has_value());
  CHECK(num.stats().solves == solves + 1);
  CHECK(num.memory_bytes() == bytes);

  // a refactor with other values: the transpose solve follows them
  auto m2 = m;
  for (std::size_t q = 0; q < m2.values.size(); ++q) {
    m2.values[q] *= 1.0 + (0.01 * static_cast<double>(q % 5));
  }
  // the dense copy follows the CSC values
  for (Index c = 0; c < m2.n; ++c) {
    for (Index q = m2.pattern.col_ptr[c]; q < m2.pattern.col_ptr[c + 1]; ++q) {
      m2.dense[(ux(m2.pattern.row_idx[q]) * ux(m2.n)) + ux(c)] =
          m2.values[ux(q)];
    }
  }
  REQUIRE(num.refactor(m2.values).has_value());
  const auto rhs = random_vec(30, 8);
  auto xt = rhs;
  REQUIRE(num.solve_transpose(xt).has_value());
  CHECK(transpose_ratio(m2, xt, rhs) <= k_c);
  CHECK(num.memory_bytes() == bytes);

  // a failed refactor leaves the Numeric unfactored: invalid again
  auto bad = m.values;
  std::ranges::fill(bad, 0.0);
  REQUIRE_FALSE(num.refactor(bad).has_value());
  const auto after = num.solve_transpose(xt);
  REQUIRE_FALSE(after.has_value());
  CHECK(after.error().status == Status::invalid);
}

TEST_CASE(
    "sparse LU transpose: a transpose of a symmetric A is its solve")  // NOLINT
{
  // A = A^T: both sweeps give the same x (to roundoff)
  const Index n = 80;
  const auto a = make(n, Shape::random, 0.05, 31);
  std::vector<double> s(ux(n) * ux(n));
  for (std::size_t r = 0; r < ux(n); ++r) {
    for (std::size_t c = 0; c < ux(n); ++c) {
      s[(r * ux(n)) + c] = a.dense[(r * ux(n)) + c] + a.dense[(c * ux(n)) + r];
    }
  }
  const auto m = from_dense(n, std::move(s));
  auto sym = analyze(Backend::builtin, m.pattern);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(m.values).has_value());
  auto x = random_vec(n, 9);
  auto y = x;
  REQUIRE(num.solve(x).has_value());
  REQUIRE(num.solve_transpose(y).has_value());
  double diff = 0.0;
  for (std::size_t i = 0; i < ux(n); ++i) {
    diff = std::max(diff, std::abs(x[i] - y[i]));
  }
  CHECK(diff <= k_c * k_eps * norm1(m) * norm_inf(x));
}

TEST_CASE("sparse LU transpose: Eigen has none")  // NOLINT
{
  if (!is_available(Backend::eigen)) {
    return;
  }
  const auto m = make(10, Shape::random, 0.2, 41);
  auto sym = analyze(Backend::eigen, m.pattern);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(m.values).has_value());
  std::vector<double> x(10, 1.0);
  const auto r = num.solve_transpose(x);
  REQUIRE_FALSE(r.has_value());
  CHECK(r.error().status == Status::unavailable);
}

TEST_CASE("sparse LU transpose: concurrent solves on one Symbolic")  // NOLINT
{
  // the threading contract of `solve`: a Numeric per thread, the
  // Symbolic shared read-only; every thread's x equals the serial one
  // bit for bit
  const Index n = 200;
  const auto m = make(n, Shape::random, 0.03, 61);
  for (const auto b : transpose_backends()) {
    CAPTURE(backend_name(b));
    auto sym = analyze(b, m.pattern);
    REQUIRE(sym.has_value());
    const SymbolicPtr& shared = *sym;
    Numeric ref(shared);
    REQUIRE(ref.factor(m.values).has_value());
    constexpr int k_threads = 8;
    constexpr int k_reps = 50;
    std::vector<std::vector<double>> expected(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      expected[ux(t)] = random_vec(n, 100 + static_cast<std::uint32_t>(t));
      REQUIRE(ref.solve_transpose(expected[ux(t)]).has_value());
    }
    std::vector<int> ok(k_threads, 0);
    {
      std::vector<std::jthread> pool;
      pool.reserve(k_threads);
      for (int t = 0; t < k_threads; ++t) {
        pool.emplace_back(
            [&, t]
            {
              Numeric num(shared);
              if (!num.factor(m.values)) {
                return;
              }
              int good = 0;
              for (int r = 0; r < k_reps; ++r) {
                auto x = random_vec(n, 100 + static_cast<std::uint32_t>(t));
                if (num.solve_transpose(x) && x == expected[ux(t)]) {
                  ++good;
                }
              }
              ok[ux(t)] = good;
            });
      }
    }
    for (int t = 0; t < k_threads; ++t) {
      CHECK(ok[ux(t)] == k_reps);
    }
  }
}

}  // namespace sparse_lu_transpose_test
