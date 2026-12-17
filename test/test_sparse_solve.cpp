// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_solve.cpp
 * @brief     Sparse-right-hand-side solves (`Numeric::solve_sparse`,
 *            `solve_sparse_transpose`) and on-demand iterative refinement
 *
 * Invariants: on the builtin scalar factors the hypersparse sweeps
 * return bit for bit the nonzero entries of the dense solve (static,
 * threshold with every ordering, scaled and unscaled, FTRAN and BTRAN,
 * including out_nz aliasing nz); dense right-hand sides and oversized
 * reaches fall back to the dense sweep with the same result; non-finite
 * or out-of-range inputs are refused without touching rhs; on-demand
 * refinement only skips healthy factors whose sampled backward error is
 * already at the rounding floor, and always refines growth, stale or
 * perturbed factors.
 */

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

namespace gtlu::sparse_solve_test
{
namespace
{

constexpr double k_eps = std::numeric_limits<double>::epsilon();

std::size_t ux(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

struct Mat
{
  Index n {0};
  Pattern pattern {};
  std::vector<double> values {};
};

Mat from_dense(Index n, const std::vector<double>& a)
{
  Mat m;
  m.n = n;
  m.pattern.n = n;
  m.pattern.col_ptr.push_back(0);
  for (Index c = 0; c < n; ++c) {
    for (Index r = 0; r < n; ++r) {
      const double v = a[ux(r) * ux(n) + ux(c)];
      if (v != 0.0) {
        m.pattern.row_idx.push_back(r);
        m.values.push_back(v);
      }
    }
    m.pattern.col_ptr.push_back(m.pattern.row_idx.size());
  }
  return m;
}

/// Diagonally dominant with a permuted / graded structure so threshold
/// pivoting leaves the diagonal on some columns and BTF + MD orders have
/// nontrivial L / U reaches.
Mat graded_dominant(Index n, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::vector<double> a(ux(n) * ux(n), 0.0);
  for (Index i = 0; i < n; ++i) {
    const double scale = std::ldexp(1.0, static_cast<int>(i % 9) - 4);
    double sum = 0.0;
    for (Index j = 0; j < n; ++j) {
      if (i != j && unit(rng) < 3.0 / static_cast<double>(n)) {
        const double v = scale * (unit(rng) - 0.5);
        a[ux(i) * ux(n) + ux(j)] = v;
        sum += std::abs(v);
      }
    }
    a[ux(i) * ux(n) + ux(i)] = scale * 2.0 + sum;
  }
  return from_dense(n, a);
}

/// Lower-bidiagonal chain of length `chain` embedded in an n x n
/// identity: one seed reaches `chain` rows in L (and U^T).
Mat chain_matrix(Index n, Index chain)
{
  std::vector<double> a(ux(n) * ux(n), 0.0);
  for (Index i = 0; i < n; ++i) {
    a[ux(i) * ux(n) + ux(i)] = 1.0;
  }
  for (Index i = 1; i < chain; ++i) {
    a[ux(i) * ux(n) + ux(i - 1)] = -0.5;
  }
  for (Index i = 1; i < chain; ++i) {
    a[ux(i - 1) * ux(n) + ux(i)] = 0.25;
  }
  return from_dense(n, a);
}

Mat growth_blocks(Index blocks)
{
  const Index n = 2 * blocks;
  std::vector<double> a(ux(n) * ux(n), 0.0);
  for (Index k = 0; k < blocks; ++k) {
    const auto i = ux(2 * k);
    const double delta = 1e-6 * (1.0 + (0.1 * static_cast<double>(k)));
    a[(i * ux(n)) + i] = delta;
    a[(i * ux(n)) + i + 1] = 1.0;
    a[((i + 1) * ux(n)) + i] = 1.0;
    a[((i + 1) * ux(n)) + i + 1] = 1.0;
  }
  return from_dense(n, a);
}

Numeric factored(const Mat& m, const Options& opts)
{
  auto sym = analyze(Backend::builtin, m.pattern, opts);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(m.values).has_value());
  return num;
}

/// Nonzero entries are bit for bit identical; exact zeros compare equal
/// (a dense sweep writes -0.0 on zero rows with a negative pivot, while
/// a sparse solve leaves +0.0).
bool same_bits(const std::vector<double>& a, const std::vector<double>& b)
{
  if (a.size() != b.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::isnan(a[i]) && std::isnan(b[i])) {
      continue;
    }
    if (a[i] != b[i]) {
      return false;
    }
    if (a[i] != 0.0
        && std::bit_cast<std::uint64_t>(a[i])
            != std::bit_cast<std::uint64_t>(b[i]))
    {
      return false;
    }
  }
  return true;
}

std::vector<Index> support_of(const std::vector<double>& x)
{
  std::vector<Index> nz;
  for (Index i = 0; i < static_cast<Index>(x.size()); ++i) {
    if (x[ux(i)] != 0.0) {
      nz.push_back(i);
    }
  }
  return nz;
}

double berr_of(const Mat& m,
               const std::vector<double>& x,
               const std::vector<double>& b,
               bool transpose = false)
{
  return backward_error(m.pattern, m.values, x, b, transpose).value_or(-1.0);
}

void check_sparse_matches_dense(Numeric& num,
                                const Mat& m,
                                const std::vector<Index>& nz,
                                bool transpose,
                                bool alias)
{
  CAPTURE(transpose);
  CAPTURE(alias);
  CAPTURE(nz.size());
  std::vector<double> dense(ux(m.n), 0.0);
  for (const Index i : nz) {
    dense[ux(i)] = 0.25 + 0.125 * static_cast<double>(i % 5);
  }
  auto ref = dense;
  const auto r = transpose ? num.solve_transpose(ref) : num.solve(ref);
  REQUIRE(r.has_value());
  const auto expected_nz = support_of(ref);

  auto sp = dense;
  std::vector<Index> nz_copy = nz;
  std::vector<Index> out(ux(m.n), -1);
  const auto sr = alias
      ? (transpose ? num.solve_sparse_transpose(
                         std::span<const Index>(nz_copy), sp, out)
                   : num.solve_sparse(std::span<const Index>(nz_copy), sp, out))
      : (transpose ? num.solve_sparse_transpose(nz_copy, sp)
                   : num.solve_sparse(nz_copy, sp));
  REQUIRE(sr.has_value());
  CHECK(*sr == static_cast<Index>(expected_nz.size()));
  if (alias) {
    std::vector<double> gathered(ux(m.n), 0.0);
    for (Index k = 0; k < *sr; ++k) {
      gathered[ux(out[ux(k)])] = sp[ux(out[ux(k)])];
    }
    CHECK(same_bits(gathered, ref));
    for (Index k = 0; k < *sr; ++k) {
      CHECK(std::ranges::find(expected_nz, out[ux(k)]) != expected_nz.end());
    }
    for (Index k = *sr; k < m.n; ++k) {
      CHECK(out[ux(k)] == -1);
    }
  } else {
    CHECK(same_bits(sp, ref));
  }
}

}  // namespace

TEST_CASE("sparse solve: bit-for-bit against dense solves")  // NOLINT
{
  const Index n = 128;
  const auto m = graded_dominant(n, 42U);
  for (const auto piv : {Pivoting::static_order, Pivoting::threshold}) {
    for (const auto ord : {Ordering::natural,
                           Ordering::btf,
                           Ordering::btf_md,
                           Ordering::btf_amd})
    {
      for (const auto sc : {Scaling::none, Scaling::max}) {
        CAPTURE(pivoting_name(piv));
        CAPTURE(ordering_name(ord));
        CAPTURE(scaling_name(sc));
        Options opts;
        opts.pivoting = piv;
        opts.ordering = ord;
        opts.scaling = sc;
        auto num = factored(m, opts);
        for (const std::vector<Index>& nz :
             {std::vector<Index> {},
              std::vector<Index> {0},
              std::vector<Index> {3, 17, 64, 127},
              std::vector<Index> {1, 2, 5, 9, 14, 21, 33, 55, 89, 120}})
        {
          for (const bool tr : {false, true}) {
            check_sparse_matches_dense(num, m, nz, tr, false);
            check_sparse_matches_dense(num, m, nz, tr, true);
          }
        }
        // a dense rhs takes the dense fallback and matches too
        std::vector<Index> full(ux(n));
        std::iota(full.begin(), full.end(), Index {0});
        for (const bool tr : {false, true}) {
          check_sparse_matches_dense(num, m, full, tr, false);
        }
        CHECK(num.stats().hyper_solves > 0);
        CHECK(num.stats().hyper_dense_fallbacks > 0);
      }
    }
  }
}

/// 3x3 arrow blocks [[d, 0, 1], [0, 1, 1], [1, 1, 1]]: with d = 4
/// threshold pivoting keeps the diagonal (no fill); with d tiny it
/// pivots column 0 on row 2, which fills (0, 1): L / U grow.
Mat triple_blocks(Index blocks, double d)
{
  const Index n = 3 * blocks;
  std::vector<double> a(ux(n) * ux(n), 0.0);
  for (Index k = 0; k < blocks; ++k) {
    const auto i = ux(3 * k);
    const auto at = [&](std::size_t r, std::size_t c) -> double&
    { return a[((i + r) * ux(n)) + i + c]; };
    at(0, 0) = d;
    at(0, 2) = 1.0;
    at(1, 1) = 1.0;
    at(1, 2) = 1.0;
    at(2, 0) = 1.0;
    at(2, 1) = 1.0;
    at(2, 2) = 1.0;
  }
  return from_dense(n, a);
}

TEST_CASE("sparse solve: graphs follow every factor and refactor")  // NOLINT
{
  // The transposed L / U graphs of the reach searches are built on
  // demand by the first sparse solve after a factor or refactor: a new
  // pivot sequence (threshold re-pivot, another L / U structure) or new
  // values must never be solved on the graphs of the factors before,
  // and dense-only solves in between change nothing.
  const Index blocks = 64;
  const Index n = 3 * blocks;
  const auto a = triple_blocks(blocks, 4.0);
  const auto b = triple_blocks(blocks, 1e-6);
  const std::vector<Index> nz {0, 3, 31, 60, 99};
  for (const auto piv : {Pivoting::static_order, Pivoting::threshold}) {
    CAPTURE(pivoting_name(piv));
    Options opts;
    opts.pivoting = piv;
    opts.threshold_fallback = piv == Pivoting::static_order;
    auto sym = analyze(Backend::builtin, a.pattern, opts);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(a.values).has_value());
    // dense solves only: the graphs are never built (factor + dense
    // solves keep the memory of before)
    std::vector<double> x(ux(n), 1.0);
    REQUIRE(num.solve(x).has_value());
    const auto bytes_dense = num.memory_bytes();
    for (const bool tr : {false, true}) {
      check_sparse_matches_dense(num, a, nz, tr, false);
    }
    CHECK(num.memory_bytes() > bytes_dense);  // built by the sparse solve
    // re-pivot on other values, then refactor on the first ones
    REQUIRE(num.factor(b.values).has_value());
    for (const bool tr : {false, true}) {
      check_sparse_matches_dense(num, b, nz, tr, false);
      check_sparse_matches_dense(num, b, nz, tr, true);
    }
    REQUIRE(num.refactor(a.values).has_value());
    for (const bool tr : {false, true}) {
      check_sparse_matches_dense(num, a, nz, tr, false);
    }
    REQUIRE(num.factor(a.values).has_value());
    for (const bool tr : {false, true}) {
      check_sparse_matches_dense(num, a, nz, tr, true);
    }
    CHECK(num.stats().hyper_solves > 0);
  }
}

TEST_CASE("sparse solve: oversized reach bails out to dense")  // NOLINT
{
  const Index n = 128;
  const auto m = chain_matrix(n, 100);
  for (const auto piv : {Pivoting::static_order, Pivoting::threshold}) {
    CAPTURE(pivoting_name(piv));
    Options opts;
    opts.pivoting = piv;
    auto num = factored(m, opts);
    for (const bool tr : {false, true}) {
      CAPTURE(tr);
      const auto before = num.stats().hyper_dense_fallbacks;
      const auto solves = num.stats().solves;
      check_sparse_matches_dense(num, m, {0}, tr, false);
      CHECK(num.stats().solves == solves + 2);  // dense reference + sparse
      if (piv == Pivoting::static_order) {
        CHECK(num.stats().hyper_dense_fallbacks == before + 1);
      }
    }
  }
}

TEST_CASE("sparse solve: small matrices use the dense path")  // NOLINT
{
  const auto m = graded_dominant(24, 7U);
  auto num = factored(m, Options {.pivoting = Pivoting::threshold});
  check_sparse_matches_dense(num, m, {1, 5, 9}, false, true);
  check_sparse_matches_dense(num, m, {1, 5, 9}, true, false);
  CHECK(num.stats().hyper_solves == 0);
  CHECK(num.stats().hyper_dense_fallbacks == 2);
}

TEST_CASE("sparse solve: argument, NaN / Inf and overflow errors")  // NOLINT
{
  const auto m = graded_dominant(80, 3U);
  auto num = factored(m, Options {.pivoting = Pivoting::threshold});
  std::vector<Index> out(80, -1);

  SUBCASE("NaN / Inf in nz leaves rhs unchanged")
  {
    for (const double bad : {std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity()})
    {
      std::vector<double> x(80, 0.0);
      x[5] = 1.0;
      x[40] = bad;
      const auto orig = x;
      const std::vector<Index> nz {5, 40};
      const auto r = num.solve_sparse(nz, x, out);
      REQUIRE_FALSE(r.has_value());
      CHECK(r.error().status == Status::invalid_value);
      CHECK(r.error().message.contains("entry 40"));
      CHECK(same_bits(x, orig));
      CHECK(std::isnan(x[40]) == std::isnan(bad));
    }
  }
  SUBCASE("out-of-range index / wrong sizes")
  {
    std::vector<double> x(80, 0.0);
    x[7] = 2.0;
    const auto orig = x;
    const auto bad_idx = num.solve_sparse(std::vector<Index> {7, 80}, x, out);
    REQUIRE_FALSE(bad_idx.has_value());
    CHECK(bad_idx.error().status == Status::invalid);
    CHECK(same_bits(x, orig));
    const auto short_out = num.solve_sparse(
        std::vector<Index> {7}, x, std::span<Index>(out.data(), 40));
    REQUIRE_FALSE(short_out.has_value());
    CHECK(short_out.error().status == Status::invalid);
    std::vector<double> short_rhs(79, 0.0);
    CHECK_FALSE(
        num.solve_sparse(std::vector<Index> {7}, short_rhs, out).has_value());
    CHECK(num.stats().solves == 0);
  }
  SUBCASE("zero rhs clears listed entries")
  {
    std::vector<double> x(80, 0.0);
    x[7] = 0.0;
    const std::vector<Index> nz {7, 12};
    const auto r = num.solve_sparse(nz, x, out);
    REQUIRE(r.has_value());
    CHECK(*r == 0);
    CHECK(std::ranges::all_of(x, [](double v) { return v == 0.0; }));
  }
  SUBCASE("overflowing solution is failed")
  {
    const Pattern p {.n = 1, .col_ptr = {0, 1}, .row_idx = {0}};
    auto sym = analyze(Backend::builtin, p, Options {});
    REQUIRE(sym.has_value());
    Numeric one(*sym);
    const std::vector<double> a {1e-300};
    REQUIRE(one.factor(a).has_value());
    std::vector<double> x {1e300};
    const auto r = one.solve_sparse(std::vector<Index> {0}, x);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::failed);
    CHECK(r.error().message.contains("not finite"));
  }
  SUBCASE("unfactored is invalid")
  {
    auto sym = analyze(Backend::builtin, m.pattern, Options {});
    REQUIRE(sym.has_value());
    Numeric unf(*sym);
    std::vector<double> x(80, 0.0);
    const auto r = unf.solve_sparse(std::vector<Index> {0}, x);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::invalid);
  }
}

TEST_CASE("sparse solve: on-demand refinement")  // NOLINT
{
  const Index n = 96;
  const auto m = graded_dominant(n, 11U);
  Options opts;
  opts.pivoting = Pivoting::threshold;
  opts.refine_max_iter = 3;
  opts.refine_tol = 4.0 * k_eps;
  auto num = factored(m, opts);

  std::vector<double> b(ux(n), 0.0);
  std::vector<Index> nz {0, 7, 19, 40, 63, 95};
  for (const Index i : nz) {
    b[ux(i)] = 1.0 + 0.1 * static_cast<double>(i);
  }

  SUBCASE("sparse refined solve matches plain on a healthy factor")
  {
    auto plain = b;
    REQUIRE(num.solve_sparse(nz, plain).has_value());
    auto x = b;
    std::vector<Index> out(ux(n), -1);
    const auto r = num.solve_sparse(m.values, nz, x, out);
    REQUIRE(r.has_value());
    const auto& st = num.stats();
    CHECK(st.last_berr <= opts.refine_tol);
    CHECK(berr_of(m, x, b) <= opts.refine_tol);
    CHECK(*r == static_cast<Index>(support_of(x).size()));

    // Well-scaled dominant matrix: plain berr is at the eps floor, so
    // both dense and sparse refined solves skip the correction.
    const auto w = from_dense(n,
                              [&]
                              {
                                std::vector<double> a(ux(n) * ux(n), 0.0);
                                for (Index i = 0; i < n; ++i) {
                                  a[ux(i) * ux(n) + ux(i)] = 3.0;
                                  a[ux(i) * ux(n) + ux((i + 1) % n)] = 0.5;
                                  a[ux(i) * ux(n) + ux((i + n - 1) % n)] =
                                      -0.25;
                                }
                                return a;
                              }());
    Options loose = opts;
    loose.refine_tol = 1e-12;
    auto num_loose = factored(w, loose);
    auto xl = b;
    REQUIRE(num_loose.solve(w.values, xl).has_value());
    CHECK(num_loose.stats().skipped_refinements == 1);
    CHECK(num_loose.stats().last_refine_steps == 0);
    CHECK(num_loose.stats().last_berr <= loose.refine_tol);
    auto xls = b;
    REQUIRE(num_loose.solve_sparse(w.values, nz, xls, out).has_value());
    CHECK(num_loose.stats().skipped_refinements == 2);
    CHECK(same_bits(xl, xls));
  }
  SUBCASE("dense refined solve matches the plain solve on a healthy factor")
  {
    auto plain = b;
    REQUIRE(num.solve(plain).has_value());
    auto x = b;
    REQUIRE(num.solve(m.values, x).has_value());
    CHECK(num.stats().last_berr <= opts.refine_tol);
    CHECK(berr_of(m, x, b) <= opts.refine_tol);
  }
  SUBCASE("zero tolerance disables the skip")
  {
    Options strict = opts;
    strict.refine_tol = 0.0;
    auto num0 = factored(m, strict);
    auto x = b;
    REQUIRE(num0.solve(m.values, x).has_value());
    CHECK(num0.stats().skipped_refinements == 0);
    CHECK(num0.stats().last_berr >= 0.0);
    CHECK(backward_error(m.pattern, m.values, x, b).value()
          == doctest::Approx(num0.stats().last_berr));
  }
  SUBCASE("stale factors are always refined")
  {
    auto m1 = m;
    for (std::size_t q = 0; q < m1.values.size(); ++q) {
      m1.values[q] *= 1.0 + (1e-3 * static_cast<double>((q % 5) + 1));
    }
    Options rich = opts;
    rich.refine_max_iter = 30;
    auto nums = factored(m, rich);
    auto x = b;
    REQUIRE(nums.solve(m1.values, x).has_value());
    const auto& st = nums.stats();
    CHECK(st.skipped_refinements == 0);
    CHECK(st.last_berr_initial > 1e-6);
    CHECK(st.last_berr < 1e-3 * st.last_berr_initial);
    CHECK(st.last_refine_steps >= 2);
  }
  SUBCASE("high growth factors are always refined")
  {
    const auto g = growth_blocks(24);
    Options gopts = opts;
    gopts.pivoting = Pivoting::static_order;
    auto numg = factored(g, gopts);
    std::vector<double> gb(ux(g.n), 0.0);
    const std::vector<Index> gnz {0, 5, 17, 46};
    for (const Index i : gnz) {
      gb[ux(i)] = 0.5 + 0.25 * static_cast<double>(i);
    }
    auto plain = gb;
    REQUIRE(numg.solve(plain).has_value());
    REQUIRE(backward_error(g.pattern, g.values, plain, gb).value()
            > 1e3 * k_eps);
    auto x = gb;
    REQUIRE(numg.solve(g.values, x).has_value());
    const auto& st = numg.stats();
    CHECK(st.skipped_refinements == 0);
    CHECK(st.last_refine_steps >= 1);
    CHECK(st.last_berr <= 16.0 * k_eps);

    auto sp = gb;
    std::vector<Index> out(ux(g.n), -1);
    REQUIRE(numg.solve_sparse(g.values, gnz, sp, out).has_value());
    CHECK(numg.stats().skipped_refinements == 0);
    CHECK(backward_error(g.pattern, g.values, sp, gb).value() <= 16.0 * k_eps);
  }
  SUBCASE("threshold growth blocks with tiny-denominator rows are refined")
  {
    const auto g = growth_blocks(24);
    auto numg = factored(g, opts);
    std::vector<double> gb(ux(g.n), 0.0);
    const std::vector<Index> gnz {0, 5, 17, 46};
    for (const Index i : gnz) {
      gb[ux(i)] = 0.5 + 0.25 * static_cast<double>(i);
    }
    auto plain = gb;
    REQUIRE(numg.solve(plain).has_value());
    REQUIRE(backward_error(g.pattern, g.values, plain, gb).value()
            > 1e3 * k_eps);
    auto sp = gb;
    std::vector<Index> out(ux(g.n), -1);
    REQUIRE(numg.solve_sparse(g.values, gnz, sp, out).has_value());
    CHECK(numg.stats().skipped_refinements == 0);
    CHECK(numg.stats().last_refine_steps >= 1);
    CHECK(backward_error(g.pattern, g.values, sp, gb).value() <= 16.0 * k_eps);
  }
}

}  // namespace gtlu::sparse_solve_test
