// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_amd.cpp
 * @brief     `Ordering::btf_amd`: the approximate minimum-degree order
 *            inside the BTF blocks of threshold pivoting
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Invariants: the column order is a permutation of [0, n) whose
 * matched rows are a permutation too, for every pattern (random, dense
 * rows, many blocks, empty and 1x1); the factors solve A x = b to a few
 * eps; the fill is no larger than a fixed factor of `btf_md`'s and far
 * below the natural order's on grids (2D convection-diffusion and its
 * 2x2-block (Vr, Vi) variant, where the supervariables form); a tree
 * and a tridiagonal matrix have no fill; a dense row / column (arrow
 * matrix) is ordered last, so it adds no fill; the order is
 * deterministic and the refactor reuses it.  `amd_order` (the same
 * algorithm on A + A^T, for the static order) is a permutation, halves
 * the static fill of a grid, keeps each 2x2 pair adjacent, puts an
 * arrow's dense node last, and refuses a malformed pattern.  Backward errors
 * are checked after two refinement steps.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>

using namespace gtlu;
namespace sparse_lu_amd_test
{
using namespace gtlu;

namespace
{

constexpr double k_eps = std::numeric_limits<double>::epsilon();

constexpr std::size_t ux(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

struct Csc
{
  Pattern pattern {};
  std::vector<double> values {};
};

/// CSC from (row, col, value) triplets, duplicates summed
Csc from_triplets(Index n, std::vector<std::tuple<Index, Index, double>> t)
{
  std::ranges::sort(t,
                    [](const auto& a, const auto& b)
                    {
                      return std::pair {std::get<1>(a), std::get<0>(a)}
                      < std::pair {std::get<1>(b), std::get<0>(b)};
                    });
  Csc m;
  m.pattern.n = n;
  m.pattern.col_ptr.assign(n + 1, 0);
  Index last_r = -1;
  Index last_c = -1;
  for (const auto& [r, c, v] : t) {
    if (r == last_r && c == last_c) {
      m.values.back() += v;
      continue;
    }
    m.pattern.row_idx.push_back(r);
    m.values.push_back(v);
    ++m.pattern.col_ptr[c + 1];
    last_r = r;
    last_c = c;
  }
  for (Index j = 0; j < n; ++j) {
    m.pattern.col_ptr[j + 1] += m.pattern.col_ptr[j];
  }
  return m;
}

/// 2D convection-diffusion on a k x k grid (5-point, non-symmetric
/// values, symmetric pattern), nodes numbered row by row
Csc grid(Index k)
{
  std::vector<std::tuple<Index, Index, double>> t;
  const auto id = [k](Index r, Index c) { return (r * k) + c; };
  for (Index r = 0; r < k; ++r) {
    for (Index c = 0; c < k; ++c) {
      const Index i = id(r, c);
      t.emplace_back(i, i, 4.5);
      if (c + 1 < k) {
        t.emplace_back(i, id(r, c + 1), -1.2);
        t.emplace_back(id(r, c + 1), i, -0.8);
      }
      if (r + 1 < k) {
        t.emplace_back(i, id(r + 1, c), -1.1);
        t.emplace_back(id(r + 1, c), i, -0.9);
      }
    }
  }
  return from_triplets(k * k, std::move(t));
}

/// The grid with a 2x2 block per node and per edge (a bus's Vr / Vi of
/// an AC Jacobian): every pair is indistinguishable, a supervariable
Csc block_grid(Index k)
{
  std::vector<std::tuple<Index, Index, double>> t;
  const auto id = [k](Index r, Index c) { return 2 * ((r * k) + c); };
  const auto block = [&t](Index a, Index b, double g, double s)
  {
    t.emplace_back(a, b, g);
    t.emplace_back(a, b + 1, -s);
    t.emplace_back(a + 1, b, s);
    t.emplace_back(a + 1, b + 1, g);
  };
  for (Index r = 0; r < k; ++r) {
    for (Index c = 0; c < k; ++c) {
      const Index i = id(r, c);
      block(i, i, 9.0, 2.0);
      if (c + 1 < k) {
        block(i, id(r, c + 1), -1.5, 0.3);
        block(id(r, c + 1), i, -1.4, 0.2);
      }
      if (r + 1 < k) {
        block(i, id(r + 1, c), -1.3, 0.4);
        block(id(r + 1, c), i, -1.6, 0.1);
      }
    }
  }
  return from_triplets(2 * k * k, std::move(t));
}

/// random sparse, column-diagonally dominant, rows permuted
Csc random_csc(Index n, unsigned seed, int per_col)
{
  std::mt19937 g(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::uniform_int_distribution<Index> pick(0, n - 1);
  std::vector<Index> perm(ux(n));
  std::ranges::iota(perm, Index {0});
  std::ranges::shuffle(perm, g);
  std::vector<std::tuple<Index, Index, double>> t;
  for (Index j = 0; j < n; ++j) {
    double sum = 0.0;
    for (int e = 0; e < per_col; ++e) {
      const Index i = pick(g);
      if (i == j) {
        continue;
      }
      const double v = u(g);
      t.emplace_back(perm[ux(i)], j, v);
      sum += std::abs(v);
    }
    t.emplace_back(perm[ux(j)], j, sum + 1.0);
  }
  return from_triplets(n, std::move(t));
}

Options threshold(Ordering o)
{
  Options opts;
  opts.pivoting = Pivoting::threshold;
  opts.ordering = o;
  opts.refine_max_iter = 2;  // berr checked after refinement
  return opts;
}

struct Solved
{
  bool ok {false};
  std::size_t fill {0};
  std::vector<double> x {};
  double berr {1.0};
};

/// analyze + factor + solve A x = b, b = A (1, 2, ...)
Solved factor_solve(const Csc& m, const Options& opts)
{
  Solved s;
  const Index n = m.pattern.n;
  std::vector<double> xt(ux(n));
  for (std::size_t i = 0; i < xt.size(); ++i) {
    xt[i] = 1.0 + static_cast<double>(i);
  }
  std::vector<double> b(ux(n), 0.0);
  for (Index j = 0; j < n; ++j) {
    for (Index q = m.pattern.col_ptr[j]; q < m.pattern.col_ptr[j + 1]; ++q) {
      b[ux(m.pattern.row_idx[q])] += m.values[ux(q)] * xt[ux(j)];
    }
  }
  auto sym = analyze(Backend::builtin, m.pattern, opts);
  if (!sym) {
    return s;
  }
  Numeric num(*sym);
  if (!num.factor(m.values)) {
    return s;
  }
  s.x = b;
  if (!num.solve(m.values, s.x)) {
    return s;
  }
  s.ok = true;
  s.fill = num.fill_nnz();
  s.berr = backward_error(m.pattern, m.values, s.x, b).value_or(1.0);
  return s;
}

/// true when v holds every value of [0, n) once
bool is_permutation(const IndexVector<Index>& v, Index n)
{
  if (v.size() != n) {
    return false;
  }
  std::vector<char> seen(ux(n), 0);
  for (Index k = 0; k < n; ++k) {
    const Index x = v[k];
    if (x < 0 || x >= n || seen[ux(x)] != 0) {
      return false;
    }
    seen[ux(x)] = 1;
  }
  return true;
}

}  // namespace

TEST_CASE("sparse LU btf_amd: name and parse")
{
  CHECK(ordering_name(Ordering::btf_amd) == "btf_amd");
  CHECK(parse_ordering("btf_amd") == Ordering::btf_amd);
  CHECK(parse_ordering("BTF_AMD") == Ordering::btf_amd);
  CHECK_FALSE(parse_ordering("amd").has_value());
}

TEST_CASE("sparse LU btf_amd: the column order is a permutation")
{
  for (unsigned seed = 1; seed <= 40; ++seed) {
    CAPTURE(seed);
    const Index n = 5 + static_cast<Index>((seed * 37) % 300);
    const auto m = random_csc(n, seed, 1 + static_cast<int>(seed % 7));
    detail::ColumnOrder out;
    Index index = -1;
    REQUIRE(detail::column_order(m.pattern, Ordering::btf_amd, out, index)
            == Status::ok);
    CHECK(is_permutation(out.q, n));
    CHECK(is_permutation(out.prefer, n));
    // the preferred row of each position is a structural entry
    for (Index k = 0; k < n; ++k) {
      const Index j = out.q[k];
      const auto* first = m.pattern.row_idx.data() + m.pattern.col_ptr[j];
      const auto* last = m.pattern.row_idx.data() + m.pattern.col_ptr[j + 1];
      CHECK(std::find(first, last, out.prefer[k]) != last);
    }
  }
}

TEST_CASE("sparse LU btf_amd: the BTF blocks keep their place")
{
  // btf and btf_amd agree on the block boundaries: the same set of
  // columns at every position range of a block
  const auto m = random_csc(400, 7, 2);
  detail::ColumnOrder a;
  detail::ColumnOrder b;
  Index index = -1;
  REQUIRE(detail::column_order(m.pattern, Ordering::btf, a, index)
          == Status::ok);
  REQUIRE(detail::column_order(m.pattern, Ordering::btf_amd, b, index)
          == Status::ok);
  CHECK(a.blocks == b.blocks);
  CHECK(a.largest_block == b.largest_block);
  CHECK(a.blocks > 1);
}

TEST_CASE("sparse LU btf_amd: grid fill and solution")
{
  for (const Index k : {Index {3}, Index {12}, Index {40}}) {
    CAPTURE(k);
    const auto m = grid(k);
    const auto amd = factor_solve(m, threshold(Ordering::btf_amd));
    const auto md = factor_solve(m, threshold(Ordering::btf_md));
    const auto nat = factor_solve(m, threshold(Ordering::natural));
    REQUIRE(amd.ok);
    REQUIRE(md.ok);
    REQUIRE(nat.ok);
    CHECK(amd.berr <= 8.0 * k_eps);
    CAPTURE(amd.fill);
    CAPTURE(md.fill);
    CAPTURE(nat.fill);
    CHECK(static_cast<double>(amd.fill) <= 1.25 * static_cast<double>(md.fill));
    if (k >= 12) {
      CHECK(amd.fill < nat.fill);  // the banded order fills k per row
    }
  }
}

TEST_CASE("sparse LU btf_amd: 2x2-block grid (supervariables)")
{
  const auto m = block_grid(25);
  const auto amd = factor_solve(m, threshold(Ordering::btf_amd));
  const auto md = factor_solve(m, threshold(Ordering::btf_md));
  const auto nat = factor_solve(m, threshold(Ordering::natural));
  REQUIRE(amd.ok);
  REQUIRE(md.ok);
  REQUIRE(nat.ok);
  CHECK(amd.berr <= 8.0 * k_eps);
  CAPTURE(amd.fill);
  CAPTURE(md.fill);
  CAPTURE(nat.fill);
  CHECK(static_cast<double>(amd.fill) <= 1.25 * static_cast<double>(md.fill));
  CHECK(amd.fill < nat.fill);
}

TEST_CASE("sparse LU btf_amd: tridiagonal and tree have no fill")
{
  SUBCASE("tridiagonal")
  {
    const Index n = 500;
    std::vector<std::tuple<Index, Index, double>> t;
    for (Index i = 0; i < n; ++i) {
      t.emplace_back(i, i, 4.0);
      if (i + 1 < n) {
        t.emplace_back(i, i + 1, -1.0);
        t.emplace_back(i + 1, i, -1.5);
      }
    }
    const auto m = from_triplets(n, std::move(t));
    const auto s = factor_solve(m, threshold(Ordering::btf_amd));
    REQUIRE(s.ok);
    CHECK(std::cmp_equal(s.fill, m.pattern.nnz()));
    CHECK(s.berr <= 8.0 * k_eps);
  }
  SUBCASE("star-of-stars tree, root first")
  {
    // node 0 joins 10 hubs, each hub 10 leaves: the natural order
    // (root first) fills the hubs into a clique; leaves-first has none
    const Index hubs = 10;
    const Index leaves = 10;
    const Index n = 1 + (hubs * (1 + leaves));
    std::vector<std::tuple<Index, Index, double>> t;
    t.reserve(ux(n) * 3);
    Index next = 1;
    for (Index i = 0; i < n; ++i) {
      t.emplace_back(i, i, 50.0);
    }
    for (Index h = 0; h < hubs; ++h) {
      const Index hub = next++;
      t.emplace_back(0, hub, -1.0);
      t.emplace_back(hub, 0, -1.1);
      for (Index l = 0; l < leaves; ++l) {
        const Index leaf = next++;
        t.emplace_back(hub, leaf, -1.2);
        t.emplace_back(leaf, hub, -0.7);
      }
    }
    const auto m = from_triplets(n, std::move(t));
    const auto amd = factor_solve(m, threshold(Ordering::btf_amd));
    const auto nat = factor_solve(m, threshold(Ordering::natural));
    REQUIRE(amd.ok);
    REQUIRE(nat.ok);
    CHECK(std::cmp_equal(amd.fill, m.pattern.nnz()));
    CHECK(nat.fill > amd.fill);
    CHECK(amd.berr <= 8.0 * k_eps);
  }
}

TEST_CASE("sparse LU btf_amd: a dense row and column are ordered last")
{
  // arrow matrix, the dense row / column first: natural order fills the
  // whole matrix, btf_amd moves it last and adds no fill
  const Index n = 300;
  std::vector<std::tuple<Index, Index, double>> t;
  for (Index i = 0; i < n; ++i) {
    t.emplace_back(i, i, i == 0 ? 1000.0 : 3.0);
    if (i > 0) {
      t.emplace_back(0, i, 1.0);
      t.emplace_back(i, 0, 0.5);
    }
  }
  const auto m = from_triplets(n, std::move(t));
  detail::ColumnOrder out;
  Index index = -1;
  REQUIRE(detail::column_order(m.pattern, Ordering::btf_amd, out, index)
          == Status::ok);
  CHECK(out.q[n - 1] == 0);
  const auto amd = factor_solve(m, threshold(Ordering::btf_amd));
  const auto nat = factor_solve(m, threshold(Ordering::natural));
  REQUIRE(amd.ok);
  REQUIRE(nat.ok);
  CHECK(std::cmp_equal(amd.fill, m.pattern.nnz()));
  CHECK(nat.fill > 50 * amd.fill);
  CHECK(amd.berr <= 8.0 * k_eps);
}

TEST_CASE("sparse LU btf_amd: random patterns solve")
{
  for (unsigned seed = 1; seed <= 12; ++seed) {
    CAPTURE(seed);
    const auto m = random_csc(250, 100 + seed, 3);
    const auto amd = factor_solve(m, threshold(Ordering::btf_amd));
    REQUIRE(amd.ok);
    CHECK(amd.berr <= 8.0 * k_eps);
  }
}

TEST_CASE("sparse LU btf_amd: small and degenerate patterns")
{
  SUBCASE("1x1")
  {
    const auto m = from_triplets(1, {{0, 0, 2.0}});
    const auto s = factor_solve(m, threshold(Ordering::btf_amd));
    REQUIRE(s.ok);
    CHECK(s.x[0] == doctest::Approx(1.0));
  }
  SUBCASE("diagonal")
  {
    std::vector<std::tuple<Index, Index, double>> t;
    t.reserve(20);
    for (Index i = 0; i < 20; ++i) {
      t.emplace_back(i, i, 1.0 + i);
    }
    const auto m = from_triplets(20, std::move(t));
    const auto s = factor_solve(m, threshold(Ordering::btf_amd));
    REQUIRE(s.ok);
    CHECK(std::cmp_equal(s.fill, 20));
  }
  SUBCASE("dense 3x3 block")
  {
    std::vector<std::tuple<Index, Index, double>> t;
    for (Index i = 0; i < 3; ++i) {
      for (Index j = 0; j < 3; ++j) {
        t.emplace_back(i, j, i == j ? 5.0 : 1.0 + i - j);
      }
    }
    const auto m = from_triplets(3, std::move(t));
    const auto s = factor_solve(m, threshold(Ordering::btf_amd));
    REQUIRE(s.ok);
    CHECK(s.berr <= 8.0 * k_eps);
  }
  SUBCASE("structurally singular")
  {
    // column 1 empty of a matchable row: rows {0} for both columns
    const auto m = from_triplets(2, {{0, 0, 1.0}, {0, 1, 1.0}});
    auto sym =
        analyze(Backend::builtin, m.pattern, threshold(Ordering::btf_amd));
    REQUIRE_FALSE(sym.has_value());
    CHECK(sym.error().status == Status::singular);
  }
}

TEST_CASE("sparse LU btf_amd: deterministic, refactor reuses the order")
{
  const auto m = block_grid(12);
  detail::ColumnOrder a;
  detail::ColumnOrder b;
  Index index = -1;
  REQUIRE(detail::column_order(m.pattern, Ordering::btf_amd, a, index)
          == Status::ok);
  REQUIRE(detail::column_order(m.pattern, Ordering::btf_amd, b, index)
          == Status::ok);
  CHECK(a.q == b.q);
  CHECK(a.prefer == b.prefer);

  const auto opts = threshold(Ordering::btf_amd);
  auto sym = analyze(Backend::builtin, m.pattern, opts);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(m.values).has_value());
  const auto fill = num.fill_nnz();
  auto v2 = m.values;
  for (auto& v : v2) {
    v *= 1.5;
  }
  REQUIRE(num.refactor(v2).has_value());
  CHECK(num.fill_nnz() == fill);
  CHECK(num.stats().refactors == 1);
  std::vector<double> x(ux(m.pattern.n), 1.0);
  auto b2 = x;
  // A2 x = b2 with x = 1: b2 = row sums of A2
  std::ranges::fill(b2, 0.0);
  for (Index j = 0; j < m.pattern.n; ++j) {
    for (Index q = m.pattern.col_ptr[j]; q < m.pattern.col_ptr[j + 1]; ++q) {
      b2[ux(m.pattern.row_idx[q])] += v2[ux(q)];
    }
  }
  auto sol = b2;
  REQUIRE(num.solve(sol).has_value());
  for (const double v : sol) {
    CHECK(v == doctest::Approx(1.0).epsilon(1e-12));
  }
}

TEST_CASE("sparse LU btf_amd: threshold fallback of the static order")
{
  // a zero diagonal: the static order fails, the fallback re-pivots with
  // the btf_amd pre-order
  const auto base = grid(10);
  std::vector<std::tuple<Index, Index, double>> t;
  const Index n = base.pattern.n;
  for (Index j = 0; j < n; ++j) {
    for (Index q = base.pattern.col_ptr[j]; q < base.pattern.col_ptr[j + 1];
         ++q)
    {
      // rows reversed: the diagonal moves off
      t.emplace_back(n - 1 - base.pattern.row_idx[q], j, base.values[ux(q)]);
    }
  }
  const auto m = from_triplets(n, std::move(t));
  Options opts;
  opts.threshold_fallback = true;
  opts.ordering = Ordering::btf_amd;
  opts.refine_max_iter = 2;
  const auto s = factor_solve(m, opts);
  REQUIRE(s.ok);
  CHECK(s.berr <= 8.0 * k_eps);
}

namespace
{

/// P A P^T for perm[k] = the row / column of A at position k
Csc permuted(const Csc& m, const std::vector<Index>& perm)
{
  const Index n = m.pattern.n;
  std::vector<Index> inv(ux(n));
  for (Index k = 0; k < n; ++k) {
    inv[ux(perm[ux(k)])] = k;
  }
  std::vector<std::tuple<Index, Index, double>> t;
  t.reserve(m.values.size());
  for (Index j = 0; j < n; ++j) {
    for (Index q = m.pattern.col_ptr[j]; q < m.pattern.col_ptr[j + 1]; ++q) {
      t.emplace_back(
          inv[ux(m.pattern.row_idx[q])], inv[ux(j)], m.values[ux(q)]);
    }
  }
  return from_triplets(n, std::move(t));
}

bool is_perm(const std::vector<Index>& v, Index n)
{
  if (std::cmp_not_equal(v.size(), n)) {
    return false;
  }
  std::vector<char> seen(ux(n), 0);
  for (const Index x : v) {
    if (x < 0 || x >= n || seen[ux(x)] != 0) {
      return false;
    }
    seen[ux(x)] = 1;
  }
  return true;
}

Options static_refined()
{
  Options opts;
  opts.refine_max_iter = 2;
  return opts;
}

}  // namespace

TEST_CASE("sparse LU amd_order: a symmetric order for the static order")
{
  SUBCASE("grid: less fill than the natural (banded) order")
  {
    const auto m = grid(40);
    const auto perm = amd_order(m.pattern);
    REQUIRE(perm.has_value());
    REQUIRE(is_perm(*perm, m.pattern.n));
    const auto pm = permuted(m, *perm);
    const auto nat = factor_solve(m, static_refined());
    const auto amd = factor_solve(pm, static_refined());
    REQUIRE(nat.ok);
    REQUIRE(amd.ok);
    CAPTURE(nat.fill);
    CAPTURE(amd.fill);
    CHECK(2 * amd.fill < nat.fill);
    CHECK(amd.berr <= 8.0 * k_eps);
  }
  SUBCASE("2x2-block grid: the pairs stay adjacent")
  {
    // each (Vr, Vi) pair is a supervariable: ordered together
    const auto m = block_grid(15);
    const auto perm = amd_order(m.pattern);
    REQUIRE(perm.has_value());
    REQUIRE(is_perm(*perm, m.pattern.n));
    std::vector<Index> pos(perm->size());
    for (std::size_t k = 0; k < perm->size(); ++k) {
      pos[ux((*perm)[k])] = static_cast<Index>(k);
    }
    int adjacent = 0;
    for (Index b = 0; b < m.pattern.n; b += 2) {
      adjacent += std::abs(pos[ux(b)] - pos[ux(b + 1)]) == 1 ? 1 : 0;
    }
    CHECK(adjacent == m.pattern.n / 2);
    const auto amd = factor_solve(permuted(m, *perm), static_refined());
    REQUIRE(amd.ok);
    CHECK(amd.berr <= 8.0 * k_eps);
  }
  SUBCASE("arrow: the dense node last, no fill")
  {
    const Index n = 300;
    std::vector<std::tuple<Index, Index, double>> t;
    t.reserve(ux(n) * 3);
    for (Index i = 0; i < n; ++i) {
      t.emplace_back(i, i, i == 0 ? 1000.0 : 3.0);
      if (i > 0) {
        t.emplace_back(0, i, 1.0);
        t.emplace_back(i, 0, 0.5);
      }
    }
    const auto m = from_triplets(n, std::move(t));
    const auto perm = amd_order(m.pattern);
    REQUIRE(perm.has_value());
    CHECK(perm->back() == 0);
    const auto amd = factor_solve(permuted(m, *perm), static_refined());
    REQUIRE(amd.ok);
    CHECK(std::cmp_equal(amd.fill, m.pattern.nnz()));
  }
  SUBCASE("unsymmetric pattern: A + A^T is used")
  {
    const auto m = random_csc(300, 5, 3);
    const auto a = amd_order(m.pattern);
    const auto b = amd_order(m.pattern);
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());
    CHECK(is_perm(*a, m.pattern.n));
    CHECK(*a == *b);  // deterministic
  }
  SUBCASE("empty, 1x1 and malformed patterns")
  {
    Pattern empty;
    empty.n = 0;
    empty.col_ptr = {0};
    const auto e = amd_order(empty);
    REQUIRE(e.has_value());
    CHECK(e->empty());
    const auto one = from_triplets(1, {{0, 0, 1.0}});
    const auto o = amd_order(one.pattern);
    REQUIRE(o.has_value());
    CHECK(*o == std::vector<Index> {0});
    Pattern bad;
    bad.n = 2;
    bad.col_ptr = {0, 1, 2};
    bad.row_idx = {0, 5};  // row out of range
    const auto x = amd_order(bad);
    REQUIRE_FALSE(x.has_value());
    CHECK(x.error().status == Status::invalid);
  }
}

}  // namespace sparse_lu_amd_test
