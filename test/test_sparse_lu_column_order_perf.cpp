// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_column_order_perf.cpp
 * @brief     The cost of the threshold column orders
 *
 * A matrix of random rotations fills in completely, which makes it the
 * worst case for the explicit-graph minimum degree of `btf_md`.  The
 * matrix is Σ, a permuted diagonal, with `levels` = 3 layers of random
 * Givens rotations applied on each side.  At n = 5,000 `btf_md` took
 * 166 s and at n = 20,000 more than 18 min before its work budget; it
 * now takes 0.6 s and 3 s (Release).  The test times `analyze` with
 * btf, btf_amd and btf_md and checks the wall time afterwards, against
 * a generous bound, Release only; nothing is timed out.  Debug runs a
 * smaller n with no bound.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

using namespace gtlu;
namespace sparse_lu_column_order_perf_test
{
using namespace gtlu;
using gtlu::Options;

namespace
{

using Col = std::vector<std::pair<Index, double>>;

constexpr std::size_t ux(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

/// [a, b] <- [c a + s b, -s a + c b], a and b sorted by row
void rotate(Col& a, Col& b, double c, double s)
{
  Col na;
  Col nb;
  na.reserve(a.size() + b.size());
  nb.reserve(a.size() + b.size());
  std::size_t i = 0;
  std::size_t j = 0;
  while (i < a.size() || j < b.size()) {
    Index r = 0;
    double va = 0.0;
    double vb = 0.0;
    if (j >= b.size() || (i < a.size() && a[i].first < b[j].first)) {
      r = a[i].first;
      va = a[i++].second;
    } else if (i >= a.size() || b[j].first < a[i].first) {
      r = b[j].first;
      vb = b[j++].second;
    } else {
      r = a[i].first;
      va = a[i++].second;
      vb = b[j++].second;
    }
    na.emplace_back(r, (c * va) + (s * vb));
    nb.emplace_back(r, (-s * va) + (c * vb));
  }
  a = std::move(na);
  b = std::move(nb);
}

/// `levels` layers of random disjoint Givens rotations of the columns
void rotate_levels(std::vector<Col>& cols, int levels, std::mt19937_64& g)
{
  const auto n = static_cast<Index>(cols.size());
  std::uniform_real_distribution<double> angle(0.0, 6.283185307179586);
  std::vector<Index> m(ux(n));
  for (int l = 0; l < levels; ++l) {
    std::ranges::iota(m, Index {0});
    std::ranges::shuffle(m, g);
    for (Index k = 0; k + 1 < n; k += 2) {
      const double t = angle(g);
      rotate(
          cols[ux(m[ux(k)])], cols[ux(m[ux(k + 1)])], std::cos(t), std::sin(t));
    }
  }
}

std::vector<Col> transpose(const std::vector<Col>& cols)
{
  std::vector<Col> t(cols.size());
  for (std::size_t j = 0; j < cols.size(); ++j) {
    for (const auto& [i, v] : cols[j]) {
      t[ux(i)].emplace_back(static_cast<Index>(j), v);
    }
  }
  return t;  // rows ascend: j runs in order
}

/// The pattern of U Σ V^T, U and V `levels` layers of rotations, Σ a
/// permuted diagonal; the diagonal always stored.
Pattern rotations(Index n, int levels, unsigned seed)
{
  std::mt19937_64 g(seed);
  std::vector<Index> perm(ux(n));
  std::ranges::iota(perm, Index {0});
  std::ranges::shuffle(perm, g);
  std::vector<Col> cols(ux(n));
  for (Index i = 0; i < n; ++i) {
    cols[ux(perm[ux(i)])].emplace_back(i, 1.0 + static_cast<double>(i % 97));
  }
  rotate_levels(cols, levels, g);
  auto rows = transpose(cols);  // rows[i] = row i, entries by column
  rotate_levels(rows, levels, g);
  cols = transpose(rows);
  Pattern p;
  p.n = n;
  p.col_ptr.push_back(0);
  for (Index j = 0; j < n; ++j) {
    auto& c = cols[ux(j)];
    if (std::ranges::none_of(c, [j](const auto& e) { return e.first == j; })) {
      c.emplace_back(j, 0.0);
      std::ranges::sort(c);
    }
    for (const auto& e : c) {
      p.row_idx.push_back(e.first);
    }
    p.col_ptr.push_back(static_cast<Index>(p.row_idx.size()));
  }
  return p;
}

}  // namespace

TEST_CASE(  // NOLINT
    "column order perf: analyze of a rotation matrix stays near linear"
    * doctest::test_suite("perf"))
{
#ifdef NDEBUG
  constexpr Index n = 20000;
  // seconds, checked after the run; the reference is 3 s (btf_md) on
  // a 2026 x86-64 server, more than 18 min before the budget
  constexpr double bound = 60.0;
#else
  constexpr Index n = 2000;
#endif
  const auto p = rotations(n, 3, 7);
  REQUIRE(p.nnz() > 50 * n);  // 3 levels each side: ~64 per column
  for (const auto o : {Ordering::btf, Ordering::btf_amd, Ordering::btf_md}) {
    CAPTURE(ordering_name(o));
    Options opts;
    opts.pivoting = Pivoting::threshold;
    opts.ordering = o;
    const auto t0 = std::chrono::steady_clock::now();
    const auto sym = analyze(Backend::builtin, p, opts);
    const double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    REQUIRE(sym.has_value());
    MESSAGE(ordering_name(o), ": analyze ", sec, " s at n = ", n);
#ifdef NDEBUG
    CHECK(sec < bound);
#endif
  }
}

}  // namespace sparse_lu_column_order_perf_test
