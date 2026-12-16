// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_low_rank.cpp
 * @brief     LowRankUpdate (Sherman–Morrison–Woodbury) against refactors
 *
 * The reference is always a fresh factor of A' = A + U V^T, assembled on
 * the union pattern.  DC networks: a branch outage against a refactor of
 * B with the branch removed, islanding against a breadth-first search
 * of the network (ground truth).  The real DC cases are opt-in:
 * `GTLU_DC_CASES_DIR` holding <case>/B.mtx and <case>/branches.mtx
 * (bench/dc_outage_cases.py writes them).
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/low_rank.hpp>
#include <gtlu/multi_rhs.hpp>
#include <gtlu/sparse_lu.hpp>

using namespace gtlu;

namespace
{
/// Index i of column c in a column-major array of leading dimension ld.
[[nodiscard]] constexpr std::size_t col_at(Index c, Index ld, Index i) noexcept
{
  return (static_cast<std::size_t>(c) * static_cast<std::size_t>(ld))
      + static_cast<std::size_t>(i);
}

struct Entry
{
  Index i;
  Index j;
  double v;
};

struct Assembled
{
  Pattern pattern;
  IndexVector<Index> slot;
  std::vector<double> values;
};

Assembled assemble(Index n, const std::vector<Entry>& es)
{
  RawPatternBuilder pb(n);
  for (const auto& e : es) {
    pb.add(e.i, e.j);
  }
  Assembled a;
  a.pattern = pb.finish(a.slot);
  a.values.assign(static_cast<std::size_t>(a.pattern.nnz()), 0.0);
  for (std::size_t k = 0; k < es.size(); ++k) {
    a.values[static_cast<std::size_t>(a.slot[static_cast<Index>(k)])] +=
        es[k].v;
  }
  return a;
}

double max_rel_diff(std::span<const double> a, std::span<const double> b)
{
  double diff = 0.0;
  double mag = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    diff = std::max(diff, std::abs(a[i] - b[i]));
    mag = std::max(mag, std::abs(b[i]));
  }
  return mag > 0.0 ? diff / mag : diff;
}

/// A random sparse diagonally dominant A (entries), sparse U, V (n x r
/// with `per_col` entries each), and A' = A + U V^T entries.
struct Problem
{
  Index n;
  Index r;
  std::vector<Entry> a;
  std::vector<double> u, v;
  std::vector<Entry> ap;  ///< A' = A + U V^T
};

Problem random_problem(Index n, Index r, Index per_col, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  std::uniform_int_distribution<Index> pick(0, n - 1);
  Problem p {.n = n, .r = r, .a = {}, .u = {}, .v = {}, .ap = {}};
  for (Index i = 0; i < n; ++i) {
    double sum = 0.0;
    for (int t = 0; t < 3; ++t) {
      const Index j = pick(rng);
      if (j != i) {
        const double x = val(rng);
        p.a.push_back({.i = i, .j = j, .v = x});
        sum += std::abs(x);
      }
    }
    p.a.push_back({.i = i, .j = i, .v = sum + 1.0});
  }
  const auto nr = static_cast<std::size_t>(n) * static_cast<std::size_t>(r);
  p.u.assign(nr, 0.0);
  p.v.assign(nr, 0.0);
  for (Index c = 0; c < r; ++c) {
    for (Index t = 0; t < per_col; ++t) {
      p.u[col_at(c, n, pick(rng))] = val(rng);
      p.v[col_at(c, n, pick(rng))] = val(rng);
    }
  }
  p.ap = p.a;
  for (Index i = 0; i < n; ++i) {
    for (Index j = 0; j < n; ++j) {
      double s = 0.0;
      for (Index c = 0; c < r; ++c) {
        s += p.u[col_at(c, n, i)] * p.v[col_at(c, n, j)];
      }
      if (s != 0.0) {
        p.ap.push_back({.i = i, .j = j, .v = s});
      }
    }
  }
  return p;
}

}  // namespace

TEST_CASE("low-rank update: Woodbury equals a refactor of A + U V^T")  // NOLINT
{
  for (const Index r : {1, 2, 3, 5, 8}) {
    for (const Index per_col : {2, 40}) {
      CAPTURE(r);
      CAPTURE(per_col);
      const Index n = 140;
      const auto pr =
          random_problem(n, r, per_col, 11U + static_cast<std::uint32_t>(r));
      const auto a = assemble(n, pr.a);
      const auto ap = assemble(n, pr.ap);
      Options thr;
      thr.pivoting = Pivoting::threshold;
      auto sym = analyze(Backend::builtin, a.pattern, thr);
      REQUIRE(sym.has_value());
      Numeric lu(*sym);
      REQUIRE(lu.factor(a.values).has_value());
      auto symp = analyze(Backend::builtin, ap.pattern, thr);
      REQUIRE(symp.has_value());
      Numeric lup(*symp);
      REQUIRE(lup.factor(ap.values).has_value());

      MultiSolver const ms(lu);
      auto upd = ms.prepare_update(
          pr.u, pr.v, r, {.values = a.values, .refine_steps = 1});
      REQUIRE(upd.has_value());
      CHECK(upd->status() == Status::ok);
      CHECK(upd->rank() == r);
      CHECK(upd->capacitance_rcond() > 1e-10);

      // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
      std::mt19937 rng(5);
      std::uniform_real_distribution<double> val(-1.0, 1.0);
      std::vector<double> b(static_cast<std::size_t>(n));
      for (auto& x : b) {
        x = val(rng);
      }
      for (const bool transpose : {false, true}) {
        CAPTURE(transpose);
        std::vector<double> x(b.size());
        const auto info =
            transpose ? upd->solve_transpose(b, x) : upd->solve(b, x);
        REQUIRE(info.has_value());
        auto ref = b;
        REQUIRE((transpose ? lup.solve_transpose(ref) : lup.solve(ref))
                    .has_value());
        CHECK(max_rel_diff(x, ref) < 1e-12);
        CHECK(info->berr >= 0.0);
        CHECK(info->berr <= info->berr_initial);
        CHECK(info->berr < 1e-15);
        // the backward error of the formed A' agrees
        const auto e = backward_error(ap.pattern, ap.values, x, b, transpose);
        CHECK(e.value_or(1.0) < 1e-14);
        // from the base solution: O(n r), same x without refinement
        auto x0 = b;
        REQUIRE(
            (transpose ? lu.solve_transpose(x0) : lu.solve(x0)).has_value());
        std::vector<double> xb(b.size());
        REQUIRE((transpose ? upd->solve_transpose_from_base(x0, xb)
                           : upd->solve_from_base(x0, xb))
                    .has_value());
        CHECK(max_rel_diff(xb, ref) < 1e-12);
        // in place (x aliases b)
        auto inplace = b;
        REQUIRE((transpose ? upd->solve_transpose(inplace, inplace)
                           : upd->solve(inplace, inplace))
                    .has_value());
        CHECK(max_rel_diff(inplace, x) < 1e-15);
      }
      // the condition estimate of A' against the dense inverse of A'
      const auto est = upd->condest();
      REQUIRE(est.has_value());
      double inv1 = 0.0;
      for (Index j = 0; j < n; ++j) {
        std::vector<double> e(static_cast<std::size_t>(n), 0.0);
        e[static_cast<std::size_t>(j)] = 1.0;
        REQUIRE(lup.solve(e).has_value());
        double s = 0.0;
        for (const double t : e) {
          s += std::abs(t);
        }
        inv1 = std::max(inv1, s);
      }
      double a1 = 0.0;
      for (Index j = 0; j < n; ++j) {
        double s = 0.0;
        for (Index q = ap.pattern.col_ptr[j]; q < ap.pattern.col_ptr[j + 1];
             ++q)
        {
          s += std::abs(ap.values[static_cast<std::size_t>(q)]);
        }
        a1 = std::max(a1, s);
      }
      const double kappa = a1 * inv1;
      CHECK(*est <= kappa * (1.0 + 1e-10));
      CHECK(*est >= kappa / 3.0);
    }
  }
}

TEST_CASE("low-rank update: Numeric::prepare_update and errors")  // NOLINT
{
  const Index n = 40;
  const auto pr = random_problem(n, 2, 3, 3);
  const auto a = assemble(n, pr.a);
  auto sym = analyze(Backend::builtin, a.pattern);
  REQUIRE(sym.has_value());
  Numeric lu(*sym);
  SUBCASE("before a factor")
  {
    const auto u = lu.prepare_update(pr.u, pr.v, 2);
    REQUIRE_FALSE(u.has_value());
    CHECK(u.error().status == Status::invalid);
  }
  REQUIRE(lu.factor(a.values).has_value());
  SUBCASE("the Numeric entry point")
  {
    auto u = lu.prepare_update(pr.u, pr.v, 2);
    REQUIRE(u.has_value());
    std::vector<double> b(static_cast<std::size_t>(n), 1.0);
    std::vector<double> x(b.size());
    const auto info = u->solve(b, x);
    REQUIRE(info.has_value());
    CHECK(info->berr == -1.0);  // no values: not computed
  }
  SUBCASE("argument errors")
  {
    std::vector<double> big(static_cast<std::size_t>(n) * 9, 0.0);
    CHECK_FALSE(lu.prepare_update(big, big, 9).has_value());
    CHECK_FALSE(lu.prepare_update(big, big, 0).has_value());
    CHECK_FALSE(
        lu.prepare_update(std::span<const double>(big.data(), 3), big, 1)
            .has_value());
    auto bad = pr.u;
    bad[0] = std::numeric_limits<double>::quiet_NaN();
    const auto r = lu.prepare_update(bad, pr.v, 2);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::invalid_value);
    std::vector<double> wrong(3);
    CHECK_FALSE(
        lu.prepare_update(pr.u, pr.v, 2, {.values = wrong}).has_value());
  }
  SUBCASE("stale after a refactor")
  {
    auto u = lu.prepare_update(pr.u, pr.v, 2);
    REQUIRE(u.has_value());
    REQUIRE(lu.refactor(a.values).has_value());
    std::vector<double> b(static_cast<std::size_t>(n), 1.0);
    std::vector<double> x(b.size());
    const auto r = u->solve(b, x);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::invalid);
  }
  SUBCASE("an exactly singular update")
  {
    // A + U V^T with U = -A e_0, V = e_0 zeroes column 0 of A'
    std::vector<double> u(static_cast<std::size_t>(n), 0.0);
    std::vector<double> v(static_cast<std::size_t>(n), 0.0);
    v[0] = 1.0;
    for (Index q = a.pattern.col_ptr[0]; q < a.pattern.col_ptr[1]; ++q) {
      u[static_cast<std::size_t>(a.pattern.row_idx[q])] =
          -a.values[static_cast<std::size_t>(q)];
    }
    auto upd = lu.prepare_update(u, v, 1, {.values = a.values});
    REQUIRE(upd.has_value());
    CHECK(upd->status() == Status::singular);
    CHECK(upd->capacitance_rcond() < 1e-12);
    std::vector<double> b(static_cast<std::size_t>(n), 1.0);
    std::vector<double> x(b.size(), 0.0);
    const auto r = upd->solve(b, x);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::singular);
    CHECK_FALSE(upd->solve_from_base(b, x).has_value());
    CHECK(upd->condest().value_or(0.0)
          == std::numeric_limits<double>::infinity());
  }
}

// ====================================================================
// DC networks
// ====================================================================

namespace
{

struct DcCase
{
  Index n {0};
  std::vector<DcBranch> branches;
};

/// B = Σ b_l a_l a_l^T, every branch's four entries in the pattern
/// (zeroed ones stay, so B' shares the pattern); values without the
/// branches in `skip` (-1: none).
Assembled assemble_b(const DcCase& c, std::span<const Index> skip = {})
{
  std::vector<Entry> es;
  for (std::size_t l = 0; l < c.branches.size(); ++l) {
    const auto& br = c.branches[l];
    const bool out =
        std::ranges::find(skip, static_cast<Index>(l)) != skip.end();
    const double b = out ? 0.0 : br.b;
    if (br.from >= 0) {
      es.push_back({.i = br.from, .j = br.from, .v = b});
    }
    if (br.to >= 0) {
      es.push_back({.i = br.to, .j = br.to, .v = b});
    }
    if (br.from >= 0 && br.to >= 0) {
      es.push_back({.i = br.from, .j = br.to, .v = -b});
      es.push_back({.i = br.to, .j = br.from, .v = -b});
    }
  }
  return assemble(c.n, es);
}

/// Every bus still connected to a reference (-1) without the branches
/// in `skip`: breadth-first search, the ground truth of islanding.
bool connected_without(const DcCase& c, std::span<const Index> skip)
{
  const Index g = c.n;  // the reference buses, merged
  std::vector<std::vector<Index>> adj(static_cast<std::size_t>(c.n) + 1);
  for (std::size_t l = 0; l < c.branches.size(); ++l) {
    if (std::ranges::find(skip, static_cast<Index>(l)) != skip.end()) {
      continue;
    }
    const auto& br = c.branches[l];
    const Index f = br.from >= 0 ? br.from : g;
    const Index t = br.to >= 0 ? br.to : g;
    adj[static_cast<std::size_t>(f)].push_back(t);
    adj[static_cast<std::size_t>(t)].push_back(f);
  }
  std::vector<char> seen(adj.size(), 0);
  std::vector<Index> q {g};
  seen[static_cast<std::size_t>(g)] = 1;
  for (std::size_t h = 0; h < q.size(); ++h) {
    for (const Index j : adj[static_cast<std::size_t>(q[h])]) {
      if (seen[static_cast<std::size_t>(j)] == 0) {
        seen[static_cast<std::size_t>(j)] = 1;
        q.push_back(j);
      }
    }
  }
  return std::cmp_equal(q.size(), adj.size());
}

/// A 2D grid with diagonal chords, a radial spur and a reference bus.
DcCase mesh_case()
{
  DcCase c;
  constexpr Index k = 7;
  c.n = (k * k) + 3;  // + a 3-bus radial spur
  std::mt19937 rng(17);  // NOLINT(bugprone-random-generator-seed) reproducible
  std::uniform_real_distribution<double> bval(2.0, 30.0);
  const auto id = [](Index i, Index j) { return (i * k) + j; };
  for (Index i = 0; i < k; ++i) {
    for (Index j = 0; j < k; ++j) {
      if (j + 1 < k) {
        c.branches.push_back(
            {.from = id(i, j), .to = id(i, j + 1), .b = bval(rng)});
      }
      if (i + 1 < k) {
        c.branches.push_back(
            {.from = id(i, j), .to = id(i + 1, j), .b = bval(rng)});
      }
      if (i + 1 < k && j + 1 < k && (i + j) % 3 == 0) {
        c.branches.push_back(
            {.from = id(i, j), .to = id(i + 1, j + 1), .b = bval(rng)});
      }
    }
  }
  c.branches.push_back(
      {.from = id(0, 0), .to = -1, .b = bval(rng)});  // to the reference
  c.branches.push_back({.from = id(k - 1, k - 1), .to = -1, .b = bval(rng)});
  c.branches.push_back(
      {.from = id(3, 3), .to = k * k, .b = bval(rng)});  // the spur
  c.branches.push_back({.from = k * k, .to = (k * k) + 1, .b = bval(rng)});
  c.branches.push_back(
      {.from = (k * k) + 1, .to = (k * k) + 2, .b = bval(rng)});
  return c;
}

struct OutageCheck
{
  Index outages {0};
  Index islanding {0};
  Index flag_mismatch {0};  ///< Woodbury flag != BFS truth
  double max_x_err {0.0};  ///< Woodbury x vs refactor x, relative
  double max_lodf_err {0.0};  ///< LODF vs refactor flow changes
  double max_berr {0.0};
  double min_rcond_ok {1.0};  ///< smallest capacitance rcond kept
  double max_rcond_island {0.0};  ///< largest one flagged
};

/// Every single-branch outage of `c`: Woodbury solve and LODF column
/// against a refactor of B', islanding against the BFS.
OutageCheck check_outages(const DcCase& c, Index max_outages = -1)
{
  OutageCheck res;
  const auto b0 = assemble_b(c);
  auto sym = analyze(Backend::builtin, b0.pattern);
  REQUIRE(sym.has_value());
  Numeric lu(*sym);
  REQUIRE(lu.factor(b0.values).has_value());
  Numeric lu2(*sym);  // the refactor reference
  MultiSolver ms(lu);
  const Index n = c.n;
  const auto m = static_cast<Index>(c.branches.size());
  // an injection with a slack at the references: p random
  std::mt19937 rng(29);  // NOLINT(bugprone-random-generator-seed) reproducible
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  std::vector<double> p(static_cast<std::size_t>(n));
  for (auto& x : p) {
    x = val(rng);
  }
  const auto flow = [&](const DcBranch& br, std::span<const double> th)
  {
    const double tf =
        br.from >= 0 ? th[static_cast<std::size_t>(br.from)] : 0.0;
    const double tt = br.to >= 0 ? th[static_cast<std::size_t>(br.to)] : 0.0;
    return br.b * (tf - tt);
  };
  std::vector<Index> all(static_cast<std::size_t>(m));
  for (Index l = 0; l < m; ++l) {
    all[static_cast<std::size_t>(l)] = l;
  }
  const Index count = max_outages < 0 ? m : std::min(m, max_outages);
  std::vector<Index> outs(all.begin(), all.begin() + count);
  std::vector<double> lodf_tab(static_cast<std::size_t>(m) * outs.size());
  std::vector<std::uint8_t> isl(outs.size());
  std::vector<double> rc(outs.size());
  REQUIRE(lodf(ms, c.branches, outs, all, lodf_tab, isl, rc).has_value());
  for (std::size_t o = 0; o < outs.size(); ++o) {
    const Index l = outs[o];
    ++res.outages;
    const std::array<Index, 1> skip {l};
    const bool truth_island = !connected_without(c, skip);
    res.islanding += truth_island ? 1 : 0;
    const std::array<DcBranch, 1> out {c.branches[static_cast<std::size_t>(l)]};
    auto upd = prepare_branch_outage(ms, out, {.values = b0.values});
    REQUIRE(upd.has_value());
    const bool flagged = upd->status() == Status::singular;
    CHECK(flagged == (isl[o] != 0));
    if (flagged != truth_island) {
      ++res.flag_mismatch;
    }
    if (flagged) {
      res.max_rcond_island = std::max(res.max_rcond_island, rc[o]);
      continue;
    }
    res.min_rcond_ok = std::min(res.min_rcond_ok, upd->capacitance_rcond());
    std::vector<double> x(p.size());
    const auto info = upd->solve(p, x);
    REQUIRE(info.has_value());
    res.max_berr = std::max(res.max_berr, info->berr);
    const auto bp = assemble_b(c, skip);
    REQUIRE(lu2.factor(bp.values).has_value());
    auto ref = p;
    REQUIRE(lu2.solve(ref).has_value());
    res.max_x_err = std::max(res.max_x_err, max_rel_diff(x, ref));
    // LODF directly from the refactor: θ' − θ = B'^-1 a_l f_l, so
    // lodf(m, l) = b_m a_m^T B'^-1 a_l (m != l), no cancellation
    std::vector<double> zl(p.size(), 0.0);
    const auto& bl = c.branches[static_cast<std::size_t>(l)];
    if (bl.from >= 0) {
      zl[static_cast<std::size_t>(bl.from)] = 1.0;
    }
    if (bl.to >= 0) {
      zl[static_cast<std::size_t>(bl.to)] = -1.0;
    }
    REQUIRE(lu2.solve(zl).has_value());
    double err = 0.0;
    double scale = 1.0;
    for (Index mm = 0; mm < m; ++mm) {
      const double want =
          mm == l ? -1.0 : flow(c.branches[static_cast<std::size_t>(mm)], zl);
      const double got = lodf_tab[(o * static_cast<std::size_t>(m))
                                  + static_cast<std::size_t>(mm)];
      err = std::max(err, std::abs(got - want));
      scale = std::max(scale, std::abs(want));
    }
    res.max_lodf_err = std::max(res.max_lodf_err, err / scale);
  }
  return res;
}

}  // namespace

TEST_CASE("low-rank update: DC branch outages, LODF and islanding")  // NOLINT
{
  const auto c = mesh_case();
  const auto r = check_outages(c);
  CHECK(r.outages == static_cast<Index>(c.branches.size()));
  CHECK(r.islanding == 3);  // the three spur branches
  CHECK(r.flag_mismatch == 0);
  CHECK(r.max_x_err < 1e-11);
  CHECK(r.max_lodf_err < 1e-10);
  CHECK(r.max_berr < 1e-15);

  SUBCASE("PTDF rows by selected entries")
  {
    const auto b0 = assemble_b(c);
    auto sym = analyze(Backend::builtin, b0.pattern);
    REQUIRE(sym.has_value());
    Numeric lu(*sym);
    REQUIRE(lu.factor(b0.values).has_value());
    MultiSolver ms(lu, {.block_size = 8});
    const std::vector<Index> mon {
        0, 5, 17, static_cast<Index>(c.branches.size()) - 1};
    std::vector<double> out(mon.size() * static_cast<std::size_t>(c.n));
    REQUIRE(ptdf(ms, c.branches, mon, out).has_value());
    for (Index k = 0; k < c.n; ++k) {
      std::vector<double> e(static_cast<std::size_t>(c.n), 0.0);
      e[static_cast<std::size_t>(k)] = 1.0;
      REQUIRE(lu.solve(e).has_value());
      for (std::size_t t = 0; t < mon.size(); ++t) {
        const auto& br = c.branches[static_cast<std::size_t>(mon[t])];
        const double want = br.b
            * ((br.from >= 0 ? e[static_cast<std::size_t>(br.from)] : 0.0)
               - (br.to >= 0 ? e[static_cast<std::size_t>(br.to)] : 0.0));
        CHECK(out[(static_cast<std::size_t>(k) * mon.size()) + t]
              == doctest::Approx(want).epsilon(1e-12));
      }
    }
  }
  SUBCASE("N-2: two branches at once, and an islanding pair")
  {
    const auto b0 = assemble_b(c);
    auto sym = analyze(Backend::builtin, b0.pattern);
    REQUIRE(sym.has_value());
    Numeric lu(*sym);
    REQUIRE(lu.factor(b0.values).has_value());
    MultiSolver const ms(lu);
    const std::array<Index, 2> pair {0, 1};  // bus 0's two grid branches
    const std::array<DcBranch, 2> out {c.branches[0], c.branches[1]};
    auto upd = prepare_branch_outage(ms, out, {.values = b0.values});
    REQUIRE(upd.has_value());
    CHECK((upd->status() == Status::ok) == connected_without(c, pair));
    if (upd->status() == Status::ok) {
      std::vector<double> p(static_cast<std::size_t>(c.n), 0.25);
      std::vector<double> x(p.size());
      REQUIRE(upd->solve(p, x).has_value());
      const auto bp = assemble_b(c, pair);
      Numeric lu2(*sym);
      REQUIRE(lu2.factor(bp.values).has_value());
      REQUIRE(lu2.solve(p).has_value());
      CHECK(max_rel_diff(x, p) < 1e-12);
    }
    // the two ends of the reference ties: bus 0 keeps its grid links
    const auto nb = static_cast<Index>(c.branches.size());
    const std::array<Index, 2> grounds {nb - 5, nb - 4};
    const std::array<DcBranch, 2> gout {
        c.branches[static_cast<std::size_t>(nb - 5)],
        c.branches[static_cast<std::size_t>(nb - 4)]};
    auto g = prepare_branch_outage(ms, gout, {.values = b0.values});
    REQUIRE(g.has_value());
    CHECK(connected_without(c, grounds) == false);  // no reference left
    CHECK(g->status() == Status::singular);
  }
}

TEST_CASE("low-rank update: a reused update allocates nothing")  // NOLINT
{
  const auto c = mesh_case();
  const auto b0 = assemble_b(c);
  auto sym = analyze(Backend::builtin, b0.pattern);
  REQUIRE(sym.has_value());
  Numeric lu(*sym);
  REQUIRE(lu.factor(b0.values).has_value());
  const MultiSolver ms(lu);
  LowRankUpdate upd;
  std::vector<double> b(static_cast<std::size_t>(c.n), 0.5);
  std::vector<double> x(b.size());
  {
    const auto r = upd.solve(b, x);  // empty: invalid, never a value
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::invalid);
  }
  std::vector<const double*> bufs;
  for (int pass = 0; pass < 3; ++pass) {
    for (auto branche : c.branches) {
      const std::array<DcBranch, 1> out {branche};
      REQUIRE(prepare_branch_outage_into(ms, out, upd, {.values = b0.values})
                  .has_value());
      // the same answer as a fresh update
      auto fresh = prepare_branch_outage(ms, out, {.values = b0.values});
      REQUIRE(fresh.has_value());
      CHECK(fresh->status() == upd.status());
      if (upd.status() != Status::ok) {
        continue;
      }
      std::vector<double> y(b.size());
      REQUIRE(upd.solve(b, x).has_value());
      REQUIRE(fresh->solve(b, y).has_value());
      CHECK(x == y);
      REQUIRE(upd.solve_transpose(b, x).has_value());
      REQUIRE(fresh->solve_transpose(b, y).has_value());
      CHECK(x == y);
    }
    // after the first pass the buffers are sized: z() keeps its storage
    bufs.push_back(upd.z().data());
  }
  CHECK(bufs[1] == bufs[2]);
  // a general rank-2 update into the same object
  std::vector<double> u(static_cast<std::size_t>(c.n) * 2, 0.0);
  std::vector<double> v(u.size(), 0.0);
  u[3] = 0.1;
  v[5] = 0.2;
  u[static_cast<std::size_t>(c.n) + 7] = -0.3;
  v[static_cast<std::size_t>(c.n) + 7] = 0.4;
  REQUIRE(ms.prepare_update_into(upd, u, v, 2, {}).has_value());
  CHECK(upd.rank() == 2);
  REQUIRE(upd.solve(b, x).has_value());
}

TEST_CASE("low-rank update: concurrent contingencies")  // NOLINT
{
  // one factor, one MultiSolver, an update per contingency prepared and
  // solved on several threads at once (TSan target)
  const auto c = mesh_case();
  const auto b0 = assemble_b(c);
  auto sym = analyze(Backend::builtin, b0.pattern);
  REQUIRE(sym.has_value());
  Numeric lu(*sym);
  REQUIRE(lu.factor(b0.values).has_value());
  const MultiSolver ms(lu);
  const auto m = c.branches.size();
  std::vector<double> p(static_cast<std::size_t>(c.n), 1.0);
  std::vector<std::vector<double>> serial(m);
  std::vector<std::vector<double>> par(m);
  for (std::size_t l = 0; l < m; ++l) {
    const std::array<DcBranch, 1> out {c.branches[l]};
    auto u = prepare_branch_outage(ms, out);
    REQUIRE(u.has_value());
    serial[l].assign(p.size(), 0.0);
    if (u->status() == Status::ok) {
      REQUIRE(u->solve(p, serial[l]).has_value());
    }
  }
  std::vector<std::uint8_t> solved(m, 1);
  {
    std::vector<std::jthread> ts;
    ts.reserve(4);
    for (std::size_t t = 0; t < 4; ++t) {
      ts.emplace_back(
          [&, t]
          {
            for (std::size_t l = t; l < m; l += 4) {
              const std::array<DcBranch, 1> out {c.branches[l]};
              auto u = prepare_branch_outage(ms, out);
              par[l].assign(p.size(), 0.0);
              if (u && u->status() == Status::ok) {
                solved[l] = u->solve(p, par[l]).has_value() ? 1 : 0;
              }
            }
          });
    }
  }
  CHECK(serial == par);
  CHECK(std::ranges::all_of(solved, [](std::uint8_t v) { return v == 1; }));
}

// ====================================================================
// real DC cases (opt-in)
// ====================================================================

namespace
{
/// Matrix Market: coordinate real (general / symmetric) into entries, or
/// array real general into a dense column-major vector.
struct Mtx
{
  Index rows {0}, cols {0};
  bool ok {false};
  std::vector<Entry> entries;
  std::vector<double> dense;
};

Mtx read_mtx(const std::filesystem::path& path)
{
  Mtx m;
  std::ifstream in(path);
  std::string line;
  if (!std::getline(in, line)) {
    return m;
  }
  const bool array = line.contains("array");
  const bool symmetric = line.contains("symmetric");
  while (std::getline(in, line) && !line.empty() && line[0] == '%') {}
  std::istringstream hdr(line);
  Index nnz = 0;
  hdr >> m.rows >> m.cols;
  if (!array) {
    hdr >> nnz;
    for (Index k = 0; k < nnz && std::getline(in, line); ++k) {
      std::istringstream ls(line);
      Index i = 0;
      Index j = 0;
      double v = 0.0;
      ls >> i >> j >> v;
      m.entries.push_back({.i = i - 1, .j = j - 1, .v = v});
      if (symmetric && i != j) {
        m.entries.push_back({.i = j - 1, .j = i - 1, .v = v});
      }
    }
  } else {
    double v = 0.0;
    while (in >> v) {
      m.dense.push_back(v);
    }
  }
  m.ok = true;
  return m;
}
}  // namespace

TEST_CASE("low-rank update: real DC cases, every branch")  // NOLINT
{
  const char* env = std::getenv("GTLU_DC_CASES_DIR");
  if (env == nullptr || !std::filesystem::is_directory(env)) {
    MESSAGE(
        "GTLU_DC_CASES_DIR not set: real DC outage cases skipped "
        "(bench/dc_outage_cases.py writes them)");
    return;
  }
  std::vector<std::filesystem::path> dirs;
  for (const auto& d : std::filesystem::directory_iterator(env)) {
    if (std::filesystem::exists(d.path() / "branches.mtx")) {
      dirs.push_back(d.path());
    }
  }
  std::ranges::sort(dirs);
  for (const auto& d : dirs) {
    const auto br = read_mtx(d / "branches.mtx");
    const auto bm = read_mtx(d / "B.mtx");
    REQUIRE(br.ok);
    REQUIRE(bm.ok);
    if (bm.rows > 3000) {
      continue;  // the 10k-bus case belongs to the bench
    }
    DcCase c;
    c.n = bm.rows;
    const auto nb = static_cast<std::size_t>(br.rows);
    for (std::size_t l = 0; l < nb; ++l) {
      c.branches.push_back({
          .from = static_cast<Index>(br.dense[l]),
          .to = static_cast<Index>(br.dense[nb + l]),
          .b = br.dense[(2 * nb) + l],
      });
    }
    const auto r = check_outages(c);
    MESSAGE(d.filename().string()
            << ": n " << c.n << ", branches " << r.outages << ", islanding "
            << r.islanding << ", max x err " << r.max_x_err << ", max LODF err "
            << r.max_lodf_err << ", berr " << r.max_berr << ", min rcond ok "
            << r.min_rcond_ok << ", max rcond island " << r.max_rcond_island);
    CHECK(r.flag_mismatch == 0);
    CHECK(r.max_x_err < 1e-9);
    CHECK(r.max_lodf_err < 1e-11);
  }
}
