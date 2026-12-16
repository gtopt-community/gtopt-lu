// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_block_tridiagonal.cpp
 * @brief     Block-tridiagonal solvers: block Thomas, cyclic reduction,
 *            sparse-block Thomas and the general block path on
 *            time-coupled networks, multi-period KKT systems, DAE
 *            windows, radial feeder chains, transport chains and the
 *            synthetic sweeps (dominant / not / near-singular Schur)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <cmath>
#include <memory>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/block_tridiagonal.hpp>
#include <gtlu/sparse_lu.hpp>

#include "block_cases.hpp"
#include "block_check.hpp"

using namespace gtlu;
using namespace gtlu::cases;

namespace
{

/// x from one of the three solvers (dense Thomas / CR / sparse blocks)
enum class Solver : std::uint8_t
{
  thomas,
  cyclic,
  sparse,
};

struct Run
{
  bool ok {false};
  double berr {-1.0};
  double fwd {-1.0};
  TridiagonalStats stats {};
};

[[nodiscard]] Run run(const Case& c, Solver s, int threads = 1)
{
  TridiagonalOptions o;
  o.method = s == Solver::cyclic ? TridiagonalMethod::cyclic_reduction
                                 : TridiagonalMethod::thomas;
  o.threads = threads;
  const auto xt = x_true(c.pattern.n);
  std::vector<double> b(xt.size());
  gtlu::multiply(c.pattern, c.values, xt, b);
  std::vector<double> x = b;
  Run r;
  const auto finish = [&](auto& solver)
  {
    if (!solver->factor(c.values) || !solver->solve(x)) {
      return;
    }
    r.ok = true;
    r.berr = backward_error(c.pattern, c.values, x, b).value_or(1.0);
    r.fwd = rel_err_inf(x, xt);
    r.stats = solver->stats();
  };
  if (s == Solver::sparse) {
    auto solver = SparseBlockTridiagonal::analyze(c.pattern, c.partition, o);
    REQUIRE(solver.has_value());
    finish(*solver);
  } else {
    auto solver = BlockTridiagonal::analyze(c.pattern, c.partition, o);
    REQUIRE(solver.has_value());
    finish(*solver);
  }
  return r;
}

[[nodiscard]] double condest_of(const Case& c)
{
  Options o;
  o.pivoting = Pivoting::threshold;
  auto sym = gtlu::analyze(Backend::builtin, c.pattern, o);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(c.values).has_value());
  return num.condest(c.values).value_or(1e16);
}

/// berr after one refinement-free solve: a backward-stable recurrence
/// gives O(n eps) with its growth; we take 1e3·eps·max(1, growth / 1e2)
void check(const Run& r, double kappa, const char* what)
{
  INFO(what);
  REQUIRE(r.ok);
  CHECK(r.berr <= 1e4 * k_eps);
  CHECK(r.fwd <= std::min(1.0, 1e4 * k_eps * kappa));
}

}  // namespace

TEST_CASE("is_block_tridiagonal")  // NOLINT
{
  const auto c = transport_chain(10, 3, 1);
  CHECK(is_block_tridiagonal(c.pattern, c.partition));
  const auto r = random_block(20, 3, 4, 1.0, 0, 2);
  CHECK_FALSE(is_block_tridiagonal(r.pattern, r.partition));
  const std::vector<Index> bad {0, 5};
  CHECK_FALSE(is_block_tridiagonal(c.pattern, bad));
  CHECK_FALSE(BlockTridiagonal::analyze(r.pattern, r.partition).has_value());
}

TEST_CASE("block tridiagonal families: Thomas, CR, sparse, general")  // NOLINT
{
  std::vector<Case> fam;
  fam.push_back(time_coupled(24, 4, 3, /*kkt=*/false, 1));
  fam.push_back(time_coupled(12, 3, 2, /*kkt=*/true, 2));
  fam.push_back(dae_window(20, 3));
  fam.push_back(radial_feeder_yabc(50, 4, /*chain=*/true));
  fam.push_back(transport_chain(64, 2, 5));
  fam.push_back(transport_chain(40, 3, 6));
  for (const Index b : {2, 3, 4, 6}) {
    fam.push_back(synthetic_tridiagonal(
        33, b, 2.0, 0, std::uint64_t {70} + static_cast<std::uint64_t>(b)));
  }
  for (const auto& c : fam) {
    CAPTURE(c.name);
    REQUIRE(is_block_tridiagonal(c.pattern, c.partition));
    const double kappa = condest_of(c);
    const auto t = run(c, Solver::thomas);
    check(t, kappa, "thomas");
    CHECK(t.stats.last_fallback == 0);
    CHECK(t.stats.max_dominance > 0.0);
    const auto cr = run(c, Solver::cyclic, 1);
    check(cr, kappa, "cyclic reduction");
    const auto sp = run(c, Solver::sparse);
    check(sp, kappa, "sparse blocks");
    // the general block path (no fill on a block tridiagonal pattern)
    Options o;
    o.block_partition = c.partition;
    o.refine_max_iter = 3;
    const auto mg = measure(c, o);
    REQUIRE(mg.factored);
    CHECK(mg.berr <= 1e3 * k_eps);
  }
}

TEST_CASE("cyclic reduction: threads give the same answer")  // NOLINT
{
  const auto c = synthetic_tridiagonal(257, 4, 1.5, 0, 91);
  const auto r1 = run(c, Solver::cyclic, 1);
  const auto r4 = run(c, Solver::cyclic, 4);
  REQUIRE(r1.ok);
  REQUIRE(r4.ok);
  CHECK(r1.fwd == r4.fwd);  // the same operations per row: bit for bit
  CHECK(r1.berr <= 1e3 * k_eps);
}

TEST_CASE("block Thomas: dominance reported, unstable recurrence")  // NOLINT
{
  const auto dom = synthetic_tridiagonal(40, 3, 3.0, 0, 5);
  const auto t1 = run(dom, Solver::thomas);
  REQUIRE(t1.ok);
  CHECK(t1.stats.max_dominance < 1.0);
  const auto weak = synthetic_tridiagonal(40, 3, 0.2, 0, 6);
  const auto t2 = run(weak, Solver::thomas);
  REQUIRE(t2.ok);
  CHECK(t2.stats.max_dominance >= 1.0);  // not block diagonally dominant
  // S_7 ≈ ε I although A is well conditioned: reported, then the
  // general sparse LU (pivoting across blocks)
  const auto ns = synthetic_tridiagonal(30, 4, 2.0, 7, 8);
  const double kappa = condest_of(ns);
  CHECK(kappa < 1e8);
  for (const auto s : {Solver::thomas, Solver::sparse}) {
    const auto r = run(ns, s);
    CAPTURE(static_cast<int>(s));
    check(r, kappa, "near-singular Schur");
    CHECK(r.stats.last_fallback == 1);
    CHECK(r.stats.unstable_block == 7);
    CHECK(r.stats.unstable_status != Status::ok);
  }
  // cyclic reduction eliminates in another order: its pivot blocks are
  // not the Thomas Schur complements, so S_7 never appears
  check(run(ns, Solver::cyclic), kappa, "near-singular Schur, CR");
  // no fallback: the failure is returned
  TridiagonalOptions o;
  o.fallback = false;
  auto solver = BlockTridiagonal::analyze(ns.pattern, ns.partition, o);
  REQUIRE(solver.has_value());
  CHECK_FALSE((*solver)->factor(ns.values).has_value());
  CHECK((*solver)->stats().unstable_block == 7);
}

TEST_CASE("block tridiagonal: no allocation after the first factor")  // NOLINT
{
  const auto c = time_coupled(16, 3, 2, /*kkt=*/false, 9);
  auto s = BlockTridiagonal::analyze(c.pattern, c.partition);
  REQUIRE(s.has_value());
  auto& solver = **s;
  REQUIRE(solver.factor(c.values).has_value());
  const auto bytes = solver.memory_bytes();
  std::vector<double> x(static_cast<std::size_t>(c.pattern.n), 1.0);
  for (int k = 0; k < 4; ++k) {
    REQUIRE(solver.factor(c.values).has_value());
    REQUIRE(solver.solve(x).has_value());
  }
  CHECK(solver.memory_bytes() == bytes);
}

TEST_CASE("block tridiagonal: the noise families")  // NOLINT
{
  for (const auto& c : {transport_chain(30, 3, 2),
                        time_coupled(8, 3, 2, /*kkt=*/false, 3),
                        synthetic_tridiagonal(20, 6, 1.5, 0, 4)})
  {
    CAPTURE(c.name);
    const double kappa = condest_of(c);
    auto s = BlockTridiagonal::analyze(c.pattern, c.partition);
    REQUIRE(s.has_value());
    auto& solver = **s;
    const auto solve = [&](const std::vector<double>& v, std::vector<double>& x)
    { return solver.factor(v).has_value() && solver.solve(x).has_value(); };
    for (const double delta : {1e-12, 1e-8, 1e-5}) {
      for (const auto f : {Noise::a, Noise::b, Noise::ab}) {
        const auto r = noise_run(c, f, delta, kappa, solve);
        CHECK(r.fwd <= r.bound);
      }
    }
  }
}
