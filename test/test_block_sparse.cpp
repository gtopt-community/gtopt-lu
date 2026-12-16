// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_block_sparse.cpp
 * @brief     The block path of the builtin LU: BSR input, detection,
 *            option rules, the block families (three-phase feeders,
 *            polar Jacobians, DAE Jacobians with variable blocks,
 *            block-angular LP bases, random block-sparse), the fallback,
 *            the noise families, threads sharing one Symbolic
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <cmath>
#include <thread>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/block_sparse.hpp>
#include <gtlu/sparse_lu.hpp>

#include "block_cases.hpp"
#include "block_check.hpp"

using namespace gtlu;
using namespace gtlu::cases;

namespace
{

[[nodiscard]] Options block_opts(const Case& c)
{
  Options o;
  if (c.block_size > 0) {
    o.block_size = c.block_size;
  } else {
    o.block_partition = c.partition;
  }
  o.refine_max_iter = 3;
  return o;
}

[[nodiscard]] Options scalar_opts()
{
  Options o;
  o.pivoting = Pivoting::threshold;
  o.ordering = Ordering::btf_md;
  o.refine_max_iter = 3;
  return o;
}

/// The stability thresholds of the bench spec: berr <= 1e3·eps,
/// forward error <= 1e3·eps·κ (capped at 1).
void check_accuracy(const Metrics& m, const char* what)
{
  INFO(what);
  REQUIRE(m.factored);
  CHECK(m.berr <= 1e3 * k_eps);
  CHECK(m.berr_t <= 1e3 * k_eps);
  CHECK(m.condest > 0.0);
  CHECK(m.fwd <= std::min(1.0, 1e3 * k_eps * m.condest));
}

}  // namespace

TEST_CASE("BlockPattern expand and analyze")  // NOLINT
{
  // 3 x 3 blocks of 2: block diagonal plus (0,2) and (2,0)
  BlockPattern bp;
  bp.nb = 3;
  bp.b = 2;
  bp.col_ptr = {0, 2, 3, 5};
  bp.row_idx = {0, 2, 1, 0, 2};
  IndexVector<Index> slot;
  const auto p = expand(bp, slot);
  REQUIRE(p.n == 6);
  CHECK(p.nnz() == 20);
  CHECK(slot.size() == 20);
  // value of block 3 (col 2, row 0) at (1, 0) -> scalar (1, 4)
  const Index s = slot[(3 * 4) + (1 * 2) + 0];
  CHECK(p.row_idx[s] == 1);
  CHECK((s >= p.col_ptr[4] && s < p.col_ptr[5]));
  auto sym = analyze(Backend::builtin, bp);
  REQUIRE(sym.has_value());
  CHECK((*sym)->options().block_size == 2);
  // malformed: unsorted block rows
  BlockPattern bad = bp;
  bad.row_idx = {2, 0, 1, 0, 2};
  CHECK(expand(bad, slot).col_ptr.empty());
  CHECK(slot.empty());
}

TEST_CASE("detect_block_size and quotient_pattern")  // NOLINT
{
  const auto f = ieee13_yabc();
  CHECK(detect_block_size(f.pattern) == 6);
  const auto j = polar_jacobian(4, 4, 3);
  CHECK(detect_block_size(j.pattern) == 2);
  const std::array<Index, 2> only3 {3, 2};
  CHECK(detect_block_size(f.pattern, only3) == 3);
  const auto q = quotient_pattern(f.pattern, f.partition);
  CHECK(q.n == 13);
  CHECK(q.nnz() == 13 + (2 * 12));  // diagonal + both directions of 12 lines
  CHECK(uniform_partition(10, 3).empty());
  CHECK(uniform_partition(6, 3) == std::vector<Index> {0, 3, 6});
}

TEST_CASE("block path option rules")  // NOLINT
{
  const auto c = polar_jacobian(3, 3, 1);
  const auto bad = [&](const Options& o)
  {
    auto s = gtlu::analyze(Backend::builtin, c.pattern, o);
    return !s && s.error().status == Status::invalid;
  };
  Options o;
  o.block_size = 3;  // does not divide n = 16
  CHECK(bad(o));
  o.block_size = 1;
  CHECK(bad(o));
  o.block_size = 2;
  o.block_partition = {0, 16};
  CHECK(bad(o));
  o.block_partition.clear();
  o.pivoting = Pivoting::threshold;
  CHECK(bad(o));
  o.pivoting = Pivoting::static_order;
  o.block_pivot_starts = {0};
  CHECK(bad(o));  // b = 2 subsumes the pairs: exclusive
  o.block_pivot_starts.clear();
  o.scaling = Scaling::max;
  CHECK(bad(o));
  o.scaling = Scaling::none;
  o.block_cond_limit = 0.5;
  CHECK(bad(o));
  o.block_cond_limit = 1e10;
  CHECK(!bad(o));
  Options v;
  v.block_partition = {0, 4, 6, 16};  // sizes 4, 2, 10
  CHECK(!bad(v));
  v.block_partition = {0, 4, 4, 16};
  CHECK(bad(v));
  v.block_partition = {0, 4, 15};
  CHECK(bad(v));
}

TEST_CASE("block path: the block families solve accurately")  // NOLINT
{
  std::vector<Case> fam;
  fam.push_back(ieee13_yabc());
  fam.push_back(radial_feeder_yabc(60, 11));
  fam.push_back(polar_jacobian(8, 9, 5));
  fam.push_back(dae_jacobian(5, 6, 9));
  fam.push_back(random_block(80, 3, 4, 1e6, 0, 21));
  fam.push_back(random_block(50, 4, 4, 1e3, 0, 22));
  fam.push_back(random_block(40, 6, 3, 1e8, 0, 23));
  for (const auto& c : fam) {
    CAPTURE(c.name);
    const auto mb = measure(c, block_opts(c));
    check_accuracy(mb, "block");
    CHECK(mb.stats.last_block_fallback == 0);
    CHECK(mb.stats.last_block_cond >= 1.0);
    const auto ms = measure(c, scalar_opts());
    check_accuracy(ms, "scalar");
    // the same condition estimate up to the estimator's own slack
    CHECK(mb.condest == doctest::Approx(ms.condest).epsilon(0.5));
  }
}

TEST_CASE("block path: a singular diagonal block falls back")  // NOLINT
{
  for (const Index b : {2, 3, 4, 6}) {
    const auto c = random_block(
        40, b, 3, 1e2, 2, std::uint64_t {31} + static_cast<std::uint64_t>(b));
    CAPTURE(c.name);
    const auto m = measure(c, block_opts(c));
    check_accuracy(m, "fallback");
    CHECK(m.stats.last_block_fallback == 1);
    CHECK(m.stats.block_fallbacks == 1);
    CHECK(m.stats.threshold_fallbacks == 1);
    CHECK(m.stats.last_block_fallback_block >= 0);
  }
}

TEST_CASE("block path: block-angular LP bases")  // NOLINT
{
  for (const Index b : {2, 3}) {
    const auto c = block_angular_basis(4, 30, 6, b, 41);
    CAPTURE(c.name);
    const auto m = measure(c, block_opts(c));
    // zero diagonals: either no structural pivot block (threshold from
    // analyze on) or a singular one (fallback); never a wrong answer
    check_accuracy(m, "block-angular");
    CHECK(m.stats.threshold_fallbacks + m.stats.last_off_preferred >= 0);
  }
}

TEST_CASE("block path: refactor, no allocation, condest")  // NOLINT
{
  const auto c = radial_feeder_yabc(40, 5);
  auto sym = gtlu::analyze(Backend::builtin, c.pattern, block_opts(c));
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(c.values).has_value());
  const auto bytes = num.memory_bytes();
  auto v = c.values;
  std::vector<double> x(static_cast<std::size_t>(c.pattern.n), 1.0);
  for (int rep = 1; rep <= 5; ++rep) {
    for (auto& e : v) {
      e *= 1.0 + (1e-3 * rep);
    }
    REQUIRE(num.refactor(v).has_value());
    REQUIRE(num.solve(x).has_value());
    REQUIRE(num.solve_transpose(x).has_value());
  }
  CHECK(num.memory_bytes() == bytes);
  CHECK(num.stats().block_fallbacks == 0);
  CHECK(num.stats().refactors == 5);
  CHECK(num.fill_nnz() > 0);
  CHECK((*sym)->memory_bytes() > 0);
}

TEST_CASE("block path: threads share one Symbolic")  // NOLINT
{
  const auto c = polar_jacobian(10, 10, 77);
  auto sym = gtlu::analyze(Backend::builtin, c.pattern, block_opts(c));
  REQUIRE(sym.has_value());
  const auto xt = x_true(c.pattern.n);
  std::vector<double> b(xt.size());
  gtlu::multiply(c.pattern, c.values, xt, b);
  constexpr int k_threads = 4;
  std::vector<std::vector<double>> out(k_threads);
  std::vector<int> ok(k_threads, 0);
  {
    std::vector<std::jthread> pool;
    pool.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      pool.emplace_back(
          [&, t]
          {
            Numeric num(*sym);
            auto x = b;
            for (int rep = 0; rep < 3; ++rep) {
              x = b;
              if (!num.refactor(c.values) || !num.solve(x)) {
                return;
              }
            }
            out[static_cast<std::size_t>(t)] = x;
            ok[static_cast<std::size_t>(t)] = 1;
          });
    }
  }
  for (int t = 0; t < k_threads; ++t) {
    REQUIRE(ok[static_cast<std::size_t>(t)] == 1);
    CHECK(out[static_cast<std::size_t>(t)] == out[0]);  // bit for bit
  }
  CHECK(rel_err_inf(out[0], xt) < 1e-10);
}

TEST_CASE("block size 2 and the declared 2x2 block pivots agree")  // NOLINT
{
  // the polar Jacobian with every (θ, V) pair declared: the scalar path
  // with block_pivot_starts and the b = 2 block path solve alike
  const auto c = polar_jacobian(6, 6, 13);
  Options pairs;
  for (Index k = 0; k < c.pattern.n; k += 2) {
    pairs.block_pivot_starts.push_back(k);
  }
  pairs.refine_max_iter = 3;
  const auto mp = measure(c, pairs);
  const auto mb = measure(c, block_opts(c));
  check_accuracy(mp, "pairs");
  check_accuracy(mb, "b = 2");
  CHECK(mb.stats.last_block_fallback == 0);
}

TEST_CASE("block path: absent diagonal block, NaN")  // NOLINT
{
  // [[0, I], [I, D]] in blocks of 2: block (0, 0) absent
  Triplets t;
  t.n = 4;
  t.add(0, 2, 1.0);
  t.add(1, 3, 1.0);
  t.add(2, 0, 1.0);
  t.add(3, 1, 1.0);
  t.add(2, 2, 4.0);
  t.add(3, 3, 5.0);
  t.add(2, 3, 1.0);
  t.add(3, 2, 1.0);
  const auto c = make_case("absent", "unit", t, {0, 2, 4});
  const auto m = measure(c, block_opts(c));
  check_accuracy(m, "absent");
  CHECK(m.stats.threshold_fallbacks == 1);  // threshold from analyze on
  auto bad = polar_jacobian(3, 3, 2);
  bad.values[3] = std::nan("");
  const auto mn = measure(bad, block_opts(bad));
  CHECK(!mn.factored);
  CHECK(mn.status == Status::invalid_value);
}

TEST_CASE("block path: the noise families stay within their bounds")  // NOLINT
{
  std::vector<Case> fam;
  fam.push_back(ieee13_yabc());
  fam.push_back(polar_jacobian(6, 7, 3));
  fam.push_back(dae_jacobian(4, 4, 5));
  fam.push_back(random_block(30, 6, 3, 1e4, 0, 61));
  fam.push_back(random_block(30, 3, 3, 1e2, 2, 62));  // with fallback
  for (const auto& c : fam) {
    CAPTURE(c.name);
    auto sym = gtlu::analyze(Backend::builtin, c.pattern, block_opts(c));
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(c.values).has_value());
    const double kappa = num.condest(c.values).value_or(1e16);
    const auto solve = [&](const std::vector<double>& v, std::vector<double>& x)
    { return num.refactor(v).has_value() && num.solve(v, x).has_value(); };
    for (const double delta : {1e-12, 1e-9, 1e-6}) {
      for (const auto fam_n : {Noise::a, Noise::b, Noise::ab}) {
        CAPTURE(delta);
        CAPTURE(static_cast<int>(fam_n));
        const auto r = noise_run(c, fam_n, delta, kappa, solve);
        CHECK(r.fwd <= r.bound);
      }
    }
  }
}
