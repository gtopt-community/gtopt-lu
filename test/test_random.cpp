// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_random.cpp
 * @brief     Randomized property tests of the gtlu contract on the random
 *            and Kronecker families (bench/support/random_gen.hpp,
 *            kronecker.hpp).  They assert the contract, never numbers:
 *            factor ok and backward stable after refinement, or a
 *            reported failure; never ok with a wrong x.
 *
 * GTLU_RANDOM_SEEDS=N sets the seeds per generator (default 3: the PR
 * run; the nightly T2 run uses thousands).
 */

#include <charconv>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

#include "support/gallery.hpp"
#include "support/kronecker.hpp"
#include "support/perturb.hpp"
#include "support/random_gen.hpp"

using namespace gtlu;
using namespace gtlu_bench;

namespace
{

/// The value of `o`, REQUIREd present (tidy-clean: no unchecked access).
template<typename T>
[[nodiscard]] T must(std::optional<T> o)
{
  REQUIRE(o.has_value());
  return std::move(o).value_or(T {});
}

[[nodiscard]] int seeds()
{
  const char* s =
      std::getenv("GTLU_RANDOM_SEEDS");  // NOLINT(concurrency-mt-unsafe)
  int n = 3;
  if (s != nullptr) {
    const std::string_view v(s);
    const auto [ptr, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
    if (ec != std::errc {} || ptr != v.data() + v.size()) {
      n = 3;
    }
  }
  return n > 0 ? n : 3;
}

struct Contract
{
  bool reported {false};
  bool ok {false};
  double omega {1.0};
  std::string why;
};

[[nodiscard]] Contract check(const Matrix& m, const Options& o)
{
  Contract c;
  std::vector<double> v;
  assemble(m, m.entries, 1.0, v);
  auto sym = analyze(Backend::builtin, m.pattern, o);
  if (!sym) {
    c.reported = true;
    c.why = sym.error().message;
    return c;
  }
  Numeric num(*sym);
  if (auto f = num.factor(v); !f) {
    c.reported = true;
    c.why = f.error().message;
    return c;
  }
  const std::vector<double> xt(static_cast<std::size_t>(m.n), 1.0);
  const auto b = apply(m.pattern, v, xt, /*transpose=*/false);
  auto x = b;
  if (auto s = num.solve(v, x); !s) {
    c.reported = true;
    c.why = s.error().message;
    return c;
  }
  c.ok = true;
  c.omega = backward_error(m.pattern, v, x, b).value_or(1.0);
  return c;
}

}  // namespace

TEST_CASE("random: the contract holds on every generator and seed")
{
  struct Gen
  {
    std::string name;
    RandomParams p;
  };
  const std::vector<Gen> gens {
      {.name = "er", .p = {{"n", 200}, {"d", 4}}},
      {.name = "er", .p = {{"n", 200}, {"d", 8}, {"values", 1}}},
      {.name = "er", .p = {{"n", 200}, {"d", 4}, {"values", 2}}},
      {.name = "er", .p = {{"n", 100}, {"d", 4}, {"diag", 0}}},
      {.name = "dd", .p = {{"n", 300}, {"d", 8}}},
      {.name = "spd", .p = {{"n", 300}, {"d", 6}}},
      {.name = "indefinite", .p = {{"n", 300}, {"d", 6}, {"p", 120}}},
      {.name = "nonnormal", .p = {{"n", 60}, {"kappa", 1e6}}},
      {.name = "lpbasis", .p = {{"n", 300}, {"d", 4}}},
      {.name = "geometric", .p = {{"n", 400}, {"d", 6}, {"form", 0}}},
      {.name = "geometric", .p = {{"n", 400}, {"d", 6}, {"form", 1}}},
      {.name = "smallworld", .p = {{"n", 400}, {"d", 4}, {"form", 2}}},
      {.name = "radial", .p = {{"n", 400}, {"loops", 0.05}, {"form", 1}}},
  };
  Options static_o;
  static_o.refine_max_iter = 3;
  Options thr = static_o;
  thr.pivoting = Pivoting::threshold;
  for (const auto& g : gens) {
    for (int s = 1; s <= seeds(); ++s) {
      const auto m =
          must(make_random(g.name, g.p, static_cast<std::uint32_t>(s)));
      for (const auto* o : {&static_o, &thr}) {
        const auto c = check(m, *o);
        CAPTURE(m.name);
        CAPTURE(o == &thr);
        CAPTURE(c.why);
        CAPTURE(c.omega);
        CHECK((c.reported || c.ok));
        if (c.ok) {
          // backward stable after refinement: the floor, or a reported
          // failure -- never ok with a large backward error
          CHECK(c.omega <= 1e-8);
        }
        if (g.name == "dd" || g.name == "spd") {
          CHECK(c.ok);  // no pivoting needed, never refused
        }
      }
    }
  }
}

TEST_CASE("random: deterministic in (generator, params, seed)")
{
  const RandomParams p {{"n", 50}, {"d", 4}};
  const auto a = must(make_random("er", p, 5));
  const auto b = must(make_random("er", p, 5));
  const auto c = must(make_random("er", p, 6));
  CHECK(a.pattern == b.pattern);
  CHECK(a.pattern != c.pattern);
  CHECK_FALSE(make_random("nope", p, 1).has_value());
}

TEST_CASE("kronecker: exact references and BTF on decoupled periods")
{
  const auto a = must(make_gallery("lehmer", 6));
  const auto b = must(make_gallery("kms", 5));
  const auto k = kron(a, b);
  CHECK(k.n == 30);
  std::vector<double> rhs(30);
  for (std::size_t i = 0; i < rhs.size(); ++i) {
    rhs[i] = 1.0 + static_cast<double>(i % 4);
  }
  double kappa = 0.0;
  const auto x = must(kron_solve(a, b, rhs, &kappa));
  double kq = 0.0;
  const auto full = must(reference_solve(k, rhs, /*transpose=*/false, &kq));
  CHECK(rel_diff1(x, full) <= 1e-13);
  CHECK(kappa == doctest::Approx(kq).epsilon(1e-6));
  // gtlu's condest against the exact product κ
  std::vector<double> v;
  assemble(k, k.entries, 1.0, v);
  auto sym =
      analyze(Backend::builtin, k.pattern, Options {.refine_max_iter = 3});
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(v).has_value());
  const double ce = num.condest(v).value_or(0.0);
  CHECK(ce >= kappa / 10.0);
  CHECK(ce <= kappa * 1.0001);
  auto y = rhs;
  REQUIRE(num.solve(v, y).has_value());
  CHECK(rel_diff1(y, x)
        <= 1e3 * std::numeric_limits<double>::epsilon() * kappa);
  // I_T ⊗ A: BTF finds the T blocks
  const auto net =
      must(make_random("geometric", {{"n", 40}, {"d", 5}, {"form", 0}}, 2));
  const auto per = periods(net, 6, 0.0);
  Options o;
  o.pivoting = Pivoting::threshold;
  o.ordering = Ordering::btf;
  auto ps = analyze(Backend::builtin, per.pattern, o);
  REQUIRE(ps.has_value());
  Numeric pn(*ps);
  std::vector<double> pv;
  assemble(per, per.entries, 1.0, pv);
  REQUIRE(pn.factor(pv).has_value());
  CHECK(pn.stats().btf_blocks >= 6);
  CHECK(pn.stats().btf_largest_block <= net.n);
  // the coupled periods: one block
  const auto cp = periods(net, 6, -0.5);
  auto cs = analyze(Backend::builtin, cp.pattern, o);
  REQUIRE(cs.has_value());
  Numeric cn(*cs);
  std::vector<double> cv;
  assemble(cp, cp.entries, 1.0, cv);
  REQUIRE(cn.factor(cv).has_value());
  CHECK(cn.stats().btf_largest_block == cp.n);
}
