// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_band_router.cpp
 * @brief     analyze_band / BandNumeric: engine choice, permuted solves,
 *            threads sharing one analysis, real matrices (opt-in)
 *
 * Invariants: a shuffled chain is routed to the band engine after RCM
 * and solved in A's own order (berr, forward error, condest); a
 * scattered matrix stays on the sparse LU; routing `off` / `always`;
 * `spd` takes band Cholesky; the band and the sparse engine agree;
 * threads share one `BandSymbolic`; errors carry the column of A.
 *
 * Real matrices (opt-in, `GTLU_MATRICES_DIR` = the private real-case
 * bundle; skipped without it): the radial feeder of Santiago (AC
 * Jacobian, n = 2529) and the B matrix of the Chilean north–south
 * system (PLP 2y): bandwidth before / after RCM, and a solve through
 * the router.
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/band.hpp>

#include "band_families.hpp"

using namespace gtlu;
namespace band_router_test
{
using namespace gtlu::band_test;

namespace
{

constexpr double k_floor = 1e3 * std::numeric_limits<double>::epsilon();
/// Router thresholds that take the band engine on the small test bands
/// (the defaults route bands narrower than 65 to `sparse_ordered`).
const BandOptions k_small_band {.min_band = 1, .min_density = 0.3};

struct Solved
{
  BandEngine engine {BandEngine::sparse};
  double berr {0.0};
  double fwd {0.0};
  double condest {0.0};
  std::vector<double> x {};
};

Solved route_and_solve(const Csc& a, const BandOptions& opts)
{
  auto sym = analyze_band(a.pattern, opts);
  REQUIRE_MESSAGE(sym.has_value(), sym.error().message);
  BandNumeric num(*sym);
  const auto f = num.factor(a.values);
  REQUIRE_MESSAGE(f.has_value(), f.error().message);
  const Rhs rhs = make_rhs(a, 13);
  Solved s;
  s.engine = num.engine();
  s.x = rhs.b;
  REQUIRE(num.solve(s.x).has_value());
  s.berr = backward_error(a.pattern, a.values, s.x, rhs.b).value_or(1.0);
  s.fwd = forward_error(s.x, rhs.x_true);
  s.condest = num.condest(a.values).value_or(-1.0);
  // transpose through the router too
  std::vector<double> bt(rhs.b.size());
  multiply(a.pattern, a.values, rhs.x_true, bt, /*transpose=*/true);
  std::vector<double> xt = bt;
  REQUIRE(num.solve_transpose(xt).has_value());
  CHECK(backward_error(a.pattern, a.values, xt, bt, /*transpose=*/true)
            .value_or(1.0)
        <= k_floor);
  return s;
}

}  // namespace

TEST_CASE("band router: engine choice")  // NOLINT
{
  SUBCASE("shuffled chains: band engine after RCM, solved in A's order")
  {
    const std::vector<std::pair<std::string, Coo>> mats {
        {"feeder", radial_feeder(300, 1)},
        {"corridor", corridor(40, 4, 2)},
        {"cascade", hydro_cascade(60, 3)},
        {"pipeline", gas_pipeline(70, 4)},
        {"heat", heat_line(200, 5)},
        {"dae", dae_by_bus(25, 6)},
    };
    for (const auto& [name, m] : mats) {
      CAPTURE(name);
      const Csc a = to_csc(shuffle(m, 77));
      const Solved s = route_and_solve(a, {.routing = BandRouting::always});
      CHECK(s.engine == BandEngine::band_lu);
      CHECK(s.berr <= k_floor);
      const double kappa = dense_kappa1(a);
      CHECK(s.fwd <= std::min(1.0, k_floor * kappa));
      CHECK(s.condest <= kappa * (1.0 + 1e-8));
      CHECK(s.condest >= kappa / 10.0);
      // automatic with the default thresholds: narrow bands take the
      // sparse LU in the band order; with min_band = 1 the dense narrow
      // ones take the band LU
      auto sym = analyze_band(a.pattern, {});
      REQUIRE(sym.has_value());
      const BandProfile& b = (*sym)->after();
      MESSAGE(name << ": band " << b.kl << "/" << b.ku << " density "
                   << b.band_density() << " -> "
                   << band_engine_name((*sym)->engine()));
      CHECK((*sym)->engine() == BandEngine::sparse_ordered);
      auto small = analyze_band(a.pattern, k_small_band);
      REQUIRE(small.has_value());
      if (b.band_density() >= k_small_band.min_density) {
        CHECK((*small)->engine() == BandEngine::band_lu);
      }
      const Solved so = route_and_solve(a, {});
      CHECK(so.engine == BandEngine::sparse_ordered);
      CHECK(so.berr <= k_floor);
      CHECK(forward_error(so.x, s.x) <= 1e-10);
    }
  }
  SUBCASE("a scattered matrix stays sparse")
  {
    const Csc a = to_csc(scattered(400, 3, 9));
    const Solved s = route_and_solve(a, {});
    CHECK(s.engine == BandEngine::sparse);
    CHECK(s.berr <= k_floor);
  }
  SUBCASE("2-D Laplacian: wide, sparse band -> sparse LU (automatic)")
  {
    const Csc a = to_csc(laplace2d(40));  // band 81, density ~0.06
    auto sym = analyze_band(a.pattern, {});
    REQUIRE(sym.has_value());
    CHECK((*sym)->engine() == BandEngine::sparse);
    CHECK((*sym)->after().kl <= 41);
  }
  SUBCASE("routing off / always")
  {
    const Csc a = to_csc(shuffle(laplace1d(100), 3));
    const Solved off = route_and_solve(a, {.routing = BandRouting::off});
    CHECK(off.engine == BandEngine::sparse);
    const Csc s = to_csc(scattered(150, 2, 4));
    const Solved always = route_and_solve(s, {.routing = BandRouting::always});
    CHECK(always.engine == BandEngine::band_lu);
    CHECK(always.berr <= k_floor);
  }
  SUBCASE("spd: the band Cholesky has its own thresholds")
  {
    const Csc a = to_csc(shuffle(corridor(30, 4, 8), 5));
    // LU thresholds that never take the band, Cholesky ones that do
    auto chol = analyze_band(a.pattern,
                             {.spd = true,
                              .min_band = 1000,
                              .cholesky_min_band = 1,
                              .cholesky_min_density = 0.0});
    REQUIRE(chol.has_value());
    CHECK((*chol)->engine() == BandEngine::band_cholesky);
    // and the other way round: the LU thresholds do not apply to spd
    auto no = analyze_band(a.pattern,
                           {.spd = true,
                            .min_band = 1,
                            .min_density = 0.0,
                            .cholesky_min_band = 1000});
    REQUIRE(no.has_value());
    CHECK((*no)->engine() != BandEngine::band_cholesky);
    CHECK((*no)->engine() != BandEngine::band_lu);
    // without spd the Cholesky thresholds are ignored
    auto lu = analyze_band(
        a.pattern,
        {.min_band = 1, .min_density = 0.0, .cholesky_min_band = 1000});
    REQUIRE(lu.has_value());
    CHECK((*lu)->engine() == BandEngine::band_lu);
  }
  SUBCASE("spd: band Cholesky, same solution as the band LU")
  {
    const Csc a = to_csc(shuffle(corridor(30, 4, 8), 5));
    const Solved chol = route_and_solve(
        a, {.spd = true, .cholesky_min_band = 1, .cholesky_min_density = 0.3});
    CHECK(chol.engine == BandEngine::band_cholesky);
    CHECK(chol.berr <= k_floor);
    const Solved lu = route_and_solve(a, {});
    CHECK(forward_error(chol.x, lu.x) <= 1e-10);
    // structurally unsymmetric + spd is refused
    const Csc u = to_csc(hydro_cascade(10, 1));
    CHECK(analyze_band(u.pattern, {.spd = true}).error().status
          == Status::invalid);
  }
  SUBCASE("orderings: natural / rcm / sloan all solve")
  {
    const Csc a = to_csc(shuffle(dae_by_bus(20, 3), 4));
    for (const auto o :
         {BandOrdering::natural, BandOrdering::rcm, BandOrdering::sloan})
    {
      const Solved s =
          route_and_solve(a, {.routing = BandRouting::always, .ordering = o});
      CHECK(s.berr <= k_floor);
    }
  }
  SUBCASE("no-pivot band LU through the router: a hostile band is caught")
  {
    const Csc a = to_csc(pivot_hostile(50, 1e-12));
    auto sym = analyze_band(a.pattern,
                            {.routing = BandRouting::always,
                             .ordering = BandOrdering::natural,
                             .lu = {.pivoting = BandPivoting::none}});
    REQUIRE(sym.has_value());
    BandNumeric num(*sym);
    const auto f = num.factor(a.values);
    REQUIRE_FALSE(f.has_value());
    CHECK(f.error().status == Status::growth);
    // partial pivoting (default) solves it
    const Solved s = route_and_solve(a, {.routing = BandRouting::always});
    CHECK(s.berr <= k_floor);
  }
  SUBCASE("a failing column is reported in A's numbering")
  {
    Coo m = laplace1d(30);
    m.add(17, 17, -2.0);  // diagonal 0 at row 17 of A...
    m.add(17, 16, 1.0);  // ...and its whole column 17 below: zero
    m.add(18, 17, 1.0);
    const Coo s = shuffle(m, 12);
    const Csc a = to_csc(s);
    auto sym = analyze_band(a.pattern,
                            {.routing = BandRouting::always,
                             .lu = {.pivoting = BandPivoting::none}});
    REQUIRE(sym.has_value());
    BandNumeric num(*sym);
    const auto f = num.factor(a.values);
    REQUIRE_FALSE(f.has_value());
    CHECK(f.error().col.has_value());
    CHECK(f.error().col.value_of() >= 0);
    CHECK(f.error().col.value_of() < 30);
  }
  SUBCASE("validation")
  {
    const Csc a = to_csc(laplace1d(5));
    CHECK(analyze_band(a.pattern, {.max_band = 0}).error().status
          == Status::invalid);
    CHECK(analyze_band(a.pattern, {.min_density = 1.5}).error().status
          == Status::invalid);
    CHECK(analyze_band(a.pattern, {.cholesky_min_band = 0}).error().status
          == Status::invalid);
    CHECK(analyze_band(a.pattern, {.cholesky_min_density = -0.1}).error().status
          == Status::invalid);
    CHECK(analyze_band(a.pattern, {.lu = {.growth_limit = 0.5}}).error().status
          == Status::invalid);
    Pattern bad {.n = 3};
    CHECK(analyze_band(bad, {}).error().status == Status::invalid);
    BandNumeric none(nullptr);
    const std::vector<double> v(13, 1.0);
    CHECK(none.factor(v).error().status == Status::invalid);
    auto sym = analyze_band(a.pattern, {});
    REQUIRE(sym.has_value());
    BandNumeric num(*sym);
    std::vector<double> b(5, 1.0);
    CHECK(num.solve(b).error().status == Status::invalid);
    CHECK(num.factor(std::vector<double>(3, 1.0)).error().status
          == Status::invalid);
    CHECK_FALSE(num.condest(a.values).has_value());
  }
}

TEST_CASE("band router: bordered band (dense border unknowns)")  // NOLINT
{
  // a chain with one unknown coupled to every other (an AC Jacobian's
  // slack / reference column) and one coupled to every other row: RCM
  // alone cannot band it, the border can
  const Index n = 300;
  Coo m = heat_line(n - 2, 3);
  m.n = n;
  const Index col_border = n - 2;
  const Index row_border = n - 1;
  for (Index i = 0; i < n - 2; ++i) {
    m.add(i, col_border, i % 7 == 0 ? 0.3 : 0.0);  // structural zeros too
    m.add(row_border, i, 0.01 * static_cast<double>(i % 5));
  }
  m.add(col_border, col_border, 5.0);
  m.add(col_border, 4, 1.0);
  m.add(row_border, row_border, 2.0);
  m.add(row_border, col_border, 1.0);
  m.spd = false;
  const Csc a = to_csc(shuffle(m, 9));
  SUBCASE("detected and solved")
  {
    auto sym = analyze_band(a.pattern, k_small_band);
    REQUIRE(sym.has_value());
    CHECK((*sym)->border() == 2);
    CHECK((*sym)->after().kl <= 2);
    CHECK((*sym)->engine() == BandEngine::band_lu);
    const Solved s = route_and_solve(a, k_small_band);
    CHECK(s.berr <= k_floor);
    const double kappa = dense_kappa1(a);
    CHECK(s.fwd <= std::min(1.0, k_floor * kappa));
    CHECK(s.condest <= kappa * (1.0 + 1e-8));
    CHECK(s.condest >= kappa / 10.0);
    // the sparse engine gives the same x
    const Solved sp = route_and_solve(a, {.routing = BandRouting::off});
    CHECK(forward_error(s.x, sp.x) <= 1e-11);
  }
  SUBCASE("no border: RCM alone leaves a wide band")
  {
    auto sym = analyze_band(
        a.pattern, {.min_band = 1, .min_density = 0.3, .max_border = 0});
    REQUIRE(sym.has_value());
    CHECK((*sym)->border() == 0);
    CHECK((*sym)->after().kl > 50);
    CHECK((*sym)->engine() == BandEngine::sparse);
  }
  SUBCASE("a singular border Schur complement is reported")
  {
    Csc z = a;
    // zero the whole border row: S = 0
    const auto perm_old = shuffle(m, 9);  // same renumbering as `a`
    (void)perm_old;
    auto sym = analyze_band(z.pattern, k_small_band);
    REQUIRE(sym.has_value());
    const auto& perm = (*sym)->perm();
    const Index rb = perm[n - 1];  // a border unknown of A
    for (Index j = 0; j < n; ++j) {
      for (Index q = z.pattern.col_ptr[j]; q < z.pattern.col_ptr[j + 1]; ++q) {
        if (z.pattern.row_idx[q] == rb) {
          z.values[uz(q)] = 0.0;
        }
      }
    }
    BandNumeric num(*sym);
    const auto f = num.factor(z.values);
    REQUIRE_FALSE(f.has_value());
    CHECK(f.error().status == Status::singular);
  }
  SUBCASE("spd bordered: band Cholesky + dense Schur")
  {
    Coo sp = laplace1d(200);
    sp.n = 201;
    for (Index i = 0; i < 200; ++i) {
      sp.add(i, 200, -0.001);
      sp.add(200, i, -0.001);
    }
    sp.add(200, 200, 10.0);
    sp.spd = true;
    const Csc s2 = to_csc(shuffle(sp, 4));
    auto sym = analyze_band(
        s2.pattern,
        {.spd = true, .cholesky_min_band = 1, .cholesky_min_density = 0.3});
    REQUIRE(sym.has_value());
    CHECK((*sym)->border() == 1);
    CHECK((*sym)->engine() == BandEngine::band_cholesky);
    const Solved s = route_and_solve(
        s2, {.spd = true, .cholesky_min_band = 1, .cholesky_min_density = 0.3});
    CHECK(s.berr <= k_floor);
  }
}

TEST_CASE("band router: threads share one analysis")  // NOLINT
{
  const Csc a = to_csc(shuffle(corridor(80, 4, 1), 2));
  auto sym = analyze_band(a.pattern, k_small_band);
  REQUIRE(sym.has_value());
  REQUIRE((*sym)->engine() == BandEngine::band_lu);
  constexpr int k_threads = 4;
  std::vector<double> worst(k_threads, 1.0);
  {
    std::vector<std::jthread> pool;
    pool.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      pool.emplace_back(
          [&a, &sym, &worst, t]
          {
            BandNumeric num(*sym);
            double w = 0.0;
            for (int rep = 0; rep < 20; ++rep) {
              // each thread its own values on the shared pattern
              std::vector<double> v = a.values;
              const double f = 1.0 + (0.01 * (t + rep));
              for (double& x : v) {
                x *= f;
              }
              if (!num.factor(v)) {
                w = 1.0;
                break;
              }
              const Csc av {.pattern = a.pattern, .values = v};
              const Rhs rhs = make_rhs(av, static_cast<std::uint32_t>(t));
              std::vector<double> x = rhs.b;
              if (!num.solve(x)) {
                w = 1.0;
                break;
              }
              w = std::max(w, forward_error(x, rhs.x_true));
            }
            worst[static_cast<std::size_t>(t)] = w;
          });
    }
  }
  for (const double w : worst) {
    CHECK(w <= 1e-10);
  }
}

namespace
{

/// Test-only Matrix Market reader (coordinate real general /
/// symmetric).
[[nodiscard]] std::optional<Csc> read_mtx(const std::filesystem::path& file)
{
  std::ifstream in(file);
  std::string line;
  if (!in || !std::getline(in, line)) {
    return std::nullopt;
  }
  const bool symmetric = line.contains("symmetric");
  while (std::getline(in, line) && (line.empty() || line.front() == '%')) {}
  std::istringstream size_line(line);
  long rows = 0;
  long cols = 0;
  long nnz = 0;
  if (!(size_line >> rows >> cols >> nnz) || rows != cols || rows <= 0) {
    return std::nullopt;
  }
  Coo m {.n = static_cast<Index>(rows)};
  for (long k = 0; k < nnz; ++k) {
    long i = 0;
    long j = 0;
    double v = 0.0;
    if (!(in >> i >> j >> v)) {
      return std::nullopt;
    }
    m.add(static_cast<Index>(i - 1), static_cast<Index>(j - 1), v);
    if (symmetric && i != j) {
      m.add(static_cast<Index>(j - 1), static_cast<Index>(i - 1), v);
    }
  }
  return to_csc(m);
}

}  // namespace

TEST_CASE("band router: real feeder and corridor matrices (opt-in)")  // NOLINT
{
  const char* env = std::getenv("GTLU_MATRICES_DIR");
  if (env == nullptr || !std::filesystem::is_directory(env)) {
    MESSAGE("GTLU_MATRICES_DIR not set: real banded matrices skipped");
    return;
  }
  const std::filesystem::path dir(env);
  const std::vector<std::pair<std::string, std::filesystem::path>> files {
      {"santiago feeder jacobian",
       dir
           / "dumps/gtlu-santiago/dump/"
             "acpf_b1_isl0_n1265_acpf_newton_jacobian.mtx"},
      {"plp_2y Bred (north-south)",
       dir / "plp/plp_2y/network/plp_2y_stage001_Bred_pu.mtx"},
  };
  for (const auto& [name, file] : files) {
    CAPTURE(name);
    if (!std::filesystem::exists(file)) {
      MESSAGE(name << ": absent, skipped");
      continue;
    }
    const auto read = read_mtx(file);
    REQUIRE(read.has_value());
    if (!read) {
      continue;
    }
    const Csc& a = *read;
    auto sym = analyze_band(a.pattern, {.routing = BandRouting::always});
    REQUIRE(sym.has_value());
    const BandProfile& b0 = (*sym)->before();
    const BandProfile& b1 = (*sym)->after();
    MESSAGE(name << ": n=" << b0.n << " nnz=" << b0.nnz << " band " << b0.kl
                 << "/" << b0.ku << " -> " << b1.kl << "/" << b1.ku
                 << ", profile " << b0.profile() << " -> " << b1.profile());
    CHECK(b1.kl + b1.ku <= b0.kl + b0.ku);
    BandNumeric num(*sym);
    REQUIRE(num.factor(a.values).has_value());
    const Rhs rhs = make_rhs(a, 3);
    std::vector<double> x = rhs.b;
    REQUIRE(num.solve(x).has_value());
    const double berr =
        backward_error(a.pattern, a.values, x, rhs.b).value_or(1.0);
    const double est = num.condest(a.values).value_or(-1.0);
    const double fwd = forward_error(x, rhs.x_true);
    MESSAGE(name << ": berr=" << berr << " fwd=" << fwd << " condest=" << est);
    CHECK(berr <= k_floor);
    CHECK(fwd <= std::min(1.0, k_floor * est * 10.0));
  }
}

}  // namespace band_router_test
