// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_band_order.cpp
 * @brief     Band profile, RCM / Sloan orderings, symmetric permutation
 *
 * Invariants: the bandwidths and envelopes of known patterns; every
 * ordering is a permutation; RCM undoes a random renumbering of a path
 * (bandwidth 1), of a k x k grid (bandwidth k) and of the power-system
 * chains (radial feeder, corridor, cascade, pipeline, DAE by bus);
 * Sloan never leaves a profile larger than the shuffled one; the
 * permuted pattern and the slot map reproduce P A Pᵀ value by value.
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/band.hpp>

#include "band_families.hpp"

using namespace gtlu;
namespace band_order_test
{
using namespace gtlu::band_test;

namespace
{

[[nodiscard]] bool is_permutation(const IndexVector<Index>& p, Index n)
{
  if (p.size() != n) {
    return false;
  }
  std::vector<std::uint8_t> seen(uz(n), 0);
  for (const Index v : p) {
    if (v < 0 || v >= n || seen[uz(v)] != 0) {
      return false;
    }
    seen[uz(v)] = 1;
  }
  return true;
}

}  // namespace

TEST_CASE("band profile of known patterns")  // NOLINT
{
  SUBCASE("tridiagonal")
  {
    const Csc a = to_csc(laplace1d(10));
    const BandProfile b = band_profile(a.pattern);
    CHECK(b.n == 10);
    CHECK(b.kl == 1);
    CHECK(b.ku == 1);
    CHECK(b.nnz == 28);
    CHECK(b.lower_profile == 9);
    CHECK(b.upper_profile == 9);
    CHECK(b.band_cells() == 28);
    CHECK(b.band_density() == doctest::Approx(1.0));
  }
  SUBCASE("2-D Laplacian, natural order: bandwidth k")
  {
    const Index k = 7;
    const Csc a = to_csc(laplace2d(k));
    const BandProfile b = band_profile(a.pattern);
    CHECK(b.kl == k);
    CHECK(b.ku == k);
    // band density 5/(2k+1) roughly: far from dense
    CHECK(b.band_density() < 0.4);
  }
  SUBCASE("unsymmetric band (kl, ku) = (3, 1)")
  {
    const Csc a = to_csc(random_band(40, 3, 1, 1.0, 7));
    const BandProfile b = band_profile(a.pattern);
    CHECK(b.kl == 3);
    CHECK(b.ku == 1);
    CHECK(b.band_density() == doctest::Approx(1.0));
  }
  SUBCASE("diagonal and empty")
  {
    Coo d {.n = 5};
    for (Index i = 0; i < 5; ++i) {
      d.add(i, i, 1.0);
    }
    const BandProfile b = band_profile(to_csc(d).pattern);
    CHECK(b.kl == 0);
    CHECK(b.ku == 0);
    CHECK(b.profile() == 0);
    const BandProfile e = band_profile(to_csc(Coo {.n = 0}).pattern);
    CHECK(e.n == 0);
    CHECK(e.band_cells() == 0);
    CHECK(e.band_density() == 0.0);
  }
  SUBCASE("malformed pattern / bad permutation")
  {
    Pattern bad {.n = 2};
    bad.col_ptr = {0, 1};
    CHECK(band_profile(bad).n == -1);
    const Csc a = to_csc(laplace1d(4));
    const IndexVector<Index> dup {0, 0, 1, 2};
    CHECK(band_profile(a.pattern, dup).n == -1);
    const IndexVector<Index> shortp {0, 1};
    CHECK(band_profile(a.pattern, shortp).n == -1);
    CHECK(rcm_order(bad).empty());
    CHECK(sloan_order(bad).empty());
    CHECK(permute_symmetric(a.pattern, dup).pattern.col_ptr.empty());
  }
  SUBCASE("profile under a permutation equals the profile of P A Pᵀ")
  {
    const Csc a = to_csc(random_band(30, 2, 3, 0.6, 3));
    const auto perm = rcm_order(a.pattern);
    const PermutedPattern pp = permute_symmetric(a.pattern, perm);
    CHECK(band_profile(a.pattern, perm) == band_profile(pp.pattern));
  }
}

TEST_CASE("RCM restores the band of renumbered chains")  // NOLINT
{
  SUBCASE("path: bandwidth 1 whatever the numbering")
  {
    for (std::uint32_t seed = 1; seed <= 5; ++seed) {
      const Csc a = to_csc(shuffle(laplace1d(200), seed));
      CHECK(band_profile(a.pattern).kl > 10);
      const auto perm = rcm_order(a.pattern);
      REQUIRE(is_permutation(perm, 200));
      const BandProfile b = band_profile(a.pattern, perm);
      CHECK(b.kl == 1);
      CHECK(b.ku == 1);
    }
  }
  SUBCASE("k x k grid: bandwidth k (the natural order's)")
  {
    const Index k = 20;
    const Csc a = to_csc(shuffle(laplace2d(k), 11));
    const auto perm = rcm_order(a.pattern);
    REQUIRE(is_permutation(perm, k * k));
    const BandProfile b = band_profile(a.pattern, perm);
    CHECK(b.kl <= k + 1);
    CHECK(b.kl == b.ku);
  }
  SUBCASE("power-system chains")
  {
    struct Case
    {
      const char* name;
      Coo m;
      Index max_band;  // kl + ku + 1 after RCM
    };
    const std::vector<Case> cases {
        {.name = "radial feeder", .m = radial_feeder(400, 5), .max_band = 61},
        {.name = "corridor", .m = corridor(60, 4, 6), .max_band = 25},
        {.name = "hydro cascade", .m = hydro_cascade(80, 7), .max_band = 5},
        {.name = "gas pipeline", .m = gas_pipeline(100, 8), .max_band = 3},
        {.name = "heat line", .m = heat_line(300, 9), .max_band = 3},
        {.name = "dae by bus", .m = dae_by_bus(40, 10), .max_band = 61},
    };
    for (const auto& c : cases) {
      const std::string name(c.name);
      CAPTURE(name);
      const Csc a = to_csc(shuffle(c.m, 99));
      const BandProfile before = band_profile(a.pattern);
      const auto perm = rcm_order(a.pattern);
      REQUIRE(is_permutation(perm, a.pattern.n));
      const BandProfile after = band_profile(a.pattern, perm);
      MESSAGE(name << ": n=" << a.pattern.n << " band " << before.kl << "/"
                   << before.ku << " -> " << after.kl << "/" << after.ku
                   << ", profile " << before.profile() << " -> "
                   << after.profile());
      CHECK(after.kl + after.ku + 1 <= c.max_band);
      CHECK(after.profile() < before.profile());
    }
  }
  SUBCASE("disconnected components and isolated nodes")
  {
    Coo m = laplace1d(10);
    Coo two {.n = 25};
    for (const auto& t : m.e) {
      two.add(t.r, t.c, t.v);
      two.add(t.r + 12, t.c + 12, t.v);
    }
    two.add(10, 10, 1.0);
    two.add(11, 11, 1.0);
    two.add(22, 22, 1.0);
    two.add(23, 23, 1.0);
    two.add(24, 24, 1.0);
    const Csc a = to_csc(shuffle(two, 3));
    const auto perm = rcm_order(a.pattern);
    REQUIRE(is_permutation(perm, 25));
    const BandProfile b = band_profile(a.pattern, perm);
    CHECK(b.kl == 1);
    CHECK(b.ku == 1);
  }
  SUBCASE("unsymmetric pattern: ordered on A + Aᵀ")
  {
    const Csc a = to_csc(shuffle(hydro_cascade(50, 2), 4));
    const auto perm = rcm_order(a.pattern);
    REQUIRE(is_permutation(perm, 100));
    const BandProfile b = band_profile(a.pattern, perm);
    CHECK(std::max(b.kl, b.ku) <= 3);
  }
  SUBCASE("deterministic")
  {
    const Csc a = to_csc(shuffle(radial_feeder(300, 1), 2));
    CHECK(rcm_order(a.pattern) == rcm_order(a.pattern));
    CHECK(sloan_order(a.pattern) == sloan_order(a.pattern));
  }
}

TEST_CASE("Sloan ordering: a permutation with a small profile")  // NOLINT
{
  const std::vector<Coo> mats {
      shuffle(laplace2d(15), 1),
      shuffle(radial_feeder(300, 2), 3),
      shuffle(corridor(40, 5, 4), 5),
      shuffle(dae_by_bus(30, 6), 7),
  };
  for (const auto& m : mats) {
    const Csc a = to_csc(m);
    const auto perm = sloan_order(a.pattern);
    REQUIRE(is_permutation(perm, a.pattern.n));
    const BandProfile before = band_profile(a.pattern);
    const BandProfile s = band_profile(a.pattern, perm);
    const auto rperm = rcm_order(a.pattern);
    const BandProfile r = band_profile(a.pattern, rperm);
    MESSAGE("n=" << a.pattern.n << " profile shuffled " << before.profile()
                 << " rcm " << r.profile() << " sloan " << s.profile()
                 << "; band rcm " << r.kl << " sloan " << s.kl);
    CHECK(s.profile() < before.profile() / 2);
    // Sloan targets the profile: never much worse than RCM's
    CHECK(s.profile() <= (3 * r.profile()) / 2);
  }
  SUBCASE("weights are validated")
  {
    const Csc a = to_csc(laplace1d(5));
    CHECK(sloan_order(a.pattern, 0.0, 1.0).empty());
    CHECK(sloan_order(a.pattern, 2.0, -1.0).empty());
  }
}

TEST_CASE("permute_symmetric maps every value")  // NOLINT
{
  const Csc a = to_csc(random_band(25, 2, 2, 0.7, 5));
  const auto perm = rcm_order(to_csc(shuffle(random_band(25, 2, 2, 0.7, 5), 2))
                                  .pattern);  // any permutation of 25
  REQUIRE(is_permutation(perm, 25));
  const PermutedPattern pp = permute_symmetric(a.pattern, perm);
  REQUIRE(pp.pattern.n == 25);
  REQUIRE(pp.slot.size() == a.pattern.nnz());
  std::vector<double> bv(a.values.size(), 0.0);
  for (Index q = 0; q < a.pattern.nnz(); ++q) {
    bv[uz(pp.slot[q])] = a.values[uz(q)];
  }
  // b_ij = a_{perm[i], perm[j]}
  const auto da = dense(a);
  const auto db = dense(Csc {.pattern = pp.pattern, .values = bv});
  for (Index i = 0; i < 25; ++i) {
    for (Index j = 0; j < 25; ++j) {
      CHECK(db[(uz(i) * 25) + uz(j)] == da[(uz(perm[i]) * 25) + uz(perm[j])]);
    }
  }
  // the slot map is a bijection
  std::set<Index> slots(pp.slot.begin(), pp.slot.end());
  CHECK(std::cmp_equal(slots.size(), a.pattern.nnz()));
}

TEST_CASE("band ordering names")  // NOLINT
{
  for (const auto o :
       {BandOrdering::natural, BandOrdering::rcm, BandOrdering::sloan})
  {
    CHECK(parse_band_ordering(band_ordering_name(o)) == o);
  }
  CHECK(parse_band_ordering("RCM") == BandOrdering::rcm);
  CHECK_FALSE(parse_band_ordering("gps").has_value());
  for (const auto p : {BandPivoting::partial, BandPivoting::none}) {
    CHECK(parse_band_pivoting(band_pivoting_name(p)) == p);
  }
  for (const auto r :
       {BandRouting::off, BandRouting::automatic, BandRouting::always})
  {
    CHECK(parse_band_routing(band_routing_name(r)) == r);
  }
  CHECK(band_engine_name(BandEngine::band_cholesky) == "band_cholesky");
  const Csc a = to_csc(laplace1d(6));
  const auto id = band_order(a.pattern, BandOrdering::natural);
  REQUIRE(id.size() == 6);
  for (Index k = 0; k < 6; ++k) {
    CHECK(id[k] == k);
  }
}

}  // namespace band_order_test
