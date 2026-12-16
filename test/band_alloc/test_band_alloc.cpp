// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_band_alloc.cpp
 * @brief     The band engines allocate nothing after the first factor
 *
 * Its own executable (`gtlu_band_alloc_test`): it replaces the global
 * operator new / delete with counting versions, which must not leak
 * into the main test binary.  After `BandLU::create` /
 * `BandCholesky::create` / the `BandNumeric` constructor, the counter
 * must stay put through factor, solve, solve_transpose, condest and
 * backward_error, for both scalars and both pivot variants.
 */

#include <complex>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <new>
#include <print>
#include <vector>

#include <gtlu/band.hpp>

#include "../band_families.hpp"

namespace
{
// a plain counter: the test is single-threaded
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::size_t g_allocs = 0;
}  // namespace

// NOLINTBEGIN(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory,misc-new-delete-overloads)
void* operator new(std::size_t n)
{
  ++g_allocs;
  if (void* p = std::malloc(n == 0 ? 1 : n)) {
    return p;
  }
  throw std::bad_alloc {};
}
void operator delete(void* p) noexcept
{
  std::free(p);
}
void operator delete(void* p, std::size_t /*n*/) noexcept
{
  std::free(p);
}
// NOLINTEND(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory,misc-new-delete-overloads)

namespace
{
using namespace gtlu;
using namespace gtlu::band_test;

// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
int g_failures = 0;

void expect(bool ok, const char* what)
{
  if (!ok) {
    std::println(stderr, "FAIL: {}", what);
    ++g_failures;
  }
}

template<class Band, class T>
void hot_loop(Band& band, std::vector<T>& b, const char* what)
{
  const std::size_t before = g_allocs;
  for (int rep = 0; rep < 5; ++rep) {
    expect(band.factor().has_value(), what);
    expect(band.solve(b).has_value(), what);
    expect(band.solve_transpose(b).has_value(), what);
    expect(band.condest().has_value(), what);
    expect(band.backward_error(b, b).has_value(), what);
  }
  if (g_allocs != before) {
    std::println(stderr,
                 "FAIL: {} allocated {} times after create",
                 what,
                 g_allocs - before);
    ++g_failures;
  }
}

void router_loop(const Csc& f, const char* what)
{
  auto sym = analyze_band(f.pattern, {.routing = BandRouting::always});
  expect(sym.has_value() && (*sym)->engine() == BandEngine::band_lu, what);
  BandNumeric num(*sym);
  std::vector<double> x(static_cast<std::size_t>(f.pattern.n), 1.0);
  const std::size_t before = g_allocs;
  for (int rep = 0; rep < 5; ++rep) {
    expect(num.factor(f.values).has_value(), what);
    expect(num.solve(x).has_value(), what);
    expect(num.solve_transpose(x).has_value(), what);
    expect(num.condest(f.values).has_value(), what);
  }
  if (g_allocs != before) {
    std::println(
        stderr, "FAIL: {} allocated {} times", what, g_allocs - before);
    ++g_failures;
  }
}

}  // namespace

int main()
try {
  const Csc a = to_csc(random_band(200, 3, 2, 0.8, 5));
  for (const auto piv : {BandPivoting::partial, BandPivoting::none}) {
    auto lu = BandLU<double>::create(200, 3, 2, {.pivoting = piv});
    expect(lu.has_value() && load(a, *lu), "create double");
    std::vector<double> b(200, 1.0);
    hot_loop(*lu, b, "BandLU<double>");
    auto lz =
        BandLU<std::complex<double>>::create(200, 3, 2, {.pivoting = piv});
    expect(lz.has_value(), "create complex");
    for (Index i = 0; i < 200; ++i) {
      lz->set(i, i, {5.0, 1.0});
      if (i > 0) {
        lz->set(i, i - 1, {0.5, -0.5});
      }
    }
    std::vector<std::complex<double>> bz(200, {1.0, 1.0});
    hot_loop(*lz, bz, "BandLU<complex>");
  }
  const Csc s = to_csc(laplace1d(300));
  auto c = BandCholesky<double>::create(300, 1);
  expect(c.has_value() && load(s, *c), "create cholesky");
  std::vector<double> b(300, 1.0);
  hot_loop(*c, b, "BandCholesky<double>");

  // the router: BandNumeric after its constructor
  const Csc f = to_csc(shuffle(radial_feeder(500, 3), 4));
  router_loop(f, "BandNumeric");
  // a bordered band: one dense column and row on a chain
  Coo bm = heat_line(400, 2);
  bm.n = 401;
  for (Index i = 0; i < 400; ++i) {
    bm.add(i, 400, 0.01);
    bm.add(400, i, 0.02);
  }
  bm.add(400, 400, 9.0);
  router_loop(to_csc(shuffle(bm, 5)), "bordered BandNumeric");
  if (g_failures == 0) {
    std::println("band alloc test: OK (no allocation after the first factor)");
  }
  return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
} catch (const std::exception& e) {
  // no formatting here: it could throw again
  (void)std::fputs("band alloc test: ", stderr);
  (void)std::fputs(e.what(), stderr);
  (void)std::fputs("\n", stderr);
  return EXIT_FAILURE;
}
