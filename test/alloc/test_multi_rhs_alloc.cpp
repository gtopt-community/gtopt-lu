// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_multi_rhs_alloc.cpp
 * @brief     No allocation in the steady state of the multi-RHS and
 *            low-rank solves (a global operator new counter)
 *
 * Its own executable: replacing operator new here cannot reach the
 * doctest suite.  After one warm-up call of each kind, repeated calls on
 * a reused MultiSolver / LowRankUpdate must allocate nothing.
 */

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <print>
#include <random>
#include <span>
#include <vector>

#include <gtlu/low_rank.hpp>
#include <gtlu/multi_rhs.hpp>
#include <gtlu/sparse_lu.hpp>

namespace
{
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::atomic<long> g_allocs {0};
}  // namespace

// NOLINTBEGIN(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory,misc-use-internal-linkage)
void* operator new(std::size_t n)
{
  g_allocs.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(n == 0 ? 1 : n)) {
    return p;
  }
  throw std::bad_alloc();
}
void* operator new[](std::size_t n)
{
  return operator new(n);
}
void operator delete(void* p) noexcept
{
  std::free(p);
}
void operator delete[](void* p) noexcept
{
  std::free(p);
}
void operator delete(void* p, std::size_t /*n*/) noexcept
{
  std::free(p);
}
void operator delete[](void* p, std::size_t /*n*/) noexcept
{
  std::free(p);
}
// NOLINTEND(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory,misc-use-internal-linkage)

namespace
{
/// true when n == 0; prints the verdict.
bool expect_zero(const char* what, long n)
{
  if (n != 0) {
    std::println(stderr, "FAIL {}: {} allocations", what, n);
    return false;
  }
  std::println(stderr, "ok   {}", what);
  return true;
}
}  // namespace

int main()  // NOLINT(bugprone-exception-escape)
{
  bool pass = true;
  using namespace gtlu;
  // a ring of 60 buses with chords, one reference tie: a DC B
  constexpr Index n = 60;
  std::vector<DcBranch> br;
  for (Index i = 0; i + 1 < n; ++i) {
    br.push_back({.from = i, .to = i + 1, .b = 5.0 + (i % 7)});
  }
  for (Index i = 0; i + 7 < n; i += 5) {
    br.push_back({.from = i, .to = i + 7, .b = 3.0});
  }
  br.push_back({.from = 0, .to = -1, .b = 10.0});
  RawPatternBuilder pb(n);
  for (const auto& b : br) {
    pb.add(b.from, b.from);
    if (b.to >= 0) {
      pb.add(b.to, b.to);
      pb.add(b.from, b.to);
      pb.add(b.to, b.from);
    }
  }
  IndexVector<Index> slot;
  const auto pattern = pb.finish(slot);
  std::vector<double> values(static_cast<std::size_t>(pattern.nnz()), 0.0);
  Index k = 0;
  for (const auto& b : br) {
    values[static_cast<std::size_t>(slot[k++])] += b.b;
    if (b.to >= 0) {
      values[static_cast<std::size_t>(slot[k++])] += b.b;
      values[static_cast<std::size_t>(slot[k++])] -= b.b;
      values[static_cast<std::size_t>(slot[k++])] -= b.b;
    }
  }
  Options opts;
  opts.pivoting = Pivoting::threshold;
  auto sym = analyze(Backend::builtin, pattern, opts);
  if (!sym) {
    return 2;
  }
  Numeric lu(*sym);
  if (!lu.factor(values)) {
    return 2;
  }
  MultiSolver ms(lu);
  constexpr Index kr = 37;
  std::vector<double> b(static_cast<std::size_t>(n * kr), 0.25);
  std::vector<double> x(b.size());
  std::vector<Index> cols {1, 2, 3, 40, 59};
  std::vector<Index> rows {0, 9, 30};
  std::vector<double> out(rows.size() * cols.size());
  const std::vector<Index> cp {0, 1, 2, 3, 4, 5};
  const SparseColumns rhs {.cols = 5, .col_ptr = cp, .row_idx = cols};
  std::vector<double> berr(kr);
  LowRankUpdate upd;
  std::vector<double> v(static_cast<std::size_t>(n), 1.0);
  std::vector<double> w(v.size());
  const auto round = [&]
  {
    bool ok = ms.solve(b, kr).has_value();
    ok = ok && ms.solve_transpose(b, kr).has_value();
    ok = ok && ms.solve_sparse(rhs, x).has_value();
    ok = ok && ms.solve_sparse(rhs, x, 0, /*transpose=*/true).has_value();
    ok = ok && ms.selected_entries(rhs, rows, out).has_value();
    ok = ok
        && ms.selected_entries(rhs, rows, out, /*transpose=*/true).has_value();
    ok = ok && ms.selected_inverse_entries(cols, rows, out).has_value();
    ok = ok
        && ms.solve_refined(values, b, kr, 0, /*transpose=*/false, berr)
               .has_value();
    for (auto& l : br) {
      const std::span<const DcBranch> one(&l, 1);
      ok = ok
          && prepare_branch_outage_into(ms, one, upd, {.values = values})
                 .has_value();
      if (upd.status() == Status::ok) {
        ok = ok && upd.solve(v, w).has_value();
        ok = ok && upd.solve_transpose(v, w).has_value();
        ok = ok && upd.solve_from_base(v, w).has_value();
      }
    }
    return ok;
  };
  if (!round()) {  // warm-up: sizes every workspace
    std::println(stderr, "a call failed");
    return 2;
  }
  const long before = g_allocs.load();
  for (int rep = 0; rep < 5; ++rep) {
    if (!round()) {
      return 2;
    }
  }
  pass = expect_zero("MultiSolver + LowRankUpdate steady state",
                     g_allocs.load() - before)
      && pass;

  // threaded: the pool is created once, then reused
  MultiSolver par(lu, {.max_threads = 3});
  if (!par.solve(b, kr) || !par.solve_refined(values, b, kr)) {
    return 2;
  }
  const long before2 = g_allocs.load();
  for (int rep = 0; rep < 5; ++rep) {
    if (!par.solve(b, kr) || !par.solve_transpose(b, kr)
        || !par.solve_refined(values, b, kr))
    {
      return 2;
    }
  }
  pass = expect_zero("threaded MultiSolver steady state",
                     g_allocs.load() - before2)
      && pass;
  return pass ? 0 : 1;
}
