// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_solve_alloc.cpp
 * @brief     No allocation in the steady state of `Numeric::solve_sparse`
 *            / `solve_sparse_transpose` (a global operator new counter)
 *
 * Its own executable: replacing operator new here cannot reach the
 * doctest suite.  After one warm-up call of each kind, repeated sparse
 * solves (plain and refined, FTRAN and BTRAN, hypersparse and dense
 * fallback) must allocate nothing.
 */

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <print>
#include <span>
#include <vector>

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
  using namespace gtlu;
  constexpr Index n = 256;
  RawPatternBuilder pb(n);
  std::vector<Index> diag_entry;
  for (Index c = 0; c < n; ++c) {
    diag_entry.push_back(pb.add(c, c));
    for (Index k = 1; k <= 3; ++k) {
      if (c + k < n) {
        pb.add(c + k, c);
      }
      if (c >= k) {
        pb.add(c - k, c);
      }
    }
  }
  IndexVector<Index> slot;
  const auto pattern = pb.finish(slot);
  std::vector<double> values(static_cast<std::size_t>(pattern.nnz()), 0.1);
  for (Index c = 0; c < n; ++c) {
    values[static_cast<std::size_t>(
        slot[diag_entry[static_cast<std::size_t>(c)]])] = 5.0;
  }
  for (const auto piv : {Pivoting::static_order, Pivoting::threshold}) {
    for (const auto sc : {Scaling::none, Scaling::max}) {
      Options opts;
      opts.pivoting = piv;
      opts.scaling = sc;
      opts.refine_max_iter = 2;
      auto sym = analyze(Backend::builtin, pattern, opts);
      if (!sym) {
        return 2;
      }
      Numeric lu(*sym);
      if (!lu.factor(values)) {
        return 2;
      }
      const std::vector<Index> sparse_nz {0, 5, 17, 64, 129, 255};
      std::vector<Index> dense_nz(static_cast<std::size_t>(n));
      for (Index i = 0; i < n; ++i) {
        dense_nz[static_cast<std::size_t>(i)] = i;
      }
      std::vector<double> b(static_cast<std::size_t>(n), 0.0);
      std::vector<Index> out(static_cast<std::size_t>(n), -1);
      const auto round = [&]() noexcept
      {
        for (const Index i : sparse_nz) {
          b[static_cast<std::size_t>(i)] =
              1.0 + (0.01 * static_cast<double>(i));
        }
        bool ok = lu.solve_sparse(sparse_nz, b, out).has_value();
        ok = ok && lu.solve_sparse_transpose(sparse_nz, b, out).has_value();
        ok = ok && lu.solve_sparse(values, sparse_nz, b, out).has_value();
        ok = ok
            && lu.solve_sparse_transpose(values, sparse_nz, b, out).has_value();
        for (const Index i : dense_nz) {
          b[static_cast<std::size_t>(i)] = 0.5;
        }
        ok = ok && lu.solve_sparse(dense_nz, b, out).has_value();
        ok = ok && lu.solve_sparse_transpose(dense_nz, b, out).has_value();
        return ok;
      };
      if (!round()) {
        std::println(stderr, "a sparse solve call failed");
        return 2;
      }
      const long before = g_allocs.load();
      for (int rep = 0; rep < 8; ++rep) {
        if (!round()) {
          return 2;
        }
      }
      if (!expect_zero("solve_sparse steady state", g_allocs.load() - before)) {
        return 1;
      }
    }
  }
  return 0;
}
