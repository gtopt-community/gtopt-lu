// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_api.cpp
 * @brief     Sparse LU layer: handle ownership, parsers, registry slots,
 *            cache and the other API contracts
 * @date      Thu Dec  3 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <functional>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>

using namespace gtlu;

// inside the layer's namespace: no using-directive leaks into the
// other tests of a unity batch
namespace gtlu::api_tests
{

namespace
{

/// The refined solve of A (or A^T with `transpose`).
Expected<> solve_mode(Numeric& num,
                      std::span<const double> values,
                      std::span<double> x,
                      bool transpose)
{
  return transpose ? num.solve_transpose(values, x) : num.solve(values, x);
}

/// The unrefined solve of A (or A^T with `transpose`).
Expected<> plain_solve(Numeric& num, std::span<double> x, bool transpose)
{
  return transpose ? num.solve_transpose(x) : num.solve(x);
}

struct Sys
{
  Pattern pattern;
  std::vector<double> values;
};

/// The n x n tridiagonal [-1, d, -1] system (d = 4 + shift).
[[nodiscard]] Sys tridiagonal(Index n, double shift = 0.0)
{
  RawPatternBuilder pb(n);
  std::vector<double> v;
  for (Index i = 0; i < n; ++i) {
    pb.add(i, i);
    v.push_back(4.0 + shift + i);
    if (i > 0) {
      pb.add(i, i - 1);
      v.push_back(-1.0);
    }
    if (i + 1 < n) {
      pb.add(i, i + 1);
      v.push_back(-1.0 - shift);
    }
  }
  IndexVector<Index> slot;
  Sys s {.pattern = pb.finish(slot), .values = {}};
  s.values.assign(s.pattern.nnz(), 0.0);
  for (const Index k : indices(slot)) {
    s.values[slot[k]] += v[k];
  }
  return s;
}

/// x = A^-1 b by a fresh analyze + factor + solve.  `b` by value: it is
/// the solve's in / out buffer and the result.
[[nodiscard]] std::vector<double> fresh_solve(const Sys& s,
                                              // cppcheck-suppress passedByValue
                                              std::vector<double> b)
{
  auto sym = analyze(Backend::builtin, s.pattern);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(s.values).has_value());
  REQUIRE(num.solve(b).has_value());
  return b;
}

}  // namespace

TEST_CASE("sparse LU: Numeric owns its handle (rule of zero)")  // NOLINT
{
  const auto sys = tridiagonal(6);
  const auto other = tridiagonal(6, 1.5);
  auto sym = analyze(Backend::builtin, sys.pattern);
  REQUIRE(sym.has_value());
  const std::vector<double> rhs(6, 1.0);
  const auto x_sys = fresh_solve(sys, rhs);
  const auto x_other = fresh_solve(other, rhs);

  SUBCASE("self move-assignment keeps the factors")
  {
    Numeric num(*sym);
    REQUIRE(num.factor(sys.values).has_value());
    Numeric& alias = num;
    num = std::move(alias);
    CHECK(num.factored());
    CHECK(num.symbolic() == *sym);
    auto b = rhs;
    REQUIRE(num.solve(b).has_value());
    CHECK(b == x_sys);  // bit for bit
  }

  SUBCASE("a moved-from Numeric is empty: every call is invalid")
  {
    Numeric a(*sym);
    REQUIRE(a.factor(sys.values).has_value());
    const Numeric b(std::move(a));
    CHECK(b.factored());
    // The moved-from state (an empty Numeric) is the contract under test.
    // NOLINTBEGIN(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
    CHECK_FALSE(a.factored());
    CHECK(a.symbolic() == nullptr);
    CHECK(a.memory_bytes() == sizeof(Numeric));
    CHECK(a.fill_nnz() == 0);
    auto y = rhs;
    const auto s = a.solve(y);
    REQUIRE_FALSE(s.has_value());
    CHECK(s.error().status == Status::invalid);
    CHECK(y == rhs);  // untouched
    const auto f = a.factor(sys.values);
    REQUIRE_FALSE(f.has_value());
    CHECK(f.error().status == Status::invalid);
    const auto r = a.refactor(sys.values);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::invalid);
    // NOLINTEND(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  }

  SUBCASE("move-assignment frees the old factors and takes the new ones")
  {
    Numeric a(*sym);
    REQUIRE(a.factor(sys.values).has_value());
    Numeric b(*sym);
    REQUIRE(b.factor(other.values).has_value());
    a = std::move(b);
    CHECK(a.factored());
    auto y = rhs;
    REQUIRE(a.solve(y).has_value());
    CHECK(y == x_other);
  }

  SUBCASE("a moved-from Numeric can be assigned again and reused")
  {
    Numeric a(*sym);
    REQUIRE(a.factor(sys.values).has_value());
    Numeric keep(std::move(a));
    a = Numeric(*sym);  // NOLINT(bugprone-use-after-move)
    CHECK_FALSE(a.factored());
    REQUIRE(a.refactor(other.values).has_value());  // a factor: none yet
    CHECK(a.stats().factors == 1);
    auto y = rhs;
    REQUIRE(a.solve(y).has_value());
    CHECK(y == x_other);
    auto z = rhs;
    REQUIRE(keep.solve(z).has_value());
    CHECK(z == x_sys);
  }

  SUBCASE("a Numeric outlives every other owner of its Symbolic")
  {
    std::optional<Numeric> num;
    {
      auto local = analyze(Backend::builtin, sys.pattern);
      REQUIRE(local.has_value());
      num.emplace(*local);
    }
    REQUIRE(num->factor(sys.values).has_value());
    auto y = rhs;
    REQUIRE(num->solve(y).has_value());
    CHECK(y == x_sys);
    num.reset();  // frees the numeric, then the last Symbolic reference
  }
}

TEST_CASE("sparse LU: name parsers return optional, ASCII-only")  // NOLINT
{
  CHECK(parse_backend("builtin") == Backend::builtin);
  CHECK(parse_backend("BuiltIn") == Backend::builtin);
  CHECK(parse_backend("EIGEN") == Backend::eigen);
  CHECK(parse_pivot_mode("ABSOLUTE") == PivotMode::absolute);
  // only ASCII letters fold: a non-ASCII byte or a longer / shorter
  // name never matches, whatever the C locale
  CHECK_FALSE(parse_backend("bu\xC4\xB0ltin").has_value());  // dotted I
  CHECK_FALSE(parse_backend("klu ").has_value());
  CHECK_FALSE(parse_backend(" klu").has_value());
  CHECK_FALSE(parse_backend("builtins").has_value());
  CHECK_FALSE(parse_pivot_mode("absolut").has_value());
  CHECK_FALSE(parse_pivot_mode(std::string_view {"ABSOLUTE\0", 9}).has_value());
  // Through string_view lvalues: string_view's `const char*` constructor
  // is not noexcept in libc++, and the check is about the parsers.
  constexpr std::string_view klu {"klu"};
  constexpr std::string_view relative {"relative"};
  static_assert(noexcept(parse_backend(klu)));
  static_assert(noexcept(parse_pivot_mode(relative)));
}

TEST_CASE(
    "sparse LU: a Backend outside the enum is unavailable, not UB")  // NOLINT
{
  // a cast from an untrusted integer (e.g. a corrupted option): the
  // registry slot is bounds-checked
  const Pattern p {.n = 1, .col_ptr = {0, 1}, .row_idx = {0}};
  for (const std::uint8_t raw : {std::uint8_t {4}, std::uint8_t {255}}) {
    const auto b = static_cast<Backend>(raw);
    CAPTURE(raw);
    CHECK_FALSE(is_available(b));
    const auto info = backend_info(b);
    CHECK_FALSE(info.available);
    CHECK(info.backend == b);
    CHECK(info.note == "unknown backend");
    CHECK(backend_name(b) == "?");
    const auto sym = analyze(b, p);
    REQUIRE_FALSE(sym.has_value());
    CHECK(sym.error().status == Status::unavailable);
    CHECK(sym.error().message.contains("unknown backend"));
  }
  // the enumerators map to their own registry entries
  for (const auto& info : available_backends()) {
    CHECK(backend_info(info.backend).backend == info.backend);
    CHECK(backend_info(info.backend).available == info.available);
    CHECK(is_available(info.backend) == info.available);
  }
  CHECK(backend_info(Backend::builtin).available);
}

TEST_CASE("sparse LU: the builtin symbolic holds no growth slack")  // NOLINT
{
  // fill(L + U) of a tridiagonal is 3n - 2: the symbolic is the A / L /
  // U index arrays plus the pattern, with no push_back slack in the
  // L / U columns
  // n - 1 = 2^k + 1 entries per factor: push_back growth would leave
  // ~2^k slack entries (kilobytes) in each of l_col / u_col
  for (const Index n : {Index {1026}, Index {4098}}) {
    CAPTURE(n);
    const auto sys = tridiagonal(n);
    auto sym = analyze(Backend::builtin, sys.pattern);
    REQUIRE(sym.has_value());
    const auto nnz = static_cast<std::size_t>(sys.pattern.nnz());
    const auto un = static_cast<std::size_t>(n);
    // CSR of A (ptr n + 1, col, pos) + L / U rows (ptr n + 1 each, col
    // n - 1 each), all Index
    const std::size_t indices_exact =
        (un + 1) + (2 * nnz) + (2 * (un + 1)) + (2 * (un - 1));
    const std::size_t pattern_bytes = sizeof(Index) * ((un + 1) + nnz);
    const auto bytes = (*sym)->memory_bytes();
    CHECK(bytes >= pattern_bytes + (sizeof(Index) * indices_exact));
    // without shrink_to_fit the doubling growth leaves up to ~n slack
    // entries in each of l_col / u_col
    CHECK(bytes <= sizeof(Symbolic) + pattern_bytes
              + (sizeof(Index) * indices_exact) + 512);
  }
}

TEST_CASE("sparse LU: a malformed pattern names its first defect")  // NOLINT
{
  struct Case
  {
    Pattern p;
    std::string_view says;
  };
  const std::vector<Case> cases {
      {
          .p = {.n = -1, .col_ptr = {}, .row_idx = {}},
          .says = "n = -1 is outside [0, INT32_MAX)",
      },
      {
          .p = {.n = 2, .col_ptr = {0, 2}, .row_idx = {0, 1}},
          .says = "col_ptr has 2 entries, expected n + 1 = 3",
      },
      {
          .p = {.n = 2, .col_ptr = {1, 1, 2}, .row_idx = {0, 1}},
          .says = "col_ptr[0] = 1, expected 0",
      },
      {
          .p = {.n = 2, .col_ptr = {0, 1, 3}, .row_idx = {0, 1}},
          .says = "col_ptr[n] = 3 but row_idx has 2 entries",
      },
      {
          .p = {.n = 3, .col_ptr = {0, 2, 1, 3}, .row_idx = {0, 1, 2}},
          .says = "col_ptr decreases at column 1 (2 > 1)",
      },
      {
          .p = {.n = 2, .col_ptr = {0, 1, 2}, .row_idx = {0, 2}},
          .says = "column 1: row 2 at CSC slot 1 is outside [0, 2)",
      },
      {
          .p = {.n = 2, .col_ptr = {0, 1, 2}, .row_idx = {-1, 1}},
          .says = "column 0: row -1 at CSC slot 0 is outside [0, 2)",
      },
      {
          .p = {.n = 3, .col_ptr = {0, 1, 2, 5}, .row_idx = {0, 1, 2, 2, 2}},
          .says = "column 2: rows not strictly increasing at CSC slot 3 "
                  "(2 then 2)",
      },
      {
          .p = {.n = 2, .col_ptr = {0, 2, 3}, .row_idx = {1, 0, 1}},
          .says = "column 0: rows not strictly increasing at CSC slot 1 "
                  "(1 then 0)",
      },
  };
  for (const auto& c : cases) {
    CAPTURE(c.says);
    const auto sym = analyze(Backend::builtin, c.p);
    REQUIRE_FALSE(sym.has_value());
    CHECK(sym.error().status == Status::invalid);
    CHECK(sym.error().message.contains("malformed CSC pattern: "));
    CHECK(sym.error().message.contains(c.says));
  }
  // well formed: n = 0 and a full 2 x 2
  CHECK(
      analyze(Backend::builtin, Pattern {.n = 0, .col_ptr = {0}}).has_value());
  CHECK(analyze(Backend::builtin,
                Pattern {.n = 2, .col_ptr = {0, 2, 4}, .row_idx = {0, 1, 0, 1}})
            .has_value());
}

TEST_CASE("sparse LU: SymbolicCache keys, capacity and no eviction")  // NOLINT
{
  const auto a = tridiagonal(8);
  const auto b = tridiagonal(9);
  // same n and nnz as `a`, other rows: only the O(nnz) compare tells
  // them apart, after an equal-size key mix
  Sys c = a;
  c.pattern.row_idx[1] = 2;  // column 0: rows {0, 1} -> {0, 2}
  REQUIRE(analyze(Backend::builtin, c.pattern).has_value());

  SUBCASE("equal keys hit, every field of the key matters")
  {
    SymbolicCache cache;
    const auto first = cache.get(Backend::builtin, a.pattern);
    REQUIRE(first.has_value());
    CHECK(cache.size() == 1);
    CHECK(cache.hits() == 0);
    const auto again = cache.get(Backend::builtin, a.pattern);
    REQUIRE(again.has_value());
    CHECK(again->get() == first->get());
    CHECK(cache.hits() == 1);
    // another pattern, same shape: a new entry
    REQUIRE(cache.get(Backend::builtin, c.pattern).has_value());
    CHECK(cache.size() == 2);
    // other options: a new entry
    Options o;
    o.pivot_tolerance = 1e-10;
    REQUIRE(cache.get(Backend::builtin, a.pattern, o).has_value());
    CHECK(cache.size() == 3);
    o.pivot_tolerance = Options {}.pivot_tolerance;
    o.pivot_mode = PivotMode::absolute;
    REQUIRE(cache.get(Backend::builtin, a.pattern, o).has_value());
    CHECK(cache.size() == 4);
    CHECK(cache.hits() == 1);
  }

  SUBCASE("-0.0 and +0.0 options are one entry (they compare equal)")
  {
    SymbolicCache cache;
    Options pos;
    pos.pivot_tolerance = 0.0;
    Options neg;
    neg.pivot_tolerance = -0.0;
    REQUIRE(pos == neg);
    const auto x = cache.get(Backend::builtin, a.pattern, pos);
    const auto y = cache.get(Backend::builtin, a.pattern, neg);
    REQUIRE(x.has_value());
    REQUIRE(y.has_value());
    CHECK(x->get() == y->get());
    CHECK(cache.size() == 1);
    CHECK(cache.hits() == 1);
  }

  SUBCASE("at capacity: analysed and returned, not stored; no eviction")
  {
    SymbolicCache cache(1);
    const auto ka = cache.get(Backend::builtin, a.pattern);
    REQUIRE(ka.has_value());
    const auto kb = cache.get(Backend::builtin, b.pattern);
    REQUIRE(kb.has_value());
    CHECK((*kb)->pattern() == b.pattern);
    CHECK(cache.size() == 1);
    // b was not stored: a second lookup analyses again (no hit)
    const auto kb2 = cache.get(Backend::builtin, b.pattern);
    REQUIRE(kb2.has_value());
    CHECK(kb2->get() != kb->get());
    CHECK(cache.hits() == 0);
    // a was not evicted
    const auto ka2 = cache.get(Backend::builtin, a.pattern);
    REQUIRE(ka2.has_value());
    CHECK(ka2->get() == ka->get());
    CHECK(cache.hits() == 1);
  }

  SUBCASE("capacity 0 stores nothing")
  {
    SymbolicCache cache(0);
    REQUIRE(cache.get(Backend::builtin, a.pattern).has_value());
    REQUIRE(cache.get(Backend::builtin, a.pattern).has_value());
    CHECK(cache.size() == 0);  // NOLINT(readability-container-size-empty)
    CHECK(cache.hits() == 0);
  }

  SUBCASE("a failed analysis is returned and not stored")
  {
    SymbolicCache cache;
    const Pattern bad {.n = 2, .col_ptr = {0, 1}, .row_idx = {0}};
    const auto r = cache.get(Backend::builtin, bad);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::invalid);
    CHECK(cache.size() == 0);  // NOLINT(readability-container-size-empty)
  }
}

TEST_CASE("sparse LU: element growth is Status::growth")  // NOLINT
{
  // [[1, 0, 1], [-1, 1, 1], [-1, -1, 1]] (Wilkinson, n = 3): unit
  // pivots, U(:, 2) = 1, 2, 4, so max|U| / max|A| = 4
  const Pattern p {
      .n = 3,
      .col_ptr = {0, 3, 5, 8},
      .row_idx = {0, 1, 2, 1, 2, 0, 1, 2},
  };
  const std::vector<double> v {1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0};
  Options o;
  o.pivot_mode = PivotMode::absolute;  // no row-relative pivot failure
  o.growth_limit = 2.0;
  auto sym = analyze(Backend::builtin, p, o);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  const auto r = num.factor(v);
  REQUIRE_FALSE(r.has_value());
  CHECK(r.error().status == Status::growth);
  CHECK(r.error().col == LuCol {2});  // the row of max|U| (d_2 = 4)
  CHECK(r.error().message.contains("element growth above the limit"));
  CHECK_FALSE(num.factored());
  // under the limit: factors, and refactor keeps the same answer
  o.growth_limit = 4.0;
  auto ok_sym = analyze(Backend::builtin, p, o);
  REQUIRE(ok_sym.has_value());
  Numeric ok(*ok_sym);
  REQUIRE(ok.factor(v).has_value());
  // a pivot failure is still tiny_pivot, not growth
  std::vector<double> tiny = v;
  tiny[0] = 1e-300;
  Numeric t(*ok_sym);
  const auto tr = t.factor(tiny);
  REQUIRE_FALSE(tr.has_value());
  CHECK(tr.error().status == Status::tiny_pivot);
  CHECK(tr.error().col == LuCol {0});
  // the new value keeps the existing ABI numbers
  static_assert(std::to_underlying(Status::failed) == 6);
  static_assert(std::to_underlying(Status::growth) == 7);
}

namespace
{

/// The builtin analysis as it was before the DFS reach (heap reach in
/// increasing k), kept verbatim as the reference.
[[nodiscard]] Status heap_reference(const Pattern& p,
                                    detail::BuiltinRows& s,
                                    Index& index)
{
  const Index n = p.n;
  s.a_ptr.assign(n + 1, 0);
  for (const Index r : p.row_idx) {
    ++s.a_ptr[r + 1];
  }
  for (Index i = 0; i < n; ++i) {
    s.a_ptr[i + 1] += s.a_ptr[i];
  }
  s.a_col.resize(p.nnz());
  s.a_pos.resize(p.nnz());
  auto next = s.a_ptr;
  for (Index j = 0; j < n; ++j) {
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const Index at = next[p.row_idx[q]]++;
      s.a_col[at] = j;
      s.a_pos[at] = q;
    }
  }
  IndexVector<char> mark(n, 0);
  IndexVector<Index> heap;
  IndexVector<Index> row;
  const auto cmp = std::greater<> {};
  s.l_ptr.assign(n + 1, 0);
  s.u_ptr.assign(n + 1, 0);
  for (Index i = 0; i < n; ++i) {
    row.clear();
    heap.clear();
    const auto visit = [&](Index j)
    {
      if (mark[j] == 0) {
        mark[j] = 1;
        row.push_back(j);
        if (j < i) {
          heap.push_back(j);
          std::ranges::push_heap(heap, cmp);
        }
      }
    };
    for (Index q = s.a_ptr[i]; q < s.a_ptr[i + 1]; ++q) {
      visit(s.a_col[q]);
    }
    while (!heap.empty()) {
      std::ranges::pop_heap(heap, cmp);
      const Index k = heap.back();
      heap.pop_back();
      for (Index q = s.u_ptr[k]; q < s.u_ptr[k + 1]; ++q) {
        visit(s.u_col[q]);
      }
    }
    std::ranges::sort(row);
    bool has_diag = false;
    for (const Index j : row) {
      mark[j] = 0;
      if (j < i) {
        s.l_col.push_back(j);
      } else if (j > i) {
        s.u_col.push_back(j);
      } else {
        has_diag = true;
      }
    }
    if (!has_diag) {
      index = i;
      return Status::singular;
    }
    s.l_ptr[i + 1] = s.l_col.size();
    s.u_ptr[i + 1] = s.u_col.size();
  }
  return Status::ok;
}

/// Random n x n pattern: the diagonal (unless `drop_diag`) plus each
/// off-diagonal entry with probability `density`, in random order with
/// duplicates.
[[nodiscard]] Pattern random_pattern(Index n,
                                     double density,
                                     std::uint32_t seed,
                                     bool drop_diag = false)
{
  std::mt19937 rng(seed);
  std::bernoulli_distribution keep(density);
  std::vector<std::pair<Index, Index>> es;
  for (Index c = 0; c < n; ++c) {
    for (Index r = 0; r < n; ++r) {
      if ((r == c && !drop_diag) || (r != c && keep(rng))) {
        es.emplace_back(r, c);
      }
    }
  }
  std::ranges::shuffle(es, rng);
  if (!es.empty()) {
    es.push_back(es.front());  // a duplicate
  }
  RawPatternBuilder pb(n);
  for (const auto& [r, c] : es) {
    pb.add(r, c);
  }
  IndexVector<Index> slot;
  return pb.finish(slot);
}

/// The analysed test matrices: random densities and sizes, and the
/// structure classes of test_sparse_lu_builtin.cpp.
[[nodiscard]] std::vector<Pattern> test_patterns()
{
  std::vector<Pattern> out;
  std::uint32_t seed = 1;
  for (const Index n :
       {Index {1}, Index {2}, Index {5}, Index {17}, Index {60}, Index {150}})
  {
    for (const double density : {0.0, 0.02, 0.1, 0.3, 0.8}) {
      out.push_back(random_pattern(n, density, seed++));
    }
  }
  // structurally singular: a missing diagonal entry somewhere
  out.push_back(random_pattern(40, 0.05, 99, /*drop_diag=*/true));
  for (const Index n : {Index {7}, Index {64}}) {
    out.push_back(tridiagonal(n).pattern);
    RawPatternBuilder arrow(n);  // dense first row and column: full fill
    RawPatternBuilder band(n);  // half-width 3
    for (Index i = 0; i < n; ++i) {
      arrow.add(i, i);
      arrow.add(0, i);
      arrow.add(i, 0);
      for (Index j = std::max(Index {0}, i - 3); j <= std::min(n - 1, i + 3);
           ++j)
      {
        band.add(i, j);
      }
    }
    IndexVector<Index> slot;
    out.push_back(arrow.finish(slot));
    out.push_back(band.finish(slot));
  }
  return out;
}

}  // namespace

TEST_CASE(
    "sparse LU: the builtin fill overflow path (fill_limit seam)")  // NOLINT
{
  // tridiagonal n = 6: nnz(L) = nnz(U) = 5, one per row from row 1 on
  const auto sys = tridiagonal(6);
  detail::BuiltinRows rows;
  Index index = -1;
  CHECK(detail::builtin_rows(sys.pattern, 5, rows, index) == Status::ok);
  CHECK(rows.l_col.size() == 5);
  // a limit of 3: row 3 would take the U offsets to 4
  detail::BuiltinRows small;
  index = -1;
  CHECK(detail::builtin_rows(sys.pattern, 3, small, index)
        == Status::out_of_memory);
  CHECK(index == 3);
  CHECK(small.u_col.size() == 3);  // rows 0..2 stored, nothing past
  CHECK(small.l_col.size() == 2);
  // through the facade the limit is INT32_MAX: the same pattern is fine
  CHECK(analyze(Backend::builtin, sys.pattern).has_value());
}

TEST_CASE(
    "sparse LU: the DFS reach builds the heap reach's L / U, bit for bit")  // NOLINT
{
  for (const auto& p : test_patterns()) {
    CAPTURE(p.n);
    CAPTURE(p.nnz());
    detail::BuiltinRows got;
    detail::BuiltinRows want;
    Index got_index = -1;
    Index want_index = -1;
    const auto got_st = detail::builtin_rows(
        p, std::numeric_limits<Index>::max(), got, got_index);
    const auto want_st = heap_reference(p, want, want_index);
    REQUIRE(got_st == want_st);
    CHECK(got_index == want_index);
    if (got_st != Status::ok) {
      continue;
    }
    CHECK(got.a_ptr == want.a_ptr);
    CHECK(got.a_col == want.a_col);
    CHECK(got.a_pos == want.a_pos);
    CHECK(got.l_ptr == want.l_ptr);
    CHECK(got.l_col == want.l_col);
    CHECK(got.u_ptr == want.u_ptr);
    CHECK(got.u_col == want.u_col);
  }
}

TEST_CASE(
    "sparse LU: PatternBuilder's counting sort equals the stable sort")  // NOLINT
{
  // the reference: the comparison sort of the entry indices by
  // (col, row), stable, then the duplicate merge
  const auto reference = [](Index n,
                            const std::vector<std::pair<Index, Index>>& es,
                            IndexVector<Index>& slot)
  {
    const Index m = narrow_index(es.size());
    IndexVector<Index> idx(m);
    std::ranges::iota(idx, Index {0});
    std::ranges::stable_sort(idx,
                             [&](Index a, Index b)
                             {
                               return std::pair {es[a].second, es[a].first}
                               < std::pair {es[b].second, es[b].first};
                             });
    Pattern p {.n = n, .col_ptr = IndexVector<Index>(n + 1, 0)};
    slot.assign(m, -1);
    Index nnz = 0;
    Index last_row = -1;
    Index last_col = -1;
    for (const Index k : idx) {
      const auto [r, c] = es[k];
      if (r != last_row || c != last_col) {
        p.row_idx.push_back(r);
        ++nnz;
        ++p.col_ptr[c + 1];
        last_row = r;
        last_col = c;
      }
      slot[k] = nnz - 1;
    }
    std::partial_sum(p.col_ptr.begin(), p.col_ptr.end(), p.col_ptr.begin());
    return p;
  };
  std::seed_seq seed {2026U};  // reproducible on purpose
  std::mt19937 rng(seed);
  for (const Index n :
       {Index {0}, Index {1}, Index {3}, Index {20}, Index {200}})
  {
    for (const int dups : {0, 1, 5}) {
      CAPTURE(n);
      CAPTURE(dups);
      std::vector<std::pair<Index, Index>> es;
      if (n > 0) {
        std::uniform_int_distribution<Index> any(0, n - 1);
        const Index count = 3 * n;
        for (Index k = 0; k < count; ++k) {
          es.emplace_back(any(rng), any(rng));
        }
        for (int d = 0; d < dups && !es.empty(); ++d) {
          es.push_back(es[es.size() / 2]);
        }
      }
      RawPatternBuilder pb(n);
      for (const auto& [r, c] : es) {
        pb.add(r, c);
      }
      IndexVector<Index> slot;
      const auto p = pb.finish(slot);
      IndexVector<Index> want_slot;
      const auto want = reference(n, es, want_slot);
      CHECK(p == want);
      CHECK(slot == want_slot);
    }
  }
}

namespace
{

/// A random n x n system, diagonally dominant, except that every value
/// of column `zero_col` (diagonal included) is 0: numerically singular
/// at exactly that column, in any column order.
[[nodiscard]] Sys zero_column_system(Index n, Index zero_col, unsigned seed)
{
  std::mt19937 rng(seed);
  std::bernoulli_distribution keep(0.15);
  std::uniform_real_distribution<double> off(-1.0, 1.0);
  RawPatternBuilder pb(n);
  std::vector<double> v;
  for (Index c = 0; c < n; ++c) {
    for (Index r = 0; r < n; ++r) {
      if (r == c || keep(rng)) {
        pb.add(r, c);
        const double x = r == c ? 4.0 * n : off(rng);
        v.push_back(c == zero_col ? 0.0 : x);
      }
    }
  }
  IndexVector<Index> slot;
  Sys s {.pattern = pb.finish(slot), .values = {}};
  s.values.assign(s.pattern.nnz(), 0.0);
  for (const Index k : indices(slot)) {
    s.values[slot[k]] += v[k];
  }
  return s;
}

[[nodiscard]] std::vector<Backend> built_backends()
{
  std::vector<Backend> out;
  for (const auto& b : available_backends()) {
    if (b.available) {
      out.push_back(b.backend);
    }
  }
  return out;
}

}  // namespace

TEST_CASE(
    "sparse LU: Error::col is the failing column in the caller's order")  // NOLINT
{
  // SuperLU factors A·Pc (COLAMD) and reports U(k, k) = 0 in the
  // permuted order; the facade must report the original column for
  // every backend that knows one (Eigen reports none)
  constexpr Index n = 30;
  for (const auto be : built_backends()) {
    CAPTURE(std::string {backend_name(be)});
    for (const Index z : {Index {0}, Index {7}, Index {18}, Index {29}}) {
      CAPTURE(z);
      const auto s = zero_column_system(n, z, 11U + static_cast<unsigned>(z));
      auto sym = analyze(be, s.pattern);
      REQUIRE(sym.has_value());
      Numeric num(*sym);
      const auto r = num.factor(s.values);
      REQUIRE_FALSE(r.has_value());
      CHECK((r.error().status == Status::singular
             || r.error().status == Status::tiny_pivot));
      if (be == Backend::eigen) {
        CHECK_FALSE(r.error().col.has_value());
      } else {
        CHECK(r.error().col == LuCol {z});
        CHECK(r.error().message.contains(std::format("at column {}", z)));
      }
      CHECK_FALSE(num.factored());
    }
  }
}

TEST_CASE(
    "sparse LU: no solve before a factor or after a failed one")  // NOLINT
{
  // the KLU / SuperLU solve entry points read factors that do not exist
  // before a successful factor: Numeric must refuse, never call them
  for (const auto be : built_backends()) {
    CAPTURE(std::string {backend_name(be)});
    const auto good = zero_column_system(12, -1, 5U);  // no zero column
    const auto bad = zero_column_system(12, 4, 5U);  // same pattern
    REQUIRE(good.pattern == bad.pattern);
    auto sym = analyze(be, good.pattern);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    std::vector<double> b(12, 1.0);

    SUBCASE("before any factor")
    {
      const auto r = num.solve(b);
      REQUIRE_FALSE(r.has_value());
      CHECK(r.error().status == Status::invalid);
      CHECK(b == std::vector<double>(12, 1.0));  // untouched
    }
    SUBCASE("after a failed refactor")
    {
      REQUIRE(num.factor(good.values).has_value());
      REQUIRE(num.solve(b).has_value());
      REQUIRE_FALSE(num.refactor(bad.values).has_value());
      CHECK_FALSE(num.factored());
      std::vector<double> c(12, 1.0);
      const auto r = num.solve(c);
      REQUIRE_FALSE(r.has_value());
      CHECK(r.error().status == Status::invalid);
      CHECK(c == std::vector<double>(12, 1.0));
      // a new factor recovers
      REQUIRE(num.factor(good.values).has_value());
      CHECK(num.solve(c).has_value());
    }
    SUBCASE("after a failed first factor")
    {
      REQUIRE_FALSE(num.factor(bad.values).has_value());
      const auto r = num.solve(b);
      REQUIRE_FALSE(r.has_value());
      CHECK(r.error().status == Status::invalid);
    }
  }
}

TEST_CASE("sparse LU: a non-finite rhs or solution is reported")  // NOLINT
{
  // the solve contract: never ok with a NaN / Inf x.  A NaN / Inf in the
  // rhs is refused (invalid_value, rhs unchanged); an overflow in x is
  // reported (failed).  Every backend, plain / transpose / refined.
  const auto sys = tridiagonal(5);
  Options opts;
  opts.refine_max_iter = 2;
  for (const auto be : built_backends()) {
    CAPTURE(std::string {backend_name(be)});
    auto sym = analyze(be, sys.pattern, opts);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(sys.values).has_value());
    const bool transpose_ok = be != Backend::eigen;
    for (const double bad : {std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity()})
    {
      CAPTURE(bad);
      std::vector<double> b {1.0, 2.0, bad, 4.0, 5.0};
      for (int mode = 0; mode < 4; ++mode) {
        CAPTURE(mode);
        if (!transpose_ok && (mode % 2) == 1) {
          continue;
        }
        auto x = b;
        const bool tr = (mode % 2) == 1;
        const auto r = mode >= 2 ? solve_mode(num, sys.values, x, tr)
                                 : plain_solve(num, x, tr);
        REQUIRE_FALSE(r.has_value());
        CHECK(r.error().status == Status::invalid_value);
        CHECK(r.error().message.contains("entry 2"));
        CHECK(x[0] == 1.0);  // left as given
        CHECK(std::isnan(x[2]) == std::isnan(bad));
      }
    }
    // a finite rhs still solves
    std::vector<double> x {1.0, 2.0, 3.0, 4.0, 5.0};
    CHECK(num.solve(x).has_value());
  }

  SUBCASE("an overflowing solution is reported, not returned as ok")
  {
    const Pattern p {.n = 1, .col_ptr = {0, 1}, .row_idx = {0}};
    const std::vector<double> a {1e-300};
    auto sym = analyze(Backend::builtin, p, opts);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(a).has_value());
    for (int mode = 0; mode < 3; ++mode) {
      CAPTURE(mode);
      std::vector<double> x {1e300};
      Expected<> r;
      if (mode == 0) {
        r = num.solve(x);
      } else if (mode == 1) {
        r = num.solve_transpose(x);
      } else {
        r = num.solve(a, x);
      }
      REQUIRE_FALSE(r.has_value());
      CHECK(r.error().status == Status::failed);
      CHECK(r.error().message.contains("not finite"));
    }
  }
}

}  // namespace gtlu::api_tests

namespace gtlu::api_tests
{

TEST_CASE(
    "sparse LU: structurally singular patterns fail at analyze")  // NOLINT
{
  // columns 1 and 2 both only in row 0: structural rank 2 of 3, on
  // every backend (the pivoting ones used to pass analyze)
  const Pattern p {.n = 3, .col_ptr = {0, 2, 3, 4}, .row_idx = {0, 2, 0, 0}};
  for (const auto be : built_backends()) {
    CAPTURE(std::string {backend_name(be)});
    for (const auto piv : {Pivoting::static_order, Pivoting::threshold}) {
      Options o;
      o.pivoting = piv;
      const auto r = analyze(be, p, o);
      REQUIRE_FALSE(r.has_value());
      CHECK(r.error().status == Status::singular);
      if (be != Backend::builtin || piv == Pivoting::threshold) {
        CHECK(r.error().message.contains("structural rank 2 of 3"));
        CHECK(r.error().col.has_value());
      }
    }
  }
  const auto sr = structural_rank(p);
  CHECK(sr.rank == 2);
  CHECK(sr.unmatched_rows == std::vector<Index> {1});
  CHECK(sr.unmatched_cols.size() == 1);
}

TEST_CASE("sparse LU: perturbed factors refuse an inconsistent rhs")  // NOLINT
{
  // [[1, 1], [1, 1]] (+ a regular 1x1 block): exactly singular; the
  // perturbation factors it, a consistent b solves, an inconsistent b
  // is refused (it used to return ok with a huge x)
  const Pattern p {.n = 3, .col_ptr = {0, 2, 4, 5}, .row_idx = {0, 1, 0, 1, 2}};
  const std::vector<double> v {1.0, 1.0, 1.0, 1.0, 2.0};
  Options o;
  o.refine_max_iter = 3;
  o.pivot_perturbation = true;
  auto sym = analyze(Backend::builtin, p, o);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(v).has_value());
  CHECK(num.stats().last_perturbations == 1);
  std::vector<double> consistent {2.0, 2.0, 4.0};  // A (1, 1, 2)
  REQUIRE(num.solve(v, consistent).has_value());
  CHECK(consistent[0] + consistent[1] == doctest::Approx(2.0));
  CHECK(consistent[2] == doctest::Approx(2.0));
  std::vector<double> inconsistent {1.0, 0.0, 4.0};
  const auto r = num.solve(v, inconsistent);
  REQUIRE_FALSE(r.has_value());
  CHECK(r.error().status == Status::singular);
  CHECK(r.error().message.contains("not in its range"));
}

#ifdef GTLU_HAS_EIGEN
TEST_CASE("sparse LU: Eigen reports a pivot of rounding size")  // NOLINT
{
  // a 2x2 block singular to rounding: SparseLU only failed on exact 0
  const double t = std::numbers::pi / 4.0;
  const double c = std::cos(t);
  const double s = std::sin(t);
  const Pattern p {.n = 2, .col_ptr = {0, 2, 4}, .row_idx = {0, 1, 0, 1}};
  const std::vector<double> v {c * c, -c * s, s, c - (2.0 * c)};
  auto sym = analyze(Backend::eigen, p);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  const auto r = num.factor(v);
  REQUIRE_FALSE(r.has_value());
  CHECK(r.error().status == Status::tiny_pivot);
}
#endif

}  // namespace gtlu::api_tests
