// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_index_vector.cpp
 * @brief     IndexVector / ISpan: the int32-indexed vector and span
 * @date      Thu Dec  3 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/index_vector.hpp>

using namespace gtlu;

namespace
{
[[nodiscard]] double sum_span(std::span<const double> s)
{
  return std::accumulate(s.begin(), s.end(), 0.0);
}
}  // namespace

TEST_CASE("IndexVector: Index-typed size and indexing")  // NOLINT
{
  static_assert(std::is_same_v<decltype(IndexVector<double> {}.size()), Index>);
  static_assert(sizeof(IndexVector<int>) == sizeof(std::vector<int>));

  SUBCASE("constructors")
  {
    const IndexVector<double> a(3);
    CHECK(a.size() == 3);
    CHECK(a[2] == doctest::Approx(0.0));
    const IndexVector<double> b(4, 1.5);
    CHECK(b.size() == 4);
    CHECK(b[3] == doctest::Approx(1.5));
    const IndexVector<Index> c {
        5,
        6,
        7,
    };
    CHECK(c.size() == 3);
    CHECK(c[0] == 5);
    CHECK(c[2] == 7);
    const IndexVector<Index> d(std::vector<Index> {1, 2});
    CHECK(d.size() == 2);
    const std::vector<Index> src {9, 8, 7};
    const IndexVector<Index> e(src.begin(), src.end());
    CHECK(e.std() == src);
    CHECK(IndexVector<int> {}.empty());
  }

  SUBCASE("element access and growth")
  {
    IndexVector<Index> v;
    v.reserve(4);
    CHECK(v.capacity() >= 4);
    v.push_back(1);
    const Index two = 2;
    v.push_back(two);
    CHECK(v.emplace_back(3) == 3);
    CHECK(v.size() == 3);
    v[1] = 20;
    CHECK(v[1] == 20);
    CHECK(v.front() == 1);
    CHECK(v.back() == 3);
    v.resize(5);
    CHECK(v.size() == 5);
    CHECK(v[4] == 0);
    v.resize(6, 7);
    CHECK(v[5] == 7);
    v.assign(2, -1);
    CHECK(v.size() == 2);
    CHECK(v[0] == -1);
    v.pop_back();
    CHECK(v.size() == 1);
    v.clear();
    CHECK(v.empty());
    CHECK(v.size() == 0);  // NOLINT(readability-container-size-empty)
  }

  SUBCASE("equality")
  {
    const IndexVector<Index> a {1, 2, 3};
    const IndexVector<Index> b {1, 2, 3};
    const IndexVector<Index> c {1, 2};
    CHECK(a == b);
    CHECK(a != c);
    CHECK(a == std::vector<Index> {1, 2, 3});
    CHECK(std::vector<Index> {1, 2} == c);
    CHECK(a != std::vector<Index> {1, 2});
  }
}

TEST_CASE("IndexVector: the size stays in [0, INT32_MAX]")  // NOLINT
{
  SUBCASE("a negative size throws, never wraps to a huge allocation")
  {
    CHECK_THROWS_AS(IndexVector<double>(-1), std::length_error);
    CHECK_THROWS_AS(IndexVector<double>(-1, 0.0), std::length_error);
    IndexVector<double> v;
    CHECK_THROWS_AS(v.resize(-2), std::length_error);
    CHECK_THROWS_AS(v.resize(-2, 1.0), std::length_error);
    CHECK_THROWS_AS(v.assign(-3, 1.0), std::length_error);
    CHECK_THROWS_AS(v.reserve(-4), std::length_error);
    CHECK(v.empty());
  }

  SUBCASE("a size above INT32_MAX is refused (the overflow seam)")
  {
    // the check every growing operation runs; reaching it through a
    // real vector would take 2^31 elements
    constexpr auto max = std::numeric_limits<Index>::max();
    CHECK_NOTHROW(index_detail::check_fits(static_cast<std::size_t>(max)));
    CHECK_THROWS_AS(index_detail::check_fits(static_cast<std::size_t>(max) + 1),
                    std::length_error);
    CHECK(index_detail::checked_size(max) == static_cast<std::size_t>(max));
    CHECK_THROWS_AS((void)index_detail::checked_size(-1), std::length_error);
  }

  SUBCASE("narrow_index: the checked size_t -> Index narrowing")
  {
    constexpr auto max = std::numeric_limits<Index>::max();
    static_assert(narrow_index(std::size_t {7}) == 7);
    CHECK(narrow_index(static_cast<std::size_t>(max)) == max);
    CHECK_THROWS_AS((void)narrow_index(static_cast<std::size_t>(max) + 1),
                    std::length_error);
    const std::vector<double> plain(5, 0.0);
    CHECK(narrow_index(plain.size()) == 5);
  }
}

TEST_CASE("IndexVector: spans, iteration and indices()")  // NOLINT
{
  IndexVector<double> v {1.0, 2.0, 3.5};

  SUBCASE("implicit span conversions see the same storage")
  {
    const std::span<double> s = v;
    CHECK(s.data() == v.data());
    CHECK(s.size() == 3);
    s[0] = 10.0;
    CHECK(v[0] == doctest::Approx(10.0));
    CHECK(sum_span(v) == doctest::Approx(15.5));
    const auto& cv = v;
    const std::span<const double> cs = cv;
    CHECK(cs.size() == 3);
  }

  SUBCASE("range-for and std algorithms")
  {
    double total = 0.0;
    for (const double x : v) {
      total += x;
    }
    CHECK(total == doctest::Approx(6.5));
    CHECK(std::ranges::max(v) == doctest::Approx(3.5));
    IndexVector<Index> idx(4);
    std::ranges::iota(idx, Index {0});
    CHECK(idx == IndexVector<Index> {0, 1, 2, 3});
  }

  SUBCASE("indices() is [0, size()) as Index")
  {
    Index count = 0;
    for (const Index i : indices(v)) {
      static_assert(std::is_same_v<std::remove_cvref_t<decltype(i)>, Index>);
      CHECK(i == count);
      ++count;
    }
    CHECK(count == v.size());
    CHECK(std::ranges::empty(indices(IndexVector<int> {})));
  }

  SUBCASE("std() is the underlying vector (ABI / Arrow edges)")
  {
    v.std().push_back(4.0);
    CHECK(v.size() == 4);
    CHECK(v.std().data() == v.data());
  }
}

TEST_CASE("ISpan: Index-typed view")  // NOLINT
{
  IndexVector<double> v {1.0, 2.0, 3.0};

  SUBCASE("from an IndexVector, mutable and const")
  {
    const ISpan s(v);
    static_assert(std::is_same_v<decltype(s), const ISpan<double>>);
    CHECK(s.size() == 3);
    s[1] = 5.0;
    CHECK(v[1] == doctest::Approx(5.0));
    const auto& cv = v;
    const ISpan cs(cv);
    static_assert(std::is_same_v<decltype(cs), const ISpan<const double>>);
    CHECK(cs[1] == doctest::Approx(5.0));
  }

  SUBCASE("from a pointer and size, as a callback array")
  {
    std::vector<double> raw {4.0, 5.0};
    const ISpan<double> s(raw.data(), 2);
    CHECK(s.size() == 2);
    CHECK(s.data() == raw.data());
    CHECK(s[0] == doctest::Approx(4.0));
    CHECK_THROWS_AS(ISpan<double>(raw.data(), -1), std::length_error);
    const ISpan<double> from_span {std::span<double> {raw}};
    CHECK(from_span.size() == 2);
  }

  SUBCASE("iteration, indices() and conversion back to std::span")
  {
    const ISpan<const double> s(v);
    double total = 0.0;
    for (const double x : s) {
      total += x;
    }
    CHECK(total == doctest::Approx(6.0));
    Index count = 0;
    for (const Index i : indices(s)) {
      CHECK(s[i] == doctest::Approx(v[i]));
      ++count;
    }
    CHECK(count == 3);
    const std::span<const double> back = s;
    CHECK(back.size() == 3);
    CHECK(ISpan<double> {}.empty());
  }
}
