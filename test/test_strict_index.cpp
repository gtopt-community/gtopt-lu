// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_strict_index.cpp
 * @brief     Compile-time and run-time tests of Idx / Count / MaybeIdx and
 *            the domain-typed IndexVector / ISpan
 * @date      Thu Dec  3 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <concepts>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/index_vector.hpp>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/strict_index.hpp>

using namespace gtlu;

namespace strict_index_tests
{
namespace
{
struct ATag
{
};
struct BTag
{
};
using A = Idx<ATag>;
using B = Idx<BTag>;

template<class V, class I>
concept subscriptable = requires(V& v, I i) { v[i]; };

template<class X, class Y>
concept addable = requires(X x, Y y) { x + y; };

// --- Idx: no cross-domain construction, no conversion, no comparison ---
static_assert(std::is_constructible_v<A, Index>);
static_assert(!std::is_convertible_v<Index, A>);  // explicit only
static_assert(!std::is_constructible_v<A, B>);
static_assert(!std::is_convertible_v<B, A>);
static_assert(!std::is_convertible_v<A, Index>);
static_assert(!std::is_constructible_v<Index, A>);
static_assert(!std::is_constructible_v<A, std::size_t>);  // narrow_idx only
static_assert(!std::is_constructible_v<A, long>);
static_assert(!std::equality_comparable_with<A, B>);
static_assert(!std::totally_ordered_with<A, B>);
static_assert(!std::equality_comparable_with<A, Index>);
static_assert(std::totally_ordered<A>);
static_assert(sizeof(A) == sizeof(Index));
static_assert(std::is_trivially_copyable_v<A>);

// --- Count: same rules; offsets only within the domain ---
static_assert(!std::is_constructible_v<Count<ATag>, Count<BTag>>);
static_assert(!std::is_convertible_v<Count<ATag>, Index>);
static_assert(addable<A, Count<ATag>>);
static_assert(!addable<A, Count<BTag>>);
static_assert(!addable<A, Index>);
static_assert(!addable<A, A>);

// --- MaybeIdx: from its own domain only, -1 inside ---
static_assert(std::is_convertible_v<A, MaybeIdx<ATag>>);
static_assert(!std::is_constructible_v<MaybeIdx<ATag>, B>);
static_assert(!std::is_constructible_v<MaybeIdx<ATag>, Index>);
static_assert(!std::is_convertible_v<MaybeIdx<ATag>, Index>);
static_assert(sizeof(MaybeIdx<ATag>) == sizeof(Index));

// --- IndexVector / ISpan: subscript with the own domain only ---
using VA = IndexVector<A, double>;
static_assert(subscriptable<VA, A>);
static_assert(!subscriptable<VA, B>);
static_assert(!subscriptable<VA, Index>);
static_assert(!subscriptable<VA, std::size_t>);
static_assert(
    std::same_as<decltype(std::declval<const VA&>().size()), Count<ATag>>);
static_assert(subscriptable<ISpan<A, double>, A>);
static_assert(!subscriptable<ISpan<A, double>, B>);
static_assert(!std::is_constructible_v<ISpan<B, double>, VA&>);
// the raw domain stays an Index-indexed vector
static_assert(subscriptable<IndexVector<double>, Index>);
static_assert(
    std::same_as<decltype(std::declval<IndexVector<double>&>().size()), Index>);
static_assert(sizeof(VA) == sizeof(std::vector<double>));

// --- the sparse LU domains ---
static_assert(!std::is_constructible_v<gtlu::LuRow, gtlu::LuCol>);
static_assert(
    !std::equality_comparable_with<gtlu::CscSlot, gtlu::EntryOrd>);
static_assert(
    !subscriptable<IndexVector<gtlu::EntryOrd, gtlu::CscSlot>,
                   gtlu::CscSlot>);
static_assert(
    !std::is_constructible_v<MaybeIdx<gtlu::LuColTag>, gtlu::LuRow>);
template<class Builder, class R, class C>
concept builder_adds = requires(Builder& b, R r, C c) { b.add(r, c); };
static_assert(builder_adds<gtlu::PatternBuilder<>,
                           gtlu::LuRow,
                           gtlu::LuCol>);
static_assert(!builder_adds<gtlu::PatternBuilder<>,
                            gtlu::LuCol,
                            gtlu::LuRow>);
static_assert(!builder_adds<gtlu::PatternBuilder<>, Index, Index>);
static_assert(builder_adds<gtlu::RawPatternBuilder, Index, Index>);

}  // namespace
}  // namespace strict_index_tests

using namespace strict_index_tests;

TEST_CASE("strict index: Idx, Count and MaybeIdx")  // NOLINT
{
  const A a {3};
  CHECK(a.value_of() == 3);
  CHECK(a.pos() == 3U);
  CHECK(a.next() == A {4});
  CHECK(A {1} < A {2});
  CHECK(a + Count<ATag> {2} == A {5});
  CHECK((A {7} - A {2}) == Count<ATag> {5});
  CHECK(A {4} < Count<ATag> {5});
  CHECK_FALSE(A {5} < Count<ATag> {5});
  CHECK(Count<ATag> {6}.end() == A {6});

  const MaybeIdx<ATag> none;
  CHECK_FALSE(none.has_value());
  CHECK(none.value_of() == -1);
  CHECK_FALSE(none.opt().has_value());
  const MaybeIdx<ATag> some = a;
  CHECK(some.has_value());
  CHECK(some.value() == a);
  CHECK(some == a);
  CHECK(some.opt().value_or(A {0}) == a);
  CHECK(MaybeIdx<ATag>::from_raw(-1) == none);
  CHECK(MaybeIdx<ATag>::from_raw(-5) == none);
  CHECK(MaybeIdx<ATag>::from_raw(2) == A {2});
  CHECK(MaybeIdx<ATag> {std::nullopt} == none);

  CHECK(narrow_idx<ATag>(42U) == A {42});
  CHECK(narrow_count<ATag>(42U) == Count<ATag> {42});
  CHECK_THROWS_AS((void)narrow_idx<ATag>(std::size_t {1} << 31U),
                  std::length_error);
}

TEST_CASE("strict index: domain IndexVector and ISpan")  // NOLINT
{
  VA v(Count<ATag> {3}, 1.0);
  CHECK(v.size() == Count<ATag> {3});
  const A last = v.push_back(4.0);
  CHECK(last == A {3});
  CHECK(v[last] == doctest::Approx(4.0));
  double sum = 0.0;
  for (const A i : v.indices()) {
    v[i] += 1.0;
    sum += v[i];
  }
  CHECK(sum == doctest::Approx(11.0));
  Index ord = 0;
  for (const A i : indices(v)) {
    CHECK(i == A {ord++});
  }
  for (auto&& [i, x] : v.enumerate()) {
    x = static_cast<double>(i.value_of());
  }
  CHECK(v.std() == std::vector<double> {0.0, 1.0, 2.0, 3.0});

  const auto span = v.span();
  span[A {1}] = 10.0;
  CHECK(v[A {1}] == doctest::Approx(10.0));
  const VA& cv = v;
  const ISpan<A, const double> cspan = cv;
  CHECK(cspan.size() == Count<ATag> {4});
  CHECK(cspan[A {1}] == doctest::Approx(10.0));
  CHECK(cv.span().size() == Count<ATag> {4});

  v.resize(Count<ATag> {2});
  CHECK(v.size() == Count<ATag> {2});
  v.assign(Count<ATag> {1}, 5.0);
  CHECK(v[A {0}] == doctest::Approx(5.0));

  // the raw default is unchanged: Index in, Index out
  IndexVector<int> r(2, 7);
  CHECK(r.push_back(8) == 2);
  CHECK(r.size() == 3);
  CHECK(r[2] == 8);
}

TEST_CASE(
    "strict index: the typed PatternBuilder equals the raw one")  // NOLINT
{
  using gtlu::CscSlot;
  using gtlu::EntryOrd;
  using gtlu::LuCol;
  using gtlu::LuRow;
  // a 3 x 3 pattern with a duplicate, in assembly order
  const std::vector<std::pair<Index, Index>> es {
      {2, 0},
      {0, 0},
      {1, 1},
      {0, 2},
      {2, 0},
      {2, 2},
      {1, 2},
  };
  gtlu::RawPatternBuilder raw(3);
  gtlu::PatternBuilder<> typed(3);
  Index k = 0;
  for (const auto& [r, c] : es) {
    CHECK(raw.add(r, c) == k);
    CHECK(typed.add(LuRow {r}, LuCol {c}) == EntryOrd {k});
    ++k;
  }
  CHECK(typed.size() == Count<gtlu::EntryOrdTag> {k});
  IndexVector<Index> raw_slot;
  IndexVector<EntryOrd, CscSlot> slot;
  const auto pr = raw.finish(raw_slot);
  const auto pt = typed.finish(slot);
  CHECK(pr == pt);
  REQUIRE(slot.size().value_of() == raw_slot.size());
  for (const EntryOrd e : slot.indices()) {
    CHECK(slot[e].value_of() == raw_slot[e.value_of()]);
  }
  CHECK(slot[EntryOrd {0}] == slot[EntryOrd {4}]);  // the duplicate

  // out of range: no CSC, the typed slot map is empty
  gtlu::PatternBuilder<> bad(2);
  bad.add(LuRow {0}, LuCol {2});
  const auto pb = bad.finish(slot);
  CHECK(pb.col_ptr.empty());
  CHECK(slot.empty());
}
