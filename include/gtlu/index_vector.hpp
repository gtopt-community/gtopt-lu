// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      index_vector.hpp
 * @brief     The int32-indexed vector and span of the AC / sparse LU code
 * @date      Thu Dec  3 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * `IndexVector<T>` is a `std::vector<T>` indexed and sized by
 * `gtlu::Index` (std::int32_t), and `ISpan<T>` the matching view.
 *
 * Why: the sparse LU, AC power flow and AC-OPF code works with int32
 * indices end to end (the width KLU / SuperLU / Eigen / Ipopt take), but
 * `std::vector` is indexed and sized by `std::size_t`.  Mixing the two
 * cost hundreds of `static_cast<std::size_t>(i)` and
 * `static_cast<int>(v.size())` at the call sites.  Here the conversion
 * happens once:
 *
 * - `operator[](Index)` holds the one `Index -> std::size_t` cast, after
 *   a debug check `0 <= i < size()`;
 * - `size()` returns `Index`; every operation that grows the vector
 *   (constructors, `assign`, `resize`, `reserve`, `push_back`,
 *   `emplace_back`) checks that the size stays in [0, INT32_MAX] and
 *   throws `std::length_error` otherwise, so `size()` never narrows a
 *   value that does not fit.
 *
 * The layout is that of `std::vector<T>` (private inheritance, no extra
 * member): `data()` / `std()` hand the storage to C APIs, plugin ABIs
 * and Arrow unchanged.  Not for the LP layer, whose `StrongIndexVector`
 * takes typed indices (strong_index_vector.hpp).
 *
 * Domains.  `IndexVector<T>` is the raw domain (`Idx<RawTag>`): indexed
 * and sized by a plain `Index`, as above.  `IndexVector<D, T>` with
 * `D = Idx<Tag>` (strict_index.hpp) is indexed by `D` only and sized by
 * `Count<Tag>`: subscripting with an `Index` or another domain does not
 * compile.  `operator[](D)` still holds the one cast.  `ISpan<T>` /
 * `ISpan<D, T>` likewise.
 */

#pragma once

#include <cassert>
#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtlu/index_type.hpp>
#include <gtlu/strict_index.hpp>

namespace gtlu
{

namespace index_detail
{
/// `n` as a size, or `std::length_error` when it is not in [0, INT32_MAX].
[[nodiscard]] constexpr std::size_t checked_size(Index n)
{
  if (n < 0) {
    throw std::length_error("IndexVector: negative size");
  }
  return static_cast<std::size_t>(n);
}

/// `From*` converts to `To*` by a qualification conversion only (T ->
/// const T), the element rule of `std::span`'s converting constructor
/// (no derived -> base pointer conversion).
template<class From, class To>
concept qualification_convertible =
    std::same_as<std::remove_cv_t<From>, std::remove_cv_t<To>>
    && std::is_convertible_v<From*, To*>;

/// `std::length_error` when a size does not fit in an `Index`.
constexpr void check_fits(std::size_t n)
{
  if (std::cmp_greater(n, std::numeric_limits<Index>::max())) {
    throw std::length_error("IndexVector: size above INT32_MAX");
  }
}
}  // namespace index_detail

/// `n` as an `Index`, or `std::length_error` when it exceeds INT32_MAX:
/// the one checked `std::size_t -> Index` narrowing, for sizes that come
/// from a `std::vector` / `std::span` outside an `IndexVector`.
[[nodiscard]] constexpr Index narrow_index(std::size_t n)
{
  index_detail::check_fits(n);
  return static_cast<Index>(n);
}

namespace index_detail
{
/// The (domain, value) pair of `IndexVector<A, B>` / `ISpan<A, B>`:
/// `<T>` is the raw domain, `<D, T>` the domain `D = Idx<Tag>`.
template<class A, class B>
struct domain_of
{
  using domain = A;
  using value = B;
  using index_type = A;
  using count_type = Count<typename A::tag_type>;
  static constexpr bool raw = std::same_as<A, Idx<RawTag>>;
};
template<class T>
struct domain_of<T, void>
{
  using domain = Idx<RawTag>;
  using value = T;
  using index_type = Index;
  using count_type = Index;
  static constexpr bool raw = true;
};
/// The raw domain `Idx<RawTag>` spelled out is the raw vector too.
template<class T>
struct domain_of<Idx<RawTag>, T> : domain_of<T, void>
{
};

[[nodiscard]] constexpr Index raw_of(Index i) noexcept
{
  return i;
}
template<class Tag>
[[nodiscard]] constexpr Index raw_of(Idx<Tag> i) noexcept
{
  return i.value_of();
}
template<class Tag>
[[nodiscard]] constexpr Index raw_of(Count<Tag> n) noexcept
{
  return n.value_of();
}
template<class X>
[[nodiscard]] constexpr X from_raw(Index v) noexcept
{
  return X {v};
}
}  // namespace index_detail

/// A `std::vector<T>` indexed and sized by `Index` (`IndexVector<T>`) or
/// by one domain (`IndexVector<Idx<Tag>, T>`); see the file comment.
template<class A, class B = void>
class IndexVector
    : private std::vector<typename index_detail::domain_of<A, B>::value>
{
  using traits = index_detail::domain_of<A, B>;
  using T = traits::value;
  using base_type = std::vector<T>;

public:
  using domain_type = traits::domain;
  /// `Index` for the raw domain, the domain's `Idx` otherwise.
  using index_type = traits::index_type;
  /// `Index` for the raw domain, the domain's `Count` otherwise.
  using count_type = traits::count_type;
  using value_type = T;
  using size_type = count_type;
  using reference = base_type::reference;
  using const_reference = base_type::const_reference;
  using pointer = base_type::pointer;
  using const_pointer = base_type::const_pointer;
  using iterator = base_type::iterator;
  using const_iterator = base_type::const_iterator;

  constexpr IndexVector() noexcept = default;
  constexpr explicit IndexVector(count_type n)
      : base_type(index_detail::checked_size(index_detail::raw_of(n)))
  {
  }
  constexpr IndexVector(count_type n, const T& value)
      : base_type(index_detail::checked_size(index_detail::raw_of(n)), value)
  {
  }
  constexpr IndexVector(std::initializer_list<T> init)
      : base_type(init)
  {
    index_detail::check_fits(base_type::size());
  }
  template<std::input_iterator It>
  constexpr IndexVector(It first, It last)
      : base_type(first, last)
  {
    index_detail::check_fits(base_type::size());
  }
  /// Adopt a vector (size checked).
  constexpr explicit IndexVector(base_type v)
      : base_type(std::move(v))
  {
    index_detail::check_fits(base_type::size());
  }
  /// Gives the storage up (moved out, no copy); this vector is left
  /// empty.
  [[nodiscard]] constexpr base_type release() noexcept
  {
    base_type out = std::move(static_cast<base_type&>(*this));
    base_type::clear();
    return out;
  }

  /// The one `index -> std::size_t` cast (debug-checked in range).
  [[nodiscard]] constexpr reference operator[](index_type i) noexcept
  {
    const Index r = index_detail::raw_of(i);
    assert(r >= 0 && r < raw_size());
    return base_type::operator[](static_cast<std::size_t>(r));
  }
  [[nodiscard]] constexpr const_reference operator[](
      index_type i) const noexcept
  {
    const Index r = index_detail::raw_of(i);
    assert(r >= 0 && r < raw_size());
    return base_type::operator[](static_cast<std::size_t>(r));
  }

  /// The size as an `Index` / `Count` (it always fits, see the file
  /// comment).
  [[nodiscard]] constexpr count_type size() const noexcept
  {
    return index_detail::from_raw<count_type>(raw_size());
  }

  constexpr void assign(count_type n, const T& value)
  {
    base_type::assign(index_detail::checked_size(index_detail::raw_of(n)),
                      value);
  }
  constexpr void resize(count_type n)
  {
    base_type::resize(index_detail::checked_size(index_detail::raw_of(n)));
  }
  constexpr void resize(count_type n, const T& value)
  {
    base_type::resize(index_detail::checked_size(index_detail::raw_of(n)),
                      value);
  }
  constexpr void reserve(count_type n)
  {
    base_type::reserve(index_detail::checked_size(index_detail::raw_of(n)));
  }
  /// Appends and returns the new element's index.
  constexpr index_type push_back(const T& value)
  {
    grow_check();
    base_type::push_back(value);
    return index_detail::from_raw<index_type>(raw_size() - 1);
  }
  constexpr index_type push_back(T&& value)
  {
    grow_check();
    base_type::push_back(std::move(value));
    return index_detail::from_raw<index_type>(raw_size() - 1);
  }
  template<class... Args>
  constexpr reference emplace_back(Args&&... args)
  {
    grow_check();
    return base_type::emplace_back(std::forward<Args>(args)...);
  }

  using base_type::back;
  using base_type::begin;
  using base_type::capacity;
  using base_type::cbegin;
  using base_type::cend;
  using base_type::clear;
  using base_type::data;
  using base_type::empty;
  using base_type::end;
  using base_type::front;
  using base_type::pop_back;
  using base_type::rbegin;
  using base_type::rend;
  using base_type::shrink_to_fit;

  // NOLINTBEGIN(*-explicit-constructor)
  constexpr operator std::span<T>() noexcept
  {
    return {data(), base_type::size()};
  }
  constexpr operator std::span<const T>() const noexcept
  {
    return {data(), base_type::size()};
  }
  // NOLINTEND(*-explicit-constructor)

  /// A view of the same domain.
  [[nodiscard]] constexpr auto span() noexcept;
  [[nodiscard]] constexpr auto span() const noexcept;

  /// [0, size()) as `index_type` values.
  [[nodiscard]] constexpr auto indices() const noexcept
  {
    return std::views::iota(Index {0}, raw_size())
        | std::views::transform(&index_detail::from_raw<index_type>);
  }
  /// (index, element) pairs.
  [[nodiscard]] constexpr auto enumerate() noexcept
  {
    return std::views::zip(indices(), std::views::all(std()));
  }
  [[nodiscard]] constexpr auto enumerate() const noexcept
  {
    return std::views::zip(indices(), std::views::all(std()));
  }

  /// The underlying vector, for ABI, C-library and Arrow edges.
  [[nodiscard]] constexpr base_type& std() noexcept { return *this; }
  [[nodiscard]] constexpr const base_type& std() const noexcept
  {
    return *this;
  }

  [[nodiscard]] friend constexpr bool operator==(const IndexVector& a,
                                                 const IndexVector& b)
  {
    return a.std() == b.std();
  }
  /// Against a plain vector (test expectations, Arrow / ABI buffers).
  [[nodiscard]] friend constexpr bool operator==(const IndexVector& a,
                                                 const base_type& b)
  {
    return a.std() == b;
  }

private:
  [[nodiscard]] constexpr Index raw_size() const noexcept
  {
    return static_cast<Index>(base_type::size());
  }
  constexpr void grow_check() const
  {
    if (raw_size() == std::numeric_limits<Index>::max()) {
      throw std::length_error("IndexVector: size above INT32_MAX");
    }
  }
};

/// [0, v.size()) as `Index` values (raw) or domain indices.
template<class A, class B>
[[nodiscard]] constexpr auto indices(const IndexVector<A, B>& v) noexcept
{
  if constexpr (index_detail::domain_of<A, B>::raw) {
    return std::views::iota(Index {0}, v.size());
  } else {
    return v.indices();
  }
}

/// A `std::span<T>` indexed and sized by `Index` (`ISpan<T>`) or by one
/// domain (`ISpan<Idx<Tag>, T>`), for views the code does not own
/// (callback arrays such as Ipopt's, slices of an IndexVector).
template<class A, class B = void>
class ISpan
{
  using traits = index_detail::domain_of<A, B>;
  using T = traits::value;

public:
  using domain_type = traits::domain;
  using index_type = traits::index_type;
  using count_type = traits::count_type;
  using value_type = std::remove_cv_t<T>;
  using size_type = count_type;
  using iterator = std::span<T>::iterator;

  constexpr ISpan() noexcept = default;
  constexpr ISpan(T* ptr, count_type n)
      : m_span_(ptr, index_detail::checked_size(index_detail::raw_of(n)))
  {
  }
  /// From a span (size checked).
  constexpr explicit ISpan(std::span<T> s)
      : m_span_(s)
  {
    index_detail::check_fits(s.size());
  }
  // NOLINTBEGIN(*-explicit-constructor)
  /// From an IndexVector (or ISpan) of the same domain whose elements
  /// convert like `std::span` allows (T -> const T).
  template<class V>
    requires(!std::same_as<std::remove_cvref_t<V>, ISpan>)
      && requires { typename std::remove_cvref_t<V>::domain_type; }
  && std::same_as<typename std::remove_cvref_t<V>::domain_type, domain_type>
      && index_detail::qualification_convertible<
                std::remove_pointer_t<decltype(std::declval<V&>().data())>,
                T>
  constexpr ISpan(V& v) noexcept
      : m_span_(v.std())
  {
  }
  /// Never from a vector / span of another domain (it would otherwise
  /// reach the explicit `std::span` constructor through its span
  /// conversion).
  template<class V>
    requires requires { typename std::remove_cvref_t<V>::domain_type; }
      && (!std::same_as<typename std::remove_cvref_t<V>::domain_type,
                        domain_type>)
  ISpan(V& v) = delete;  // a vector of another index domain
  constexpr operator std::span<T>() const noexcept { return m_span_; }
  // NOLINTEND(*-explicit-constructor)

  [[nodiscard]] constexpr T& operator[](index_type i) const noexcept
  {
    const Index r = index_detail::raw_of(i);
    assert(r >= 0 && std::cmp_less(r, m_span_.size()));
    return m_span_[static_cast<std::size_t>(r)];
  }
  [[nodiscard]] constexpr count_type size() const noexcept
  {
    return index_detail::from_raw<count_type>(
        static_cast<Index>(m_span_.size()));
  }
  [[nodiscard]] constexpr bool empty() const noexcept
  {
    return m_span_.empty();
  }
  [[nodiscard]] constexpr T* data() const noexcept { return m_span_.data(); }
  [[nodiscard]] constexpr iterator begin() const noexcept
  {
    return m_span_.begin();
  }
  [[nodiscard]] constexpr iterator end() const noexcept
  {
    return m_span_.end();
  }
  /// The underlying span, for library calls.
  [[nodiscard]] constexpr std::span<T> std() const noexcept { return m_span_; }

private:
  std::span<T> m_span_ {};
};

template<class A, class B>
constexpr auto IndexVector<A, B>::span() noexcept
{
  if constexpr (traits::raw) {
    return ISpan<T> {*this};
  } else {
    return ISpan<domain_type, T> {*this};
  }
}
template<class A, class B>
constexpr auto IndexVector<A, B>::span() const noexcept
{
  if constexpr (traits::raw) {
    return ISpan<const T> {*this};
  } else {
    return ISpan<domain_type, const T> {*this};
  }
}

template<class T>
ISpan(IndexVector<T>&) -> ISpan<T>;
template<class T>
ISpan(const IndexVector<T>&) -> ISpan<const T>;

/// [0, s.size()) as `Index` values (raw) or domain indices.
template<class A, class B>
[[nodiscard]] constexpr auto indices(ISpan<A, B> s) noexcept
{
  using traits = index_detail::domain_of<A, B>;
  const auto n = index_detail::raw_of(s.size());
  if constexpr (traits::raw) {
    return std::views::iota(Index {0}, n);
  } else {
    return std::views::iota(Index {0}, n)
        | std::views::transform(
               &index_detail::from_raw<typename traits::index_type>);
  }
}

}  // namespace gtlu
