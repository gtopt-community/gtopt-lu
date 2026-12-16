// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      strict_index.hpp
 * @brief     Strict, domain-tagged int32 indices: Idx, Count, MaybeIdx
 * @date      Thu Dec  3 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * The AC / sparse LU code works with many int32 index domains at once
 * (LU row vs LU column, CSC slot vs entry ordinal, Network bus vs
 * reached position, Newton unknown vs equation, ...), all bare `int`
 * until now.  `Idx<Tag>` makes the domain part of the type:
 *
 * - `Idx<Tag>`: a position in one domain.  Built only explicitly from an
 *   `Index` (exactly `Index`: no silent narrowing from `std::size_t` or
 *   `long`); no implicit conversion to anything; constructing from or
 *   comparing with another domain does not compile.  `value_of()` and
 *   `pos()` are the only ways out.  Offsets go through `Count<Tag>`.
 * - `Count<Tag>`: a size or an offset in one domain.
 * - `MaybeIdx<Tag>`: an optional `Idx<Tag>`, int32 with -1 for "none"
 *   inside (the size of today's `-1` sentinels).
 * - `narrow_idx<Tag>(std::size_t)` / `narrow_count<Tag>`: the one
 *   checked `std::size_t -> Idx` narrowing.
 *
 * Unlike `StrongIndexType` (strong_type.hpp), these never decay to int.
 * `IndexVector<D, T>` (index_vector.hpp) is the matching container.
 */

#pragma once

#include <cassert>
#include <compare>
#include <concepts>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

#include <gtlu/index_type.hpp>

namespace gtlu
{

/// The tag of the untyped (raw `Index`) domain: `IndexVector<T>`.
struct RawTag
{
};

template<class Tag>
class Count;

/// A position in the domain `Tag` (see the file comment).
template<class Tag>
class Idx
{
public:
  using tag_type = Tag;
  using difference_type = Index;

  constexpr Idx() noexcept = default;
  /// Exactly an `Index`: `Idx<T> {sz}` with a `std::size_t` does not
  /// compile (use `narrow_idx`).
  template<std::same_as<Index> I>
  constexpr explicit Idx(I v) noexcept
      : m_v_(v)
  {
  }
  template<class Other>
    requires(!std::same_as<Other, Tag>)
  Idx(Idx<Other>) = delete;  // an index of another domain

  [[nodiscard]] constexpr Index value_of() const noexcept { return m_v_; }
  /// The position as a `std::size_t` (debug-checked non-negative).
  [[nodiscard]] constexpr std::size_t pos() const noexcept
  {
    assert(m_v_ >= 0);
    return static_cast<std::size_t>(m_v_);
  }

  constexpr Idx& operator++() noexcept
  {
    ++m_v_;
    return *this;
  }
  constexpr Idx operator++(int) noexcept
  {
    const Idx old = *this;
    ++m_v_;
    return old;
  }
  [[nodiscard]] constexpr Idx next() const noexcept { return Idx {m_v_ + 1}; }

  [[nodiscard]] friend constexpr bool operator==(Idx, Idx) noexcept = default;
  [[nodiscard]] friend constexpr auto operator<=>(Idx, Idx) noexcept = default;
  template<class Other>
    requires(!std::same_as<Other, Tag>)
  friend bool operator==(Idx, Idx<Other>) = delete;  // another domain
  template<class Other>
    requires(!std::same_as<Other, Tag>)
  friend auto operator<=>(Idx, Idx<Other>) = delete;  // another domain

  [[nodiscard]] friend constexpr Idx operator+(Idx i, Count<Tag> n) noexcept
  {
    return Idx {i.m_v_ + n.value_of()};
  }
  [[nodiscard]] friend constexpr Count<Tag> operator-(Idx a, Idx b) noexcept
  {
    return Count<Tag> {a.m_v_ - b.m_v_};
  }

private:
  Index m_v_ {0};
};

/// A size or an offset in the domain `Tag`.
template<class Tag>
class Count
{
public:
  using tag_type = Tag;

  constexpr Count() noexcept = default;
  template<std::same_as<Index> I>
  constexpr explicit Count(I v) noexcept
      : m_v_(v)
  {
  }
  template<class Other>
    requires(!std::same_as<Other, Tag>)
  Count(Count<Other>) = delete;  // a count of another domain

  [[nodiscard]] constexpr Index value_of() const noexcept { return m_v_; }
  /// The count as a `std::size_t` (debug-checked non-negative).
  [[nodiscard]] constexpr std::size_t size() const noexcept
  {
    assert(m_v_ >= 0);
    return static_cast<std::size_t>(m_v_);
  }
  /// One past the last position: [Idx {0}, end()).
  [[nodiscard]] constexpr Idx<Tag> end() const noexcept
  {
    return Idx<Tag> {m_v_};
  }

  [[nodiscard]] friend constexpr bool operator==(Count,
                                                 Count) noexcept = default;
  [[nodiscard]] friend constexpr auto operator<=>(Count,
                                                  Count) noexcept = default;
  [[nodiscard]] friend constexpr bool operator<(Idx<Tag> i, Count n) noexcept
  {
    return i.value_of() < n.m_v_;
  }
  [[nodiscard]] friend constexpr Count operator+(Count a, Count b) noexcept
  {
    return Count {a.m_v_ + b.m_v_};
  }

private:
  Index m_v_ {0};
};

/// An optional `Idx<Tag>`: int32 with -1 for "none".
template<class Tag>
class MaybeIdx
{
public:
  using tag_type = Tag;

  constexpr MaybeIdx() noexcept = default;
  // NOLINTBEGIN(*-explicit-constructor): implicit like std::optional
  constexpr MaybeIdx(std::nullopt_t /*none*/) noexcept {}
  constexpr MaybeIdx(Idx<Tag> i) noexcept
      : m_v_(i.value_of())
  {
    assert(m_v_ >= 0);
  }
  // NOLINTEND(*-explicit-constructor)
  template<class Other>
    requires(!std::same_as<Other, Tag>)
  MaybeIdx(Idx<Other>) = delete;  // an index of another domain

  /// From a raw value whose -1 (any negative) means "none": the ABI and
  /// C-library edges.
  [[nodiscard]] static constexpr MaybeIdx from_raw(Index v) noexcept
  {
    return v < 0 ? MaybeIdx {} : MaybeIdx {Idx<Tag> {v}};
  }

  [[nodiscard]] constexpr bool has_value() const noexcept { return m_v_ >= 0; }
  [[nodiscard]] constexpr explicit operator bool() const noexcept
  {
    return has_value();
  }
  /// The index (debug-checked present).
  [[nodiscard]] constexpr Idx<Tag> value() const noexcept
  {
    assert(has_value());
    return Idx<Tag> {m_v_};
  }
  [[nodiscard]] constexpr std::optional<Idx<Tag>> opt() const noexcept
  {
    return has_value() ? std::optional {Idx<Tag> {m_v_}} : std::nullopt;
  }
  /// The raw value, -1 for "none" (messages, ABI edges).
  [[nodiscard]] constexpr Index value_of() const noexcept { return m_v_; }

  [[nodiscard]] friend constexpr bool operator==(MaybeIdx,
                                                 MaybeIdx) noexcept = default;

private:
  Index m_v_ {-1};
};

/// `n` as an `Idx<Tag>`, or `std::length_error` when it exceeds
/// INT32_MAX: the one checked `std::size_t -> Idx` narrowing.
template<class Tag>
[[nodiscard]] constexpr Idx<Tag> narrow_idx(std::size_t n)
{
  if (std::cmp_greater(n, std::numeric_limits<Index>::max())) {
    throw std::length_error("narrow_idx: value above INT32_MAX");
  }
  return Idx<Tag> {static_cast<Index>(n)};
}

/// `n` as a `Count<Tag>`, checked like `narrow_idx`.
template<class Tag>
[[nodiscard]] constexpr Count<Tag> narrow_count(std::size_t n)
{
  return Count<Tag> {narrow_idx<Tag>(n).value_of()};
}

}  // namespace gtlu
