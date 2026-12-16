// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      rect_pattern.hpp
 * @brief     Rectangular (m x n) sparsity patterns, their builder and the
 *            column orderings / column elimination tree shared by the
 *            sparse QR and the rectangular LU
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * The square `Pattern` of sparse_lu.hpp is the n x n special case; the
 * least-squares, minimum-norm, rank and basis-selection code works on
 * m x n patterns with m > n (tall), m < n (wide) or m == n.
 */

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

#include <gtlu/index_type.hpp>
#include <gtlu/index_vector.hpp>
#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

/// An m x n sparsity pattern in compressed sparse column form, the same
/// rules as `Pattern` with two dimensions: `col_ptr` of size n + 1,
/// col_ptr[0] == 0, col_ptr[n] == nnz, non-decreasing; rows in [0, m)
/// strictly increasing within a column.  Values are indexed by CSC slot.
struct RectPattern
{
  Index m {0};
  Index n {0};
  IndexVector<Index> col_ptr {};
  IndexVector<Index> row_idx {};

  [[nodiscard]] Index nnz() const noexcept { return row_idx.size(); }
  [[nodiscard]] bool operator==(const RectPattern&) const = default;
};

/// O(m + n + nnz) check of every rule above (no allocation).  The
/// message names the first violated rule; empty when valid.
[[nodiscard]] Expected<> validate(const RectPattern& p);

/// The square `Pattern` as an n x n `RectPattern` (a copy).
[[nodiscard]] RectPattern to_rect(const Pattern& p);

/// The pattern of A^T and `map[q]`, the slot in A^T of the entry in slot
/// q of A (so `values_t[map[q]] = values[q]`).  `p` must be valid.
[[nodiscard]] RectPattern transpose(const RectPattern& p,
                                    IndexVector<Index>& map);

/// Builds a `RectPattern` from (row, col) entries in assembly order
/// (duplicates allowed, summed by the caller through the slot map, as
/// `PatternBuilder`).  An entry outside [0, m) x [0, n) or a negative
/// dimension builds no CSC (empty `col_ptr`: `validate` fails) and every
/// slot is -1.
class RectPatternBuilder
{
public:
  RectPatternBuilder(Index m, Index n)
      : m_m_(m)
      , m_n_(n)
  {
  }
  /// The entry's ordinal (its key in the slot map).  Allocates.
  Index add(Index row, Index col)
  {
    return m_entries_.push_back({
        .row = row,
        .col = col,
    });
  }
  [[nodiscard]] Index size() const noexcept { return m_entries_.size(); }
  /// The pattern and `slot[k]`, the CSC slot of the k-th `add`.
  [[nodiscard]] RectPattern finish(IndexVector<Index>& slot) const;

private:
  Index m_m_;
  Index m_n_;
  IndexVector<detail::RawEntry> m_entries_;
};

/// The column pre-orders of the QR and the rectangular LU.
enum class ColumnOrdering : std::uint8_t
{
  natural,  ///< the caller's column order
  /// a column approximate minimum-degree order of the pattern of A^T A,
  /// computed from the row cliques of A without forming A^T A (written
  /// from Davis, Gilbert, Larimore and Ng, "A column approximate minimum
  /// degree ordering algorithm", ACM TOMS 30(3), 2004: quotient graph of
  /// rows as elements, approximate external degrees, aggressive element
  /// absorption, optional supercolumns (columns of identical element
  /// lists, eliminated together), dense rows ignored and dense columns ordered
  /// last), then a postorder of the column elimination tree
  colamd,
};

/// "natural", "colamd".
[[nodiscard]] std::string_view column_ordering_name(ColumnOrdering o) noexcept;
/// By name (ASCII case-insensitive), or nullopt.
[[nodiscard]] std::optional<ColumnOrdering> parse_column_ordering(
    std::string_view name) noexcept;

struct ColamdOptions
{
  /// A row with more than max(16, dense_row · sqrt(n)) entries is left
  /// out of the ordering (it would make A^T A dense); < 0: none is.
  double dense_row {10.0};
  /// A column with more than max(16, dense_col · sqrt(min(m, n)))
  /// entries (after the dense rows are dropped) is ordered last; < 0:
  /// none is.
  double dense_col {10.0};
  /// Merge indistinguishable columns (identical element lists in the
  /// quotient graph, found by hashing, at the start and after every
  /// pivot) into supercolumns, which are scored once and eliminated
  /// together (mass elimination); false: one column at a time.  Off by
  /// default: on the real T2 cases (102 to 1200 columns) the hashing
  /// costs more than it saves (colamd 1.22x slower, median of 48), and
  /// the cases have few indistinguishable columns.
  bool supercolumns {false};

  [[nodiscard]] bool operator==(const ColamdOptions&) const = default;
};

/// The colamd column order of `p` (valid): `perm[k]` = the column of A
/// placed k-th.  Postordered by its column elimination tree.
[[nodiscard]] IndexVector<Index> colamd_order(const RectPattern& p,
                                              const ColamdOptions& o = {});

/// The column elimination tree of A Q (the elimination tree of
/// Q^T A^T A Q, computed from the rows of A, Liu's algorithm with path
/// compression; Liu, "The role of elimination trees in sparse
/// factorization", SIMAX 11(1), 1990): parent[k] in (k, n) or -1 for a
/// root.  `perm` empty = natural.
[[nodiscard]] IndexVector<Index> column_etree(const RectPattern& p,
                                              std::span<const Index> perm);

/// A postorder of a forest given by `parent` (children visited in
/// increasing order): post[t] = the node visited t-th.
[[nodiscard]] IndexVector<Index> tree_postorder(std::span<const Index> parent);

}  // namespace gtlu
