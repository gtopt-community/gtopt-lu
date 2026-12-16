// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_lu_block.hpp
 * @brief     Internal: the block path of the builtin sparse LU
 *            (`Options::block_size` / `Options::block_partition`)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Private to the library (src/): the builtin backend (sparse_lu.cpp)
 * holds one `BlockSymbolic` in its symbolic object and one
 * `BlockNumeric` in each numeric object when the caller declares a
 * block structure.  See sparse_lu_block.cpp for the method and the
 * literature.
 */

#pragma once

#include <cstddef>
#include <span>

#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>

namespace gtlu::detail
{

/// The analysis of the block path, immutable after `block_analyze`
/// (shared read-only by every thread's numeric object).  Block indices
/// I, J, K are positions of the block order (the fill-reducing order of
/// the quotient graph); a block's scalars keep their relative order.
struct BlockSymbolic
{
  Index n {0};  ///< scalar dimension
  Index nb {0};  ///< number of blocks
  Index b {0};  ///< the common block size, 0 when the sizes vary
  Index b_max {0};  ///< largest block
  /// block I -> its first scalar position in the permuted order (nb + 1)
  IndexVector<Index> off {};
  /// permuted scalar position -> row / column of A (symmetric: the
  /// diagonal blocks of A stay the pivot blocks)
  IndexVector<Index> scal {};
  /// block order -> block of the caller's partition
  IndexVector<Index> perm {};
  /// the quotient structure in block order: a_ptr / a_col (block CSR of
  /// A), l_ptr / l_col and u_ptr / u_col (block row patterns of L and U)
  BuiltinRows rows {};
  /// A entry t of `rows` (block CSR position) -> its scalars
  /// [ent_ptr[t], ent_ptr[t+1]): the CSC slot and the offset inside the
  /// dense row-major block (r · size(J) + c), and its row r
  IndexVector<Index> ent_ptr {}, ent_slot {}, ent_off {}, ent_row {};
  /// value offsets of the L / U blocks (one per block entry, + 1) and of
  /// the diagonal inverses (nb + 1)
  IndexVector<Index> l_off {}, u_off {}, d_off {};
  /// the largest dense block row (workspace of one row of the factor)
  Index w_max {0};
  /// quotient BTF blocks (stats)
  Index btf_blocks {0};
  Index btf_largest {0};
};

/// The per-thread block factors and workspaces: every array is sized by
/// `block_create`, nothing is allocated by a factor or a solve.
struct BlockNumeric
{
  /// L blocks (unit block lower, L_IK = W_IK D_K^-1), U blocks (the
  /// block rows right of the diagonal) and the explicit inverses of the
  /// pivot blocks, all row-major
  IndexVector<double> lv {}, uv {}, dinv {};
  /// one dense block row, the permuted rhs, one block's LU scratch and
  /// its row scales / maxima
  IndexVector<double> w {}, t {}, lu {}, amax {}, umax {};
  IndexVector<Index> wpos {}, piv {};
  double tol {1e-12};
  bool relative {true};
  double growth_limit {0.0};
  double cond_limit {1e10};
  /// stats of the last factor: element growth (as the scalar path),
  /// min / max |pivot| inside the dense blocks, the largest 1-norm
  /// condition number of a pivot block, the failing block (block order,
  /// -1 none) and why
  double growth {-1.0};
  double row_growth {-1.0};
  Index row_growth_row {-1};
  double pivot_ratio {-1.0};
  double max_block_cond {-1.0};
  Index fail_block {-1};
};

/// Analysis of the block path of `p` for `opts` (`block_size` > 1 or a
/// `block_partition`, validated by the caller).  `ok`; `singular` with
/// `index` a scalar column when a diagonal block is structurally absent
/// (the caller then takes the scalar threshold path); `invalid` when the
/// partition does not fit p; `out_of_memory` / `failed`.  `fallback`
/// receives the scalar column pre-order of the threshold fallback: the
/// block order expanded, diagonal preferred (O(n), no scalar analysis).
[[nodiscard]] Status block_analyze(const Pattern& p,
                                   const Options& opts,
                                   BlockSymbolic& s,
                                   ColumnOrder& fallback,
                                   Index& index) noexcept;

/// Size every array of `f` for `s` (the only allocation of the path).
[[nodiscard]] Status block_create(const BlockSymbolic& s,
                                  const Options& opts,
                                  BlockNumeric& f) noexcept;

/// The block LU of A = `values` (CSC slots of the pattern).  `ok`;
/// `singular` / `tiny_pivot` (a pivot block failing its pivot test, or
/// its condition number above `block_cond_limit`), `growth`,
/// `invalid_value` (a NaN / Inf in A) with `index` the scalar column of
/// A where it showed.
[[nodiscard]] Status block_factor(const BlockSymbolic& s,
                                  BlockNumeric& f,
                                  const double* values,
                                  Index& index) noexcept;

/// A x = b / A^T x = b in place on the factors of the last good factor.
void block_solve(const BlockSymbolic& s, BlockNumeric& f, double* b) noexcept;
void block_solve_transpose(const BlockSymbolic& s,
                           BlockNumeric& f,
                           double* b) noexcept;

[[nodiscard]] std::size_t block_symbolic_bytes(const BlockSymbolic& s) noexcept;
[[nodiscard]] std::size_t block_numeric_bytes(const BlockNumeric& f) noexcept;
/// scalars stored in L, U and the pivot blocks
[[nodiscard]] std::size_t block_fill(const BlockNumeric& f) noexcept;

/// `column_order` with the diagonal as the matching (sparse_lu_pivoting
/// .cpp): a symmetric permutation, so the diagonal entries stay pivots.
/// `singular` with `index` the column when a diagonal entry is absent.
[[nodiscard]] Status column_order_diagonal(const Pattern& p,
                                           Ordering ordering,
                                           ColumnOrder& out,
                                           Index& index) noexcept;

}  // namespace gtlu::detail
