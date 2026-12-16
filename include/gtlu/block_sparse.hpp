// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      block_sparse.hpp
 * @brief     Block-sparse (BSR) input of the builtin sparse LU and block
 *            structure detection
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Matrices whose nonzeros come in dense b x b blocks (three-phase
 * Y_abc, polar AC Jacobians, machine blocks of a DAE) are factored by
 * the builtin backend's block path (`Options::block_size`,
 * `Options::block_partition`, see sparse_lu.hpp).  This header adds:
 *
 * - `BlockPattern`, a block compressed sparse column (BSR / BCSC)
 *   pattern, its scalar expansion with the value map, and an `analyze`
 *   that declares the block size itself;
 * - `detect_block_size`, which finds the largest b whose blocks the
 *   scalar pattern fills (auto-detection from the pattern);
 * - `quotient_pattern`, the block graph of a scalar pattern.
 *
 * The scalar `Numeric` API is unchanged: values stay in the scalar CSC
 * order of the expanded pattern.
 */

#pragma once

#include <span>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

/// Square block pattern: nb x nb blocks of b x b scalars, in block CSC
/// form (`col_ptr` nb + 1 offsets, `row_idx` the block rows, strictly
/// increasing per block column).  The block values are stored block by
/// block in that order, each block row-major: value v of block q at
/// (r, c) is `values[q·b² + r·b + c]`.
struct BlockPattern
{
  Index nb {0};
  Index b {0};
  IndexVector<Index> col_ptr {};
  IndexVector<Index> row_idx {};

  [[nodiscard]] Index nnzb() const noexcept { return row_idx.size(); }
  [[nodiscard]] Index n() const noexcept { return nb * b; }
  [[nodiscard]] bool operator==(const BlockPattern&) const = default;
};

/// The scalar CSC pattern of `bp` (every block entry present, explicit
/// zeros included) and `slot[v]`, the CSC slot of BSR value v
/// (nnzb · b² entries): `csc[slot[v]] = bsr[v]` assembles the scalar
/// values.  A malformed block pattern (b < 1, a block row outside
/// [0, nb), unsorted, n past INT32_MAX) gives an empty `col_ptr`
/// (`analyze` -> `invalid`) and an empty slot map.
[[nodiscard]] Pattern expand(const BlockPattern& bp, IndexVector<Index>& slot);

/// `analyze(backend, expand(bp), opts)` with `opts.block_size = bp.b`
/// when the caller left both `block_size` and `block_partition` unset
/// (the declared block structure turns the block path on; b = 1 leaves
/// the scalar path).
[[nodiscard]] Expected<SymbolicPtr> analyze(Backend backend,
                                            const BlockPattern& bp,
                                            Options opts = {});

/// The largest b of `candidates` (default 8, 6, 4, 3, 2) that divides n
/// and whose b x b blocks of rows / columns [k·b, (k+1)·b) are each
/// either absent or at least `min_density` full (1 = every touched
/// block dense), and 1 when none is.  O(nnz) per candidate.
[[nodiscard]] Index detect_block_size(const Pattern& p,
                                      std::span<const Index> candidates = {},
                                      double min_density = 1.0);

/// The quotient (block) graph of `p` for the block starts `partition`
/// (n_blocks + 1 entries, 0 first, n last): block (I, J) present when
/// any scalar entry is.  Empty `col_ptr` when the partition does not
/// fit p.
[[nodiscard]] Pattern quotient_pattern(const Pattern& p,
                                       std::span<const Index> partition);

/// The scalar symmetric permutation the block path uses for `p` and
/// `partition`: the fill-reducing `ordering` of the quotient graph with
/// the diagonal blocks kept (Tarjan's BTF, then minimum degree inside
/// its blocks), expanded block by block.  perm[k] = row / column of A at
/// position k.  Empty when the partition does not fit or a diagonal block
/// is structurally absent.  For callers that run a scalar static-order
/// LU on the same structure (P A P^T), or compare against the block
/// path on equal fill.
[[nodiscard]] std::vector<Index> block_fill_order(
    const Pattern& p,
    std::span<const Index> partition,
    Ordering ordering = Ordering::btf_md);

/// 0, b, 2b, ..., n (b must divide n; empty otherwise).
[[nodiscard]] std::vector<Index> uniform_partition(Index n, Index b);

}  // namespace gtlu
