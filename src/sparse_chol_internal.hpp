// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_chol_internal.hpp
 * @brief     The data of the symmetric factorisations shared by
 *            sparse_chol.cpp and sparse_ldlt_pivot.cpp (private)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <gtlu/sparse_chol.hpp>

namespace gtlu::chol
{

/// Roundoff floor of every pivot test, whatever `pivot_tolerance` is
/// (as the LU's `detail::k_pivot_roundoff`): a pivot with |d| <=
/// k_roundoff · m, m the largest partial sum it was accumulated through
/// (|a_kk| and every |a_kk − Σ ...| along the way: each term is within a
/// factor 2 of it), is cancellation noise, not a pivot.  c · eps with
/// c = 1e3 (2.2e-13).  `pivot_tolerance` = 0 then means "no tolerance
/// above roundoff".  A 2x2 block: |det| <= k_roundoff · max(|a c|, b²).
inline constexpr double k_roundoff =
    1e3 * std::numeric_limits<double>::epsilon();

/// An `Error` with the message "sparse Cholesky: <what> at column <col>"
/// (col the column of A in the caller's order, -1 none).
[[nodiscard]] Error make_chol_error(Status s, Index col, std::string what);

struct Symbolic::Data
{
  Pattern pattern {};
  Options opts {};
  Index n {0};
  std::vector<Index> perm {};  ///< new -> old
  std::vector<Index> pinv {};  ///< old -> new
  /// C = P A P^T, upper triangle by columns: rows ci[cp[k]..cp[k+1]) of
  /// column k (ascending, <= k), each from CSC slot csrc[] of A
  std::vector<Index> cp {}, ci {}, csrc {};
  std::vector<Index> parent {};  ///< etree of C
  std::vector<Index> colcount {};  ///< nnz of column k of L, diagonal in
  std::vector<Index> lp {}, li {};  ///< pattern of L (CSC, diagonal first)
  std::vector<Index> rp {}, rj {};  ///< row patterns of L (strict, asc.)
  Index dense {0};
  double flops {0.0};
  SymmetricPivoting pivoting {SymmetricPivoting::none};  ///< resolved
  /// fundamental supernodes: snode[k] the id of node k's supernode;
  /// snode_first[s] its first node, snode_parent[s] the parent
  /// supernode (-1 at a root)
  std::vector<Index> snode {}, snode_first {}, snode_parent {};
  Index nsnodes {0};
  /// symmetric pivoting: C = P A P^T with BOTH triangles by columns,
  /// with the source slots
  std::vector<Index> fcp {}, fci {}, fsrc {};
};

/// The dynamic L D L^T of the symmetric pivoting: L by columns in pivot
/// order (row indices in the P A P^T numbering), every slot linked into
/// the list of its row, and the 1x1 / 2x2 blocks of D.
struct Numeric::Pivoted
{
  std::vector<Index> piv {};  ///< position -> node pivoted there
  std::vector<std::uint8_t> blk {};  ///< 1: 1x1, 2/3: first/second of 2x2
  std::vector<double> d1 {};  ///< diagonal of D per position
  std::vector<double> doff {};  ///< D(p, p+1) at the first of a 2x2
  std::vector<double> dinv1 {}, dinvoff {};  ///< the inverse blocks
  std::vector<Index> colstart {};  ///< L(:, p) = slots [colstart[p], [p+1])
  std::vector<Index> li {};  ///< row (P A P^T numbering) per slot
  std::vector<double> lx {};
  std::vector<Index> colpos {};  ///< pivot position of each slot's column
  std::vector<Index> rownext {};  ///< next slot of the same row
  std::vector<Index> rowhead {};  ///< first slot of each row
  // workspaces (size n), all zero / -1 between calls
  std::vector<double> x1 {}, x2 {}, rowval {};
  std::vector<Index> pat1 {}, pat2 {};
  std::vector<Index> mark1 {}, mark2 {}, blkmark {};
  Index stamp {0};
  std::vector<std::uint8_t> pending {};
  std::vector<Index> qnext {}, qprev {};  ///< the queue of pending nodes
  std::vector<Index> cur_snode {};  ///< window of each pending node
  std::vector<double> w {};  ///< solve workspace

  [[nodiscard]] std::size_t bytes() const noexcept;
};

}  // namespace gtlu::chol
