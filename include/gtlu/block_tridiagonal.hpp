// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      block_tridiagonal.hpp
 * @brief     Block-tridiagonal solvers: block Thomas, block cyclic
 *            reduction (threaded) and block Thomas on sparse blocks
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * A = tridiag(L_k, D_k, U_k), k = 0..N−1, blocks of the partition
 * (block row k = rows [part[k], part[k+1])): time-coupled systems
 * (a network over T periods linked by storage / ramp states), an
 * all-at-once DAE window, a radial feeder ordered along its main line,
 * a discretised 1-D transport chain.  The general block path of the
 * sparse LU (`Options::block_partition`) solves such a matrix with no
 * fill already; the solvers here are the dedicated ones:
 *
 * - `BlockTridiagonal` with `TridiagonalMethod::thomas`: block LU by
 *   the Schur complements S_0 = D_0, S_k = D_k − L_k S_{k−1}^-1 U_{k−1},
 *   dense blocks, partial pivoting inside each S_k (G. H. Golub and
 *   C. F. Van Loan, Matrix Computations, 4th ed., §4.5.1 "block
 *   tridiagonal systems").  Monitored per factor: the pivots of S_k
 *   against their row scale, κ1(S_k), the growth max‖S_k‖ / max‖D_k‖,
 *   and the dominance ratio ρ_k = ‖S_k^-1‖∞ (‖L_k‖∞ + ‖U_k‖∞) (all
 *   ρ_k < 1: the recurrence is block diagonally dominant, the case in
 *   which block LU without pivoting across blocks is stable: J. M.
 *   Varah, "On the solution of block-tridiagonal systems arising from
 *   certain finite-difference equations", Math. Comp. 26(120), 1972;
 *   Golub–Van Loan §4.5).  A failure (singular / ill-conditioned S_k
 *   or growth) is reported (`TridiagonalStats::unstable_block`) and,
 *   with `fallback`, the system goes to the general sparse LU
 *   (threshold pivoting across blocks).
 * - `TridiagonalMethod::cyclic_reduction`: block odd-even reduction
 *   (D. Heller, "Some aspects of the cyclic reduction algorithm for
 *   block tridiagonal linear systems", SIAM J. Numer. Anal. 13(4),
 *   1976): every level eliminates every other block row; the rows of a
 *   level are independent, so they run on `threads` workers.  About
 *   twice the flops of Thomas, log2 N levels.  Uniform block sizes.
 * - `SparseBlockTridiagonal`: block Thomas whose D_k are sparse (a
 *   period's network matrix) and whose couplings L_k, U_k touch few rows
 *   / columns (storage, ramps).  Each S_k is factored by gtlu's sparse
 *   LU; its update L_k S_{k−1}^-1 U_{k−1} is dense on the r_L x r_U
 *   coupled rows and columns only (r_U sparse solves per period).  It
 *   pays while r = |coupled columns| stays small next to the period's
 *   size; see the bench for the crossover.
 *
 * Threading: a solver object belongs to one thread; cyclic reduction
 * owns its worker threads (started by `analyze`, joined by the
 * destructor).  No allocation after the first factor (the fallback's
 * sparse LU allocates on its first use).
 */

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

/// True when every entry of `p` lies in a diagonal, sub- or
/// super-diagonal block of `partition` (block starts, n_blocks + 1).
[[nodiscard]] bool is_block_tridiagonal(const Pattern& p,
                                        std::span<const Index> partition);

enum class TridiagonalMethod : std::uint8_t
{
  thomas,
  cyclic_reduction,
};

struct TridiagonalOptions
{
  TridiagonalMethod method {TridiagonalMethod::thomas};
  /// cyclic reduction: worker threads (the caller's thread included)
  int threads {1};
  /// pivot of S_k (Thomas) / of an eliminated block (cyclic reduction):
  /// fails when |pivot| <= tol · its row scale in A
  double pivot_tolerance {1e-12};
  /// largest κ1 of a pivot block before the recurrence is declared
  /// unstable
  double cond_limit {1e12};
  /// largest max‖S_k‖ / max‖D_k‖ (entrywise max) before the recurrence
  /// is declared unstable; 0 = off
  double growth_limit {1e8};
  /// sparse blocks: a row r of S_k with max_j |S_k(r, j)| <= this ·
  /// max_j |a_rj| lost its digits to cancellation in D_k − L_k S_{k−1}^-1
  /// U_{k−1} (the sparse LU's own column-relative pivot test cannot see
  /// it: S_k is small everywhere); the recurrence is then unstable
  double cancellation_limit {1e-10};
  /// on an unstable recurrence, factor with the general sparse LU
  /// (builtin, threshold pivoting, BTF + minimum degree) instead of
  /// failing
  bool fallback {true};
};

struct TridiagonalStats
{
  std::int32_t factors {0};
  std::int32_t solves {0};
  /// the last factor: 1 when it went to the general sparse LU, and the
  /// count over all factors
  std::int32_t last_fallback {0};
  std::int32_t fallbacks {0};
  /// block row where the recurrence failed (-1 none) and its status
  Index unstable_block {-1};
  Status unstable_status {Status::ok};
  /// max_k ρ_k = ‖S_k^-1‖∞ (‖L_k‖∞ + ‖U_k‖∞) (Thomas, dense / sparse
  /// with dense blocks; -1 not computed): < 1 certifies block diagonal
  /// dominance of the recurrence
  double max_dominance {-1.0};
  /// max |S| / max |D| over the pivot blocks, the largest κ1 of a pivot
  /// block
  double growth {-1.0};
  double max_block_cond {-1.0};
  /// sparse blocks: the largest coupling rank r (columns of U_k)
  Index max_coupling_rank {0};
};

/// Dense-block tridiagonal solver (Thomas or cyclic reduction).
class BlockTridiagonal
{
public:
  /// `invalid` when `p` is not block tridiagonal for `partition`, or
  /// cyclic reduction is asked for with non-uniform blocks.
  [[nodiscard]] static Expected<std::unique_ptr<BlockTridiagonal>> analyze(
      const Pattern& p,
      std::vector<Index> partition,
      const TridiagonalOptions& opts = {});

  BlockTridiagonal(const BlockTridiagonal&) = delete;
  BlockTridiagonal& operator=(const BlockTridiagonal&) = delete;
  BlockTridiagonal(BlockTridiagonal&&) = delete;
  BlockTridiagonal& operator=(BlockTridiagonal&&) = delete;
  ~BlockTridiagonal();

  /// Factor A = `values` (the pattern's CSC order).
  [[nodiscard]] Expected<> factor(std::span<const double> values);
  /// Solve A x = rhs in place on the last factor.
  [[nodiscard]] Expected<> solve(std::span<double> rhs);

  [[nodiscard]] const TridiagonalStats& stats() const noexcept;
  [[nodiscard]] std::size_t memory_bytes() const noexcept;

  struct Impl;

private:
  explicit BlockTridiagonal(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> m_impl_;
};

/// Block Thomas on sparse blocks (see the file comment).
class SparseBlockTridiagonal
{
public:
  [[nodiscard]] static Expected<std::unique_ptr<SparseBlockTridiagonal>>
  analyze(const Pattern& p,
          std::vector<Index> partition,
          const TridiagonalOptions& opts = {});

  SparseBlockTridiagonal(const SparseBlockTridiagonal&) = delete;
  SparseBlockTridiagonal& operator=(const SparseBlockTridiagonal&) = delete;
  SparseBlockTridiagonal(SparseBlockTridiagonal&&) = delete;
  SparseBlockTridiagonal& operator=(SparseBlockTridiagonal&&) = delete;
  ~SparseBlockTridiagonal();

  [[nodiscard]] Expected<> factor(std::span<const double> values);
  [[nodiscard]] Expected<> solve(std::span<double> rhs);
  [[nodiscard]] const TridiagonalStats& stats() const noexcept;
  [[nodiscard]] std::size_t memory_bytes() const noexcept;

  struct Impl;

private:
  explicit SparseBlockTridiagonal(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> m_impl_;
};

}  // namespace gtlu
