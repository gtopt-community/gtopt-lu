// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      multi_rhs.hpp
 * @brief     Solves with many right-hand sides on one LU factorisation
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Power-system workloads solve one matrix for many right-hand sides:
 * PTDF / LODF columns (B x = e_k), N-1 screening, SDDP apertures (one
 * LP basis, many RHS), the blocks of an AC check.  A `MultiSolver` reads
 * the factors of a builtin `Numeric` (never writes them) and
 *
 * - solves a dense block of k right-hand sides (column major) with one
 *   traversal of L and U per block of `block_size` columns: the inner
 *   loop runs over the columns of the block on a row-major workspace,
 *   so it is contiguous and vectorises; per column the operations are
 *   those of `Numeric::solve` in the same order, so the result is the
 *   same bit for bit (`solve_transpose`: the same up to the sign of a
 *   zero and to 0 · Inf, which `Numeric::solve_transpose` skips);
 * - solves sparse right-hand sides (unit vectors e_k, branch incidence
 *   vectors e_f − e_t) by the union of their reaches in the graph of L
 *   (Gilbert and Peierls, "Sparse partial pivoting in time proportional
 *   to arithmetic operations", SIAM J. Sci. Stat. Comput. 9(5), 1988):
 *   the forward sweep visits only the rows a block can reach;
 * - returns selected entries of op(A)^-1 B: the backward sweep runs only
 *   on the rows the requested entries depend on (the closure of those
 *   rows in the graph of U), the partial solution of Amestoy, Duff,
 *   L'Excellent and Rouet, "Parallel computation of entries of A^-1",
 *   SIAM J. Sci. Comput. 37(2), 2015, and of the sparse vector methods
 *   of Tinney, Brandwajn and Chan, IEEE PAS-104(2), 1985.  A PTDF row
 *   set needs the voltage angles at the monitored branches' ends only;
 * - refines a block (one residual and one correction per column and
 *   step, judged by the Oettli–Prager backward error as
 *   `Numeric::solve(values, rhs)` does).
 *
 * Threads: blocks of right-hand sides may run in parallel, up to
 * `MultiSolveOptions::max_threads` lanes (default 1: the caller's
 * thread only), on a caller-supplied `LaneExecutor` or on a small pool of
 * jthreads the solver owns.  Each lane has its own workspace; the factor
 * is only read.  A `MultiSolver` itself is one thread's object (its
 * calls are not reentrant); several MultiSolvers on one `Numeric` may
 * run concurrently as long as nobody refactors it.
 *
 * Allocation: workspaces are sized by the first call of each kind and
 * reused; a later call of the same or a smaller size allocates nothing
 * (the internal pool is created once).  A refactor of the Numeric makes
 * the next call rebuild the solver's index maps (one O(n + nnz(L))
 * pass).
 *
 * Backends: the builtin LU without 2x2 block pivots (the others return
 * `Status::unavailable`).
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

struct LowRankOptions;
class LowRankUpdate;
struct DcBranch;

namespace detail
{
struct MrhsPlan;
struct MrhsLane;
class LanePool;
}  // namespace detail

/// A caller's parallel executor: `run(self, lanes, fn, ctx)` must call
/// `fn(ctx, lane)` exactly once for every lane in [0, lanes), on any
/// threads, concurrently or not, and return when all calls have
/// returned.  `fn` never throws.  An adapter for a work pool (gtopt's
/// WorkPool, oneTBB, ...) is a few lines.  Not the parallel factor's
/// `gtlu::Executor` (<gtlu/executor.hpp>, an abstract bulk-job pool).
struct LaneExecutor
{
  using LaneFn = void (*)(void* ctx, std::size_t lane) noexcept;
  void (*run)(void* self, std::size_t lanes, LaneFn fn, void* ctx) {nullptr};
  void* self {nullptr};
};

struct MultiSolveOptions
{
  /// Right-hand sides per traversal of the factors: 1, 2, 4, 8, 16 or 32
  /// (another value is rounded down to one of these); 0 = auto, by
  /// measurement (README "Multi-RHS speed"): the widest whose n x width
  /// workspace fits in 512 KiB — A: 16, 8 or 4; A^T: 32, 8 or 4.
  Index block_size {0};
  /// The most lanes a call uses (the caller's thread included): 1 =
  /// single threaded (default).  Capped by the number of blocks and by
  /// std::thread::hardware_concurrency(); never more threads than this.
  int max_threads {1};
  /// Runs the lanes when set; otherwise lanes > 1 use the solver's own
  /// pool of max_threads − 1 jthreads (created at the first parallel
  /// call, joined by the destructor).
  LaneExecutor executor {};
  /// `solve_refined`: at most this many corrections per column (>= 0)
  /// and the backward-error target (as `Options::refine_tol`).
  std::int32_t refine_max_iter {3};
  double refine_tol {4.0 * std::numeric_limits<double>::epsilon()};
};

/// Right-hand sides compressed by column: column c has the rows
/// row_idx[col_ptr[c] .. col_ptr[c+1]) (rows of op(A)'s right-hand side,
/// the caller's order) with `values` (empty: every value 1, so one entry
/// per column is the unit vector e_row).  Duplicates are summed.
struct SparseColumns
{
  Index cols {0};
  std::span<const Index> col_ptr {};
  std::span<const Index> row_idx {};
  std::span<const double> values {};
};

/// Per-column result of `MultiSolver::solve_refined`.
struct RefineSummary
{
  std::int32_t columns_refined {0};  ///< columns with >= 1 kept correction
  std::int32_t corrections {0};  ///< kept corrections over all columns
  double max_berr_initial {0.0};  ///< worst berr of the plain solves
  double max_berr {0.0};  ///< worst berr returned
};

class MultiSolver
{
public:
  /// Reads `lu`'s factors; `lu` must outlive the solver.  A call after
  /// `lu` was refactored uses the new factors (the index maps are
  /// rebuilt); one on an unfactored `lu`, another backend or factors
  /// with 2x2 block pivots fails (`invalid` / `unavailable`).
  explicit MultiSolver(const Numeric& lu, MultiSolveOptions opts = {});
  ~MultiSolver();
  MultiSolver(const MultiSolver&) = delete;
  MultiSolver& operator=(const MultiSolver&) = delete;
  MultiSolver(MultiSolver&&) noexcept;
  MultiSolver& operator=(MultiSolver&&) noexcept;

  /// A X = B in place: `b` holds k columns of n, column c at
  /// b[c · ld .. c · ld + n), ld >= n (0 = n).
  [[nodiscard]] Expected<> solve(std::span<double> b, Index k, Index ld = 0);
  /// A^T X = B in place, same layout.
  [[nodiscard]] Expected<> solve_transpose(std::span<double> b,
                                           Index k,
                                           Index ld = 0);
  /// op(A) X = B in place with iterative refinement against A = `values`
  /// (the pattern's CSC order): per column at most `refine_max_iter`
  /// corrections, each kept only when it lowers the componentwise
  /// backward error (Oettli–Prager), stopping when berr <= refine_tol or
  /// when it is not halved — `Numeric::solve(values, rhs)` per column.
  /// `berr` (optional, k entries) receives each column's final berr.
  [[nodiscard]] Expected<RefineSummary> solve_refined(
      std::span<const double> values,
      std::span<double> b,
      Index k,
      Index ld = 0,
      bool transpose = false,
      std::span<double> berr = {});
  /// X = op(A)^-1 B for sparse B (`rhs.cols` columns), into the dense
  /// column-major `x` (leading dimension ld, 0 = n).  The forward sweep
  /// visits the union reach of each block only.
  [[nodiscard]] Expected<> solve_sparse(const SparseColumns& rhs,
                                        std::span<double> x,
                                        Index ld = 0,
                                        bool transpose = false);
  /// out(w, c) = (op(A)^-1 B)(rows[w], c), column major |rows| x
  /// rhs.cols.  `rows` are rows of the solution (unknowns, the caller's
  /// order).  Forward sweep on the union reach of each block, backward
  /// sweep on the closure of `rows` only.
  [[nodiscard]] Expected<> selected_entries(const SparseColumns& rhs,
                                            std::span<const Index> rows,
                                            std::span<double> out,
                                            bool transpose = false);
  /// `selected_entries` for the unit vectors e_{cols[c]}: entries of
  /// op(A)^-1 itself.
  [[nodiscard]] Expected<> selected_inverse_entries(std::span<const Index> cols,
                                                    std::span<const Index> rows,
                                                    std::span<double> out,
                                                    bool transpose = false);

  /// A' = A + U V^T without a refactor (see low_rank.hpp); U and V are n
  /// x r column major, 1 <= r <= 8.  Reads this solver's index maps
  /// only, so many updates may be prepared concurrently from one solver
  /// (it must be current: built or used after the last refactor).
  [[nodiscard]] Expected<LowRankUpdate> prepare_update(
      std::span<const double> u, std::span<const double> v, Index r) const;
  [[nodiscard]] Expected<LowRankUpdate> prepare_update(
      std::span<const double> u,
      std::span<const double> v,
      Index r,
      const LowRankOptions& opts) const;

  /// `prepare_update` into `into`, reusing its buffers (no allocation
  /// once sized for this n and rank).
  [[nodiscard]] Expected<> prepare_update_into(
      LowRankUpdate& up,
      std::span<const double> u,
      std::span<const double> v,
      Index r,
      const LowRankOptions& opts) const;

  [[nodiscard]] Index n() const noexcept;
  [[nodiscard]] const Numeric& numeric() const noexcept { return *m_lu_; }
  [[nodiscard]] const MultiSolveOptions& options() const noexcept
  {
    return m_opts_;
  }
  /// The block width used (block_size resolved) for A, or A^T.
  [[nodiscard]] Index block_width(bool transpose = false) const noexcept
  {
    return transpose ? m_kbt_ : m_kb_;
  }
  /// Bytes of the index maps and of every lane workspace.
  [[nodiscard]] std::size_t memory_bytes() const noexcept;
  /// The shared index maps (low_rank.cpp); null when not current.
  [[nodiscard]] const std::shared_ptr<const detail::MrhsPlan>& plan()
      const noexcept
  {
    return m_plan_;
  }

private:
  [[nodiscard]] Expected<> dense_call(std::span<double> b,
                                      Index k,
                                      Index ld,
                                      bool transpose);
  friend Expected<> prepare_branch_outage_into(const MultiSolver& b_solver,
                                               std::span<const DcBranch> out,
                                               LowRankUpdate& into,
                                               const LowRankOptions& opts);
  /// The rest of a prepare once into.m_u_ / m_v_ hold U, V (n x r).
  [[nodiscard]] Expected<> finish_update(LowRankUpdate& up,
                                         Index r,
                                         const LowRankOptions& opts) const;
  /// The index maps of the current factors, rebuilt after a refactor.
  [[nodiscard]] Expected<> refresh();
  /// Lanes for `blocks` blocks of width `kb`, workspaces sized.
  [[nodiscard]] std::size_t prepare_lanes(Index blocks);
  /// Runs fn(ctx, lane) on `lanes` lanes.
  void run_lanes(std::size_t lanes,
                 void (*fn)(void*, std::size_t) noexcept,
                 void* ctx);

  const Numeric* m_lu_;
  MultiSolveOptions m_opts_;
  Index m_kb_ {16};
  Index m_kbt_ {32};
  std::shared_ptr<const detail::MrhsPlan> m_plan_ {};
  std::vector<std::unique_ptr<detail::MrhsLane>> m_lanes_ {};
  std::unique_ptr<detail::LanePool> m_pool_ {};
  /// selected entries: the positions wanted and their closure
  IndexVector<Index> m_want_ {}, m_closure_ {}, m_cmark_ {};
  /// `selected_inverse_entries`: the column pointers 0, 1, ..., k
  IndexVector<Index> m_unit_ptr_ {};
  Index m_cstamp_ {0};
};

}  // namespace gtlu
