// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      multi_rhs_detail.hpp
 * @brief     Internals shared by multi_rhs.cpp and low_rank.cpp
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

#include <gtlu/multi_rhs.hpp>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>

namespace gtlu::detail
{

/// The widest block (columns per traversal) of the kernels.
inline constexpr Index k_max_block = 32;

/// The index maps of one factorisation, shared read-only by a
/// MultiSolver and the LowRankUpdates prepared from it.
struct MrhsPlan
{
  const Numeric* lu {nullptr};
  std::int64_t generation {0};
  FactorView f {};
  /// row of A -> pivot position (inverse of f.prow), column of A ->
  /// pivot position (inverse of f.q); empty: the identity
  IndexVector<Index> pinv {}, qinv {};
  /// the pattern of L by columns: column j holds the rows i > j with an
  /// L entry (i, j), the reach graph of the forward sweep
  IndexVector<Index> lc_ptr {}, lc_row {};

  [[nodiscard]] std::size_t bytes() const noexcept;
};

/// The plan of `lu`'s current factors (builtin, factored, no 2x2 block
/// pivots), or the error.
[[nodiscard]] Expected<std::shared_ptr<const MrhsPlan>> make_plan(
    const Numeric& lu);
/// `plan` is still the plan of its Numeric's factors.
[[nodiscard]] bool plan_current(const MrhsPlan& plan) noexcept;

/// One lane's workspace.  `w` is the row-major n x width block of the
/// kernels; `mark` / `stamp` the reach marks; the rest the scratch of
/// the sparse inputs and the refinement.
struct MrhsLane
{
  std::vector<double> w {};
  bool dirty {false};  ///< w may hold nonzeros (the sparse path needs 0)
  IndexVector<Index> mark {};
  Index stamp {0};
  IndexVector<Index> list {}, stack {};
  /// a dense input read as sparse columns (low_rank.cpp)
  IndexVector<Index> in_ptr {}, in_row {};
  std::vector<double> in_val {};
  /// refinement: b, residuals, previous x (n x width), |A||x| + |b|
  std::vector<double> b0 {}, r {}, xp {}, den {};
  /// per-lane result of a refined block solve
  RefineSummary summary {};

  /// Sizes the kernel workspace for n rows and `width` columns.
  void reserve(Index n, Index width);
  /// Sizes the refinement buffers too.
  void reserve_refine(Index n, Index width);
  [[nodiscard]] std::size_t bytes() const noexcept;
};

/// The next mark stamp (the marks reset to 0 on wrap-around).
[[nodiscard]] Index next_stamp(IndexVector<Index>& mark, Index& stamp) noexcept;

/// The supported block widths: 1, 2, 4, 8, 16, 32; `k` rounded up.
[[nodiscard]] Index block_width_for(Index k) noexcept;

/// op(A) X = B in place for kb <= k_max_block columns of `b` (column
/// major, leading dimension ld); one traversal of L and U.
void dense_block(const MrhsPlan& plan,
                 MrhsLane& lane,
                 double* b,
                 Index kb,
                 Index ld,
                 bool transpose) noexcept;

/// Where a sparse block's solution goes: the full columns of `x`
/// (leading dimension ld), or the selected entries `want` (pivot
/// positions, |want| = nw) into out(w, c), column major with leading
/// dimension nw, `closure` the rows the backward sweep needs (in
/// descending order), `cmark[i] == cstamp` marking them.
struct SparseOutput
{
  double* x {nullptr};
  Index ld {0};
  const Index* want {nullptr};
  Index nw {0};
  double* out {nullptr};
  const Index* closure {nullptr};
  Index nclosure {0};
  const Index* cmark {nullptr};
  Index cstamp {0};
};

/// op(A)^-1 for the columns [c0, c0 + kb) of `rhs` (validated by the
/// caller), forward on their union reach; output by `out` (columns
/// offset by c0).
void sparse_block(const MrhsPlan& plan,
                  MrhsLane& lane,
                  const SparseColumns& rhs,
                  Index c0,
                  Index kb,
                  bool transpose,
                  const SparseOutput& out);

/// The closure of the pivot positions `want` (marked in `mark` with
/// `stamp`) in the backward graph of op(A): U by rows (A) or L by
/// columns (A^T); into `closure`, sorted descending.
void backward_closure(const MrhsPlan& plan,
                      std::span<const Index> want,
                      bool transpose,
                      IndexVector<Index>& mark,
                      Index stamp,
                      IndexVector<Index>& stack,
                      IndexVector<Index>& closure);

/// A small persistent pool: `workers` jthreads waiting for `run`.
class LanePool
{
public:
  explicit LanePool(int workers);
  ~LanePool();
  LanePool(const LanePool&) = delete;
  LanePool& operator=(const LanePool&) = delete;
  LanePool(LanePool&&) = delete;
  LanePool& operator=(LanePool&&) = delete;

  [[nodiscard]] int workers() const noexcept
  {
    return static_cast<int>(m_threads_.size());
  }
  /// fn(ctx, 0) on the caller's thread, fn(ctx, i) for i in [1, lanes)
  /// on the workers (lanes <= workers + 1); returns when all are done.
  void run(std::size_t lanes, LaneExecutor::LaneFn fn, void* ctx);

private:
  void loop(const std::stop_token& st, std::size_t id);

  std::mutex m_mutex_;
  std::condition_variable_any m_start_;
  std::condition_variable m_done_;
  std::uint64_t m_generation_ {0};
  std::size_t m_lanes_ {0};
  std::size_t m_pending_ {0};
  LaneExecutor::LaneFn m_fn_ {nullptr};
  void* m_ctx_ {nullptr};
  std::vector<std::jthread> m_threads_;
};

}  // namespace gtlu::detail
