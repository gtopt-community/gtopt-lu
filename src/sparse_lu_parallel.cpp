// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_lu_parallel.cpp
 * @brief     Parallel static-structure factor of the builtin LU: rows
 *            scheduled on the elimination DAG, bit-identical to serial
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * The kernel parallelised here is the one that runs on a fixed row
 * structure: the static pivot order (`Pivoting::static_order`) and every
 * refactor of threshold pivots (`Numeric::refactor` on P A Q), the hot
 * loops of Newton iterations and of SDDP / simplex refactors.  Threshold
 * pivoting chooses its pivots column by column and stays serial (see
 * README, "Parallel factor").
 *
 * The up-looking factor computes row i of L, D and U from row i of A
 * and the finished rows k < i with L(i, k) != 0 (`factor_row`,
 * sparse_lu_rows.hpp).  Those L entries are the edges of the column
 * dependency DAG of the factor: for a symmetric pattern its transitive
 * reduction is the elimination tree (Liu, "The role of elimination trees
 * in sparse factorization", SIAM J. Matrix Anal. Appl. 11, 1990), for
 * an unsymmetric one it is the DAG of the row patterns of L
 * (Gilbert & Peierls, "Sparse partial pivoting in time proportional to
 * arithmetic operations", SIAM J. Sci. Stat. Comput. 9, 1988, the
 * symbolic reach).  Independent subtrees / rows of one level of the DAG
 * may be factored at the same time.
 *
 * Schedule (built once per row structure, O(n + nnz(L))):
 * - level(i) = 1 + max level(k) over L(i, k) != 0 (0 without), the
 *   length of the longest dependency chain ending at row i;
 * - the rows sorted by (level, i): a topological order;
 * - cut into chunks: inside a wide level (at least `threads` rows) runs
 *   of independent rows of about `grain` work, the bottom of the DAG
 *   where whole subtrees are independent (the subtree-to-thread
 *   "cluster" mode of NICSLU, Chen, Wang & Yang, "NICSLU: an adaptive
 *   sparse matrix solver for parallel circuit simulation", IEEE TCAD
 *   32(2), 2013, and the bottom of Basker's tree, Booth, Rajamanickam &
 *   Thornquist, "Basker: a threaded sparse LU factorization utilizing
 *   hierarchical parallelism and data layouts", IPDPS workshops 2016);
 *   in a narrow level, one row per chunk, the top of the DAG run as a
 *   pipeline (NICSLU's "pipeline" mode): a thread starts a row as soon
 *   as it takes it and waits, entry by entry, only for the rows k it
 *   is about to read.
 *
 * Execution: one bulk job of `threads` identical tasks on the executor;
 * each task takes the next chunk from a shared counter (dynamic load
 * balance, no static assignment) and factors its rows in order, waiting
 * (spin, then yield) on a per-row "done" flag (release / acquire) before
 * it reads row k.  Chunks are taken in topological order, so the row
 * waited for always belongs to a chunk already taken by a running task:
 * no deadlock, and the calling thread alone finishes the job if no
 * other task ever starts.
 *
 * Determinism: a row's arithmetic reads only A and the rows it depends
 * on, in the fixed order of its pattern, so every factor entry is the
 * same bits for any thread count and any interleaving.  The order-
 * dependent bookkeeping of the serial kernel is reproduced exactly:
 * - failures: the serial kernel stops at its first failing row; here
 *   the smallest failing row wins (an atomic minimum; rows above it are
 *   skipped, rows below it are all computed and identical to serial);
 * - perturbation limit: every eligible pivot is perturbed, then, when
 *   the count exceeds `perturbation_limit`, the (limit + 1)-th perturbed
 *   row in row order is the failure the serial kernel would report;
 * - growth: per-task maxima combined with the smallest row on ties, the
 *   serial kernel's first-maximum rule.
 *
 * Written from the papers cited; no code of KLU, Basker / Trilinos,
 * NICSLU, SuperLU_MT, PARDISO or MUMPS was used.
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <thread>
#include <vector>

#include "sparse_lu_rows.hpp"

#if defined(__x86_64__) || defined(__i386__)
#  include <immintrin.h>
#endif

namespace gtlu::detail
{

namespace
{

/// The smallest chunk of a wide level, in work units (one unit = one
/// multiply-add of the elimination, or one entry moved): below it the
/// shared counter costs more than the rows.
constexpr double k_min_grain = 2048.0;
/// Chunks per task and level work: enough to balance a level whose
/// rows differ in cost.
constexpr double k_chunks_per_task = 8.0;
/// The work of a chunk of a narrow top level: light rows share a
/// chunk, a heavy one is a chunk of its own.
constexpr double k_top_grain = 512.0;
/// A subtree holds at most W / (k_subtree_fraction · tasks) work, so
/// the subtrees balance over the tasks.
constexpr double k_subtree_fraction = 4.0;
/// The least available parallelism (work / critical path) worth the
/// threads (the pipelined critical path of `build_schedule`): below it
/// the hand-offs cost more than they overlap.
constexpr double k_min_parallelism = 4.0;

inline void cpu_relax() noexcept
{
#if defined(__x86_64__) || defined(__i386__)
  _mm_pause();
#endif
}

}  // namespace

struct ParallelRows
{
  ParallelConfig cfg {};
  Executor* ex {nullptr};  ///< nullptr: shared_thread_pool()

  // ---- schedule of one row structure ----
  bool have_schedule {false};
  std::uint64_t structure {0};
  Index sched_n {-1};
  Index sched_l_nnz {-1};
  Index sched_u_nnz {-1};
  int sched_tasks {0};
  ScheduleInfo info {};
  IndexVector<Index> order {};  ///< subtree rows, then the top rows
  Index segments {0};  ///< the first `segments` chunks are subtrees
  IndexVector<Index> chunk_ptr {};  ///< chunk c = order[chunk_ptr[c], c+1)
  IndexVector<Index> level {};  ///< scratch of the build: DAG level
  IndexVector<double> path {};  ///< scratch: critical path ending at i

  // ---- run state ----
  // sized at run time; atomics are not movable, so no vector
  // NOLINTNEXTLINE(modernize-avoid-c-arrays)
  std::unique_ptr<std::atomic<std::uint32_t>[]> done {};
  Index done_n {0};
  std::uint32_t epoch {0};
  std::vector<double> ws {};  ///< tasks x n dense rows, all zero
  int ws_tasks {0};
  Index ws_n {0};
  IndexVector<std::uint8_t> pert {};  ///< 1 when row i was perturbed
  IndexVector<double> d_orig {};  ///< d_i before its perturbation
  int last_threads {1};
};

namespace
{

/// The work of row i: its A entries, its U entries, and for every
/// L(i, k) one division plus the multiply-adds of row k of U.
[[nodiscard]] double row_work(const BuiltinRows& s, Index i) noexcept
{
  double w = static_cast<double>(s.a_ptr[i + 1] - s.a_ptr[i])
      + static_cast<double>(s.u_ptr[i + 1] - s.u_ptr[i]) + 1.0;
  for (Index p = s.l_ptr[i]; p < s.l_ptr[i + 1]; ++p) {
    const Index k = s.l_col[p];
    w += 1.0 + static_cast<double>(s.u_ptr[k + 1] - s.u_ptr[k]);
  }
  return w;
}

/// Union-find root with path halving.
[[nodiscard]] Index uf_root(IndexVector<Index>& parent, Index x) noexcept
{
  while (parent[x] != x) {
    parent[x] = parent[parent[x]];
    x = parent[x];
  }
  return x;
}

/// The schedule of `s` for `tasks` tasks: the order in which the tasks
/// take the rows, cut into chunks, and the work / critical-path record.
///
/// Two parts, as Basker's tree (Booth et al. 2016) and NICSLU's cluster
/// + pipeline modes (Chen et al. 2013), on the dependency DAG of the
/// up-looking rows (edges k -> i for L(i, k) != 0):
///
/// - "subtrees" (the bottom): the rows are walked in index order and
///   grown into connected components of the DAG (union-find over the
///   edges): a row joins the union of its rows' components unless that
///   would exceed `limit` work (about W / (4 · tasks)), or one of its
///   rows is already a top row; then it is a top row itself.  Distinct
///   components share no edge, so they are independent: whole subtrees,
///   each factored by one task in index order (the serial kernel's
///   locality: a row reuses the U rows just factored), with no wait.
///   Components are packed into chunks of about `grain` work.
/// - "top" (the separators joining several subtrees, and everything
///   that depends on them): sorted by DAG level (longest dependency
///   chain), then by row; a wide level (>= tasks rows) is cut into
///   `grain` chunks, the narrow upper levels into small chunks (a row of
///   its own once it is heavy): a wavefront.  A top row whose rows are
///   all done runs the serial row code; one that would wait runs the
///   pipelined row (`pipelined_row`, NICSLU's pipeline mode: it waits for
///   each row k just before reading it), out of line because a wait
///   inside the elimination loop costs it registers (measured).
///
/// Every component chunk precedes every top chunk, and the top rows are
/// in level order: the order is topological, which the deadlock freedom
/// of the run needs (a waited-for row was always taken earlier).
/// Measured alternatives: all rows by level (no subtrees) lost the
/// serial kernel's locality (1.9x its time on one core, CEN DAE
/// Jacobian); rows in index order with contiguous segments needs a
/// postordered DAG (an AMD / minimum-degree order is not) and ran a
/// band in series.
void build_schedule(ParallelRows& p, const BuiltinRows& s, Index n, int tasks)
{
  p.level.assign(n, 0);
  p.path.assign(n, 0.0);
  IndexVector<double> wrow(n, 0.0);
  double work = 0.0;
  double critical = 0.0;
  Index levels = 0;
  for (Index i = 0; i < n; ++i) {
    // finish time of row i with a processor per row, pipelined: the row
    // starts at once and its update by row k (in pattern order) waits
    // only for row k itself (`pipelined_row`)
    Index lv = 0;
    auto t = static_cast<double>(s.a_ptr[i + 1] - s.a_ptr[i]);
    for (Index q = s.l_ptr[i]; q < s.l_ptr[i + 1]; ++q) {
      const Index k = s.l_col[q];
      lv = std::max(lv, p.level[k] + 1);
      t = std::max(t, p.path[k]) + 1.0
          + static_cast<double>(s.u_ptr[k + 1] - s.u_ptr[k]);
    }
    t += 1.0 + static_cast<double>(s.u_ptr[i + 1] - s.u_ptr[i]);
    wrow[i] = row_work(s, i);
    p.level[i] = lv;
    p.path[i] = t;
    work += wrow[i];
    critical = std::max(critical, p.path[i]);
    levels = std::max(levels, lv + 1);
  }
  const double grain = std::max(
      k_min_grain, work / (static_cast<double>(tasks) * k_chunks_per_task));
  const double limit =
      std::max(grain, work / (static_cast<double>(tasks) * k_subtree_fraction));

  // ---- subtrees: components of the DAG on the non-top rows ----
  IndexVector<Index> parent(n, 0);
  IndexVector<double> cwork(n, 0.0);  // by root
  IndexVector<char> top(n, 0);
  IndexVector<Index> roots;
  for (Index i = 0; i < n; ++i) {
    parent[i] = i;
    bool is_top = false;
    double total = wrow[i];
    roots.clear();
    for (Index q = s.l_ptr[i]; q < s.l_ptr[i + 1] && !is_top; ++q) {
      const Index k = s.l_col[q];
      if (top[k] != 0) {
        is_top = true;
        break;
      }
      const Index r = uf_root(parent, k);
      if (std::ranges::find(roots, r) == roots.end()) {
        roots.push_back(r);
        total += cwork[r];
      }
    }
    if (is_top || total > limit) {
      top[i] = 1;
      continue;
    }
    for (const Index r : roots) {
      parent[r] = i;  // i becomes the root of the union
    }
    cwork[i] = total;
  }
  // components in the order of their first row, packed into chunks
  IndexVector<Index> chunk_of(n, -1);  // by root
  Index chunks = 0;
  double acc = 0.0;
  Index in_subtrees = 0;
  for (Index i = 0; i < n; ++i) {
    if (top[i] != 0) {
      continue;
    }
    ++in_subtrees;
    const Index r = uf_root(parent, i);
    if (chunk_of[r] >= 0) {
      continue;
    }
    if (chunks == 0 || acc >= grain) {
      ++chunks;
      acc = 0.0;
    }
    chunk_of[r] = chunks - 1;
    acc += cwork[r];
  }
  // counting sort of the subtree rows by chunk (stable: index order)
  p.chunk_ptr.assign(chunks + 1, 0);
  for (Index i = 0; i < n; ++i) {
    if (top[i] == 0) {
      ++p.chunk_ptr[chunk_of[uf_root(parent, i)] + 1];
    }
  }
  for (Index c = 0; c < chunks; ++c) {
    p.chunk_ptr[c + 1] += p.chunk_ptr[c];
  }
  p.order.assign(n, 0);
  {
    IndexVector<Index> next(chunks, 0);
    for (Index c = 0; c < chunks; ++c) {
      next[c] = p.chunk_ptr[c];
    }
    for (Index i = 0; i < n; ++i) {
      if (top[i] == 0) {
        p.order[next[chunk_of[uf_root(parent, i)]]++] = i;
      }
    }
  }
  p.segments = chunks;

  // ---- top: by (level, row) ----
  IndexVector<Index> start(levels + 1, 0);
  for (Index i = 0; i < n; ++i) {
    if (top[i] != 0) {
      ++start[p.level[i] + 1];
    }
  }
  for (Index l = 0; l < levels; ++l) {
    start[l + 1] += start[l];
  }
  {
    IndexVector<Index> next = start;
    for (Index i = 0; i < n; ++i) {
      if (top[i] != 0) {
        p.order[in_subtrees + next[p.level[i]]++] = i;
      }
    }
  }
  for (Index l = 0; l < levels; ++l) {
    const Index b = in_subtrees + start[l];
    const Index e = in_subtrees + start[l + 1];
    const bool wide = e - b >= tasks;
    const double cut = wide ? grain : k_top_grain;
    double t_acc = 0.0;
    for (Index t = b; t < e; ++t) {
      t_acc += wrow[p.order[t]];
      if (t_acc >= cut || t + 1 == e) {
        p.chunk_ptr.push_back(t + 1);
        t_acc = 0.0;
      }
    }
  }
  p.info = ScheduleInfo {
      .work = work,
      .critical = critical,
      .levels = n - in_subtrees,
      .chunks = p.chunk_ptr.size() - 1,
  };
  p.sched_tasks = tasks;
}

/// What one task found (combined by the caller, deterministically).
struct TaskOutcome
{
  RowsOutcome g {};
  Index fail_row {-1};
  Status fail_status {Status::ok};
};

struct RunCtx
{
  ParallelRows* p {nullptr};
  const RowArgs* args {nullptr};
  bool scaled {false};
  Index n {0};
  std::uint32_t epoch {0};
  std::atomic<Index> next_chunk {0};
  std::atomic<Index> fail {0};  ///< smallest failing row so far (n: none)
  TaskOutcome* outcome {nullptr};  ///< one per task
};

/// Spin (pause), then yield, until `flag` == epoch.
[[gnu::noinline, gnu::cold]] void wait_for_row(
    const std::atomic<std::uint32_t>& flag, std::uint32_t epoch) noexcept
{
  for (int spin = 0; flag.load(std::memory_order_acquire) != epoch; ++spin) {
    if (spin < 256) {
      cpu_relax();
    } else {
      std::this_thread::yield();
    }
  }
}

/// Row i waiting for each row k just before it reads row k of U (the
/// pipeline mode of NICSLU, Chen et al. 2013): a top row overlaps its
/// updates by the rows already done with the rows still in progress.
template<bool Scaled>
[[gnu::noinline]] RowResult pipelined_row(
    const RowArgs& args,
    Index i,
    double* w,
    const std::atomic<std::uint32_t>* done,
    std::uint32_t epoch) noexcept
{
  const RowArgs a = args;
  const auto wait = [done, epoch](Index k) noexcept
  {
    if (done[k].load(std::memory_order_acquire) != epoch) [[unlikely]] {
      wait_for_row(done[k], epoch);
    }
  };
  return factor_row<Scaled>(a, i, w, /*may_perturb=*/true, wait);
}

/// The rows order[b, e) of one chunk, in order, as the serial loop does
/// them: the row code inlined, the bookkeeping in locals, `top` rows
/// first waiting for their rows k.  Out of line and lean on purpose:
/// inlined into the task loop the elimination lost its registers to the
/// task's state (two stack reloads per multiply-add, +40 % on one core,
/// measured).  A failing row ends the chunk (the rows after it in the
/// chunk are marked done unfactored: only rows above a failure are
/// ever skipped, and those never matter).
template<bool Scaled>
[[gnu::noinline]] void run_chunk(const RowArgs& args,
                                 const Index* order,
                                 Index b,
                                 Index e,
                                 bool top,
                                 double* w,
                                 std::atomic<std::uint32_t>* done,
                                 std::uint32_t epoch,
                                 std::atomic<Index>& fail,
                                 std::uint8_t* pert,
                                 double* d_orig,
                                 TaskOutcome& out) noexcept
{
  // a const local: stores through the double arrays cannot alias it, so
  // its fields stay in registers (through the reference they were
  // reloaded after every store, as `tol` is a double)
  const RowArgs a = args;
  RowsOutcome g = out.g;
  for (Index t = b; t < e; ++t) {
    const Index i = order[t];
    if (i > fail.load(std::memory_order_relaxed)) {
      // above a failure: irrelevant, but its dependants wait on it
      done[i].store(epoch, std::memory_order_release);
      continue;
    }
    bool ready = true;
    if (top) {
      // its rows k may belong to other tasks: all done already?
      for (Index q = a.l_ptr[i]; q < a.l_ptr[i + 1]; ++q) {
        if (done[a.l_col[q]].load(std::memory_order_acquire) != epoch) {
          ready = false;
          break;
        }
      }
    }
    // a subtree row depends only on earlier rows of its own subtree,
    // done by this task; a ready top row likewise: the serial row code.
    // A top row still waiting: the pipelined row (NICSLU), which waits
    // for each row k just before it reads it (out of line: its waits
    // cost the elimination loop registers)
    const RowResult r = ready
        ? factor_row<Scaled>(a, i, w, /*may_perturb=*/true, NoWait {})
        : pipelined_row<Scaled>(a, i, w, done, epoch);
    if (r.status != Status::ok) [[unlikely]] {
      if (out.fail_row < 0 || i < out.fail_row) {
        out.fail_row = i;
        out.fail_status = r.status;
      }
      Index cur = fail.load(std::memory_order_relaxed);
      while (i < cur
             && !fail.compare_exchange_weak(cur, i, std::memory_order_relaxed))
      {}
      done[i].store(epoch, std::memory_order_release);
      continue;
    }
    if (pert != nullptr) {
      pert[i] = r.perturbed ? 1 : 0;
      if (r.perturbed) {
        d_orig[i] = r.d_orig;
        ++g.perturbations;
      }
    }
    if (a.scan) {
      // the serial GrowthTrack; first maximum = smallest row on ties
      const double u = std::max(std::abs(a.d[i]), r.u_row);
      g.a_max = std::max(g.a_max, r.a_row);
      if (u > g.u_max || (u == g.u_max && u > 0.0 && i < g.u_arg)) {
        g.u_max = u;
        g.u_arg = i;
      }
      if (r.a_row > 0.0) {
        const double ratio = u / r.a_row;
        if (ratio > g.row_max || (ratio == g.row_max && i < g.row_arg)) {
          g.row_max = ratio;
          g.row_arg = i;
        }
      }
    }
    done[i].store(epoch, std::memory_order_release);
  }
  out.g = g;
}

/// The rows of one task: chunks from the shared counter until none.
template<bool Scaled>
void run_task(RunCtx& c, int task) noexcept
{
  ParallelRows& p = *c.p;
  double* w = p.ws.data()
      + (static_cast<std::size_t>(task) * static_cast<std::size_t>(c.n));
  const Index chunks = p.chunk_ptr.size() - 1;
  std::uint8_t* pert = c.args->perturb ? p.pert.data() : nullptr;
  double* d_orig = c.args->perturb ? p.d_orig.data() : nullptr;
  while (true) {
    const Index ch = c.next_chunk.fetch_add(1, std::memory_order_relaxed);
    if (ch >= chunks) {
      return;
    }
    run_chunk<Scaled>(*c.args,
                      p.order.data(),
                      p.chunk_ptr[ch],
                      p.chunk_ptr[ch + 1],
                      ch >= p.segments,
                      w,
                      p.done.get(),
                      c.epoch,
                      c.fail,
                      pert,
                      d_orig,
                      c.outcome[task]);
  }
}

void task_entry_scaled(void* ctx, int task) noexcept
{
  run_task<true>(*static_cast<RunCtx*>(ctx), task);
}

void task_entry_plain(void* ctx, int task) noexcept
{
  run_task<false>(*static_cast<RunCtx*>(ctx), task);
}

[[nodiscard]] Executor& executor_of(const ParallelRows& p) noexcept
{
  return p.ex != nullptr ? *p.ex : *shared_thread_pool();
}

}  // namespace

ParallelRows* make_parallel_rows(const ParallelConfig& cfg)
{
  if (cfg.max_threads <= 1) {
    return nullptr;
  }
  auto* p = new ParallelRows {};  // NOLINT(cppcoreguidelines-owning-memory)
  p->cfg = cfg;
  return p;
}

void free_parallel_rows(ParallelRows* p) noexcept
{
  const std::unique_ptr<ParallelRows> own {p};
}

std::size_t parallel_rows_bytes(const ParallelRows* p) noexcept
{
  if (p == nullptr) {
    return 0;
  }
  return sizeof(ParallelRows)
      + (sizeof(Index)
         * (p->order.std().capacity() + p->chunk_ptr.std().capacity()
            + p->level.std().capacity()))
      + (sizeof(double)
         * (p->path.std().capacity() + p->ws.capacity()
            + p->d_orig.std().capacity()))
      + (sizeof(std::atomic<std::uint32_t>)
         * static_cast<std::size_t>(p->done_n))
      + p->pert.std().capacity();
}

void set_parallel_executor(ParallelRows& p, Executor* ex) noexcept
{
  p.ex = ex;
}

void reset_parallel_last(ParallelRows& p) noexcept
{
  p.last_threads = 1;
}

int parallel_last_threads(const ParallelRows& p) noexcept
{
  return p.last_threads;
}

ScheduleInfo parallel_schedule_info(const ParallelRows& p) noexcept
{
  return p.info;
}

int parallel_rows_factor(ParallelRows& p,
                         const BuiltinRows& s,
                         std::uint64_t structure,
                         const RowArgs& args,
                         bool scaled,
                         std::int32_t perturb_limit,
                         Index n,
                         RowsOutcome& out,
                         Status& status,
                         Index& index) noexcept
{
  p.last_threads = 1;
  if (n < 2) {
    return -1;
  }
  try {
    // the schedule first (cheap, once per structure): a factor below the
    // cutoff never touches the executor (the shared pool is not created)
    if (!p.have_schedule || p.structure != structure || p.sched_n != n
        || p.sched_l_nnz != s.l_col.size() || p.sched_u_nnz != s.u_col.size())
    {
      build_schedule(p, s, n, p.cfg.max_threads);
      p.have_schedule = true;
      p.structure = structure;
      p.sched_n = n;
      p.sched_l_nnz = s.l_col.size();
      p.sched_u_nnz = s.u_col.size();
    }
    // min_work 0: always parallel (the tests force the kernel with it)
    if (p.cfg.min_work > 0.0
        && (p.info.work < p.cfg.min_work
            || p.info.work < k_min_parallelism * p.info.critical))
    {
      return -1;  // too small, or a chain: the serial kernel
    }
  } catch (...) {
    return -1;  // no memory for the schedule: the serial kernel needs none
  }
  Executor& ex = executor_of(p);
  // the chunks were cut for max_threads tasks; fewer tasks just take
  // more chunks each
  const int tasks = std::min(p.cfg.max_threads, ex.concurrency());
  if (tasks <= 1) {
    return -1;
  }
  try {
    if (p.done_n != n) {
      p.done = std::make_unique<
          std::atomic<std::uint32_t>[]>(  // NOLINT(modernize-avoid-c-arrays)
          static_cast<std::size_t>(n));
      p.done_n = n;
      p.epoch = 0;
    }
    if (p.ws_tasks < tasks || p.ws_n != n) {
      p.ws.assign(static_cast<std::size_t>(tasks) * static_cast<std::size_t>(n),
                  0.0);
      p.ws_tasks = tasks;
      p.ws_n = n;
    }
    if (args.perturb && p.pert.size() != n) {
      p.pert.assign(n, 0);
      p.d_orig.assign(n, 0.0);
    }
  } catch (const std::bad_alloc&) {
    return -1;  // no workspace: the serial kernel needs none
  } catch (...) {
    return -1;
  }
  if (++p.epoch == 0) {
    // wrapped after 2^32 factors: no stale flag may equal the new epoch
    for (Index i = 0; i < n; ++i) {
      p.done[i].store(0, std::memory_order_relaxed);
    }
    p.epoch = 1;
  }
  // at most `tasks` (<= max_threads, a small number): on the stack
  constexpr int k_stack_tasks = 64;
  std::array<TaskOutcome, k_stack_tasks> small {};
  std::vector<TaskOutcome> big;
  TaskOutcome* outcomes = small.data();
  if (tasks > k_stack_tasks) {
    try {
      big.resize(static_cast<std::size_t>(tasks));
    } catch (...) {
      return -1;
    }
    outcomes = big.data();
  }
  RunCtx ctx;
  ctx.p = &p;
  ctx.args = &args;
  ctx.scaled = scaled;
  ctx.n = n;
  ctx.epoch = p.epoch;
  ctx.fail.store(n, std::memory_order_relaxed);
  ctx.outcome = outcomes;
  try {
    ex.bulk(tasks, scaled ? &task_entry_scaled : &task_entry_plain, &ctx);
  } catch (...) {
    // an executor that throws before running the tasks: the serial
    // kernel recomputes every row (the workspaces are still clean: a
    // task always finishes its rows)
    return -1;
  }
  p.last_threads = tasks;

  // ---- combine, in a fixed order (task index), ties by row ----
  Index fail_row = n;
  Status fail_status = Status::ok;
  RowsOutcome g {};
  std::int32_t perturbations = 0;
  for (int t = 0; t < tasks; ++t) {
    const TaskOutcome& o = outcomes[t];
    if (o.fail_row >= 0 && o.fail_row < fail_row) {
      fail_row = o.fail_row;
      fail_status = o.fail_status;
    }
    perturbations += o.g.perturbations;
    g.a_max = std::max(g.a_max, o.g.a_max);
    if (o.g.u_max > g.u_max
        || (o.g.u_max == g.u_max && o.g.u_max > 0.0 && o.g.u_arg < g.u_arg))
    {
      g.u_max = o.g.u_max;
      g.u_arg = o.g.u_arg;
    }
    if (o.g.row_arg >= 0
        && (o.g.row_max > g.row_max
            || (o.g.row_max == g.row_max && o.g.row_arg < g.row_arg)))
    {
      g.row_max = o.g.row_max;
      g.row_arg = o.g.row_arg;
    }
  }
  if (args.perturb && (fail_row < n || perturbations > perturb_limit)) {
    // the serial count: perturbed rows in row order up to the failure;
    // the (limit + 1)-th one is where the serial kernel stopped
    std::int32_t count = 0;
    for (Index i = 0; i < fail_row; ++i) {
      if (p.pert[i] == 0) {
        continue;
      }
      if (count == perturb_limit) {
        fail_row = i;
        fail_status =
            p.d_orig[i] == 0.0 ? Status::singular : Status::tiny_pivot;
        break;
      }
      ++count;
    }
    perturbations = count;
  }
  out = g;
  out.perturbations = perturbations;
  if (fail_row < n) {
    status = fail_status;
    index = fail_row;
  } else {
    status = Status::ok;
    index = -1;
  }
  return 0;
}

}  // namespace gtlu::detail
