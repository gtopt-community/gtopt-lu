// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      executor.hpp
 * @brief     Executors of the parallel factorisation: the interface a
 *            host implements and the library's own thread pool
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * The builtin LU factors one matrix on several threads when
 * `Options::max_threads` > 1 (sparse_lu_parallel.cpp).  It hands its
 * work to an `Executor` as one bulk job of identical tasks; each task
 * takes chunks of rows from a shared counter until none is left.  So:
 *
 * - the kernel never needs two tasks to run at the same time: the
 *   calling thread alone finishes the job, extra tasks only make it
 *   faster.  The results are the same bits for any number of tasks
 *   that actually run (the parallel kernel's determinism contract).
 * - an `Executor::bulk` must run every task before it returns, and it
 *   must make progress on the calling thread alone ("work helping": a
 *   task no worker took yet is run by the caller).  A pool that only
 *   queues the tasks and blocks the caller deadlocks when all its
 *   threads are themselves callers of `bulk` (nested fork-join).
 * - a task, once started, runs to its end on its thread: a task may
 *   spin while it waits for a row that another started task computes,
 *   so a cooperative (fiber) executor that suspends a started task in
 *   favour of a queued one of the same job must not be used.
 *
 * `ThreadPool` is such an executor: persistent std::jthread workers,
 * several jobs at once (concurrent `bulk` calls from many threads, e.g.
 * many `Numeric`s sharing one pool), the caller always helping.  It
 * never starts a thread per job, so the threads in use are at most the
 * callers plus the pool's workers.
 */

#pragma once

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace gtlu
{

/// What the parallel factorisation runs its tasks on.
class Executor
{
public:
  /// One task of a bulk job: `fn(ctx, task)`, task in [0, count).
  using TaskFn = void (*)(void* ctx, int task) noexcept;

  Executor() = default;
  Executor(const Executor&) = delete;
  Executor& operator=(const Executor&) = delete;
  Executor(Executor&&) = delete;
  Executor& operator=(Executor&&) = delete;
  virtual ~Executor() = default;

  /// The largest number of tasks that may run at once, the calling
  /// thread included (>= 1).  The kernels never ask for more tasks
  /// than this.
  [[nodiscard]] virtual int concurrency() const noexcept = 0;
  /// Run fn(ctx, t) for every t in [0, count) and return when all have
  /// returned.  Contract: see the file comment (the caller helps; a
  /// started task is never suspended for another of the same job).
  /// `fn` never throws.
  virtual void bulk(int count, TaskFn fn, void* ctx) = 0;
};

/// A pool of persistent worker threads (std::jthread) that runs bulk
/// jobs of any number of callers at once; the caller of `bulk` takes
/// tasks of its own job too, so a job finishes even when every worker
/// is busy with other jobs.  Workers sleep on a condition variable
/// between jobs (no spinning while idle).
class ThreadPool final : public Executor
{
public:
  /// `threads` = the concurrency, the caller included: threads - 1
  /// workers (threads <= 1: none, every job runs on its caller).
  explicit ThreadPool(int threads);
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;
  ThreadPool(ThreadPool&&) = delete;
  ThreadPool& operator=(ThreadPool&&) = delete;
  ~ThreadPool() override;

  [[nodiscard]] int concurrency() const noexcept override
  {
    return m_workers_count_ + 1;
  }
  void bulk(int count, TaskFn fn, void* ctx) override;

private:
  struct Job
  {
    TaskFn fn {nullptr};
    void* ctx {nullptr};
    int count {0};
    int next {0};  ///< next unclaimed task (under m_mutex_)
    int running {0};  ///< claimed, not finished (under m_mutex_)
  };

  /// Claim a task of `job` (under the lock): its index, or -1.
  [[nodiscard]] static int claim(Job& job) noexcept;
  void worker_loop(const std::stop_token& stop);

  int m_workers_count_ {0};
  std::mutex m_mutex_;
  std::condition_variable_any m_work_cv_;  ///< workers: a job arrived
  std::condition_variable m_done_cv_;  ///< callers: a task finished
  /// jobs with unclaimed tasks, oldest first (each lives on the stack of
  /// its `bulk` caller, which removes it before returning)
  std::vector<Job*> m_jobs_;
  std::vector<std::jthread> m_workers_;  ///< last: stopped and joined first
};

/// The process-wide pool used by a `Numeric` with `Options::max_threads`
/// > 1 and no executor of its own (`Numeric::set_executor`): created at
/// the first call with std::thread::hardware_concurrency() threads (the
/// caller included), never resized.  Thread-safe.
[[nodiscard]] const std::shared_ptr<Executor>& shared_thread_pool();

}  // namespace gtlu
