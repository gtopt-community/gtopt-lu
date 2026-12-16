// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      executor.cpp
 * @brief     ThreadPool and the process-wide pool of the parallel factor
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <algorithm>
#include <memory>
#include <mutex>
#include <ranges>
#include <stop_token>
#include <thread>

#include <gtlu/executor.hpp>

namespace gtlu
{

ThreadPool::ThreadPool(int threads)
    : m_workers_count_(std::max(0, threads - 1))
{
  m_workers_.reserve(static_cast<std::size_t>(m_workers_count_));
  for (int w = 0; w < m_workers_count_; ++w) {
    m_workers_.emplace_back([this](const std::stop_token& stop)
                            { worker_loop(stop); });
  }
}

ThreadPool::~ThreadPool()
{
  // request_stop wakes the condition_variable_any waits (stop_token
  // overload); the jthreads then join in their own destructors
  for (auto& t : m_workers_) {
    t.request_stop();
  }
  m_workers_.clear();
}

int ThreadPool::claim(Job& job) noexcept
{
  if (job.next >= job.count) {
    return -1;
  }
  ++job.running;
  return job.next++;
}

void ThreadPool::worker_loop(const std::stop_token& stop)
{
  std::unique_lock lock(m_mutex_);
  while (true) {
    if (!m_work_cv_.wait(lock, stop, [this] { return !m_jobs_.empty(); })) {
      return;  // stop requested
    }
    Job& job = *m_jobs_.front();
    const int task = claim(job);
    if (job.next >= job.count) {
      // every task claimed: later workers look at the next job
      m_jobs_.erase(m_jobs_.begin());
    }
    if (task < 0) {
      continue;
    }
    lock.unlock();
    job.fn(job.ctx, task);
    lock.lock();
    // under the lock: the caller frees `job` only after it saw
    // running == 0 under the same lock, so it is alive here
    --job.running;
    m_done_cv_.notify_all();
  }
}

void ThreadPool::bulk(int count, TaskFn fn, void* ctx)
{
  if (count <= 0) {
    return;
  }
  if (m_workers_count_ == 0 || count == 1) {
    for (int t = 0; t < count; ++t) {
      fn(ctx, t);
    }
    return;
  }
  Job job {.fn = fn, .ctx = ctx, .count = count};
  std::unique_lock lock(m_mutex_);
  m_jobs_.push_back(&job);
  // wake only as many workers as there are tasks beyond the caller's
  for (int t = 1; t < count; ++t) {
    m_work_cv_.notify_one();
  }
  // the caller helps: it takes tasks of its own job until none is left
  while (true) {
    const int task = claim(job);
    if (task < 0) {
      break;
    }
    lock.unlock();
    fn(ctx, task);
    lock.lock();
    --job.running;
  }
  // all claimed: make sure no worker can still find the job
  if (const auto it = std::ranges::find(m_jobs_, &job); it != m_jobs_.end()) {
    m_jobs_.erase(it);
  }
  m_done_cv_.wait(lock, [&job] { return job.running == 0; });
}

const std::shared_ptr<Executor>& shared_thread_pool()
{
  // a function-local static: built once (thread-safe), joined at exit
  static const std::shared_ptr<Executor> pool = std::make_shared<ThreadPool>(
      static_cast<int>(std::max(1U, std::thread::hardware_concurrency())));
  return pool;
}

}  // namespace gtlu
