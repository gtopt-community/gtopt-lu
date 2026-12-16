// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      bench_metrics.hpp
 * @brief     gtlu_bench speed and stability metrics (docs/benchmarks.md)
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "support/matrix.hpp"

namespace gtlu_bench
{

/// Allocations counted by gtlu_bench's global operator new.
[[nodiscard]] std::uint64_t allocation_count() noexcept;

struct SpeedConfig
{
  int warmup {2};
  int reps {10};
  std::vector<int> threads {};  ///< empty: no thread-scaling run
  int thread_iters {20};
};

/// The speed record of `m` on `backend` (docs/benchmarks.md, "Speed").
[[nodiscard]] nlohmann::json speed(const Matrix& m,
                                   gtlu::Backend backend,
                                   const SpeedConfig& cfg);

struct StabilityConfig
{
  gtlu::Index dense_max {1000};  ///< kappa_ref by a dense LU up to this n
  double c {1e3};  ///< the roundoff floor c·eps
};

/// The stability records of `m` on `backend`, one per options set, each
/// with its verdict (PASS / WARN / FAIL) and the threshold it hit.
[[nodiscard]] nlohmann::json stability(const Matrix& m,
                                       gtlu::Backend backend,
                                       const StabilityConfig& cfg);

/// The perturbation study of `m` on `backend` (docs/benchmarks.md,
/// "Perturbation"): noise in A and / or b against the classical and
/// Skeel bounds, drift refactors, 100 right-hand sides on one factor,
/// special right-hand sides, and the least-squares routes of an lsq case.
[[nodiscard]] nlohmann::json perturbation(const Matrix& m,
                                          gtlu::Backend backend,
                                          const StabilityConfig& cfg);

/// The worst verdict of a list of option-set records.
[[nodiscard]] std::string worst_verdict(const nlohmann::json& sets);

}  // namespace gtlu_bench
