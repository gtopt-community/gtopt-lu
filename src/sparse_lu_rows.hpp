// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_lu_rows.hpp
 * @brief     One row of the builtin up-looking LU, shared by the serial
 *            kernel (sparse_lu.cpp) and the parallel one
 *            (sparse_lu_parallel.cpp)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Private header (not installed).  Row i of L, D and U is computed from
 * row i of A and the finished rows k < i with L(i, k) != 0, in the fixed
 * order of the row pattern: the arithmetic of a row depends on nothing
 * else, which is why the parallel kernel reproduces the serial factors
 * bit for bit whatever thread computes which row.  Both kernels call
 * this one function; the parallel one passes a `wait(k)` that blocks
 * until row k is published.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <gtlu/executor.hpp>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>

namespace gtlu::detail
{

/// sqrt(eps) = 2^-26 exactly: the static-pivot perturbation (Li & Demmel)
inline constexpr double k_row_sqrt_eps = 0x1p-26;

/// What every row of one factor reads and writes (raw arrays, hoisted
/// once per factor).
struct RowArgs
{
  const Index* a_ptr {nullptr};
  const Index* a_col {nullptr};
  const Index* a_pos {nullptr};
  const Index* l_ptr {nullptr};
  const Index* l_col {nullptr};
  const Index* u_ptr {nullptr};
  const Index* u_col {nullptr};
  const double* values {nullptr};
  const double* rs {nullptr};  ///< row scales by pivot position (Scaled)
  const double* cs {nullptr};  ///< column scales by pivot position (Scaled)
  double* l {nullptr};
  double* u {nullptr};
  double* d {nullptr};
  double tol {0.0};
  bool relative {true};  ///< PivotMode::relative
  bool scan {true};  ///< relative mode or a growth limit: row maxima
  bool perturb {false};  ///< Options::pivot_perturbation
};

/// The outcome of one row.
struct RowResult
{
  Status status {Status::ok};  ///< ok, or the failure of the row
  bool perturbed {false};  ///< d_i replaced by the perturbation
  double a_row {0.0};  ///< max_j |a_ij| (scan only)
  double u_row {0.0};  ///< max_{j>i} |u_ij| (scan only)
  double d_orig {0.0};  ///< d_i before a perturbation
};

/// No wait: the serial kernel's rows k < i are all done.
struct NoWait
{
  void operator()(Index /*k*/) const noexcept {}
};

/// Row i of the up-looking LU into l / u / d, `w` the dense work row
/// (all zero on entry, all zero on return).  `may_perturb`: a failing
/// finite pivot may be perturbed (the caller's count is below the
/// limit).  `wait(k)` is called before row k of U and d_k are read.
///
/// The arithmetic is the one of the serial kernel of before, operation
/// for operation; see `scalar_factor` in sparse_lu.cpp for the
/// pivot-test rationale (the NaN poison sums, the relative scale).
template<bool Scaled, class Wait>
[[nodiscard]] inline RowResult factor_row(const RowArgs& a,
                                          Index i,
                                          double* w,
                                          bool may_perturb,
                                          const Wait& wait) noexcept
{
  RowResult r;
  double a_row = 0.0;
  double u_row = 0.0;
  double poison = 0.0;
  double poison_a = 0.0;
  for (Index q = a.a_ptr[i]; q < a.a_ptr[i + 1]; ++q) {
    // `Scaled` is a template constant: the unscaled kernel multiplies
    // by a literal 1.0, which the compiler folds away (x · 1 = x)
    const double v =
        a.values[a.a_pos[q]] * (Scaled ? a.rs[i] * a.cs[a.a_col[q]] : 1.0);
    w[a.a_col[q]] = v;
    if (a.scan) {
      a_row = std::max(a_row, std::abs(v));
      poison_a += v * 0.0;
    }
  }
  poison += poison_a;
  // the largest partial sum of d_i = a_ii - sum_k l_ik u_ki: the
  // magnitude its cancellation is measured against (roundoff floor;
  // every term is the difference of two partial sums, so it is within
  // a factor 2 of the largest term).  O(1) per entry of L.
  double dmag = std::abs(w[i]);
  for (Index p = a.l_ptr[i]; p < a.l_ptr[i + 1]; ++p) {
    const Index k = a.l_col[p];
    wait(k);
    const double lik = w[k] / a.d[k];
    a.l[p] = lik;
    w[k] = 0.0;
    if (lik != 0.0) {
      for (Index q = a.u_ptr[k]; q < a.u_ptr[k + 1]; ++q) {
        w[a.u_col[q]] -= lik * a.u[q];
      }
    }
    dmag = std::max(dmag, std::abs(w[i]));
    if (a.scan) {
      poison += lik * 0.0;
    }
  }
  double di = w[i];
  a.d[i] = di;
  w[i] = 0.0;
  for (Index q = a.u_ptr[i]; q < a.u_ptr[i + 1]; ++q) {
    const double v = w[a.u_col[q]];
    a.u[q] = v;
    w[a.u_col[q]] = 0.0;
    if (a.scan) {
      u_row = std::max(u_row, std::abs(v));
      poison += v * 0.0;
    }
  }
  r.a_row = a_row;
  r.u_row = u_row;
  r.d_orig = di;
  const double scale = a.relative ? std::max(a_row, u_row) + poison : 1.0;
  if (!std::isfinite(di) || !(std::abs(di) > a.tol * scale)
      || !(std::abs(di) > k_pivot_roundoff * dmag))
  {
    // static-pivot perturbation (relative mode only, `analyze` checks):
    // a finite tiny pivot of a finite, nonzero row becomes
    // sign(d_i)·sqrt(eps)·s_i, within the caller's cap
    const double s_i = std::max(a_row, u_row);
    if (a.perturb && std::isfinite(di) && std::isfinite(scale) && s_i > 0.0
        && may_perturb)
    {
      di = std::copysign(k_row_sqrt_eps * s_i, di);
      a.d[i] = di;
      r.perturbed = true;
    } else if (std::isnan(poison_a)) {
      r.status = Status::invalid_value;
    } else {
      r.status = di == 0.0 ? Status::singular : Status::tiny_pivot;
    }
  }
  return r;
}

/// The parallel state of one builtin numeric object (sparse_lu_parallel.cpp):
/// the executor, the schedule of the rows and the per-task workspaces.
struct ParallelRows;

/// Options::max_threads / parallel_min_work of a numeric object.
struct ParallelConfig
{
  std::int32_t max_threads {1};
  double min_work {0.0};
};

/// The growth record and the counters a factor leaves behind (mirror of
/// the serial kernel's `GrowthTrack` + `perturbations`).
struct RowsOutcome
{
  double a_max {0.0};
  double u_max {0.0};
  Index u_arg {0};
  double row_max {-1.0};
  Index row_arg {-1};
  std::int32_t perturbations {0};
};

/// Create / free the parallel state (nullptr when `cfg.max_threads` <= 1).
[[nodiscard]] ParallelRows* make_parallel_rows(const ParallelConfig& cfg);
void free_parallel_rows(ParallelRows* p) noexcept;
std::size_t parallel_rows_bytes(const ParallelRows* p) noexcept;
/// The executor of the parallel kernel (nullptr: the shared pool).
void set_parallel_executor(ParallelRows& p, Executor* ex) noexcept;
/// Mark the next factor serial until the kernel runs parallel.
void reset_parallel_last(ParallelRows& p) noexcept;
/// Threads used by the last factor through `p` (1: serial).
[[nodiscard]] int parallel_last_threads(const ParallelRows& p) noexcept;
/// Total work, critical-path work and levels of the last schedule (the
/// available parallelism is work / critical), 0 before one.
struct ScheduleInfo
{
  double work {0.0};
  double critical {0.0};
  Index levels {0};  ///< rows outside the independent segments (top)
  Index chunks {0};
};
[[nodiscard]] ScheduleInfo parallel_schedule_info(
    const ParallelRows& p) noexcept;

/// The rows of `s` factored on several threads, or -1 when the parallel
/// path declines (one thread, work below `min_work`, too little
/// parallelism, no workspace): the caller then runs the serial kernel.
/// `structure` identifies the row structure (it changes with the
/// threshold pivots): the schedule is rebuilt when it differs from the
/// one it was built for.  Otherwise the status (as the serial kernel:
/// the smallest failing row in `index`, the outcome only on success).
[[nodiscard]] int parallel_rows_factor(ParallelRows& p,
                                       const BuiltinRows& s,
                                       std::uint64_t structure,
                                       const RowArgs& args,
                                       bool scaled,
                                       std::int32_t perturb_limit,
                                       Index n,
                                       RowsOutcome& out,
                                       Status& status,
                                       Index& index) noexcept;

}  // namespace gtlu::detail
