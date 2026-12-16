// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      cmp_common.hpp
 * @brief     Shared pieces of the external LU comparison (bench/compare):
 *            CSC matrices, Matrix Market input, error metrics, counters
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Part of the opt-in comparison bench (`-DGTLU_BENCH_COMPARE=ON`); none
 * of it is in the gtlu library.
 */

#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace gtlu_cmp
{

/// A square (or m x n) matrix in compressed sparse columns, 0-based,
/// sorted row indices, no duplicates.
struct Csc
{
  int rows {0};
  int cols {0};
  std::vector<int> p {};  ///< cols + 1 column starts
  std::vector<int> i {};  ///< row indices
  std::vector<double> x {};  ///< values

  [[nodiscard]] int nnz() const noexcept { return static_cast<int>(i.size()); }
};

/// Reads a Matrix Market `coordinate` file (real / integer / pattern;
/// general / symmetric / skew-symmetric; pattern entries are 1).  A
/// symmetric file is expanded to both triangles.  Duplicates are summed.
/// nullopt with `error` set on a malformed file.
[[nodiscard]] std::optional<Csc> read_mtx(const std::filesystem::path& file,
                                          std::string& error,
                                          bool& symmetric_file);

/// Numerically symmetric (pattern and values, exact)?
[[nodiscard]] bool is_symmetric(const Csc& a);
/// The lower triangle (diagonal included; missing diagonal entries added
/// as explicit zeros when `with_diagonal`).
[[nodiscard]] Csc lower_triangle(const Csc& a, bool with_diagonal);
[[nodiscard]] Csc transpose(const Csc& a);
/// B(k, l) = A(row_of[k], col_of[l]) (new -> old maps).
[[nodiscard]] Csc permute(const Csc& a,
                          std::span<const int> row_of,
                          std::span<const int> col_of);
/// y = A x (or A^T x); `abs_out` (optional) = |A| |x| (or |A^T| |x|).
void multiply(const Csc& a,
              std::span<const double> x,
              std::span<double> y,
              bool transpose,
              std::span<double> abs_out = {});

/// Plain-solve accuracy: Oettli–Prager componentwise backward error
/// max_i |b - A x|_i / (|A| |x| + |b|)_i and the forward error
/// ||x - x_true||_inf / ||x_true||_inf.  NaN / Inf in x give +inf.
struct Accuracy
{
  double berr {0.0};
  double fwd {0.0};
};
[[nodiscard]] Accuracy accuracy(const Csc& a,
                                std::span<const double> x_true,
                                std::span<const double> x,
                                std::span<const double> b,
                                bool transpose);

/// User-space instructions retired (perf_event_open) and wall time of a
/// measured section.  Without a counter (perf_event_paranoid, non-Linux)
/// the instruction count is -1.
class Probe
{
public:
  Probe();
  ~Probe();
  Probe(const Probe&) = delete;
  Probe& operator=(const Probe&) = delete;
  Probe(Probe&&) = delete;
  Probe& operator=(Probe&&) = delete;

  void start() noexcept;
  /// Ends the section: its wall seconds and instructions.
  void stop() noexcept;
  [[nodiscard]] double seconds() const noexcept { return m_seconds_; }
  [[nodiscard]] double instructions() const noexcept { return m_instr_; }
  [[nodiscard]] bool counting() const noexcept { return m_fd_ >= 0; }

private:
  int m_fd_ {-1};
  std::chrono::steady_clock::time_point m_t0_ {};
  double m_seconds_ {0.0};
  double m_instr_ {-1.0};
};

/// Peak resident set size of this process so far (KiB), -1 unknown.
[[nodiscard]] long peak_rss_kib() noexcept;

[[nodiscard]] double median(std::vector<double> v);
/// Interquartile range (q3 - q1, linear interpolation).
[[nodiscard]] double iqr(std::vector<double> v);

}  // namespace gtlu_cmp
