// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      cmp_common.cpp
 * @brief     Matrix Market input, permutations and metrics of the
 *            external LU comparison
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <string_view>
#include <tuple>

#include "cmp_common.hpp"

#ifdef __linux__
#  include <linux/perf_event.h>
#  include <sys/ioctl.h>
#  include <sys/resource.h>
#  include <sys/syscall.h>
#  include <unistd.h>
#endif

namespace gtlu_cmp
{

namespace
{

constexpr std::size_t ux(int i) noexcept
{
  return static_cast<std::size_t>(i);
}

std::string lower(std::string s)
{
  std::ranges::transform(s,
                         s.begin(),
                         [](unsigned char c)
                         { return static_cast<char>(std::tolower(c)); });
  return s;
}

struct Triplet
{
  int r;
  int c;
  double v;
};

/// CSC from triplets: sorted, duplicates summed.
Csc from_triplets(int rows, int cols, std::vector<Triplet>& t)
{
  std::ranges::sort(t,
                    [](const Triplet& a, const Triplet& b)
                    { return std::tie(a.c, a.r) < std::tie(b.c, b.r); });
  Csc a;
  a.rows = rows;
  a.cols = cols;
  a.p.assign(ux(cols) + 1, 0);
  a.i.reserve(t.size());
  a.x.reserve(t.size());
  for (std::size_t k = 0; k < t.size(); ++k) {
    if (k > 0 && t[k].r == t[k - 1].r && t[k].c == t[k - 1].c) {
      a.x.back() += t[k].v;
      continue;
    }
    a.i.push_back(t[k].r);
    a.x.push_back(t[k].v);
    ++a.p[ux(t[k].c) + 1];
  }
  for (int j = 0; j < cols; ++j) {
    a.p[ux(j) + 1] += a.p[ux(j)];
  }
  return a;
}

}  // namespace

std::optional<Csc> read_mtx(const std::filesystem::path& file,
                            std::string& error,
                            bool& symmetric_file)
{
  std::ifstream in(file);
  if (!in) {
    error = "cannot open " + file.string();
    return std::nullopt;
  }
  std::string line;
  std::getline(in, line);
  const auto head = lower(line);
  if (!head.starts_with("%%matrixmarket") || !head.contains("coordinate")) {
    error = "not a Matrix Market coordinate file: " + file.string();
    return std::nullopt;
  }
  if (head.contains("complex")) {
    error = "complex matrices are not compared: " + file.string();
    return std::nullopt;
  }
  const bool pattern = head.contains("pattern");
  const bool skew = head.contains("skew-symmetric");
  symmetric_file = !skew && head.contains("symmetric");
  while (std::getline(in, line) && (line.empty() || line.front() == '%')) {}
  int rows = 0;
  int cols = 0;
  long nnz = 0;
  {
    std::istringstream hs(line);
    if (!(hs >> rows >> cols >> nnz) || rows <= 0 || cols <= 0 || nnz < 0) {
      error = "bad size line in " + file.string();
      return std::nullopt;
    }
  }
  std::vector<Triplet> t;
  t.reserve(static_cast<std::size_t>(nnz) * (symmetric_file || skew ? 2 : 1));
  for (long k = 0; k < nnz; ++k) {
    int r = 0;
    int c = 0;
    double v = 1.0;
    if (!(in >> r >> c) || (!pattern && !(in >> v))) {
      error = "truncated entries in " + file.string();
      return std::nullopt;
    }
    if (r < 1 || r > rows || c < 1 || c > cols) {
      error = "entry out of range in " + file.string();
      return std::nullopt;
    }
    t.push_back({.r = r - 1, .c = c - 1, .v = v});
    if ((symmetric_file || skew) && r != c) {
      t.push_back({.r = c - 1, .c = r - 1, .v = skew ? -v : v});
    }
  }
  return from_triplets(rows, cols, t);
}

bool is_symmetric(const Csc& a)
{
  if (a.rows != a.cols) {
    return false;
  }
  const auto t = transpose(a);
  return t.p == a.p && t.i == a.i && t.x == a.x;
}

Csc lower_triangle(const Csc& a, bool with_diagonal)
{
  Csc l;
  l.rows = a.rows;
  l.cols = a.cols;
  l.p.assign(ux(a.cols) + 1, 0);
  for (int j = 0; j < a.cols; ++j) {
    bool diag = false;
    for (int q = a.p[ux(j)]; q < a.p[ux(j) + 1]; ++q) {
      const int r = a.i[ux(q)];
      if (r < j) {
        continue;
      }
      if (r == j) {
        diag = true;
      } else if (with_diagonal && !diag) {
        l.i.push_back(j);
        l.x.push_back(0.0);
        diag = true;
      }
      l.i.push_back(r);
      l.x.push_back(a.x[ux(q)]);
    }
    if (with_diagonal && !diag) {
      l.i.push_back(j);
      l.x.push_back(0.0);
    }
    l.p[ux(j) + 1] = static_cast<int>(l.i.size());
  }
  return l;
}

Csc transpose(const Csc& a)
{
  Csc t;
  t.rows = a.cols;
  t.cols = a.rows;
  t.p.assign(ux(a.rows) + 1, 0);
  t.i.resize(a.i.size());
  t.x.resize(a.x.size());
  for (const int r : a.i) {
    ++t.p[ux(r) + 1];
  }
  for (int r = 0; r < a.rows; ++r) {
    t.p[ux(r) + 1] += t.p[ux(r)];
  }
  std::vector<int> next(t.p.begin(), t.p.end() - 1);
  for (int j = 0; j < a.cols; ++j) {
    for (int q = a.p[ux(j)]; q < a.p[ux(j) + 1]; ++q) {
      const auto dst = ux(next[ux(a.i[ux(q)])]++);
      t.i[dst] = j;
      t.x[dst] = a.x[ux(q)];
    }
  }
  return t;
}

Csc permute(const Csc& a,
            std::span<const int> row_of,
            std::span<const int> col_of)
{
  std::vector<int> new_row(ux(a.rows), -1);
  for (std::size_t k = 0; k < row_of.size(); ++k) {
    new_row[ux(row_of[k])] = static_cast<int>(k);
  }
  std::vector<Triplet> t;
  t.reserve(a.i.size());
  for (std::size_t l = 0; l < col_of.size(); ++l) {
    const int j = col_of[l];
    for (int q = a.p[ux(j)]; q < a.p[ux(j) + 1]; ++q) {
      t.push_back({.r = new_row[ux(a.i[ux(q)])],
                   .c = static_cast<int>(l),
                   .v = a.x[ux(q)]});
    }
  }
  return from_triplets(a.rows, a.cols, t);
}

void multiply(const Csc& a,
              std::span<const double> x,
              std::span<double> y,
              bool transpose,
              std::span<double> abs_out)
{
  std::ranges::fill(y, 0.0);
  std::ranges::fill(abs_out, 0.0);
  const bool with_abs = !abs_out.empty();
  for (int j = 0; j < a.cols; ++j) {
    double s = 0.0;
    double sa = 0.0;
    for (int q = a.p[ux(j)]; q < a.p[ux(j) + 1]; ++q) {
      const auto r = ux(a.i[ux(q)]);
      const double v = a.x[ux(q)];
      if (transpose) {
        s += v * x[r];
        sa += std::abs(v * x[r]);
      } else {
        y[r] += v * x[ux(j)];
        if (with_abs) {
          abs_out[r] += std::abs(v * x[ux(j)]);
        }
      }
    }
    if (transpose) {
      y[ux(j)] = s;
      if (with_abs) {
        abs_out[ux(j)] = sa;
      }
    }
  }
}

Accuracy accuracy(const Csc& a,
                  std::span<const double> x_true,
                  std::span<const double> x,
                  std::span<const double> b,
                  bool transpose)
{
  constexpr double inf = std::numeric_limits<double>::infinity();
  const auto n = x.size();
  std::vector<double> ax(n);
  std::vector<double> den(n);
  multiply(a, x, ax, transpose, den);
  Accuracy acc;
  double num = 0.0;
  double xn = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(x[i])) {
      return {.berr = inf, .fwd = inf};
    }
    const double r = std::abs(b[i] - ax[i]);
    const double d = den[i] + std::abs(b[i]);
    if (r > 0.0) {
      acc.berr = std::max(acc.berr, d > 0.0 ? r / d : inf);
    }
    num = std::max(num, std::abs(x[i] - x_true[i]));
    xn = std::max(xn, std::abs(x_true[i]));
  }
  acc.fwd = xn > 0.0 ? num / xn : num;
  return acc;
}

Probe::Probe()
{
#ifdef __linux__
  perf_event_attr attr {};
  attr.type = PERF_TYPE_HARDWARE;
  attr.size = sizeof attr;
  attr.config = PERF_COUNT_HW_INSTRUCTIONS;
  attr.disabled = 1;
  attr.exclude_kernel = 1;
  attr.exclude_hv = 1;
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
  m_fd_ = static_cast<int>(syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0));
#endif
}

Probe::~Probe()
{
#ifdef __linux__
  if (m_fd_ >= 0) {
    close(m_fd_);
  }
#endif
}

void Probe::start() noexcept
{
#ifdef __linux__
  if (m_fd_ >= 0) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
    ioctl(m_fd_, PERF_EVENT_IOC_RESET, 0);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
    ioctl(m_fd_, PERF_EVENT_IOC_ENABLE, 0);
  }
#endif
  m_t0_ = std::chrono::steady_clock::now();
}

void Probe::stop() noexcept
{
  m_seconds_ =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - m_t0_)
          .count();
#ifdef __linux__
  if (m_fd_ >= 0) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
    ioctl(m_fd_, PERF_EVENT_IOC_DISABLE, 0);
    long long v = 0;
    m_instr_ =
        read(m_fd_, &v, sizeof v) == sizeof v ? static_cast<double>(v) : -1.0;
  }
#endif
}

long peak_rss_kib() noexcept
{
#ifdef __linux__
  rusage u {};
  if (getrusage(RUSAGE_SELF, &u) == 0) {
    return u.ru_maxrss;  // NOLINT(cppcoreguidelines-pro-type-union-access)
  }
#endif
  return -1;
}

double median(std::vector<double> v)
{
  if (v.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const auto mid = v.size() / 2;
  std::ranges::nth_element(v, v.begin() + static_cast<std::ptrdiff_t>(mid));
  const double hi = v[mid];
  if (v.size() % 2 == 1) {
    return hi;
  }
  const double lo = *std::ranges::max_element(
      v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
  return 0.5 * (lo + hi);
}

double iqr(std::vector<double> v)
{
  if (v.size() < 2) {
    return 0.0;
  }
  std::ranges::sort(v);
  const auto q = [&v](double f)
  {
    const double pos = f * static_cast<double>(v.size() - 1);
    const auto k = static_cast<std::size_t>(pos);
    const double w = pos - static_cast<double>(k);
    return k + 1 < v.size() ? ((1.0 - w) * v[k]) + (w * v[k + 1]) : v[k];
  };
  return q(0.75) - q(0.25);
}

}  // namespace gtlu_cmp
