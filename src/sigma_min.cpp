// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sigma_min.cpp
 * @brief     σ_min / σ_max by inverse and power iteration (sigma_min.hpp)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtlu/sigma_min.hpp>

namespace gtlu
{

namespace
{

std::unexpected<Error> sigma_invalid(std::string message)
{
  return std::unexpected(Error {
      .status = Status::invalid,
      .message = "sigma_min: " + std::move(message),
  });
}

}  // namespace

SigmaMinEstimator::SigmaMinEstimator(SymbolicPtr symbolic) noexcept
    : m_lu_(std::move(symbolic))
{
}

Expected<> SigmaMinEstimator::set_mask(std::span<const std::uint8_t> keep)
{
  const auto& sym = m_lu_.symbolic();
  if (!sym) {
    return sigma_invalid("no symbolic analysis");
  }
  if (keep.empty()) {
    m_keep_.clear();
    return {};
  }
  if (std::cmp_not_equal(keep.size(), sym->pattern().n)) {
    return sigma_invalid("mask of a wrong size");
  }
  if (std::ranges::none_of(keep, [](std::uint8_t k) { return k != 0; })) {
    return sigma_invalid("empty mask");
  }
  m_keep_.assign(keep.begin(), keep.end());
  return {};
}

Expected<SigmaMinResult> SigmaMinEstimator::estimate(
    std::span<const double> values, const SigmaMinOptions& opts)
{
  const auto& sym = m_lu_.symbolic();
  if (!sym) {
    return sigma_invalid("no symbolic analysis");
  }
  const auto& p = sym->pattern();
  if (std::cmp_not_equal(values.size(), p.nnz())) {
    return sigma_invalid("values of a wrong size");
  }
  if (opts.max_iter < 1 || opts.power_iter < 0 || !(opts.rel_tol >= 0.0)) {
    return sigma_invalid("max_iter >= 1, power_iter >= 0, rel_tol >= 0");
  }
  const auto n = static_cast<std::size_t>(p.n);
  if (n == 0) {
    return sigma_invalid("empty matrix");
  }
  const bool masked = !m_keep_.empty();
  const auto kept = [&](std::size_t i) { return !masked || m_keep_[i] != 0; };
  // a row outside K must be a scaled identity row
  if (masked) {
    for (Index j = 0; j < p.n; ++j) {
      for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
        const auto i = static_cast<std::size_t>(p.row_idx[q]);
        if (kept(i)) {
          continue;
        }
        const double a = values[static_cast<std::size_t>(q)];
        if (std::cmp_equal(i, j) ? !(a != 0.0) : a != 0.0) {
          return sigma_invalid(
              "a row outside the mask is not a scaled identity row");
        }
      }
    }
  }
  m_v_.resize(n);
  m_w_.resize(n);
  m_y_.resize(n);
  // zero outside K, the 2-norm of the rest
  const auto restrict_norm = [&](std::vector<double>& v)
  {
    double sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      if (!kept(i)) {
        v[i] = 0.0;
      }
      sq += v[i] * v[i];
    }
    return std::sqrt(sq);
  };
  const auto scale = [](std::vector<double>& v, double f)
  {
    for (auto& x : v) {
      x *= f;
    }
  };
  // a deterministic start with every kept component nonzero
  const auto start = [&]
  {
    for (std::size_t i = 0; i < n; ++i) {
      m_v_[i] = 1.0 + (0.1 * static_cast<double>(i % 7));
    }
    scale(m_v_, 1.0 / restrict_norm(m_v_));
  };

  SigmaMinResult out;
  // σ_max: power iteration on A^T A, products in CSC
  start();
  for (int it = 0; it < opts.power_iter; ++it) {
    std::ranges::fill(m_y_, 0.0);
    for (Index j = 0; j < p.n; ++j) {
      const double xj = m_v_[static_cast<std::size_t>(j)];
      for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
        m_y_[static_cast<std::size_t>(p.row_idx[q])] +=
            values[static_cast<std::size_t>(q)] * xj;
      }
    }
    out.sigma_max = restrict_norm(m_y_);  // ||A v|| with ||v|| = 1
    for (Index j = 0; j < p.n; ++j) {
      double acc = 0.0;
      for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
        acc += values[static_cast<std::size_t>(q)]
            * m_y_[static_cast<std::size_t>(p.row_idx[q])];
      }
      m_w_[static_cast<std::size_t>(j)] = acc;
    }
    const double nw = restrict_norm(m_w_);
    if (!(nw > 0.0) || !std::isfinite(nw)) {
      break;
    }
    std::ranges::copy(m_w_, m_v_.begin());
    scale(m_v_, 1.0 / nw);
  }

  // σ_min: inverse iteration on A^-1 A^-T
  if (const auto f = m_lu_.factor(values); !f) {
    if (f.error().status == Status::invalid
        || f.error().status == Status::out_of_memory
        || f.error().status == Status::unavailable)
    {
      return std::unexpected(f.error());
    }
    out.singular = true;  // a zero / tiny pivot, growth: singular to it
    return out;
  }
  start();
  double sigma = std::numeric_limits<double>::infinity();
  for (int it = 0; it < opts.max_iter; ++it) {
    std::ranges::copy(m_v_, m_w_.begin());
    if (auto r = m_lu_.solve_transpose(m_w_); !r) {
      return std::unexpected(r.error());
    }
    ++out.solves;
    const double nw = restrict_norm(m_w_);  // ||A^-T v|| -> 1 / σ_min
    if (!(nw > 0.0) || !std::isfinite(nw)) {
      out.singular = true;
      sigma = 0.0;
      break;
    }
    const double prev = sigma;
    sigma = 1.0 / nw;
    std::ranges::copy(m_w_, m_y_.begin());
    if (auto r = m_lu_.solve(m_y_); !r) {
      return std::unexpected(r.error());
    }
    ++out.solves;
    ++out.iterations;
    const double ny = restrict_norm(m_y_);
    if (!(ny > 0.0) || !std::isfinite(ny)) {
      out.singular = true;
      sigma = 0.0;
      break;
    }
    std::ranges::copy(m_y_, m_v_.begin());
    scale(m_v_, 1.0 / ny);
    if (std::abs(sigma - prev) <= opts.rel_tol * sigma) {
      out.converged = true;
      break;
    }
  }
  out.sigma_min = std::isfinite(sigma) ? sigma : 0.0;
  std::size_t arg = 0;
  for (std::size_t i = 1; i < n; ++i) {
    if (std::abs(m_v_[i]) > std::abs(m_v_[arg])) {
      arg = i;
    }
  }
  if (m_v_[arg] != 0.0) {
    out.arg = LuCol {static_cast<Index>(arg)};
  }
  return out;
}

}  // namespace gtlu
