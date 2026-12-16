// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      scaled_numeric.cpp
 * @brief     A Numeric on S = D_r A D_c (scaled_numeric.hpp)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <span>
#include <string>
#include <utility>

#include <gtlu/scaled_numeric.hpp>

namespace gtlu
{

namespace
{

/// 2^-e with |x| in [2^(e-1), 2^e): 1/x to a power of two (exact); 1
/// for 0 or a non-finite x (the LU's own tests then see it)
double pow2_inverse_of(double x) noexcept
{
  if (!(x > 0.0) || !std::isfinite(x)) {
    return 1.0;
  }
  int e = 0;
  (void)std::frexp(x, &e);
  return std::ldexp(1.0, -e);
}

Error size_error(const char* what)
{
  return Error {
      .status = Status::invalid,
      .message = std::string {"ScaledNumeric: "} + what,
  };
}

}  // namespace

ScaledNumeric::ScaledNumeric(SymbolicPtr symbolic) noexcept
    : m_num_(std::move(symbolic))
{
}

Expected<> ScaledNumeric::set_column_weights(std::span<const double> w)
{
  const auto& sym = m_num_.symbolic();
  if (!sym || std::cmp_not_equal(w.size(), sym->pattern().n)) {
    return std::unexpected(size_error("column weights of a wrong size"));
  }
  for (const double v : w) {
    if (!(v > 0.0) || !std::isfinite(v)) {
      return std::unexpected(
          size_error("column weights must be finite and > 0"));
    }
  }
  m_w_c_.resize(w.size());
  for (std::size_t j = 0; j < w.size(); ++j) {
    m_w_c_[j] = pow2_inverse_of(w[j]);
  }
  m_weighted_ = true;
  return {};
}

void ScaledNumeric::clear_column_weights() noexcept
{
  m_weighted_ = false;
}

Expected<> ScaledNumeric::scale(std::span<const double> values,
                                std::span<double> out,
                                bool recompute_rows)
{
  const auto& sym = m_num_.symbolic();
  if (!sym || std::cmp_not_equal(values.size(), sym->pattern().nnz())) {
    return std::unexpected(size_error("values of a wrong size"));
  }
  const auto& p = sym->pattern();
  const auto n = static_cast<std::size_t>(p.n);
  if (recompute_rows) {
    m_r_.resize(n);
    m_c_.resize(n);
    m_tmp_.resize(n);
    if (m_weighted_) {
      std::ranges::copy(m_w_c_, m_c_.begin());
    } else {
      std::ranges::fill(m_c_, 1.0);
    }
    std::ranges::fill(m_r_, 0.0);
    for (Index j = 0; j < p.n; ++j) {
      const double cj = m_c_[static_cast<std::size_t>(j)];
      for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
        auto& r = m_r_[static_cast<std::size_t>(p.row_idx[q])];
        r = std::max(r, std::abs(values[static_cast<std::size_t>(q)] * cj));
      }
    }
    for (auto& r : m_r_) {
      r = pow2_inverse_of(r);
    }
  } else if (m_r_.size() != n) {
    return std::unexpected(Error {
        .status = Status::invalid,
        .message = "ScaledNumeric: solve before a factor",
    });
  }
  for (Index j = 0; j < p.n; ++j) {
    const double cj = m_c_[static_cast<std::size_t>(j)];
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const auto t = static_cast<std::size_t>(q);
      out[t] = values[t] * m_r_[static_cast<std::size_t>(p.row_idx[q])] * cj;
    }
  }
  return {};
}

Expected<> ScaledNumeric::factor(std::span<const double> values)
{
  m_sv_.resize(values.size());
  if (auto s = scale(values, m_sv_, /*recompute_rows=*/true); !s) {
    return s;
  }
  return m_num_.factor(m_sv_);
}

Expected<> ScaledNumeric::refactor(std::span<const double> values)
{
  m_sv_.resize(values.size());
  if (auto s = scale(values, m_sv_, /*recompute_rows=*/true); !s) {
    return s;
  }
  return m_num_.refactor(m_sv_);
}

Expected<> ScaledNumeric::solve(std::span<double> rhs)
{
  if (rhs.size() != m_r_.size()) {
    return std::unexpected(size_error("rhs of a wrong size or no factor"));
  }
  for (std::size_t i = 0; i < rhs.size(); ++i) {
    rhs[i] *= m_r_[i];
  }
  auto s = m_num_.solve(rhs);
  for (std::size_t j = 0; j < rhs.size(); ++j) {
    rhs[j] *= m_c_[j];
  }
  return s;
}

Expected<> ScaledNumeric::solve_transpose(std::span<double> rhs)
{
  if (rhs.size() != m_c_.size()) {
    return std::unexpected(size_error("rhs of a wrong size or no factor"));
  }
  for (std::size_t j = 0; j < rhs.size(); ++j) {
    rhs[j] *= m_c_[j];
  }
  auto s = m_num_.solve_transpose(rhs);
  for (std::size_t i = 0; i < rhs.size(); ++i) {
    rhs[i] *= m_r_[i];
  }
  return s;
}

Expected<> ScaledNumeric::solve(std::span<const double> values,
                                std::span<double> rhs)
{
  if (rhs.size() != m_r_.size() || values.size() != m_sv_.size()) {
    return std::unexpected(size_error("sizes do not match the last factor"));
  }
  // the refinement's matrix in the scaled units: m_sv_ is rewritten only
  // when `values` are other than those of the factor
  if (values.data() != m_sv_.data()) {
    if (auto s = scale(values, m_sv_, /*recompute_rows=*/false); !s) {
      return s;
    }
  }
  for (std::size_t i = 0; i < rhs.size(); ++i) {
    rhs[i] *= m_r_[i];
  }
  auto s = m_num_.solve(m_sv_, rhs);
  for (std::size_t j = 0; j < rhs.size(); ++j) {
    rhs[j] *= m_c_[j];
  }
  return s;
}

Expected<double> ScaledNumeric::condest()
{
  return m_num_.condest(m_sv_);
}

}  // namespace gtlu
