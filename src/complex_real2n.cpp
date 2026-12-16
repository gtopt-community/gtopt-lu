// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      complex_real2n.cpp
 * @brief     A complex system as its real 2n form (complex_real2n.hpp)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtlu/complex_real2n.hpp>

namespace gtlu
{

namespace
{

std::unexpected<Error> real2n_invalid(std::string message)
{
  return std::unexpected(Error {
      .status = Status::invalid,
      .message = "complex real2n: " + std::move(message),
  });
}

constexpr std::size_t r2n_ux(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

}  // namespace

Expected<> ComplexReal2nLu::analyze(const Pattern& p,
                                    const ComplexReal2nOptions& opts)
{
  m_num_.reset();
  // the node order validates the pattern too
  auto order = amd_order(p);
  if (!order) {
    return std::unexpected(order.error());
  }
  const Index n = p.n;
  m_n_ = n;
  m_cp_ = p;
  m_rotate_ = opts.rotate_rows;
  m_pos_.assign(r2n_ux(n), 0);
  // the diagonal-pivot modes eliminate in this order: a fill-reducing
  // node order (threshold re-orders the 2n columns itself)
  if (opts.pivot != Real2nPivot::threshold) {
    for (Index k = 0; k < n; ++k) {
      m_pos_[r2n_ux((*order)[r2n_ux(k)])] = k;
    }
  } else {
    for (Index k = 0; k < n; ++k) {
      m_pos_[r2n_ux(k)] = k;
    }
  }
  RawPatternBuilder pb(2 * n);
  m_diag_.assign(r2n_ux(n), -1);
  for (Index j = 0; j < n; ++j) {
    const Index cj = 2 * m_pos_[r2n_ux(j)];
    for (Index s = p.col_ptr[j]; s < p.col_ptr[j + 1]; ++s) {
      const Index i = p.row_idx[s];
      const Index ri = 2 * m_pos_[r2n_ux(i)];
      pb.add(ri, cj);  // Re
      pb.add(ri + 1, cj);  // Im
      pb.add(ri, cj + 1);  // -Im
      pb.add(ri + 1, cj + 1);  // Re
      if (i == j) {
        m_diag_[r2n_ux(i)] = s;
      }
    }
  }
  IndexVector<Index> slot;
  Pattern rp = pb.finish(slot);
  if (rp.col_ptr.empty()) {
    return real2n_invalid("the real pattern could not be built");
  }
  m_slot_.assign(slot.begin(), slot.end());
  Options lo = opts.lu;
  lo.block_pivot_starts.clear();
  switch (opts.pivot) {
    case Real2nPivot::static_order:
      lo.pivoting = Pivoting::static_order;
      break;
    case Real2nPivot::block_2x2:
      lo.pivoting = Pivoting::static_order;
      lo.block_pivot_starts.resize(r2n_ux(n));
      for (Index k = 0; k < n; ++k) {
        lo.block_pivot_starts[r2n_ux(k)] = 2 * k;
      }
      break;
    case Real2nPivot::threshold:
      lo.pivoting = Pivoting::threshold;
      break;
  }
  m_values_.assign(r2n_ux(rp.nnz()), 0.0);
  m_rhs_.assign(r2n_ux(2 * n), 0.0);
  m_turn_.assign(r2n_ux(n), Complex {1.0, 0.0});
  auto sym = gtlu::analyze(Backend::builtin, std::move(rp), lo);
  if (!sym) {
    return std::unexpected(sym.error());
  }
  m_num_.emplace(std::move(*sym));
  return {};
}

Expected<> ComplexReal2nLu::factor(std::span<const Complex> values)
{
  if (!m_num_) {
    return real2n_invalid("factor before analyze");
  }
  if (std::cmp_not_equal(values.size(), m_cp_.nnz())) {
    return real2n_invalid("values of a wrong size");
  }
  for (Index i = 0; i < m_n_; ++i) {
    Complex t {1.0, 0.0};
    if (const Index s = m_diag_[r2n_ux(i)]; m_rotate_ && s >= 0) {
      const Complex d = values[r2n_ux(s)];
      if (const double a = std::abs(d); a > 0.0 && std::isfinite(a)) {
        t = std::conj(d) / a;
      }
    }
    m_turn_[r2n_ux(i)] = t;
  }
  std::ranges::fill(m_values_, 0.0);
  for (Index j = 0; j < m_n_; ++j) {
    for (Index s = m_cp_.col_ptr[j]; s < m_cp_.col_ptr[j + 1]; ++s) {
      const Complex y = m_turn_[r2n_ux(m_cp_.row_idx[s])] * values[r2n_ux(s)];
      const std::size_t b = 4 * r2n_ux(s);
      m_values_[r2n_ux(m_slot_[b])] += y.real();
      m_values_[r2n_ux(m_slot_[b + 1])] += y.imag();
      m_values_[r2n_ux(m_slot_[b + 2])] -= y.imag();
      m_values_[r2n_ux(m_slot_[b + 3])] += y.real();
    }
  }
  return m_num_->factor(m_values_);
}

Expected<> ComplexReal2nLu::solve(std::span<Complex> rhs)
{
  if (!m_num_ || std::cmp_not_equal(rhs.size(), m_n_)) {
    return real2n_invalid("solve before analyze or rhs of a wrong size");
  }
  // T b at the real positions
  for (Index i = 0; i < m_n_; ++i) {
    const Complex b = m_turn_[r2n_ux(i)] * rhs[r2n_ux(i)];
    const std::size_t pi = 2 * r2n_ux(m_pos_[r2n_ux(i)]);
    m_rhs_[pi] = b.real();
    m_rhs_[pi + 1] = b.imag();
  }
  if (auto s = m_num_->solve(m_rhs_); !s) {
    return s;
  }
  for (Index j = 0; j < m_n_; ++j) {
    const std::size_t pj = 2 * r2n_ux(m_pos_[r2n_ux(j)]);
    rhs[r2n_ux(j)] = Complex {m_rhs_[pj], m_rhs_[pj + 1]};
  }
  return {};
}

Expected<> ComplexReal2nLu::solve_conjugate_transpose(std::span<Complex> rhs)
{
  if (!m_num_ || std::cmp_not_equal(rhs.size(), m_n_)) {
    return real2n_invalid("solve before analyze or rhs of a wrong size");
  }
  // A = T^H S: A^H x = b is S^H (T x) = b, and the real form of S^H is
  // the transpose of S's
  for (Index j = 0; j < m_n_; ++j) {
    const std::size_t pj = 2 * r2n_ux(m_pos_[r2n_ux(j)]);
    m_rhs_[pj] = rhs[r2n_ux(j)].real();
    m_rhs_[pj + 1] = rhs[r2n_ux(j)].imag();
  }
  if (auto s = m_num_->solve_transpose(m_rhs_); !s) {
    return s;
  }
  for (Index i = 0; i < m_n_; ++i) {
    const std::size_t pi = 2 * r2n_ux(m_pos_[r2n_ux(i)]);
    rhs[r2n_ux(i)] =
        std::conj(m_turn_[r2n_ux(i)]) * Complex {m_rhs_[pi], m_rhs_[pi + 1]};
  }
  return {};
}

}  // namespace gtlu
