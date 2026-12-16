// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      adapter_soplex.cpp
 * @brief     SoPlex's basis LU (SLUFactor, Apache-2.0) in the external
 *            comparison
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * soplex::SLUFactor<double>: load (its Markowitz factor with threshold
 * pivoting), solveRight (B x = b), solveLeft (B^T y = c).  No outside
 * order; refactor = load again.
 */

#include <format>
#include <memory>
#include <string>
#include <vector>

#include <soplex/config.h>
#include <soplex/slufactor.h>

#include "cmp_solver.hpp"

namespace gtlu_cmp
{

namespace
{

constexpr std::size_t ux(int i) noexcept
{
  return static_cast<std::size_t>(i);
}

class SoplexSolver final : public Solver
{
public:
  SoplexSolver()
  {
    m_lu_.setTolerances(std::make_shared<soplex::Tolerances>());
  }

  Outcome analyze(const Csc& a, bool /*natural*/) override
  {
    m_a_ = a;
    m_n_ = a.cols;
    m_cols_.clear();
    m_cols_.reserve(ux(m_n_));
    for (int j = 0; j < m_n_; ++j) {
      m_cols_.emplace_back(a.p[ux(j) + 1] - a.p[ux(j)]);
    }
    m_ptr_.resize(ux(m_n_));
    m_x_.reDim(m_n_);
    m_b_.reDim(m_n_);
    return {};
  }

  Outcome factor(std::span<const double> x) override
  {
    for (int j = 0; j < m_n_; ++j) {
      auto& c = m_cols_[ux(j)];
      c.clear();
      for (int q = m_a_.p[ux(j)]; q < m_a_.p[ux(j) + 1]; ++q) {
        c.add(m_a_.i[ux(q)], x[ux(q)]);
      }
      m_ptr_[ux(j)] = &c;
    }
    const auto st = m_lu_.load(m_ptr_.data(), m_n_);
    if (st == soplex::SLinSolver<double>::SINGULAR) {
      return {.ok = false, .singular = true, .message = "SINGULAR"};
    }
    if (st != soplex::SLinSolver<double>::OK) {
      return {
          .ok = false,
          .message = std::format("SLUFactor status {}", static_cast<int>(st))};
    }
    return {};
  }

  Outcome solve(std::span<double> b, bool transpose) override
  {
    for (int k = 0; k < m_n_; ++k) {
      m_b_[k] = b[ux(k)];
    }
    if (transpose) {
      m_lu_.solveLeft(m_x_, m_b_);
    } else {
      m_lu_.solveRight(m_x_, m_b_);
    }
    for (int k = 0; k < m_n_; ++k) {
      b[ux(k)] = m_x_[k];
    }
    return {};
  }

  [[nodiscard]] std::int64_t fill() const override { return m_lu_.memory(); }

private:
  soplex::SLUFactor<double> m_lu_ {};
  Csc m_a_ {};
  int m_n_ {0};
  std::vector<soplex::DSVectorBase<double>> m_cols_ {};
  std::vector<const soplex::SVectorBase<double>*> m_ptr_ {};
  soplex::VectorBase<double> m_x_ {0};
  soplex::VectorBase<double> m_b_ {0};
};

}  // namespace

void register_soplex(std::vector<SolverEntry>& s)
{
  s.push_back({.name = "soplex",
               .library = std::format("SoPlex {}.{}.{} SLUFactor",
                                      SOPLEX_VERSION_MAJOR,
                                      SOPLEX_VERSION_MINOR,
                                      SOPLEX_VERSION_PATCH),
               .licence = "Apache-2.0",
               .make = [] -> std::unique_ptr<Solver>
               { return std::make_unique<SoplexSolver>(); }});
}

}  // namespace gtlu_cmp
