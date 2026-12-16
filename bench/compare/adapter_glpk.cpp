// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      adapter_glpk.cpp
 * @brief     GLPK's basis factorisation (LU + Forrest–Tomlin, luf) in the
 *            external comparison (GPL-3.0: local only)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * GLPK exposes its LU only through a problem object: A is loaded as the
 * constraint matrix of an m x m LP whose structural columns are all
 * basic, so the basis matrix is (I | -A)(:, m+1..2m) = -A, and
 * glp_factorize / glp_ftran / glp_btran factor and solve with it (the
 * sign is undone).  Its default basis factorisation (LU, FT update).
 * No outside order; refactor = glp_factorize again (new values loaded
 * into the problem, which counts in the factor time).
 */

#include <format>
#include <string>
#include <vector>

#include <glpk.h>

#include "cmp_solver.hpp"

namespace gtlu_cmp
{

namespace
{

constexpr std::size_t ux(int i) noexcept
{
  return static_cast<std::size_t>(i);
}

class GlpkSolver final : public Solver
{
public:
  GlpkSolver()
      : m_p_(glp_create_prob())
  {
    glp_term_out(GLP_OFF);
  }
  ~GlpkSolver() override { glp_delete_prob(m_p_); }
  GlpkSolver(const GlpkSolver&) = delete;
  GlpkSolver& operator=(const GlpkSolver&) = delete;
  GlpkSolver(GlpkSolver&&) = delete;
  GlpkSolver& operator=(GlpkSolver&&) = delete;

  Outcome analyze(const Csc& a, bool /*natural*/) override
  {
    m_a_ = a;
    m_n_ = a.cols;
    glp_add_rows(m_p_, m_n_);
    glp_add_cols(m_p_, m_n_);
    for (int k = 1; k <= m_n_; ++k) {
      glp_set_row_stat(m_p_, k, GLP_NL);
      glp_set_col_stat(m_p_, k, GLP_BS);
    }
    m_ri_.assign(ux(m_n_) + 1, 0);
    m_rv_.assign(ux(m_n_) + 1, 0.0);
    m_x_.assign(ux(m_n_) + 1, 0.0);
    return {};
  }

  Outcome factor(std::span<const double> x) override
  {
    for (int j = 0; j < m_n_; ++j) {
      int len = 0;
      for (int q = m_a_.p[ux(j)]; q < m_a_.p[ux(j) + 1]; ++q) {
        ++len;
        m_ri_[ux(len)] = m_a_.i[ux(q)] + 1;
        m_rv_[ux(len)] = x[ux(q)];
      }
      glp_set_mat_col(m_p_, j + 1, len, m_ri_.data(), m_rv_.data());
    }
    const int st = glp_factorize(m_p_);
    if (st == GLP_ESING || st == GLP_ECOND) {
      return {.ok = false,
              .singular = true,
              .message = st == GLP_ESING ? "GLP_ESING" : "GLP_ECOND"};
    }
    if (st != 0) {
      return {.ok = false, .message = std::format("glp_factorize {}", st)};
    }
    m_head_.resize(ux(m_n_));
    for (int k = 1; k <= m_n_; ++k) {
      // basis position k holds column head - m (a structural)
      m_head_[ux(k - 1)] = glp_get_bhead(m_p_, k) - m_n_ - 1;
    }
    return {};
  }

  Outcome solve(std::span<double> b, bool transpose) override
  {
    if (transpose) {
      // (-A)^T y = -c: c by column -> by position
      for (int k = 0; k < m_n_; ++k) {
        m_x_[ux(k) + 1] = -b[ux(m_head_[ux(k)])];
      }
      glp_btran(m_p_, m_x_.data());
      for (int r = 0; r < m_n_; ++r) {
        b[ux(r)] = m_x_[ux(r) + 1];
      }
    } else {
      for (int r = 0; r < m_n_; ++r) {
        m_x_[ux(r) + 1] = b[ux(r)];
      }
      glp_ftran(m_p_, m_x_.data());
      for (int k = 0; k < m_n_; ++k) {
        b[ux(m_head_[ux(k)])] = -m_x_[ux(k) + 1];
      }
    }
    return {};
  }

  [[nodiscard]] std::int64_t fill() const override { return -1; }

private:
  glp_prob* m_p_;
  Csc m_a_ {};
  int m_n_ {0};
  std::vector<int> m_ri_ {};
  std::vector<double> m_rv_ {};
  std::vector<double> m_x_ {};
  std::vector<int> m_head_ {};
};

}  // namespace

void register_glpk(std::vector<SolverEntry>& s)
{
  s.push_back({.name = "glpk",
               .library = std::format("GLPK {}.{} basis factorisation (luf)",
                                      GLP_MAJOR_VERSION,
                                      GLP_MINOR_VERSION),
               .licence = "GPL-3.0-or-later",
               .make = [] -> std::unique_ptr<Solver>
               { return std::make_unique<GlpkSolver>(); }});
}

}  // namespace gtlu_cmp
