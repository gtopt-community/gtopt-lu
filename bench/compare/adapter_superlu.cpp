// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      adapter_superlu.cpp
 * @brief     SuperLU (serial, BSD-3-Clause) in the external comparison
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * dgstrf / dgstrs through the public API: COLAMD (own) or the natural
 * column order (given), DiagPivotThresh 1.0 (SuperLU's default), no
 * equilibration (dgstrf has none; dgssvx would add it).  refactor =
 * dgstrf with SamePattern_SameRowPerm (same row permutation and L / U
 * storage).
 */

#include <format>
#include <string>
#include <vector>

#include <superlu/slu_ddefs.h>

#include "cmp_solver.hpp"

namespace gtlu_cmp
{

namespace
{

constexpr std::size_t ux(int i) noexcept
{
  return static_cast<std::size_t>(i);
}

class SuperluSolver final : public Solver
{
public:
  SuperluSolver()
  {
    set_default_options(&m_opt_);
    m_opt_.PrintStat = NO;
    StatInit(&m_stat_);
  }
  ~SuperluSolver() override
  {
    drop_lu();
    if (m_have_ac_) {
      Destroy_CompCol_Permuted(&m_ac_);
    }
    if (m_have_a_) {
      Destroy_SuperMatrix_Store(&m_a_);
    }
    StatFree(&m_stat_);
  }
  SuperluSolver(const SuperluSolver&) = delete;
  SuperluSolver& operator=(const SuperluSolver&) = delete;
  SuperluSolver(SuperluSolver&&) = delete;
  SuperluSolver& operator=(SuperluSolver&&) = delete;

  Outcome analyze(const Csc& a, bool natural) override
  {
    m_n_ = a.cols;
    m_p_ = a.p;
    m_i_ = a.i;
    m_vals_ = a.x;
    dCreate_CompCol_Matrix(&m_a_,
                           m_n_,
                           m_n_,
                           a.nnz(),
                           m_vals_.data(),
                           m_i_.data(),
                           m_p_.data(),
                           SLU_NC,
                           SLU_D,
                           SLU_GE);
    m_have_a_ = true;
    m_perm_c_.assign(ux(m_n_), 0);
    m_perm_r_.assign(ux(m_n_), 0);
    m_etree_.assign(ux(m_n_), 0);
    m_opt_.ColPerm = natural ? NATURAL : COLAMD;
    get_perm_c(natural ? 0 : 3, &m_a_, m_perm_c_.data());
    sp_preorder(&m_opt_, &m_a_, m_perm_c_.data(), m_etree_.data(), &m_ac_);
    m_have_ac_ = true;
    return {};
  }

  Outcome factor(std::span<const double> x) override
  {
    drop_lu();
    std::ranges::copy(x, m_vals_.begin());
    m_opt_.Fact = SamePattern;
    return run();
  }

  Outcome refactor(std::span<const double> x) override
  {
    if (!m_have_lu_) {
      return factor(x);
    }
    std::ranges::copy(x, m_vals_.begin());
    m_opt_.Fact = SamePattern_SameRowPerm;
    return run();
  }

  Outcome solve(std::span<double> b, bool transpose) override
  {
    SuperMatrix rhs {};
    dCreate_Dense_Matrix(&rhs, m_n_, 1, b.data(), m_n_, SLU_DN, SLU_D, SLU_GE);
    int info = 0;
    dgstrs(transpose ? TRANS : NOTRANS,
           &m_l_,
           &m_u_,
           m_perm_c_.data(),
           m_perm_r_.data(),
           &rhs,
           &m_stat_,
           &info);
    Destroy_SuperMatrix_Store(&rhs);
    return info == 0
        ? Outcome {}
        : Outcome {.ok = false, .message = std::format("dgstrs {}", info)};
  }

  [[nodiscard]] std::int64_t fill() const override
  {
    if (!m_have_lu_) {
      return -1;
    }
    // SuperLU's own count (its examples print nnz(L+U) this way)
    const auto* ls = static_cast<const SCformat*>(m_l_.Store);
    const auto* us = static_cast<const NCformat*>(m_u_.Store);
    return static_cast<std::int64_t>(ls->nnz) + us->nnz - m_n_;
  }

  [[nodiscard]] std::int64_t library_peak_bytes() const override
  {
    if (!m_have_lu_) {
      return -1;
    }
    mem_usage_t mu {};
    dQuerySpace(const_cast<SuperMatrix*>(&m_l_),  // NOLINT
                const_cast<SuperMatrix*>(&m_u_),  // NOLINT
                &mu);
    return static_cast<std::int64_t>(mu.total_needed);
  }

private:
  void drop_lu()
  {
    if (m_have_lu_) {
      Destroy_SuperNode_Matrix(&m_l_);
      Destroy_CompCol_Matrix(&m_u_);
      m_have_lu_ = false;
    }
  }

  Outcome run()
  {
    int_t info = 0;
    dgstrf(&m_opt_,
           &m_ac_,
           sp_ienv(2),
           sp_ienv(1),
           m_etree_.data(),
           nullptr,
           0,
           m_perm_c_.data(),
           m_perm_r_.data(),
           &m_l_,
           &m_u_,
           &m_glu_,
           &m_stat_,
           &info);
    if (info >= 0 && info <= m_n_) {
      m_have_lu_ = true;
    }
    if (info == 0) {
      return {};
    }
    if (info > 0 && info <= m_n_) {
      return {.ok = false,
              .singular = true,
              .message = std::format("zero pivot at {}", info)};
    }
    m_have_lu_ = false;
    return {.ok = false, .message = std::format("dgstrf {}", info)};
  }

  superlu_options_t m_opt_ {};
  SuperLUStat_t m_stat_ {};
  GlobalLU_t m_glu_ {};
  SuperMatrix m_a_ {};
  SuperMatrix m_ac_ {};
  SuperMatrix m_l_ {};
  SuperMatrix m_u_ {};
  bool m_have_a_ {false};
  bool m_have_ac_ {false};
  bool m_have_lu_ {false};
  std::vector<int> m_p_ {};
  std::vector<int> m_i_ {};
  std::vector<double> m_vals_ {};
  std::vector<int> m_perm_c_ {};
  std::vector<int> m_perm_r_ {};
  std::vector<int> m_etree_ {};
  int m_n_ {0};
};

}  // namespace

void register_superlu(std::vector<SolverEntry>& s)
{
  s.push_back(
      {.name = "superlu",
       .library = std::format(
           "SuperLU {}.{}", SUPERLU_MAJOR_VERSION, SUPERLU_MINOR_VERSION),
       .licence = "BSD-3-Clause",
       .given_order = true,
       .make = [] -> std::unique_ptr<Solver>
       { return std::make_unique<SuperluSolver>(); }});
}

}  // namespace gtlu_cmp
