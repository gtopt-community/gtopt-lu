// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      adapter_pardiso.cpp
 * @brief     Intel MKL PARDISO (sequential MKL) in the external comparison
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * mtype 11 (real unsymmetric) or -2 (real symmetric indefinite, upper
 * triangle by rows = our lower triangle by columns); 0-based CSR; METIS
 * (own) or a user permutation = identity (given, iparm[4] = 1); MKL's
 * defaults otherwise (weighted matching and scaling for mtype 11, pivot
 * perturbation 1e-13 / 1e-8).  iparm[7] = 0: no refinement steps are
 * requested; PARDISO still runs two automatically after perturbed pivots
 * (reported as `refinement_steps`).  refactor = phase 22 again.
 */

#include <array>
#include <format>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

#include <mkl/mkl_pardiso.h>
#include <mkl/mkl_service.h>
#include <mkl/mkl_version.h>

#include "cmp_solver.hpp"

namespace gtlu_cmp
{

namespace
{

constexpr std::size_t ux(MKL_INT i) noexcept
{
  return static_cast<std::size_t>(i);
}

class PardisoSolver final : public Solver
{
public:
  explicit PardisoSolver(bool symmetric)
      : m_mtype_(symmetric ? -2 : 11)
  {
    mkl_set_num_threads(1);
    pardisoinit(static_cast<void*>(m_pt_.data()), &m_mtype_, m_iparm_.data());
    m_iparm_[0] = 1;  // iparm set by hand from here
    m_iparm_[7] = 0;  // no refinement requested
    m_iparm_[17] = -1;  // report nnz(factors)
    m_iparm_[26] = 0;  // no matrix checker
    m_iparm_[34] = 1;  // 0-based
  }
  ~PardisoSolver() override
  {
    if (m_n_ > 0) {
      std::ignore = raw_call(-1, nullptr, nullptr);
    }
  }
  PardisoSolver(const PardisoSolver&) = delete;
  PardisoSolver& operator=(const PardisoSolver&) = delete;
  PardisoSolver(PardisoSolver&&) = delete;
  PardisoSolver& operator=(PardisoSolver&&) = delete;

  Outcome analyze(const Csc& a, bool natural) override
  {
    m_n_ = a.cols;
    // A by rows (the CSC of A^T), the symmetric mode its upper triangle
    Csc idx = a;
    for (int q = 0; q < a.nnz(); ++q) {
      idx.x[ux(q)] = static_cast<double>(q) + 1.0;  // slot + 1
    }
    const bool sym = m_mtype_ != 11;
    // sym: the lower CSC is the upper CSR (same arrays); the diagonal
    // entries it adds are zeros (slot + 1 = 0 -> -1)
    const Csc rows =
        sym ? lower_triangle(idx, /*with_diagonal=*/true) : transpose(idx);
    m_ia_ = rows.p;
    m_ja_ = rows.i;
    m_from_.resize(rows.x.size());
    for (std::size_t k = 0; k < rows.x.size(); ++k) {
      m_from_[k] = static_cast<int>(rows.x[k]) - 1;
    }
    m_vals_.assign(m_from_.size(), 0.0);
    load(a.x);
    m_perm_.resize(ux(m_n_));
    if (natural) {
      std::ranges::iota(m_perm_, 0);
      m_iparm_[4] = 1;
    } else {
      m_iparm_[1] = 2;  // METIS
    }
    m_x_.resize(ux(m_n_));
    return call(11, nullptr, nullptr);
  }

  Outcome factor(std::span<const double> x) override
  {
    load(x);
    return call(22, nullptr, nullptr);
  }

  Outcome solve(std::span<double> b, bool transpose) override
  {
    m_iparm_[11] = transpose && m_mtype_ == 11 ? 2 : 0;
    auto st = call(33, b.data(), m_x_.data());
    std::ranges::copy(m_x_, b.begin());
    return st;
  }

  [[nodiscard]] std::int64_t fill() const override { return m_iparm_[17]; }

  [[nodiscard]] std::int64_t library_peak_bytes() const override
  {
    return 1024
        * std::max<std::int64_t>(m_iparm_[14], m_iparm_[15] + m_iparm_[16]);
  }

  [[nodiscard]] nlohmann::json stats() const override
  {
    return {{"perturbed_pivots", m_iparm_[13]},
            {"refinement_steps", m_iparm_[6]},
            {"positive_pivots", m_iparm_[21]},
            {"negative_pivots", m_iparm_[22]}};
  }

private:
  void load(std::span<const double> x)
  {
    for (std::size_t k = 0; k < m_from_.size(); ++k) {
      const int f = m_from_[k];
      m_vals_[k] = f >= 0 ? x[ux(f)] : 0.0;
    }
  }

  /// The PARDISO call; returns its error code.
  [[nodiscard]] MKL_INT raw_call(MKL_INT phase, double* b, double* x) noexcept
  {
    const MKL_INT maxfct = 1;
    const MKL_INT mnum = 1;
    const MKL_INT nrhs = 1;
    const MKL_INT msglvl = 0;
    MKL_INT error = 0;
    pardiso(static_cast<void*>(m_pt_.data()),
            &maxfct,
            &mnum,
            &m_mtype_,
            &phase,
            &m_n_,
            m_vals_.data(),
            m_ia_.data(),
            m_ja_.data(),
            m_perm_.data(),
            &nrhs,
            m_iparm_.data(),
            &msglvl,
            b,
            x,
            &error);
    return error;
  }

  Outcome call(MKL_INT phase, double* b, double* x)
  {
    const MKL_INT error = raw_call(phase, b, x);
    if (error != 0) {
      return {
          .ok = false,
          .singular = error == -4,
          .message = std::format("pardiso phase {} error {}", phase, error)};
    }
    return {.ok = true, .singular = phase == 22 && m_iparm_[13] > 0};
  }

  MKL_INT m_mtype_;
  std::array<void*, 64> m_pt_ {};
  std::array<MKL_INT, 64> m_iparm_ {};
  MKL_INT m_n_ {0};
  std::vector<MKL_INT> m_ia_ {};
  std::vector<MKL_INT> m_ja_ {};
  std::vector<MKL_INT> m_perm_ {};
  std::vector<int> m_from_ {};
  std::vector<double> m_vals_ {};
  std::vector<double> m_x_ {};
};

}  // namespace

void register_pardiso(std::vector<SolverEntry>& s)
{
  const auto lib = std::format("Intel MKL PARDISO {}.{}.{} (sequential)",
                               __INTEL_MKL__,
                               __INTEL_MKL_MINOR__,
                               __INTEL_MKL_UPDATE__);
  s.push_back({.name = "pardiso",
               .library = lib,
               .licence = "ISSL (Intel Simplified Software License)",
               .given_order = true,
               .make = [] -> std::unique_ptr<Solver>
               { return std::make_unique<PardisoSolver>(false); }});
  s.push_back({.name = "pardiso_sym",
               .library = lib + " symmetric indefinite",
               .licence = "ISSL (Intel Simplified Software License)",
               .symmetric_only = true,
               .given_order = true,
               .make = [] -> std::unique_ptr<Solver>
               { return std::make_unique<PardisoSolver>(true); }});
}

}  // namespace gtlu_cmp
