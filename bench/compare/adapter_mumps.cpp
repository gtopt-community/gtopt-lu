// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      adapter_mumps.cpp
 * @brief     MUMPS, sequential (CeCILL-C), in the external comparison
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * dmumps_c with the sequential MPI stub: unsymmetric (SYM = 0) or
 * general symmetric (SYM = 2, lower triangle) LDL^T; its automatic
 * ordering, row permutation and scaling (own) or the given order
 * (ICNTL(7) = 1, PERM_IN = identity); no iterative refinement
 * (ICNTL(10) = 0, the default); refactor = JOB 2 again.
 */

#include <format>
#include <numeric>
#include <string>
#include <vector>

#include <dmumps_c.h>

#include "cmp_solver.hpp"

namespace gtlu_cmp
{

namespace
{

constexpr std::size_t ux(int i) noexcept
{
  return static_cast<std::size_t>(i);
}

constexpr int k_use_comm_world = -987654;

/// MUMPS's ICNTL(i) / INFOG(i) are 1-based in its documentation.
int& icntl(DMUMPS_STRUC_C& id, int i)
{
  return id.icntl[ux(i - 1)];
}

int infog(const DMUMPS_STRUC_C& id, int i)
{
  return id.infog[ux(i - 1)];
}

/// INFOG values that may be negative = millions.
std::int64_t big(int v)
{
  return v < 0 ? static_cast<std::int64_t>(-v) * 1000000 : v;
}

class MumpsSolver final : public Solver
{
public:
  explicit MumpsSolver(bool symmetric)
      : m_symmetric_(symmetric)
  {
    m_id_.comm_fortran = k_use_comm_world;
    m_id_.par = 1;
    m_id_.sym = symmetric ? 2 : 0;
    m_id_.job = -1;
    dmumps_c(&m_id_);
    icntl(m_id_, 1) = -1;
    icntl(m_id_, 2) = -1;
    icntl(m_id_, 3) = -1;
    icntl(m_id_, 4) = 0;
  }
  ~MumpsSolver() override
  {
    m_id_.job = -2;
    dmumps_c(&m_id_);
  }
  MumpsSolver(const MumpsSolver&) = delete;
  MumpsSolver& operator=(const MumpsSolver&) = delete;
  MumpsSolver(MumpsSolver&&) = delete;
  MumpsSolver& operator=(MumpsSolver&&) = delete;

  Outcome analyze(const Csc& a, bool natural) override
  {
    // coordinate format, 1-based; the symmetric mode takes the lower
    // triangle; `m_from_` maps the entries to the full CSC slots
    m_irn_.clear();
    m_jcn_.clear();
    m_from_.clear();
    for (int j = 0; j < a.cols; ++j) {
      for (int q = a.p[ux(j)]; q < a.p[ux(j) + 1]; ++q) {
        const int r = a.i[ux(q)];
        if (m_symmetric_ && r < j) {
          continue;
        }
        m_irn_.push_back(r + 1);
        m_jcn_.push_back(j + 1);
        m_from_.push_back(q);
      }
    }
    m_vals_.assign(m_from_.size(), 0.0);
    for (std::size_t k = 0; k < m_from_.size(); ++k) {
      m_vals_[k] = a.x[ux(m_from_[k])];
    }
    m_id_.n = a.cols;
    m_id_.nnz = static_cast<MUMPS_INT8>(m_irn_.size());
    m_id_.irn = m_irn_.data();
    m_id_.jcn = m_jcn_.data();
    m_id_.a = m_vals_.data();
    if (natural) {
      m_perm_.resize(ux(a.cols));
      std::ranges::iota(m_perm_, 1);
      icntl(m_id_, 7) = 1;
      m_id_.perm_in = m_perm_.data();
    }
    m_id_.job = 1;
    dmumps_c(&m_id_);
    m_rhs_.resize(ux(a.cols));
    return status("analysis");
  }

  Outcome factor(std::span<const double> x) override
  {
    for (std::size_t k = 0; k < m_from_.size(); ++k) {
      m_vals_[k] = x[ux(m_from_[k])];
    }
    m_id_.job = 2;
    dmumps_c(&m_id_);
    // INFOG(1) = -9 / -8: the estimated workspace was too small (delayed
    // pivots); the MUMPS manual's remedy is a larger ICNTL(14) and a new
    // factorisation, as a solver driver does
    for (int retry = 0;
         retry < 4 && (infog(m_id_, 1) == -9 || infog(m_id_, 1) == -8);
         ++retry)
    {
      icntl(m_id_, 14) = (2 * icntl(m_id_, 14)) + 20;
      ++m_retries_;
      dmumps_c(&m_id_);
    }
    return status("factorization");
  }

  Outcome solve(std::span<double> b, bool transpose) override
  {
    m_id_.rhs = b.data();
    icntl(m_id_, 9) = transpose && !m_symmetric_ ? 0 : 1;
    m_id_.job = 3;
    dmumps_c(&m_id_);
    return status("solve");
  }

  [[nodiscard]] std::int64_t fill() const override
  {
    return big(infog(m_id_, 29));
  }

  [[nodiscard]] std::int64_t library_peak_bytes() const override
  {
    return big(infog(m_id_, 21)) * 1000000;
  }

  [[nodiscard]] nlohmann::json stats() const override
  {
    return {{"ordering", infog(m_id_, 7)},
            {"null_pivots", infog(m_id_, 28)},
            {"delayed_pivots", infog(m_id_, 13)},
            {"negative_pivots", infog(m_id_, 12)},
            {"workspace_retries", m_retries_},
            {"icntl14", m_id_.icntl[13]}};
  }

private:
  [[nodiscard]] Outcome status(std::string_view what) const
  {
    const int e = infog(m_id_, 1);
    if (e >= 0) {
      return {.ok = true, .singular = infog(m_id_, 28) > 0};
    }
    return {
        .ok = false,
        .singular = e == -10,
        .message = std::format(
            "MUMPS {} INFOG(1) = {} INFOG(2) = {}", what, e, infog(m_id_, 2))};
  }

  bool m_symmetric_;
  int m_retries_ {0};
  DMUMPS_STRUC_C m_id_ {};
  std::vector<int> m_irn_ {};
  std::vector<int> m_jcn_ {};
  std::vector<int> m_from_ {};
  std::vector<int> m_perm_ {};
  std::vector<double> m_vals_ {};
  std::vector<double> m_rhs_ {};
};

}  // namespace

void register_mumps(std::vector<SolverEntry>& s)
{
  const std::string lib = std::format("MUMPS {} (sequential)", MUMPS_VERSION);
  s.push_back({.name = "mumps",
               .library = lib,
               .licence = "CECILL-C",
               .given_order = true,
               .make = [] -> std::unique_ptr<Solver>
               { return std::make_unique<MumpsSolver>(false); }});
  s.push_back({.name = "mumps_sym",
               .library = lib + " LDL^T",
               .licence = "CECILL-C",
               .symmetric_only = true,
               .given_order = true,
               .make = [] -> std::unique_ptr<Solver>
               { return std::make_unique<MumpsSolver>(true); }});
}

}  // namespace gtlu_cmp
