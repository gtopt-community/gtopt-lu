// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      adapter_eigen.cpp
 * @brief     Eigen SparseLU (MPL-2.0) in the external comparison
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Eigen::SparseLU with COLAMD (own) or the natural order (given);
 * refactor = factorize again (Eigen keeps no pivot sequence).  Called
 * directly, not through gtlu's Eigen backend, so the numbers are
 * Eigen's alone.  EIGEN_DONT_PARALLELIZE: one thread.
 */

#include <format>
#include <string>
#include <vector>

#include <Eigen/OrderingMethods>
#include <Eigen/SparseCore>
#include <Eigen/SparseLU>

#include "cmp_solver.hpp"

namespace gtlu_cmp
{

namespace
{

using Mat = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;

/// SparseLU with read access to its fill counts (protected members).
template<class Ordering>
class Lu : public Eigen::SparseLU<Mat, Ordering>
{
public:
  [[nodiscard]] std::int64_t nnz_lu() const
  {
    return static_cast<std::int64_t>(this->m_nnzL) + this->m_nnzU;
  }
};

template<class Ordering>
class EigenSolver final : public Solver
{
public:
  Outcome analyze(const Csc& a, bool /*natural: the ordering type*/) override
  {
    m_a_ = Eigen::Map<const Mat>(
        a.rows, a.cols, a.nnz(), a.p.data(), a.i.data(), a.x.data());
    m_lu_.analyzePattern(m_a_);
    return {};
  }

  Outcome factor(std::span<const double> x) override
  {
    std::ranges::copy(x, m_a_.valuePtr());
    m_lu_.factorize(m_a_);
    if (m_lu_.info() != Eigen::Success) {
      return {.ok = false,
              .singular = m_lu_.info() == Eigen::NumericalIssue,
              .message = m_lu_.lastErrorMessage()};
    }
    return {};
  }

  Outcome solve(std::span<double> b, bool transpose) override
  {
    Eigen::Map<Eigen::VectorXd> v(b.data(),
                                  static_cast<Eigen::Index>(b.size()));
    if (transpose) {
      m_x_ = m_lu_.transpose().solve(v);
    } else {
      m_x_ = m_lu_.solve(v);
    }
    v = m_x_;
    return {};
  }

  [[nodiscard]] std::int64_t fill() const override
  {
    // as SuperLU (Eigen's SparseLU is its port): supernodal L with the
    // diagonal blocks, U outside them, the pivots counted once
    return m_lu_.nnz_lu() - m_a_.cols();
  }

private:
  Mat m_a_ {};
  Lu<Ordering> m_lu_ {};
  Eigen::VectorXd m_x_ {};
};

}  // namespace

void register_eigen(std::vector<SolverEntry>& s)
{
  const auto lib = std::format("Eigen SparseLU {}.{}.{}",
                               EIGEN_WORLD_VERSION,
                               EIGEN_MAJOR_VERSION,
                               EIGEN_MINOR_VERSION);
  s.push_back(
      {.name = "eigen",
       .library = lib + " (COLAMD)",
       .licence = "MPL-2.0",
       .make = [] -> std::unique_ptr<Solver>
       {
         return std::make_unique<EigenSolver<Eigen::COLAMDOrdering<int>>>();
       }});
  s.push_back(
      {.name = "eigen_natural",
       .library = lib + " (natural order)",
       .licence = "MPL-2.0",
       .given_order = true,
       .given_only = true,
       .make = [] -> std::unique_ptr<Solver>
       {
         return std::make_unique<EigenSolver<Eigen::NaturalOrdering<int>>>();
       }});
}

}  // namespace gtlu_cmp
