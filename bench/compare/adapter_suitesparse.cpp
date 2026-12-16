// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      adapter_suitesparse.cpp
 * @brief     KLU, UMFPACK and CHOLMOD (SuiteSparse) in the external
 *            comparison, through their public C APIs
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * KLU is LGPL-2.1+, UMFPACK and CHOLMOD (Supernodal) GPL-2.0+: linked
 * only into the local comparison executable, never distributed
 * (bench/compare/README.md).
 */

#include <array>
#include <cstring>
#include <format>
#include <string>
#include <vector>

#include <suitesparse/cholmod.h>
#include <suitesparse/klu.h>
#include <suitesparse/umfpack.h>

#include "cmp_solver.hpp"

namespace gtlu_cmp
{

namespace
{

constexpr std::size_t ux(int i) noexcept
{
  return static_cast<std::size_t>(i);
}

/// KLU: BTF + AMD (own order) or the given order without BTF, partial
/// pivoting with KLU's tol 0.001 and its default row scaling; refactor =
/// klu_refactor (same pivots).
class KluSolver final : public Solver
{
public:
  KluSolver() { klu_defaults(&m_c_); }
  ~KluSolver() override
  {
    klu_free_numeric(&m_num_, &m_c_);
    klu_free_symbolic(&m_sym_, &m_c_);
  }
  KluSolver(const KluSolver&) = delete;
  KluSolver& operator=(const KluSolver&) = delete;
  KluSolver(KluSolver&&) = delete;
  KluSolver& operator=(KluSolver&&) = delete;

  Outcome analyze(const Csc& a, bool natural) override
  {
    m_p_ = a.p;
    m_i_ = a.i;
    m_n_ = a.cols;
    if (natural) {
      m_c_.btf = 0;
      m_sym_ = klu_analyze_given(
          m_n_, m_p_.data(), m_i_.data(), nullptr, nullptr, &m_c_);
    } else {
      m_sym_ = klu_analyze(m_n_, m_p_.data(), m_i_.data(), &m_c_);
    }
    if (m_sym_ == nullptr) {
      return {.ok = false,
              .message = std::format("klu_analyze status {}", m_c_.status)};
    }
    return {};
  }

  Outcome factor(std::span<const double> x) override
  {
    klu_free_numeric(&m_num_, &m_c_);
    m_x_ = x.data();
    m_num_ = klu_factor(m_p_.data(),
                        m_i_.data(),
                        const_cast<double*>(x.data()),  // NOLINT
                        m_sym_,
                        &m_c_);
    return status(m_num_ != nullptr);
  }

  Outcome refactor(std::span<const double> x) override
  {
    if (m_num_ == nullptr) {
      return factor(x);
    }
    m_x_ = x.data();
    const int ok = klu_refactor(m_p_.data(),
                                m_i_.data(),
                                const_cast<double*>(x.data()),  // NOLINT
                                m_sym_,
                                m_num_,
                                &m_c_);
    return status(ok != 0);
  }

  Outcome solve(std::span<double> b, bool transpose) override
  {
    const int ok = transpose
        ? klu_tsolve(m_sym_, m_num_, m_n_, 1, b.data(), &m_c_)
        : klu_solve(m_sym_, m_num_, m_n_, 1, b.data(), &m_c_);
    return ok != 0 ? Outcome {} : Outcome {.ok = false, .message = "solve"};
  }

  [[nodiscard]] std::int64_t fill() const override
  {
    if (m_num_ == nullptr) {
      return -1;
    }
    return static_cast<std::int64_t>(m_num_->lnz) + m_num_->unz - m_n_
        + m_sym_->nzoff;
  }

  [[nodiscard]] std::int64_t library_peak_bytes() const override
  {
    return static_cast<std::int64_t>(m_c_.mempeak);
  }

  [[nodiscard]] nlohmann::json stats() const override
  {
    if (m_num_ == nullptr) {
      return nlohmann::json::object();
    }
    klu_rgrowth(const_cast<int*>(m_p_.data()),  // NOLINT (read only)
                const_cast<int*>(m_i_.data()),  // NOLINT (read only)
                const_cast<double*>(m_x_),  // NOLINT
                m_sym_,
                m_num_,
                &m_c_);
    klu_rcond(m_sym_, m_num_, &m_c_);
    return {{"rgrowth", m_c_.rgrowth},
            {"rcond", m_c_.rcond},
            {"btf_blocks", m_sym_->nblocks},
            {"numerical_rank", m_c_.numerical_rank},
            {"noffdiag", m_c_.noffdiag}};
  }

private:
  Outcome status(bool ok) const
  {
    if (m_c_.status == KLU_SINGULAR) {
      return {.ok = ok, .singular = true, .message = "KLU_SINGULAR"};
    }
    if (!ok || m_c_.status != KLU_OK) {
      return {.ok = false,
              .message = std::format("klu status {}", m_c_.status)};
    }
    return {};
  }

  mutable klu_common m_c_ {};
  klu_symbolic* m_sym_ {nullptr};
  klu_numeric* m_num_ {nullptr};
  std::vector<int> m_p_ {};
  std::vector<int> m_i_ {};
  const double* m_x_ {nullptr};
  int m_n_ {0};
};

/// UMFPACK: its automatic strategy and ordering (own) or no fill
/// reducing ordering with Q fixed (given); no iterative refinement in
/// the solves (IRSTEP 0).  It has no same-pivot refactor: refactor is
/// umfpack_di_numeric again on the kept symbolic object.
class UmfpackSolver final : public Solver
{
public:
  UmfpackSolver()
  {
    umfpack_di_defaults(m_control_.data());
    m_control_[UMFPACK_IRSTEP] = 0;
    m_control_[UMFPACK_PRL] = 0;
  }
  ~UmfpackSolver() override
  {
    umfpack_di_free_numeric(&m_num_);
    umfpack_di_free_symbolic(&m_sym_);
  }
  UmfpackSolver(const UmfpackSolver&) = delete;
  UmfpackSolver& operator=(const UmfpackSolver&) = delete;
  UmfpackSolver(UmfpackSolver&&) = delete;
  UmfpackSolver& operator=(UmfpackSolver&&) = delete;

  Outcome analyze(const Csc& a, bool natural) override
  {
    m_p_ = a.p;
    m_i_ = a.i;
    m_n_ = a.cols;
    m_b_.resize(ux(m_n_));
    if (natural) {
      m_control_[UMFPACK_ORDERING] = UMFPACK_ORDERING_NONE;
      m_control_[UMFPACK_FIXQ] = 1;
    }
    const int st = umfpack_di_symbolic(m_n_,
                                       m_n_,
                                       m_p_.data(),
                                       m_i_.data(),
                                       a.x.data(),
                                       &m_sym_,
                                       m_control_.data(),
                                       m_info_.data());
    if (st != UMFPACK_OK) {
      return {.ok = false, .message = std::format("umfpack_symbolic {}", st)};
    }
    return {};
  }

  Outcome factor(std::span<const double> x) override
  {
    umfpack_di_free_numeric(&m_num_);
    m_x_ = x.data();
    const int st = umfpack_di_numeric(m_p_.data(),
                                      m_i_.data(),
                                      x.data(),
                                      m_sym_,
                                      &m_num_,
                                      m_control_.data(),
                                      m_info_.data());
    if (st == UMFPACK_WARNING_singular_matrix) {
      return {.ok = true, .singular = true, .message = "singular"};
    }
    if (st != UMFPACK_OK) {
      return {.ok = false, .message = std::format("umfpack_numeric {}", st)};
    }
    return {};
  }

  Outcome solve(std::span<double> b, bool transpose) override
  {
    std::ranges::copy(b, m_b_.begin());
    const int st = umfpack_di_solve(transpose ? UMFPACK_At : UMFPACK_A,
                                    m_p_.data(),
                                    m_i_.data(),
                                    m_x_,
                                    b.data(),
                                    m_b_.data(),
                                    m_num_,
                                    m_control_.data(),
                                    m_info_.data());
    if (st != UMFPACK_OK && st != UMFPACK_WARNING_singular_matrix) {
      return {.ok = false, .message = std::format("umfpack_solve {}", st)};
    }
    return {};
  }

  [[nodiscard]] std::int64_t fill() const override
  {
    return static_cast<std::int64_t>(m_info_[UMFPACK_LNZ]
                                     + m_info_[UMFPACK_UNZ])
        - m_n_;
  }

  [[nodiscard]] std::int64_t library_peak_bytes() const override
  {
    return static_cast<std::int64_t>(m_info_[UMFPACK_PEAK_MEMORY]
                                     * m_info_[UMFPACK_SIZE_OF_UNIT]);
  }

  [[nodiscard]] nlohmann::json stats() const override
  {
    return {{"strategy_used", m_info_[UMFPACK_STRATEGY_USED]},
            {"ordering_used", m_info_[UMFPACK_ORDERING_USED]},
            {"rcond", m_info_[UMFPACK_RCOND]}};
  }

private:
  std::array<double, UMFPACK_CONTROL> m_control_ {};
  mutable std::array<double, UMFPACK_INFO> m_info_ {};
  void* m_sym_ {nullptr};
  void* m_num_ {nullptr};
  std::vector<int> m_p_ {};
  std::vector<int> m_i_ {};
  std::vector<double> m_b_ {};
  const double* m_x_ {nullptr};
  int m_n_ {0};
};

/// The lower triangle of a full CSC, with the full slot of each entry.
struct LowerMap
{
  Csc lower {};
  std::vector<int> from {};  ///< lower slot -> full slot (-1: added zero)
};

LowerMap lower_map(const Csc& a)
{
  LowerMap m;
  Csc idx = a;
  for (int q = 0; q < a.nnz(); ++q) {
    idx.x[ux(q)] = static_cast<double>(q) + 1.0;
  }
  m.lower = lower_triangle(idx, /*with_diagonal=*/true);
  m.from.resize(m.lower.x.size());
  for (std::size_t k = 0; k < m.lower.x.size(); ++k) {
    m.from[k] = static_cast<int>(m.lower.x[k]) - 1;
  }
  return m;
}

/// CHOLMOD (supernodal L L^T where it pays, else simplicial): its own
/// ordering (AMD / METIS / NESDIS tries) or the natural one (given).
/// SPD matrices only.
class CholmodSolver final : public Solver
{
public:
  CholmodSolver()
  {
    cholmod_start(&m_c_);
    m_c_.print = 0;
  }
  ~CholmodSolver() override
  {
    cholmod_free_factor(&m_l_, &m_c_);
    cholmod_finish(&m_c_);
  }
  CholmodSolver(const CholmodSolver&) = delete;
  CholmodSolver& operator=(const CholmodSolver&) = delete;
  CholmodSolver(CholmodSolver&&) = delete;
  CholmodSolver& operator=(CholmodSolver&&) = delete;

  Outcome analyze(const Csc& a, bool natural) override
  {
    m_map_ = lower_map(a);
    m_vals_.resize(m_map_.lower.x.size());
    m_a_ = cholmod_sparse {};
    m_a_.nrow = ux(a.rows);
    m_a_.ncol = ux(a.cols);
    m_a_.nzmax = m_map_.lower.i.size();
    m_a_.p = m_map_.lower.p.data();
    m_a_.i = m_map_.lower.i.data();
    m_a_.x = m_vals_.data();
    m_a_.stype = -1;
    m_a_.itype = CHOLMOD_INT;
    m_a_.xtype = CHOLMOD_REAL;
    m_a_.dtype = CHOLMOD_DOUBLE;
    m_a_.sorted = 1;
    m_a_.packed = 1;
    if (natural) {
      m_c_.nmethods = 1;
      m_c_.method[0].ordering = CHOLMOD_NATURAL;
      m_c_.postorder = 0;
    }
    m_l_ = cholmod_analyze(&m_a_, &m_c_);
    if (m_l_ == nullptr) {
      return {.ok = false,
              .message = std::format("cholmod_analyze {}", m_c_.status)};
    }
    m_b_.resize(ux(a.rows));
    return {};
  }

  Outcome factor(std::span<const double> x) override
  {
    for (std::size_t k = 0; k < m_vals_.size(); ++k) {
      const int f = m_map_.from[k];
      m_vals_[k] = f >= 0 ? x[ux(f)] : 0.0;
    }
    const int ok = cholmod_factorize(&m_a_, m_l_, &m_c_);
    if (m_c_.status == CHOLMOD_NOT_POSDEF) {
      return {
          .ok = false, .singular = true, .message = "not positive definite"};
    }
    if (ok == 0 || m_c_.status < CHOLMOD_OK) {
      return {.ok = false,
              .message = std::format("cholmod_factorize {}", m_c_.status)};
    }
    return {};
  }

  Outcome solve(std::span<double> b, bool /*transpose*/) override
  {
    // symmetric: A^T = A
    cholmod_dense rhs {};
    rhs.nrow = b.size();
    rhs.ncol = 1;
    rhs.nzmax = b.size();
    rhs.d = b.size();
    rhs.x = b.data();
    rhs.xtype = CHOLMOD_REAL;
    rhs.dtype = CHOLMOD_DOUBLE;
    cholmod_dense* x = cholmod_solve(CHOLMOD_A, m_l_, &rhs, &m_c_);
    if (x == nullptr) {
      return {.ok = false, .message = "cholmod_solve"};
    }
    std::memcpy(b.data(), x->x, b.size() * sizeof(double));
    cholmod_free_dense(&x, &m_c_);
    return {};
  }

  [[nodiscard]] std::int64_t fill() const override
  {
    return static_cast<std::int64_t>(m_c_.lnz);
  }

  [[nodiscard]] std::int64_t library_peak_bytes() const override
  {
    return static_cast<std::int64_t>(m_c_.memory_usage);
  }

  [[nodiscard]] nlohmann::json stats() const override
  {
    return {{"supernodal", m_l_ != nullptr ? m_l_->is_super : 0},
            {"ordering", m_l_ != nullptr ? m_l_->ordering : -1}};
  }

private:
  cholmod_common m_c_ {};
  cholmod_factor* m_l_ {nullptr};
  cholmod_sparse m_a_ {};
  LowerMap m_map_ {};
  std::vector<double> m_vals_ {};
  std::vector<double> m_b_ {};
};

}  // namespace

void register_suitesparse(std::vector<SolverEntry>& s)
{
  s.push_back({.name = "klu",
               .library = std::format("SuiteSparse KLU {}.{}.{}",
                                      KLU_MAIN_VERSION,
                                      KLU_SUB_VERSION,
                                      KLU_SUBSUB_VERSION),
               .licence = "LGPL-2.1-or-later",
               .given_order = true,
               .make = [] -> std::unique_ptr<Solver>
               { return std::make_unique<KluSolver>(); }});
  s.push_back({.name = "umfpack",
               .library = std::format("SuiteSparse UMFPACK {}.{}.{}",
                                      UMFPACK_MAIN_VERSION,
                                      UMFPACK_SUB_VERSION,
                                      UMFPACK_SUBSUB_VERSION),
               .licence = "GPL-2.0-or-later",
               .given_order = true,
               .make = [] -> std::unique_ptr<Solver>
               { return std::make_unique<UmfpackSolver>(); }});
  s.push_back({.name = "cholmod",
               .library = std::format("SuiteSparse CHOLMOD {}.{}.{}",
                                      CHOLMOD_MAIN_VERSION,
                                      CHOLMOD_SUB_VERSION,
                                      CHOLMOD_SUBSUB_VERSION),
               .licence = "GPL-2.0-or-later (Supernodal), LGPL-2.1+ (Core)",
               .symmetric_only = true,
               .spd_only = true,
               .given_order = true,
               .make = [] -> std::unique_ptr<Solver>
               { return std::make_unique<CholmodSolver>(); }});
}

}  // namespace gtlu_cmp
