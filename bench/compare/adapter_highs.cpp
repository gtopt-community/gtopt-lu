// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      adapter_highs.cpp
 * @brief     HiGHS factorisations in the external comparison: HFactor
 *            (the simplex LU), basiclu (IPX's LU) and HiPO's FactorHighs
 *            (the interior-point L D L^T), through the installed headers
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * HiGHS is MIT (HiPO's METIS / AMD come with libhighs_extras).
 * HFactor: setup + build (Markowitz kernel, threshold 0.1), ftranCall /
 * btranCall, update (Forrest–Tomlin by default).  basiclu: the
 * basiclu_obj_* C API (Forrest–Tomlin with its own update file).
 * FactorHighs: the documented standalone C API (FactorHighs_c_api.h).
 */

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <string>
#include <vector>

#include "cmp_solver.hpp"
#include "ipm/hipo/factorhighs/FactorHighs_c_api.h"
#include "util/HFactor.h"
#include "util/HVector.h"

extern "C"
{
#include "ipm/basiclu/basiclu.h"
#include "ipm/basiclu/basiclu_obj_factorize.h"
#include "ipm/basiclu/basiclu_obj_free.h"
#include "ipm/basiclu/basiclu_obj_initialize.h"
#include "ipm/basiclu/basiclu_obj_solve_dense.h"
#include "ipm/basiclu/basiclu_obj_solve_for_update.h"
#include "ipm/basiclu/basiclu_obj_solve_sparse.h"
#include "ipm/basiclu/basiclu_obj_update.h"
}

namespace gtlu_cmp
{

namespace
{

constexpr std::size_t ux(int i) noexcept
{
  return static_cast<std::size_t>(i);
}

std::string highs_version()
{
  return FactorHighs_version();
}

// ------------------------------------------------------------- HFactor

/// HFactor on a general square matrix: basic = all n columns, no
/// logicals; refactor = build again (HFactor reads the values through
/// the pointers given to setup).  build may permute `basic`: position k
/// holds column basic[k].
class HfactorSolver final : public Solver
{
public:
  Outcome analyze(const Csc& a, bool /*natural*/) override
  {
    m_n_ = a.cols;
    m_p_ = a.p;
    m_i_ = a.i;
    m_vals_ = a.x;
    m_basic_.resize(ux(m_n_));
    m_work_.resize(ux(m_n_));
    return {};
  }

  Outcome factor(std::span<const double> x) override
  {
    std::ranges::copy(x, m_vals_.begin());
    std::ranges::iota(m_basic_, 0);
    m_hf_.setup(
        m_n_, m_n_, m_p_.data(), m_i_.data(), m_vals_.data(), m_basic_.data());
    const HighsInt rank_deficiency = m_hf_.build();
    if (rank_deficiency != 0) {
      return {.ok = false,
              .singular = true,
              .message = std::format("rank deficiency {}", rank_deficiency)};
    }
    return {};
  }

  Outcome solve(std::span<double> b, bool transpose) override
  {
    if (transpose) {
      // A^T y = c: c by column -> by position; y by row
      for (int k = 0; k < m_n_; ++k) {
        m_work_[ux(k)] = b[ux(m_basic_[ux(k)])];
      }
      m_hf_.btranCall(m_work_);
      std::ranges::copy(m_work_, b.begin());
    } else {
      std::ranges::copy(b, m_work_.begin());
      m_hf_.ftranCall(m_work_);
      for (int k = 0; k < m_n_; ++k) {
        b[ux(m_basic_[ux(k)])] = m_work_[ux(k)];
      }
    }
    return {};
  }

  [[nodiscard]] std::int64_t fill() const override
  {
    const auto inv = m_hf_.getInvert();
    return static_cast<std::int64_t>(inv.l_index.size() + inv.u_index.size())
        + m_n_;
  }

  [[nodiscard]] nlohmann::json stats() const override
  {
    return {{"kernel_dim", m_hf_.kernel_dim}};
  }

private:
  HFactor m_hf_ {};
  int m_n_ {0};
  std::vector<HighsInt> m_p_ {};
  std::vector<HighsInt> m_i_ {};
  std::vector<double> m_vals_ {};
  std::vector<HighsInt> m_basic_ {};
  std::vector<double> m_work_ {};
};

/// HFactor as the simplex uses it (the replay of hfactor_replay.cpp in
/// the feat/simplex-lu results, generalised): sparse HVector solves with
/// running density estimates, FT update, rebuild on a hint.
class HfactorBasis final : public BasisSolver
{
public:
  Outcome build(const Csc& pool, std::vector<int>& basic) override
  {
    if (m_pool_ != &pool) {
      m_pool_ = &pool;
      m_m_ = pool.rows;
      m_aq_.setup(m_m_);
      m_ep_.setup(m_m_);
      m_ex_.setup(m_m_);
    }
    m_basic_.assign(basic.begin(), basic.end());
    m_hf_.setup(pool.cols,
                pool.rows,
                pool.p.data(),
                pool.i.data(),
                pool.x.data(),
                m_basic_.data());
    const HighsInt rd = m_hf_.build();
    std::ranges::copy(m_basic_, basic.begin());
    if (rd != 0) {
      return {.ok = false,
              .singular = true,
              .message = std::format("rank deficiency {}", rd)};
    }
    return {};
  }

  int ftran_entering(int v) override
  {
    m_enter_ = v;
    load(m_aq_, v);
    m_hf_.ftranCall(m_aq_, m_d_aq_);
    m_d_aq_ = density(m_d_aq_, m_aq_.count);
    return m_aq_.count;
  }

  [[nodiscard]] double pivot(int p) const override
  {
    return m_aq_.array[ux(p)];
  }

  int btran_unit(int p) override
  {
    m_ep_.clear();
    m_ep_.packFlag = true;
    m_ep_.index[0] = p;
    m_ep_.array[ux(p)] = 1.0;
    m_ep_.count = 1;
    m_hf_.btranCall(m_ep_, m_d_ep_);
    m_d_ep_ = density(m_d_ep_, m_ep_.count);
    return m_ep_.count;
  }

  int ftran_other(int v) override
  {
    load(m_ex_, v);
    m_hf_.ftranCall(m_ex_, m_d_exf_);
    m_d_exf_ = density(m_d_exf_, m_ex_.count);
    return m_ex_.count;
  }

  int btran_other(int p) override
  {
    m_ex_.clear();
    m_ex_.index[0] = p;
    m_ex_.array[ux(p)] = 1.0;
    m_ex_.count = 1;
    m_hf_.btranCall(m_ex_, m_d_exb_);
    m_d_exb_ = density(m_d_exb_, m_ex_.count);
    return m_ex_.count;
  }

  Outcome update(int p, bool& refactor) override
  {
    HighsInt row = p;
    HighsInt hint = 0;
    m_hf_.update(&m_aq_, &m_ep_, &row, &hint);
    m_basic_[ux(p)] = m_enter_;
    refactor = hint != 0;
    return {};
  }

  void ftran_dense(std::vector<double>& v) override { m_hf_.ftranCall(v); }
  void btran_dense(std::vector<double>& v) override { m_hf_.btranCall(v); }

  [[nodiscard]] std::int64_t fill() const override
  {
    const auto inv = m_hf_.getInvert();
    return static_cast<std::int64_t>(inv.l_index.size() + inv.u_index.size())
        + m_m_;
  }

private:
  [[nodiscard]] double density(double d, HighsInt count) const
  {
    return (0.95 * d) + (0.05 * static_cast<double>(count) / m_m_);
  }

  void load(HVector& h, int v) const
  {
    h.clear();
    h.packFlag = true;
    if (v < m_pool_->cols) {
      for (int q = m_pool_->p[ux(v)]; q < m_pool_->p[ux(v) + 1]; ++q) {
        const int r = m_pool_->i[ux(q)];
        h.index[ux(h.count++)] = r;
        h.array[ux(r)] = m_pool_->x[ux(q)];
      }
    } else {
      const int r = v - m_pool_->cols;
      h.index[ux(h.count++)] = r;
      h.array[ux(r)] = 1.0;
    }
  }

  const Csc* m_pool_ {nullptr};
  int m_m_ {0};
  HFactor m_hf_ {};
  std::vector<HighsInt> m_basic_ {};
  HVector m_aq_ {};
  HVector m_ep_ {};
  HVector m_ex_ {};
  int m_enter_ {-1};
  double m_d_aq_ {0.0};
  double m_d_ep_ {0.0};
  double m_d_exf_ {0.0};
  double m_d_exb_ {0.0};
};

// ------------------------------------------------------------- basiclu

/// The BASICLU object; positions are fixed (column j stays slot j).
class Basiclu
{
public:
  Basiclu() = default;
  ~Basiclu() { basiclu_obj_free(&m_obj_); }
  Basiclu(const Basiclu&) = delete;
  Basiclu& operator=(const Basiclu&) = delete;
  Basiclu(Basiclu&&) = delete;
  Basiclu& operator=(Basiclu&&) = delete;

  void init(int m)
  {
    if (m_m_ != m) {
      basiclu_obj_free(&m_obj_);
      basiclu_obj_initialize(&m_obj_, m);
      m_m_ = m;
    }
  }

  [[nodiscard]] Outcome factorize(const Csc& b)
  {
    const auto n = ux(b.cols);
    m_begin_.assign(b.p.begin(), b.p.begin() + static_cast<long>(n));
    m_end_.assign(b.p.begin() + 1, b.p.end());
    const lu_int st = basiclu_obj_factorize(
        &m_obj_, m_begin_.data(), m_end_.data(), b.i.data(), b.x.data());
    if (st == BASICLU_WARNING_singular_matrix) {
      return {.ok = false, .singular = true, .message = "singular (slacks in)"};
    }
    if (st != BASICLU_OK) {
      return {.ok = false, .message = std::format("basiclu factorize {}", st)};
    }
    return {};
  }

  [[nodiscard]] basiclu_object& obj() noexcept { return m_obj_; }
  [[nodiscard]] const basiclu_object& obj() const noexcept { return m_obj_; }

  [[nodiscard]] std::int64_t fill() const
  {
    if (m_obj_.xstore == nullptr) {
      return -1;
    }
    return static_cast<std::int64_t>(m_obj_.xstore[BASICLU_LNZ]
                                     + m_obj_.xstore[BASICLU_UNZ])
        + m_m_;
  }

private:
  basiclu_object m_obj_ {};
  int m_m_ {-1};
  std::vector<lu_int> m_begin_ {};
  std::vector<lu_int> m_end_ {};
};

class BasicluSolver final : public Solver
{
public:
  Outcome analyze(const Csc& a, bool /*natural*/) override
  {
    m_a_ = a;
    m_lu_.init(a.cols);
    m_x_.resize(ux(a.cols));
    return {};
  }

  Outcome factor(std::span<const double> x) override
  {
    std::ranges::copy(x, m_a_.x.begin());
    return m_lu_.factorize(m_a_);
  }

  Outcome solve(std::span<double> b, bool transpose) override
  {
    const lu_int st = basiclu_obj_solve_dense(
        &m_lu_.obj(), b.data(), m_x_.data(), transpose ? 'T' : 'N');
    std::ranges::copy(m_x_, b.begin());
    return st == BASICLU_OK
        ? Outcome {}
        : Outcome {.ok = false, .message = std::format("solve {}", st)};
  }

  [[nodiscard]] std::int64_t fill() const override { return m_lu_.fill(); }

private:
  Csc m_a_ {};
  Basiclu m_lu_ {};
  std::vector<double> m_x_ {};
};

/// The basis matrix B = [A | I](:, basic).
Csc basis_of(const Csc& pool, std::span<const int> basic)
{
  Csc b;
  b.rows = pool.rows;
  b.cols = static_cast<int>(basic.size());
  b.p.assign(basic.size() + 1, 0);
  for (std::size_t k = 0; k < basic.size(); ++k) {
    const int v = basic[k];
    if (v < pool.cols) {
      for (int q = pool.p[ux(v)]; q < pool.p[ux(v) + 1]; ++q) {
        b.i.push_back(pool.i[ux(q)]);
        b.x.push_back(pool.x[ux(q)]);
      }
    } else {
      b.i.push_back(v - pool.cols);
      b.x.push_back(1.0);
    }
    b.p[k + 1] = static_cast<int>(b.i.size());
  }
  return b;
}

class BasicluBasis final : public BasisSolver
{
public:
  Outcome build(const Csc& pool, std::vector<int>& basic) override
  {
    m_pool_ = &pool;
    m_lu_.init(pool.rows);
    m_x_.resize(ux(pool.rows));
    return m_lu_.factorize(basis_of(pool, basic));
  }

  int ftran_entering(int v) override
  {
    load(v);
    basiclu_obj_solve_for_update(&m_lu_.obj(),
                                 static_cast<lu_int>(m_ri_.size()),
                                 m_ri_.data(),
                                 m_rx_.data(),
                                 'N',
                                 1);
    m_alpha_ = m_lu_.obj().lhs[ux(m_leave_)];
    return m_lu_.obj().nzlhs;
  }

  [[nodiscard]] double pivot(int /*p: the slot of btran_unit*/) const override
  {
    return m_alpha_;
  }

  int btran_unit(int p) override
  {
    m_leave_ = p;
    const lu_int slot = p;
    basiclu_obj_solve_for_update(&m_lu_.obj(), 0, &slot, nullptr, 'T', 1);
    return m_lu_.obj().nzlhs;
  }

  int ftran_other(int v) override
  {
    load(v);
    basiclu_obj_solve_sparse(&m_lu_.obj(),
                             static_cast<lu_int>(m_ri_.size()),
                             m_ri_.data(),
                             m_rx_.data(),
                             'N');
    return m_lu_.obj().nzlhs;
  }

  int btran_other(int p) override
  {
    const lu_int slot = p;
    const double one = 1.0;
    basiclu_obj_solve_sparse(&m_lu_.obj(), 1, &slot, &one, 'T');
    return m_lu_.obj().nzlhs;
  }

  Outcome update(int /*p*/, bool& refactor) override
  {
    const lu_int st = basiclu_obj_update(&m_lu_.obj(), m_alpha_);
    refactor =
        st != BASICLU_OK || m_lu_.obj().xstore[BASICLU_UPDATE_COST] > 1.0;
    if (st == BASICLU_ERROR_singular_update) {
      return {.ok = false, .singular = true, .message = "singular update"};
    }
    if (st != BASICLU_OK) {
      return {.ok = false, .message = std::format("basiclu update {}", st)};
    }
    return {};
  }

  void ftran_dense(std::vector<double>& v) override
  {
    basiclu_obj_solve_dense(&m_lu_.obj(), v.data(), m_x_.data(), 'N');
    v = m_x_;
  }

  void btran_dense(std::vector<double>& v) override
  {
    basiclu_obj_solve_dense(&m_lu_.obj(), v.data(), m_x_.data(), 'T');
    v = m_x_;
  }

  [[nodiscard]] std::int64_t fill() const override { return m_lu_.fill(); }

private:
  void load(int v)
  {
    m_ri_.clear();
    m_rx_.clear();
    if (v < m_pool_->cols) {
      for (int q = m_pool_->p[ux(v)]; q < m_pool_->p[ux(v) + 1]; ++q) {
        m_ri_.push_back(m_pool_->i[ux(q)]);
        m_rx_.push_back(m_pool_->x[ux(q)]);
      }
    } else {
      m_ri_.push_back(v - m_pool_->cols);
      m_rx_.push_back(1.0);
    }
  }

  const Csc* m_pool_ {nullptr};
  Basiclu m_lu_ {};
  std::vector<lu_int> m_ri_ {};
  std::vector<double> m_rx_ {};
  std::vector<double> m_x_ {};
  int m_leave_ {0};
  double m_alpha_ {0.0};
};

// ---------------------------------------------------------- FactorHighs

/// HiPO's L D L^T (static Bunch–Kaufman with dynamic regularisation),
/// lower triangle, its METIS order (own) or the identity (given).
/// Symmetric matrices only; the expected pivot signs are unknown (0):
/// the computed sign decides the regularisation.
class HipoSolver final : public Solver
{
public:
  HipoSolver()
      : m_init_ok_(hipo_initialised())
      , m_s_(FactorHighs_symbolic_create())
      , m_fh_(FactorHighs_create())
  {
    FactorHighs_setLogging(m_fh_, 0);
  }
  ~HipoSolver() override
  {
    FactorHighs_destroy(m_fh_);
    FactorHighs_symbolic_destroy(m_s_);
  }
  HipoSolver(const HipoSolver&) = delete;
  HipoSolver& operator=(const HipoSolver&) = delete;
  HipoSolver(HipoSolver&&) = delete;
  HipoSolver& operator=(HipoSolver&&) = delete;

  Outcome analyze(const Csc& a, bool natural) override
  {
    Csc idx = a;
    for (int q = 0; q < a.nnz(); ++q) {
      idx.x[ux(q)] = static_cast<double>(q) + 1.0;
    }
    m_l_ = lower_triangle(idx, /*with_diagonal=*/true);
    m_from_.resize(m_l_.x.size());
    for (std::size_t k = 0; k < m_l_.x.size(); ++k) {
      m_from_[k] = static_cast<int>(m_l_.x[k]) - 1;
    }
    m_n_ = a.cols;
    m_perm_.resize(ux(m_n_));
    m_signs_.assign(ux(m_n_), 0);
    const auto nz = static_cast<HighsInt>(m_l_.i.size());
    if (natural) {
      std::ranges::iota(m_perm_, 0);
    } else if (FactorHighs_reorderMetis(m_fh_,
                                        m_n_,
                                        nz,
                                        m_l_.i.data(),
                                        m_l_.p.data(),
                                        m_perm_.data())
               != 0)
    {
      return {.ok = false, .message = "FactorHighs_reorderMetis"};
    }
    const HighsInt st = FactorHighs_analyse(m_fh_,
                                            m_s_,
                                            m_n_,
                                            nz,
                                            m_l_.i.data(),
                                            m_l_.p.data(),
                                            m_signs_.data(),
                                            m_perm_.data());
    if (st != 0 || !m_init_ok_) {
      return {.ok = false,
              .message = std::format("FactorHighs_analyse {}", st)};
    }
    return {};
  }

  Outcome factor(std::span<const double> x) override
  {
    for (std::size_t k = 0; k < m_from_.size(); ++k) {
      const int f = m_from_[k];
      m_l_.x[k] = f >= 0 ? x[ux(f)] : 0.0;
    }
    const HighsInt st =
        FactorHighs_factorise(m_fh_,
                              m_s_,
                              m_n_,
                              static_cast<HighsInt>(m_l_.i.size()),
                              m_l_.i.data(),
                              m_l_.p.data(),
                              m_l_.x.data());
    if (st != 0) {
      return {.ok = false,
              .message = std::format("FactorHighs_factorise {}", st)};
    }
    return {};
  }

  Outcome solve(std::span<double> b, bool /*transpose: symmetric*/) override
  {
    const HighsInt st = FactorHighs_solve(m_fh_, b.data(), 1);
    return st == 0
        ? Outcome {}
        : Outcome {.ok = false,
                   .message = std::format("FactorHighs_solve {}", st)};
  }

  [[nodiscard]] std::int64_t fill() const override
  {
    return FactorHighs_getFactorNz(m_s_);
  }

  [[nodiscard]] nlohmann::json stats() const override
  {
    // the regularisation added to each pivot (n values)
    std::vector<double> reg(ux(m_n_), 0.0);
    FactorHighs_getRegularisation(m_fh_, reg.data());
    double reg_max = 0.0;
    int reg_count = 0;
    for (const double r : reg) {
      reg_max = std::max(reg_max, std::abs(r));
      reg_count += r != 0.0 ? 1 : 0;
    }
    HighsInt pos = 0;
    HighsInt neg = 0;
    HighsInt zero = 0;
    FactorHighs_inertia(m_fh_, &pos, &neg, &zero, 1e-16);
    return {{"regularised_pivots", reg_count},
            {"max_regularisation", reg_max},
            {"inertia", {pos, neg, zero}}};
  }

private:
  /// FactorHighs_initialise once per process (one thread).
  static bool hipo_initialised()
  {
    static const bool ok = FactorHighs_initialise(1) == 0;
    return ok;
  }

  bool m_init_ok_;
  void* m_s_;
  void* m_fh_;
  int m_n_ {0};
  Csc m_l_ {};
  std::vector<int> m_from_ {};
  std::vector<HighsInt> m_perm_ {};
  std::vector<HighsInt> m_signs_ {};
};

}  // namespace

void register_highs(std::vector<SolverEntry>& s, std::vector<BasisEntry>& b)
{
  const auto ver = highs_version();
  s.push_back({.name = "hfactor",
               .library = "HiGHS " + ver + " HFactor",
               .licence = "MIT",
               .make = [] -> std::unique_ptr<Solver>
               { return std::make_unique<HfactorSolver>(); }});
  s.push_back({.name = "basiclu",
               .library = "HiGHS " + ver + " basiclu (IPX)",
               .licence = "MIT",
               .make = [] -> std::unique_ptr<Solver>
               { return std::make_unique<BasicluSolver>(); }});
  s.push_back({.name = "hipo",
               .library = "HiGHS " + ver + " HiPO FactorHighs (LDL^T)",
               .licence = "MIT (METIS Apache-2.0, AMD BSD-3-Clause)",
               .symmetric_only = true,
               .given_order = true,
               .make = [] -> std::unique_ptr<Solver>
               { return std::make_unique<HipoSolver>(); }});
  b.push_back({.name = "hfactor",
               .library = "HiGHS " + ver + " HFactor (FT update)",
               .licence = "MIT",
               .make = [] -> std::unique_ptr<BasisSolver>
               { return std::make_unique<HfactorBasis>(); }});
  b.push_back({.name = "basiclu",
               .library = "HiGHS " + ver + " basiclu (FT update)",
               .licence = "MIT",
               .make = [] -> std::unique_ptr<BasisSolver>
               { return std::make_unique<BasicluBasis>(); }});
}

}  // namespace gtlu_cmp
