// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      adapter_coin.cpp
 * @brief     CoinUtils CoinFactorization (CLP's simplex LU, EPL-2.0) in
 *            the external comparison
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * factorize from triplets (its Markowitz search, pivot tolerance 0.1),
 * updateColumn / updateColumnTranspose, updateColumnFT + replaceColumn
 * (Forrest–Tomlin).  Positions = pivot rows: after a factor `basic` is
 * reordered so that position r holds the column pivoted on row r, as
 * CLP's pivotVariable.
 */

#include <format>
#include <string>
#include <utility>
#include <vector>

#include <coin/CoinFactorization.hpp>
#include <coin/CoinIndexedVector.hpp>
#include <coin/CoinUtilsConfig.h>

#include "cmp_solver.hpp"

namespace gtlu_cmp
{

namespace
{

constexpr std::size_t ux(int i) noexcept
{
  return static_cast<std::size_t>(i);
}

/// Updates allowed before CoinFactorization asks for a refactor (the
/// comparison refactors every 100).
constexpr int k_max_pivots = 250;

/// One CoinFactorization of an m x m matrix given by columns.
class CoinLu
{
public:
  /// `perm[j]` = the pivot row of column j on success.
  [[nodiscard]] Outcome factorize(const Csc& b, std::vector<int>& perm)
  {
    const int m = b.cols;
    m_rows_ = b.i;
    m_cols_.resize(b.i.size());
    for (int j = 0; j < m; ++j) {
      for (int q = b.p[ux(j)]; q < b.p[ux(j) + 1]; ++q) {
        m_cols_[ux(q)] = j;
      }
    }
    perm.assign(ux(m), -1);
    // the updates put new pivots after row m (as CLP, the work regions
    // hold numberRows + maximumPivots entries)
    m_f_.maximumPivots(k_max_pivots);
    if (m_work_.capacity() < m + k_max_pivots + 1) {
      m_work_.reserve(m + k_max_pivots + 1);
      m_v_.reserve(m + k_max_pivots + 1);
    }
    double area = 0.0;
    for (int attempt = 0; attempt < 6; ++attempt) {
      const int st = m_f_.factorize(m,
                                    m,
                                    b.nnz(),
                                    (4 * b.nnz()) + (4 * m),
                                    (4 * b.nnz()) + (4 * m),
                                    m_rows_.data(),
                                    m_cols_.data(),
                                    b.x.data(),
                                    perm.data(),
                                    area);
      if (st == 0) {
        return {};
      }
      if (st == -1) {
        return {.ok = false, .singular = true, .message = "singular"};
      }
      area = area == 0.0 ? 4.0 : 2.0 * area;
    }
    return {.ok = false, .message = "CoinFactorization: out of room"};
  }

  [[nodiscard]] CoinFactorization& f() noexcept { return m_f_; }
  [[nodiscard]] const CoinFactorization& f() const noexcept { return m_f_; }
  [[nodiscard]] CoinIndexedVector& work() noexcept { return m_work_; }
  [[nodiscard]] CoinIndexedVector& v() noexcept { return m_v_; }
  [[nodiscard]] int capacity() const noexcept { return m_work_.capacity(); }

  [[nodiscard]] std::int64_t fill() const
  {
    // numberElementsU counts the pivots
    return static_cast<std::int64_t>(m_f_.numberElementsL())
        + m_f_.numberElementsU();
  }

private:
  CoinFactorization m_f_ {};
  CoinIndexedVector m_work_ {};
  CoinIndexedVector m_v_ {};
  std::vector<int> m_rows_ {};
  std::vector<int> m_cols_ {};
};

/// Dense rhs `in` (by row) into `v`.
void load_dense(CoinIndexedVector& v, std::span<const double> in)
{
  v.clear();
  for (std::size_t r = 0; r < in.size(); ++r) {
    if (in[r] != 0.0) {
      v.insert(static_cast<int>(r), in[r]);
    }
  }
}

void store_dense(const CoinIndexedVector& v, std::span<double> out)
{
  const double* d = v.denseVector();
  for (std::size_t r = 0; r < out.size(); ++r) {
    out[r] = d[r];
  }
}

class CoinSolver final : public Solver
{
public:
  Outcome analyze(const Csc& a, bool /*natural*/) override
  {
    m_a_ = a;
    m_tmp_.resize(ux(a.cols));
    return {};
  }

  Outcome factor(std::span<const double> x) override
  {
    std::ranges::copy(x, m_a_.x.begin());
    return m_lu_.factorize(m_a_, m_perm_);
  }

  Outcome solve(std::span<double> b, bool transpose) override
  {
    const auto n = b.size();
    if (transpose) {
      // by column -> by pivot row
      for (std::size_t j = 0; j < n; ++j) {
        m_tmp_[ux(m_perm_[j])] = b[j];
      }
      load_dense(m_lu_.v(), m_tmp_);
      m_lu_.f().updateColumnTranspose(&m_lu_.work(), &m_lu_.v());
      store_dense(m_lu_.v(), b);
      m_lu_.v().clear();
    } else {
      load_dense(m_lu_.v(), b);
      m_lu_.f().updateColumn(&m_lu_.work(), &m_lu_.v());
      store_dense(m_lu_.v(), m_tmp_);
      m_lu_.v().clear();
      for (std::size_t j = 0; j < n; ++j) {
        b[j] = m_tmp_[ux(m_perm_[j])];
      }
    }
    return {};
  }

  [[nodiscard]] std::int64_t fill() const override { return m_lu_.fill(); }

private:
  Csc m_a_ {};
  CoinLu m_lu_ {};
  std::vector<int> m_perm_ {};
  std::vector<double> m_tmp_ {};
};

Csc coin_basis_of(const Csc& pool, std::span<const int> basic)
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

class CoinBasis final : public BasisSolver
{
public:
  Outcome build(const Csc& pool, std::vector<int>& basic) override
  {
    m_pool_ = &pool;
    const int m = pool.rows;
    if (m_aq_.capacity() < m + k_max_pivots + 1) {
      m_aq_.reserve(m + k_max_pivots + 1);
      m_ep_.reserve(m + k_max_pivots + 1);
      m_ex_.reserve(m + k_max_pivots + 1);
    }
    m_aq_.clear();
    auto st = m_lu_.factorize(coin_basis_of(pool, basic), m_perm_);
    if (!st.ok) {
      return st;
    }
    // position = pivot row
    std::vector<int> by_row(basic.size());
    for (std::size_t j = 0; j < basic.size(); ++j) {
      by_row[ux(m_perm_[j])] = basic[j];
    }
    basic = std::move(by_row);
    m_tmp_.resize(ux(m));
    return {};
  }

  int ftran_entering(int v) override
  {
    load(m_aq_, v);
    m_lu_.f().updateColumnFT(&m_lu_.work(), &m_aq_);
    return m_aq_.getNumElements();
  }

  [[nodiscard]] double pivot(int p) const override
  {
    return m_aq_.denseVector()[p];
  }

  int btran_unit(int p) override
  {
    m_ep_.clear();
    m_ep_.insert(p, 1.0);
    m_lu_.f().updateColumnTranspose(&m_lu_.work(), &m_ep_);
    return m_ep_.getNumElements();
  }

  int ftran_other(int v) override
  {
    load(m_ex_, v);
    m_lu_.f().updateColumn(&m_lu_.work(), &m_ex_);
    return m_ex_.getNumElements();
  }

  int btran_other(int p) override
  {
    m_ex_.clear();
    m_ex_.insert(p, 1.0);
    m_lu_.f().updateColumnTranspose(&m_lu_.work(), &m_ex_);
    return m_ex_.getNumElements();
  }

  Outcome update(int p, bool& refactor) override
  {
    const double alpha = m_aq_.denseVector()[p];
    const int st = m_lu_.f().replaceColumn(&m_lu_.work(), p, alpha);
    m_aq_.clear();
    refactor = st != 0;
    if (st == 2) {
      return {.ok = false, .singular = true, .message = "replaceColumn 2"};
    }
    if (st == 1) {
      return {.ok = false, .message = "replaceColumn 1 (unstable)"};
    }
    return {};
  }

  void ftran_dense(std::vector<double>& v) override
  {
    load_dense(m_ex_, v);
    m_lu_.f().updateColumn(&m_lu_.work(), &m_ex_);
    store_dense(m_ex_, v);
    m_ex_.clear();
  }

  void btran_dense(std::vector<double>& v) override
  {
    load_dense(m_ex_, v);
    m_lu_.f().updateColumnTranspose(&m_lu_.work(), &m_ex_);
    store_dense(m_ex_, v);
    m_ex_.clear();
  }

  [[nodiscard]] std::int64_t fill() const override { return m_lu_.fill(); }

private:
  void load(CoinIndexedVector& h, int v) const
  {
    h.clear();
    if (v < m_pool_->cols) {
      for (int q = m_pool_->p[ux(v)]; q < m_pool_->p[ux(v) + 1]; ++q) {
        h.insert(m_pool_->i[ux(q)], m_pool_->x[ux(q)]);
      }
    } else {
      h.insert(v - m_pool_->cols, 1.0);
    }
  }

  const Csc* m_pool_ {nullptr};
  CoinLu m_lu_ {};
  CoinIndexedVector m_aq_ {};
  CoinIndexedVector m_ep_ {};
  CoinIndexedVector m_ex_ {};
  std::vector<int> m_perm_ {};
  std::vector<double> m_tmp_ {};
};

}  // namespace

void register_coin(std::vector<SolverEntry>& s, std::vector<BasisEntry>& b)
{
  const std::string lib =
      std::string("CoinUtils ") + COINUTILS_VERSION + " CoinFactorization";
  s.push_back({.name = "coin",
               .library = lib,
               .licence = "EPL-2.0",
               .make = [] -> std::unique_ptr<Solver>
               { return std::make_unique<CoinSolver>(); }});
  b.push_back({.name = "coin",
               .library = lib + " (FT update)",
               .licence = "EPL-2.0",
               .make = [] -> std::unique_ptr<BasisSolver>
               { return std::make_unique<CoinBasis>(); }});
}

}  // namespace gtlu_cmp
