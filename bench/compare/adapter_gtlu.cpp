// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      adapter_gtlu.cpp
 * @brief     gtlu in the external comparison: the builtin LU (threshold
 *            and static order), and the simplex basis factor when the tree
 *            has one (<gtlu/basis_lu.hpp>, feat/simplex-lu)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <algorithm>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include <gtlu/sparse_lu.hpp>

#include "cmp_solver.hpp"

#if __has_include(<gtlu/sparse_chol.hpp>)
#  include <gtlu/sparse_chol.hpp>
#  define GTLU_CMP_HAVE_CHOL 1
#endif

#if __has_include(<gtlu/basis_lu.hpp>)
#  include <gtlu/basis_lu.hpp>
#  define GTLU_CMP_HAVE_BASIS_LU 1
#endif

namespace gtlu_cmp
{

namespace
{

constexpr std::size_t ux(int i) noexcept
{
  return static_cast<std::size_t>(i);
}

gtlu::Pattern pattern_of(const Csc& a)
{
  return {
      .n = a.cols,
      .col_ptr = gtlu::IndexVector<gtlu::Index>(a.p),
      .row_idx = gtlu::IndexVector<gtlu::Index>(a.i),
  };
}

Outcome outcome_of(const gtlu::Expected<>& r)
{
  if (r) {
    return {};
  }
  const auto st = r.error().status;
  return {.ok = false,
          .singular =
              st == gtlu::Status::singular || st == gtlu::Status::tiny_pivot,
          .message = r.error().message};
}

/// The builtin LU.  `threshold`: threshold partial pivoting, the column
/// pre-order btf_md (own order) or natural (the caller's order); else
/// the static order with the threshold fallback (gtopt's default use).
class GtluSolver final : public Solver
{
public:
  explicit GtluSolver(bool threshold,
                      gtlu::Ordering own = gtlu::Ordering::btf_md)
      : m_threshold_(threshold)
      , m_own_(own)
  {
  }

  Outcome analyze(const Csc& a, bool natural) override
  {
    gtlu::Options o;
    if (m_threshold_) {
      o.pivoting = gtlu::Pivoting::threshold;
      o.ordering = natural ? gtlu::Ordering::natural : m_own_;
      // experiment knob: GTLU_CMP_THRESHOLD_U overrides the threshold u
      // NOLINTNEXTLINE(concurrency-mt-unsafe): read once, single thread
      if (const char* u = std::getenv("GTLU_CMP_THRESHOLD_U")) {
        o.threshold_u = std::strtod(u, nullptr);
      }
    } else {
      o.threshold_fallback = true;
    }
    auto sym = gtlu::analyze(gtlu::Backend::builtin, pattern_of(a), o);
    if (!sym) {
      return outcome_of(std::unexpected(sym.error()));
    }
    m_sym_ = std::move(*sym);
    m_num_ = std::make_unique<gtlu::Numeric>(m_sym_);
    return {};
  }

  Outcome factor(std::span<const double> x) override
  {
    return outcome_of(m_num_->factor(x));
  }

  Outcome refactor(std::span<const double> x) override
  {
    return outcome_of(m_num_->refactor(x));
  }

  Outcome solve(std::span<double> b, bool transpose) override
  {
    return outcome_of(transpose ? m_num_->solve_transpose(b)
                                : m_num_->solve(b));
  }

  [[nodiscard]] std::int64_t fill() const override
  {
    return m_num_ ? static_cast<std::int64_t>(m_num_->fill_nnz()) : -1;
  }

  [[nodiscard]] std::int64_t library_peak_bytes() const override
  {
    return m_num_ ? static_cast<std::int64_t>(m_num_->memory_bytes()
                                              + m_sym_->memory_bytes())
                  : -1;
  }

  [[nodiscard]] nlohmann::json stats() const override
  {
    if (!m_num_) {
      return nlohmann::json::object();
    }
    const auto& s = m_num_->stats();
    return {
        {"growth", s.last_growth},
        {"pivot_ratio", s.last_pivot_ratio},
        {"threshold_fallbacks", s.threshold_fallbacks},
        {"off_preferred", s.last_off_preferred},
        {"btf_blocks", s.btf_blocks},
        {"btf_largest_block", s.btf_largest_block},
    };
  }

private:
  bool m_threshold_;
  gtlu::Ordering m_own_;
  gtlu::SymbolicPtr m_sym_ {};
  std::unique_ptr<gtlu::Numeric> m_num_ {};
};

#ifdef GTLU_CMP_HAVE_CHOL
/// gtlu::chol (feat/cholesky): L L^T (SPD) or L D L^T (rook pivoting
/// unless declared quasi-definite) of the lower triangle, AMD (own) or
/// natural (given).
class GtluCholSolver final : public Solver
{
public:
  explicit GtluCholSolver(bool ldlt)
      : m_ldlt_(ldlt)
  {
  }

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
    gtlu::chol::Options o;
    o.factorization = m_ldlt_ ? gtlu::chol::Factorization::ldlt
                              : gtlu::chol::Factorization::llt;
    o.ordering =
        natural ? gtlu::chol::Ordering::natural : gtlu::chol::Ordering::amd;
    auto sym = gtlu::chol::analyze(pattern_of(m_l_), o);
    if (!sym) {
      return outcome_of(std::unexpected(sym.error()));
    }
    m_sym_ = std::move(*sym);
    m_num_ = std::make_unique<gtlu::chol::Numeric>(m_sym_);
    return {};
  }

  Outcome factor(std::span<const double> x) override
  {
    load(x);
    return outcome_of(m_num_->factor(m_l_.x));
  }

  Outcome refactor(std::span<const double> x) override
  {
    load(x);
    return outcome_of(m_num_->refactor(m_l_.x));
  }

  Outcome solve(std::span<double> b, bool /*transpose: symmetric*/) override
  {
    return outcome_of(m_num_->solve(b));
  }

  [[nodiscard]] std::int64_t fill() const override
  {
    return m_num_ ? static_cast<std::int64_t>(m_num_->fill_nnz()) : -1;
  }

  [[nodiscard]] std::int64_t library_peak_bytes() const override
  {
    return m_num_ ? static_cast<std::int64_t>(m_num_->memory_bytes()) : -1;
  }

  [[nodiscard]] nlohmann::json stats() const override
  {
    if (!m_num_) {
      return nlohmann::json::object();
    }
    const auto& s = m_num_->stats();
    return {{"regularized", s.last_regularized},
            {"two_by_two", s.last_two_by_two}};
  }

private:
  void load(std::span<const double> x)
  {
    for (std::size_t k = 0; k < m_from_.size(); ++k) {
      const int f = m_from_[k];
      m_l_.x[k] = f >= 0 ? x[ux(f)] : 0.0;
    }
  }

  bool m_ldlt_;
  Csc m_l_ {};
  std::vector<int> m_from_ {};
  gtlu::chol::SymbolicPtr m_sym_ {};
  std::unique_ptr<gtlu::chol::Numeric> m_num_ {};
};
#endif

/// The basis matrix B = [A | I](:, basic) as CSC.
Csc basis_matrix(const Csc& pool, std::span<const int> basic)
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

/// The column of variable v as a dense vector by row.
void dense_column(const Csc& pool, int v, std::vector<double>& out)
{
  std::ranges::fill(out, 0.0);
  if (v < pool.cols) {
    for (int q = pool.p[ux(v)]; q < pool.p[ux(v) + 1]; ++q) {
      out[ux(pool.i[ux(q)])] = pool.x[ux(q)];
    }
  } else {
    out[ux(v - pool.cols)] = 1.0;
  }
}

int count_nonzeros(std::span<const double> v)
{
  return static_cast<int>(
      std::ranges::count_if(v, [](double a) { return a != 0.0; }));
}

/// gtlu master has no basis update: every basis change is a new analyse
/// and factor of B (threshold pivoting, btf_md), the solves dense.  The
/// baseline a simplex would get from the general LU alone.
class GtluRefactorBasis final : public BasisSolver
{
public:
  Outcome build(const Csc& pool, std::vector<int>& basic) override
  {
    m_pool_ = &pool;
    m_basic_ = basic;
    m_work_.assign(ux(pool.rows), 0.0);
    m_aq_.assign(ux(pool.rows), 0.0);
    return refactor_now();
  }

  int ftran_entering(int v) override
  {
    m_enter_ = v;
    dense_column(*m_pool_, v, m_aq_);
    std::ignore = m_num_->solve(m_aq_);
    return count_nonzeros(m_aq_);
  }

  [[nodiscard]] double pivot(int p) const override { return m_aq_[ux(p)]; }

  int btran_unit(int p) override { return btran_other(p); }

  int ftran_other(int v) override
  {
    dense_column(*m_pool_, v, m_work_);
    std::ignore = m_num_->solve(m_work_);
    return count_nonzeros(m_work_);
  }

  int btran_other(int p) override
  {
    std::ranges::fill(m_work_, 0.0);
    m_work_[ux(p)] = 1.0;
    std::ignore = m_num_->solve_transpose(m_work_);
    return count_nonzeros(m_work_);
  }

  Outcome update(int p, bool& refactor) override
  {
    refactor = false;
    m_basic_[ux(p)] = m_enter_;
    return refactor_now();
  }

  void ftran_dense(std::vector<double>& v) override
  {
    std::ignore = m_num_->solve(v);
  }

  void btran_dense(std::vector<double>& v) override
  {
    std::ignore = m_num_->solve_transpose(v);
  }

  [[nodiscard]] std::int64_t fill() const override
  {
    return m_num_ ? static_cast<std::int64_t>(m_num_->fill_nnz()) : -1;
  }

private:
  Outcome refactor_now()
  {
    const auto b = basis_matrix(*m_pool_, m_basic_);
    const gtlu::Options o {.pivoting = gtlu::Pivoting::threshold,
                           .ordering = gtlu::Ordering::btf_md};
    auto sym = gtlu::analyze(gtlu::Backend::builtin, pattern_of(b), o);
    if (!sym) {
      return outcome_of(std::unexpected(sym.error()));
    }
    m_num_ = std::make_unique<gtlu::Numeric>(*sym);
    return outcome_of(m_num_->factor(b.x));
  }

  const Csc* m_pool_ {nullptr};
  std::vector<int> m_basic_ {};
  std::unique_ptr<gtlu::Numeric> m_num_ {};
  std::vector<double> m_work_ {};
  std::vector<double> m_aq_ {};
  int m_enter_ {-1};
};

#ifdef GTLU_CMP_HAVE_BASIS_LU
/// gtlu::BasisLu (feat/simplex-lu): Markowitz factor, Forrest–Tomlin
/// update, hypersparse solves.
class GtluBasisLu final : public BasisSolver
{
public:
  Outcome build(const Csc& pool, std::vector<int>& basic) override
  {
    if (m_pool_ != &pool) {
      m_pool_ = &pool;
      m_aq_.resize(pool.rows);
      m_ep_.resize(pool.rows);
      m_work_.resize(pool.rows);
    }
    m_basic_ = basic;
    if (!m_opts_set_) {
      // the simplex adapters' settings: the replay's --limit decides the
      // refactors, the update file may grow to 5 nnz(L + U)
      gtlu::BasisLuOptions o = m_lu_.options();
      o.update_limit = 1 << 20;
      o.update_fill_limit = 5.0;
      m_lu_.set_options(o);
      m_opts_set_ = true;
    }
    const gtlu::CscView a {.n_rows = pool.rows,
                           .n_cols = pool.cols,
                           .col_ptr = pool.p,
                           .row_idx = pool.i,
                           .values = pool.x};
    return outcome_of(m_lu_.factor(a, m_basic_));
  }

  int ftran_entering(int v) override
  {
    load(m_aq_, v);
    m_lu_.ftran(m_aq_, true);
    return std::max(m_aq_.count, 0);
  }

  [[nodiscard]] double pivot(int p) const override { return m_aq_.array[p]; }

  int btran_unit(int p) override
  {
    m_ep_.clear();
    m_ep_.push(p, 1.0);
    m_lu_.btran(m_ep_);
    return std::max(m_ep_.count, 0);
  }

  int ftran_other(int v) override
  {
    load(m_work_, v);
    m_lu_.ftran(m_work_);
    return std::max(m_work_.count, 0);
  }

  int btran_other(int p) override
  {
    m_work_.clear();
    m_work_.push(p, 1.0);
    m_lu_.btran(m_work_);
    return std::max(m_work_.count, 0);
  }

  Outcome update(int p, bool& refactor) override
  {
    const auto st = m_lu_.update(m_aq_, p);
    refactor = st != gtlu::UpdateStatus::ok;
    if (st == gtlu::UpdateStatus::unstable || st == gtlu::UpdateStatus::invalid)
    {
      return {.ok = false,
              .message = std::string(gtlu::update_status_name(st))};
    }
    return {};
  }

  void ftran_dense(std::vector<double>& v) override { m_lu_.ftran(v); }
  void btran_dense(std::vector<double>& v) override { m_lu_.btran(v); }

  [[nodiscard]] std::int64_t fill() const override
  {
    return m_lu_.l_nnz() + m_lu_.u_nnz() + m_lu_.dim();
  }

private:
  void load(gtlu::SparseVec& s, int v) const
  {
    s.clear();
    if (v < m_pool_->cols) {
      for (int q = m_pool_->p[ux(v)]; q < m_pool_->p[ux(v) + 1]; ++q) {
        s.push(m_pool_->i[ux(q)], m_pool_->x[ux(q)]);
      }
    } else {
      s.push(v - m_pool_->cols, 1.0);
    }
  }

  const Csc* m_pool_ {nullptr};
  std::vector<int> m_basic_ {};
  bool m_opts_set_ {false};
  gtlu::BasisLu m_lu_ {};
  gtlu::SparseVec m_aq_ {};
  gtlu::SparseVec m_ep_ {};
  gtlu::SparseVec m_work_ {};
};
#endif

}  // namespace

void register_gtlu(std::vector<SolverEntry>& s, std::vector<BasisEntry>& b)
{
  const std::string lib = "gtopt-lu " + std::string(gtlu::version());
  s.push_back({.name = "gtlu",
               .library = lib + " builtin, threshold pivoting",
               .licence = "MIT OR Apache-2.0",
               .given_order = true,
               .make = [] -> std::unique_ptr<Solver>
               { return std::make_unique<GtluSolver>(true); }});
#ifdef GTLU_CMP_HAVE_BTF_AMD
  s.push_back({.name = "gtlu_amd",
               .library = lib + " builtin, threshold pivoting, btf_amd",
               .licence = "MIT OR Apache-2.0",
               .make = [] -> std::unique_ptr<Solver>
               {
                 return std::make_unique<GtluSolver>(true,
                                                     gtlu::Ordering::btf_amd);
               }});
#endif
  s.push_back({.name = "gtlu_static",
               .library = lib + " builtin, static order + fallback",
               .licence = "MIT OR Apache-2.0",
               .given_order = true,
               .given_only = true,
               .make = [] -> std::unique_ptr<Solver>
               { return std::make_unique<GtluSolver>(false); }});
#ifdef GTLU_CMP_HAVE_CHOL
  s.push_back({.name = "gtlu_chol",
               .library = lib + " chol L L^T",
               .licence = "MIT OR Apache-2.0",
               .symmetric_only = true,
               .spd_only = true,
               .given_order = true,
               .make = [] -> std::unique_ptr<Solver>
               { return std::make_unique<GtluCholSolver>(false); }});
  s.push_back({.name = "gtlu_ldlt",
               .library = lib + " chol L D L^T",
               .licence = "MIT OR Apache-2.0",
               .symmetric_only = true,
               .given_order = true,
               .make = [] -> std::unique_ptr<Solver>
               { return std::make_unique<GtluCholSolver>(true); }});
#endif
  b.push_back({.name = "gtlu_refactor",
               .library = lib + " builtin, analyse + factor per basis",
               .licence = "MIT OR Apache-2.0",
               .make = [] -> std::unique_ptr<BasisSolver>
               { return std::make_unique<GtluRefactorBasis>(); }});
#ifdef GTLU_CMP_HAVE_BASIS_LU
  b.push_back({.name = "gtlu_basislu",
               .library = lib + " BasisLu (Forrest-Tomlin)",
               .licence = "MIT OR Apache-2.0",
               .make = [] -> std::unique_ptr<BasisSolver>
               { return std::make_unique<GtluBasisLu>(); }});
#endif
}

}  // namespace gtlu_cmp
