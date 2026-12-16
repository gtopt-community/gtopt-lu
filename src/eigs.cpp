// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      eigs.cpp
 * @brief     Sparse eigensolvers on gtlu factorisations (see eigs.hpp)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Written from the papers cited in eigs.hpp (Stewart 2001, Sorensen
 * 1992, Wu & Simon 2000, Meerbergen & Spence 1997) and Y. Saad,
 * *Numerical Methods for Large Eigenvalue Problems*, 2nd ed., SIAM,
 * 2011.  No code of ARPACK, SLEPc, LAPACK, Eigen or Spectra was used or
 * translated.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <format>
#include <limits>
#include <memory>
#include <numbers>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include <gtlu/eigs.hpp>

// The complex LU of feat/complex-lu: used for complex shifts when present
#if __has_include(<gtlu/sparse_lu_complex.hpp>)
#  include <gtlu/sparse_lu_complex.hpp>
#  define GTLU_EIGS_HAVE_COMPLEX_LU 1
#endif

namespace gtlu
{

namespace
{

constexpr double k_eps = std::numeric_limits<double>::epsilon();
using Sz = std::size_t;
using Clock = std::chrono::steady_clock;

[[nodiscard]] double seconds_since(Clock::time_point t0)
{
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

[[nodiscard]] Error eig_error(Status s, std::string msg)
{
  return Error {.status = s, .col = {}, .message = std::move(msg)};
}

[[nodiscard]] bool same_size(const SparseMatrix& a, const SparseMatrix& b)
{
  return a.pattern.n == b.pattern.n
      && a.values.size() == static_cast<Sz>(a.pattern.nnz())
      && b.values.size() == static_cast<Sz>(b.pattern.nnz())
      && a.pattern.col_ptr.size() == a.pattern.n + 1
      && b.pattern.col_ptr.size() == b.pattern.n + 1;
}

/// The union pattern of J and E with the slot of every J and E entry.
struct UnionPattern
{
  Pattern pattern {};
  std::vector<Index> jslot {};
  std::vector<Index> eslot {};
};

UnionPattern union_pattern(const SparseMatrix& j, const SparseMatrix& e)
{
  const Index n = j.pattern.n;
  RawPatternBuilder pb(n);
  for (const auto* m : {&j, &e}) {
    for (Index c = 0; c < n; ++c) {
      for (Index q = m->pattern.col_ptr[c]; q < m->pattern.col_ptr[c + 1]; ++q)
      {
        pb.add(m->pattern.row_idx[q], c);
      }
    }
  }
  IndexVector<Index> slot;
  UnionPattern u;
  u.pattern = pb.finish(slot);
  const Index nj = j.pattern.nnz();
  const Index ne = e.pattern.nnz();
  u.jslot.resize(static_cast<Sz>(nj));
  u.eslot.resize(static_cast<Sz>(ne));
  for (Index k = 0; k < nj; ++k) {
    u.jslot[static_cast<Sz>(k)] = slot[k];
  }
  for (Index k = 0; k < ne; ++k) {
    u.eslot[static_cast<Sz>(k)] = slot[nj + k];
  }
  return u;
}

/// The interleaved real 2n x 2n pattern of a complex matrix on pattern
/// `u`: entry s of u -> slots q[4s .. 4s+3] = (2i,2j), (2i+1,2j),
/// (2i,2j+1), (2i+1,2j+1).
Pattern real2n_pattern(const Pattern& u, std::vector<Index>& q)
{
  const Index n = u.n;
  RawPatternBuilder pb(2 * n);
  for (Index c = 0; c < n; ++c) {
    for (Index s = u.col_ptr[c]; s < u.col_ptr[c + 1]; ++s) {
      const Index r = u.row_idx[s];
      pb.add(2 * r, 2 * c);
      pb.add((2 * r) + 1, 2 * c);
      pb.add(2 * r, (2 * c) + 1);
      pb.add((2 * r) + 1, (2 * c) + 1);
    }
  }
  IndexVector<Index> slot;
  Pattern p = pb.finish(slot);
  q.resize(static_cast<Sz>(slot.size()));
  for (Index k = 0; k < slot.size(); ++k) {
    q[static_cast<Sz>(k)] = slot[k];
  }
  return p;
}

[[nodiscard]] bool factor_failure_is_numeric(Status s) noexcept
{
  return s == Status::singular || s == Status::tiny_pivot
      || s == Status::growth;
}

/// One factored system (a Symbolic and its Numeric) with its refactor
/// bookkeeping.
struct LuSlot
{
  SymbolicPtr sym {};
  std::unique_ptr<Numeric> num {};
  bool ready {false};  ///< factored values on this slot (refactor ok)
  bool strict {false};  ///< threshold u = 1 (classic partial pivoting)
};

[[nodiscard]] Expected<LuSlot> make_slot(const Pattern& p, const Options& o)
{
  auto sym = analyze(Backend::builtin, p, o);
  if (!sym) {
    return std::unexpected(sym.error());
  }
  LuSlot s;
  s.sym = *sym;
  s.num = std::make_unique<Numeric>(s.sym);
  return s;
}

/// factor (or refactor) `values` on `s`; counts into `st`.
[[nodiscard]] Expected<> factor_slot(LuSlot& s,
                                     std::span<const double> values,
                                     ShiftSolverStats& st)
{
  if (s.ready) {
    if (const auto r = s.num->refactor(values); r) {
      ++st.refactors;
      return {};
    }
  }
  s.ready = false;
  if (auto r = s.num->factor(values); !r) {
    return std::unexpected(r.error());
  }
  ++st.factors;
  s.ready = true;
  return {};
}

[[nodiscard]] Options lu_options(ShiftLu strategy,
                                 const ShiftSolverOptions& o,
                                 Index blocks_n);

/// A threshold-pivoting slot: on a numeric failure, once, the slot is
/// rebuilt with u = 1 (classic partial pivoting) and the factor retried.
/// u = 0.1 lets multipliers reach 10; on the real 2n form of some
/// matrices (a circulant, n = 256) the minimum-degree order then meets a
/// pivot below the relative tolerance although J − σE is far from
/// singular; partial pivoting does not.
[[nodiscard]] Expected<> factor_threshold_slot(LuSlot& s,
                                               const Pattern& p,
                                               std::span<const double> values,
                                               const ShiftSolverOptions& o,
                                               ShiftSolverStats& st)
{
  auto r = factor_slot(s, values, st);
  if (r || s.strict || !factor_failure_is_numeric(r.error().status)) {
    return r;
  }
  Options lo = lu_options(ShiftLu::threshold, o, 0);
  lo.threshold_u = 1.0;
  auto ns = make_slot(p, lo);
  if (!ns) {
    return std::unexpected(ns.error());
  }
  s = std::move(*ns);
  s.strict = true;
  ++st.partial_pivot_switches;
  return factor_slot(s, values, st);
}

void note_slot(const LuSlot& s, ShiftSolverStats& st, Index dim)
{
  st.dim = dim;
  st.fill_nnz = s.num->fill_nnz();
  st.memory_bytes = s.num->memory_bytes() + s.sym->memory_bytes();
  st.last_pivot_ratio = s.num->stats().last_pivot_ratio;
}

[[nodiscard]] Options lu_options(ShiftLu strategy,
                                 const ShiftSolverOptions& o,
                                 Index blocks_n)
{
  Options lo;
  lo.refine_max_iter = o.refine_steps;
  lo.profile = false;
  lo.pivot_tolerance = o.pivot_tolerance;
  if (strategy == ShiftLu::threshold || blocks_n == 0) {
    lo.pivoting = Pivoting::threshold;
    lo.ordering = Ordering::btf_md;
  } else {
    lo.block_pivot_starts.resize(static_cast<Sz>(blocks_n));
    for (Index k = 0; k < blocks_n; ++k) {
      lo.block_pivot_starts[static_cast<Sz>(k)] = 2 * k;
    }
  }
  return lo;
}

double norm1_complex(std::span<const Complex> x) noexcept
{
  double s = 0.0;
  for (const auto& v : x) {
    s += std::abs(v);
  }
  return s;
}

double norm2_complex(std::span<const Complex> x) noexcept
{
  double s = 0.0;
  for (const auto& v : x) {
    s += std::norm(v);
  }
  return std::sqrt(s);
}

}  // namespace

// ---------------------------------------------------------------------
// Sparse helpers
// ---------------------------------------------------------------------

Expected<SparseMatrix> sparse_from_triplets(Index n,
                                            std::span<const Index> rows,
                                            std::span<const Index> cols,
                                            std::span<const double> vals)
{
  if (n < 0 || rows.size() != cols.size() || rows.size() != vals.size()) {
    return std::unexpected(
        eig_error(Status::invalid, "sparse_from_triplets: size mismatch"));
  }
  RawPatternBuilder pb(n);
  for (Sz k = 0; k < rows.size(); ++k) {
    if (rows[k] < 0 || rows[k] >= n || cols[k] < 0 || cols[k] >= n) {
      return std::unexpected(eig_error(
          Status::invalid,
          std::format("sparse_from_triplets: entry {} ({}, {}) outside n = {}",
                      k,
                      rows[k],
                      cols[k],
                      n)));
    }
    pb.add(rows[k], cols[k]);
  }
  IndexVector<Index> slot;
  SparseMatrix m;
  m.pattern = pb.finish(slot);
  m.values.assign(static_cast<Sz>(m.pattern.nnz()), 0.0);
  for (Sz k = 0; k < vals.size(); ++k) {
    m.values[static_cast<Sz>(slot[static_cast<Index>(k)])] += vals[k];
  }
  return m;
}

SparseMatrix sparse_diagonal(std::span<const double> d)
{
  const auto n = static_cast<Index>(d.size());
  SparseMatrix m;
  m.pattern.n = n;
  m.pattern.col_ptr.resize(n + 1);
  m.pattern.row_idx.resize(n);
  for (Index i = 0; i <= n; ++i) {
    m.pattern.col_ptr[i] = i;
  }
  for (Index i = 0; i < n; ++i) {
    m.pattern.row_idx[i] = i;
  }
  m.values.assign(d.begin(), d.end());
  return m;
}

void sparse_multiply(const SparseMatrix& a,
                     std::span<const Complex> x,
                     std::span<Complex> y) noexcept
{
  std::ranges::fill(y, Complex {});
  for (Index c = 0; c < a.pattern.n; ++c) {
    const Complex xc = x[static_cast<Sz>(c)];
    for (Index q = a.pattern.col_ptr[c]; q < a.pattern.col_ptr[c + 1]; ++q) {
      y[static_cast<Sz>(a.pattern.row_idx[q])] +=
          a.values[static_cast<Sz>(q)] * xc;
    }
  }
}

double sparse_norm1(const SparseMatrix& a) noexcept
{
  double best = 0.0;
  for (Index c = 0; c < a.pattern.n; ++c) {
    double s = 0.0;
    for (Index q = a.pattern.col_ptr[c]; q < a.pattern.col_ptr[c + 1]; ++q) {
      s += std::abs(a.values[static_cast<Sz>(q)]);
    }
    best = std::max(best, s);
  }
  return best;
}

std::vector<double> sparse_to_dense(const SparseMatrix& a)
{
  const auto n = static_cast<Sz>(a.pattern.n);
  std::vector<double> d(n * n, 0.0);
  for (Index c = 0; c < a.pattern.n; ++c) {
    for (Index q = a.pattern.col_ptr[c]; q < a.pattern.col_ptr[c + 1]; ++q) {
      d[static_cast<Sz>(a.pattern.row_idx[q]) + (static_cast<Sz>(c) * n)] +=
          a.values[static_cast<Sz>(q)];
    }
  }
  return d;
}

double damping_ratio(Complex lambda) noexcept
{
  const double r = std::abs(lambda);
  return r > 0.0 ? -lambda.real() / r : 1.0;
}

// ---------------------------------------------------------------------
// LuShiftSolver: builtin LU, real n x n or interleaved real 2n x 2n
// ---------------------------------------------------------------------

bool native_complex_available() noexcept
{
#ifdef GTLU_EIGS_HAVE_COMPLEX_LU
  return true;
#else
  return false;
#endif
}

#ifdef GTLU_EIGS_HAVE_COMPLEX_LU
namespace
{
/// The native complex slot: n x n, threshold pivoting, u -> 1 once after
/// a numeric failure (as the real threshold slots).
struct ComplexSlot
{
  SymbolicPtr sym {};
  std::unique_ptr<ComplexNumeric> num {};
  bool ready {false};
  bool strict {false};
};

[[nodiscard]] Expected<ComplexSlot> make_complex_slot(const Pattern& p,
                                                      const Options& o)
{
  auto sym = analyze(Backend::builtin, p, o);
  if (!sym) {
    return std::unexpected(sym.error());
  }
  ComplexSlot s;
  s.sym = *sym;
  s.num = std::make_unique<ComplexNumeric>(s.sym);
  return s;
}

[[nodiscard]] Expected<> factor_complex_slot(ComplexSlot& s,
                                             const Pattern& p,
                                             std::span<const Complex> values,
                                             const ShiftSolverOptions& o,
                                             ShiftSolverStats& st)
{
  if (s.ready) {
    if (const auto r = s.num->refactor(values); r) {
      ++st.refactors;
      return {};
    }
  }
  s.ready = false;
  auto r = s.num->factor(values);
  if (!r && !s.strict && factor_failure_is_numeric(r.error().status)) {
    Options lo = lu_options(ShiftLu::threshold, o, 0);
    lo.threshold_u = 1.0;
    auto ns = make_complex_slot(p, lo);
    if (!ns) {
      return std::unexpected(ns.error());
    }
    s = std::move(*ns);
    s.strict = true;
    ++st.partial_pivot_switches;
    r = s.num->factor(values);
  }
  if (!r) {
    return std::unexpected(r.error());
  }
  ++st.factors;
  s.ready = true;
  return {};
}
}  // namespace
#endif

struct LuShiftSolver::Impl
{
  const SparseMatrix* j {nullptr};
  const SparseMatrix* e {nullptr};
  ShiftSolverOptions opts {};
  UnionPattern u {};
  std::vector<Index> q4 {};  ///< union slot -> 4 slots of the 2n form
  Pattern p2 {};
  LuSlot real {};  ///< real σ, n x n (threshold pivoting)
  LuSlot cplx {};  ///< complex σ, 2n x 2n (static + blocks)
  LuSlot cplx_thr {};  ///< complex σ, 2n x 2n (threshold), on demand
  bool use_thr {false};
  bool real_active {false};
  bool native {false};  ///< complex σ on the complex LU
#ifdef GTLU_EIGS_HAVE_COMPLEX_LU
  ComplexSlot cnat {};
  std::vector<Complex> vals_c {};
#endif
  std::vector<double> vals_n {};
  std::vector<double> vals_2n {};
  std::vector<double> rhs_n {};
  std::vector<double> rhs_2n {};
};

LuShiftSolver::LuShiftSolver(std::unique_ptr<Impl> impl) noexcept
    : m_impl_(std::move(impl))
{
}

LuShiftSolver::~LuShiftSolver() = default;

Expected<std::unique_ptr<LuShiftSolver>> LuShiftSolver::create(
    const SparseMatrix& j, const SparseMatrix& e, ShiftSolverOptions opts)
{
  if (!same_size(j, e)) {
    return std::unexpected(
        eig_error(Status::invalid, "LuShiftSolver: J and E sizes differ"));
  }
  auto im = std::make_unique<Impl>();
  im->j = &j;
  im->e = &e;
  im->opts = opts;
  im->u = union_pattern(j, e);
  im->p2 = real2n_pattern(im->u.pattern, im->q4);
  const Index n = j.pattern.n;
  auto real = make_slot(im->u.pattern, lu_options(ShiftLu::threshold, opts, 0));
  if (!real) {
    return std::unexpected(real.error());
  }
  im->real = std::move(*real);
  auto cplx = make_slot(im->p2, lu_options(opts.strategy, opts, n));
  if (!cplx) {
    return std::unexpected(cplx.error());
  }
  im->cplx = std::move(*cplx);
  im->use_thr = opts.strategy == ShiftLu::threshold;
  im->vals_n.resize(static_cast<Sz>(im->u.pattern.nnz()));
  im->vals_2n.resize(static_cast<Sz>(im->p2.nnz()));
  im->rhs_n.resize(static_cast<Sz>(n));
  im->rhs_2n.resize(2 * static_cast<Sz>(n));
#ifdef GTLU_EIGS_HAVE_COMPLEX_LU
  if (opts.complex_form == ComplexForm::native) {
    auto cs = make_complex_slot(im->u.pattern,
                                lu_options(ShiftLu::threshold, opts, 0));
    if (!cs) {
      return std::unexpected(cs.error());
    }
    im->cnat = std::move(*cs);
    im->vals_c.resize(static_cast<Sz>(im->u.pattern.nnz()));
    im->native = true;
  }
#endif
  return std::make_unique<LuShiftSolver>(std::move(im));
}

Expected<> LuShiftSolver::factor(Complex sigma)
{
  auto& im = *m_impl_;
  const auto t0 = Clock::now();
  const double a = sigma.real();
  const double b = sigma.imag();
  // union values of J − αE (real part) and −βE (imaginary part)
  std::ranges::fill(im.vals_n, 0.0);
  std::vector<double> imag_part;
  if (b != 0.0) {
    imag_part.assign(im.vals_n.size(), 0.0);
  }
  for (Sz k = 0; k < im.u.jslot.size(); ++k) {
    im.vals_n[static_cast<Sz>(im.u.jslot[k])] += im.j->values[k];
  }
  for (Sz k = 0; k < im.u.eslot.size(); ++k) {
    const auto s = static_cast<Sz>(im.u.eslot[k]);
    im.vals_n[s] -= a * im.e->values[k];
    if (b != 0.0) {
      imag_part[s] -= b * im.e->values[k];
    }
  }
  Expected<> r;
  if (b == 0.0) {
    im.real_active = true;
    r = factor_threshold_slot(
        im.real, im.u.pattern, im.vals_n, im.opts, m_stats_);
    if (r) {
      note_slot(im.real, m_stats_, im.u.pattern.n);
    }
  } else if (im.native) {
    im.real_active = false;
#ifdef GTLU_EIGS_HAVE_COMPLEX_LU
    for (Sz s = 0; s < im.vals_n.size(); ++s) {
      im.vals_c[s] = Complex {im.vals_n[s], imag_part[s]};
    }
    r = factor_complex_slot(
        im.cnat, im.u.pattern, im.vals_c, im.opts, m_stats_);
    if (r) {
      m_stats_.dim = im.u.pattern.n;
      m_stats_.fill_nnz = im.cnat.num->fill_nnz();
      m_stats_.memory_bytes =
          im.cnat.num->memory_bytes() + im.cnat.sym->memory_bytes();
      m_stats_.last_pivot_ratio = im.cnat.num->stats().last_pivot_ratio;
    }
#endif
  } else {
    im.real_active = false;
    for (Sz s = 0; s < im.vals_n.size(); ++s) {
      const double re = im.vals_n[s];
      const double imv = imag_part[s];
      im.vals_2n[static_cast<Sz>(im.q4[4 * s])] = re;
      im.vals_2n[static_cast<Sz>(im.q4[(4 * s) + 1])] = imv;
      im.vals_2n[static_cast<Sz>(im.q4[(4 * s) + 2])] = -imv;
      im.vals_2n[static_cast<Sz>(im.q4[(4 * s) + 3])] = re;
    }
    if (!im.use_thr) {
      r = factor_slot(im.cplx, im.vals_2n, m_stats_);
      if (!r && factor_failure_is_numeric(r.error().status)) {
        // the static order with 2x2 blocks failed: threshold pivoting
        // from now on (same pattern, refactor afterwards)
        im.use_thr = true;
        ++m_stats_.threshold_switches;
      } else if (r) {
        note_slot(im.cplx, m_stats_, im.p2.n);
      }
    }
    if (im.use_thr) {
      if (!im.cplx_thr.sym) {
        auto s = make_slot(im.p2, lu_options(ShiftLu::threshold, im.opts, 0));
        if (!s) {
          return std::unexpected(s.error());
        }
        im.cplx_thr = std::move(*s);
      }
      r = factor_threshold_slot(
          im.cplx_thr, im.p2, im.vals_2n, im.opts, m_stats_);
      if (r) {
        note_slot(im.cplx_thr, m_stats_, im.p2.n);
      }
    }
  }
  if (im.opts.profile) {
    m_stats_.factor_seconds += seconds_since(t0);
  }
  if (!r) {
    return std::unexpected(r.error());
  }
  m_sigma_ = sigma;
  return {};
}

Expected<> LuShiftSolver::solve(std::span<Complex> x)
{
  auto& im = *m_impl_;
  const auto n = static_cast<Sz>(im.u.pattern.n);
  if (x.size() != n) {
    return std::unexpected(
        eig_error(Status::invalid, "LuShiftSolver::solve: size mismatch"));
  }
  const auto t0 = Clock::now();
  const bool refine = im.opts.refine_steps > 0;
  const auto note_berr = [&](const Numeric& num)
  {
    if (refine) {
      m_stats_.max_berr = std::max(m_stats_.max_berr, num.stats().last_berr);
    }
  };
  if (im.real_active) {
    auto& num = *im.real.num;
    if (!num.factored()) {
      return std::unexpected(
          eig_error(Status::invalid, "LuShiftSolver::solve before factor"));
    }
    for (int part = 0; part < 2; ++part) {
      for (Sz i = 0; i < n; ++i) {
        im.rhs_n[i] = part == 0 ? x[i].real() : x[i].imag();
      }
      auto r = refine ? num.solve(im.vals_n, im.rhs_n) : num.solve(im.rhs_n);
      if (!r) {
        return std::unexpected(r.error());
      }
      note_berr(num);
      for (Sz i = 0; i < n; ++i) {
        x[i] = part == 0 ? Complex {im.rhs_n[i], x[i].imag()}
                         : Complex {x[i].real(), im.rhs_n[i]};
      }
    }
    m_stats_.solves += 2;
  } else if (im.native) {
#ifdef GTLU_EIGS_HAVE_COMPLEX_LU
    auto& num = *im.cnat.num;
    if (!im.cnat.ready) {
      return std::unexpected(
          eig_error(Status::invalid, "LuShiftSolver::solve before factor"));
    }
    auto r = refine ? num.solve(im.vals_c, x) : num.solve(x);
    if (!r) {
      return std::unexpected(r.error());
    }
    if (refine) {
      m_stats_.max_berr = std::max(m_stats_.max_berr, num.stats().last_berr);
    }
    ++m_stats_.solves;
#endif
  } else {
    auto& slot = im.use_thr ? im.cplx_thr : im.cplx;
    if (!slot.num || !slot.num->factored()) {
      return std::unexpected(
          eig_error(Status::invalid, "LuShiftSolver::solve before factor"));
    }
    for (Sz i = 0; i < n; ++i) {
      im.rhs_2n[2 * i] = x[i].real();
      im.rhs_2n[(2 * i) + 1] = x[i].imag();
    }
    auto r = refine ? slot.num->solve(im.vals_2n, im.rhs_2n)
                    : slot.num->solve(im.rhs_2n);
    if (!r) {
      return std::unexpected(r.error());
    }
    note_berr(*slot.num);
    for (Sz i = 0; i < n; ++i) {
      x[i] = Complex {im.rhs_2n[2 * i], im.rhs_2n[(2 * i) + 1]};
    }
    ++m_stats_.solves;
  }
  if (im.opts.profile) {
    m_stats_.solve_seconds += seconds_since(t0);
  }
  return {};
}

std::string_view LuShiftSolver::name() const noexcept
{
  return m_impl_->native ? "gtlu-builtin-complex" : "gtlu-builtin-real2n";
}

ComplexForm LuShiftSolver::complex_form() const noexcept
{
  return m_impl_->native ? ComplexForm::native : ComplexForm::real2n;
}

// ---------------------------------------------------------------------
// LuRealShiftSolver
// ---------------------------------------------------------------------

struct LuRealShiftSolver::Impl
{
  const SparseMatrix* k {nullptr};
  const SparseMatrix* m {nullptr};
  ShiftSolverOptions opts {};
  UnionPattern u {};
  LuSlot slot {};
  std::vector<double> vals {};
};

LuRealShiftSolver::LuRealShiftSolver(std::unique_ptr<Impl> impl) noexcept
    : m_impl_(std::move(impl))
{
}

LuRealShiftSolver::~LuRealShiftSolver() = default;

Expected<std::unique_ptr<LuRealShiftSolver>> LuRealShiftSolver::create(
    const SparseMatrix& k, const SparseMatrix& m, ShiftSolverOptions opts)
{
  if (!same_size(k, m)) {
    return std::unexpected(
        eig_error(Status::invalid, "LuRealShiftSolver: K and M sizes differ"));
  }
  auto im = std::make_unique<Impl>();
  im->k = &k;
  im->m = &m;
  im->opts = opts;
  im->u = union_pattern(k, m);
  auto s = make_slot(im->u.pattern, lu_options(ShiftLu::threshold, opts, 0));
  if (!s) {
    return std::unexpected(s.error());
  }
  im->slot = std::move(*s);
  im->vals.resize(static_cast<Sz>(im->u.pattern.nnz()));
  return std::make_unique<LuRealShiftSolver>(std::move(im));
}

Expected<> LuRealShiftSolver::factor(double sigma)
{
  auto& im = *m_impl_;
  const auto t0 = Clock::now();
  std::ranges::fill(im.vals, 0.0);
  for (Sz q = 0; q < im.u.jslot.size(); ++q) {
    im.vals[static_cast<Sz>(im.u.jslot[q])] += im.k->values[q];
  }
  for (Sz q = 0; q < im.u.eslot.size(); ++q) {
    im.vals[static_cast<Sz>(im.u.eslot[q])] -= sigma * im.m->values[q];
  }
  auto r =
      factor_threshold_slot(im.slot, im.u.pattern, im.vals, im.opts, m_stats_);
  if (im.opts.profile) {
    m_stats_.factor_seconds += seconds_since(t0);
  }
  if (!r) {
    return std::unexpected(r.error());
  }
  note_slot(im.slot, m_stats_, im.u.pattern.n);
  return {};
}

Expected<> LuRealShiftSolver::solve(std::span<double> x)
{
  auto& im = *m_impl_;
  if (!im.slot.num->factored()) {
    return std::unexpected(
        eig_error(Status::invalid, "LuRealShiftSolver::solve before factor"));
  }
  const auto t0 = Clock::now();
  auto r = im.opts.refine_steps > 0 ? im.slot.num->solve(im.vals, x)
                                    : im.slot.num->solve(x);
  if (!r) {
    return std::unexpected(r.error());
  }
  if (im.opts.refine_steps > 0) {
    m_stats_.max_berr =
        std::max(m_stats_.max_berr, im.slot.num->stats().last_berr);
  }
  ++m_stats_.solves;
  if (im.opts.profile) {
    m_stats_.solve_seconds += seconds_since(t0);
  }
  return {};
}

// ---------------------------------------------------------------------
// Krylov–Schur (complex)
// ---------------------------------------------------------------------

namespace
{

/// Factor at σ, moving σ off an eigenvalue when allowed.  Returns the
/// shift actually factored.
template<class Solver, class Scalar>
[[nodiscard]] Expected<Scalar> factor_at(Solver& solver,
                                         Scalar sigma,
                                         double scale,
                                         bool perturb,
                                         std::int32_t& moves,
                                         std::int32_t& factorizations)
{
  auto r = solver.factor(sigma);
  ++factorizations;
  if (r) {
    return sigma;
  }
  if (!perturb || !factor_failure_is_numeric(r.error().status)) {
    return std::unexpected(r.error());
  }
  const double base = std::max(std::abs(sigma), scale);
  for (const double rel : {1e-8, 1e-6, 1e-4}) {
    Scalar moved = sigma;
    if constexpr (std::same_as<Scalar, Complex>) {
      // a fixed direction off both axes (never along a symmetry line)
      moved += rel * base * Complex {0.6, 0.8};
    } else {
      moved += rel * base;
    }
    ++moves;
    ++factorizations;
    if (const auto rr = solver.factor(moved); rr) {
      return moved;
    }
  }
  auto err = r.error();
  err.message = std::format(
      "shift-invert: J − σE singular at the shift and at three moves of "
      "it ({})",
      err.message);
  return std::unexpected(err);
}

/// The true relative residual η of (λ, x).
double pencil_residual(const SparseMatrix& j,
                       const SparseMatrix& e,
                       double nj,
                       double ne,
                       Complex lambda,
                       std::span<const Complex> x,
                       std::vector<Complex>& jx,
                       std::vector<Complex>& ex)
{
  sparse_multiply(j, x, jx);
  sparse_multiply(e, x, ex);
  double r = 0.0;
  for (Sz i = 0; i < x.size(); ++i) {
    r += std::abs(jx[i] - (lambda * ex[i]));
  }
  const double den = (nj + (std::abs(lambda) * ne)) * norm1_complex(x);
  if (den > 0.0) {
    return r / den;
  }
  return r == 0.0 ? 0.0 : 1.0;
}

}  // namespace

Expected<EigsResult> eigs_shift_invert(const SparseMatrix& j,
                                       const SparseMatrix& e,
                                       Complex sigma,
                                       ShiftSolver& solver,
                                       const EigsOptions& opts)
{
  const auto t0 = Clock::now();
  if (!same_size(j, e)) {
    return std::unexpected(
        eig_error(Status::invalid, "eigs_shift_invert: J and E sizes differ"));
  }
  const auto n = static_cast<Sz>(j.pattern.n);
  if (opts.nev < 1 || std::cmp_greater_equal(opts.nev, n)) {
    return std::unexpected(eig_error(
        Status::invalid,
        std::format("eigs_shift_invert: nev = {} needs 1 <= nev < n = {}",
                    opts.nev,
                    n)));
  }
  const auto nev = static_cast<Sz>(opts.nev);
  Sz m = opts.ncv > 0 ? static_cast<Sz>(opts.ncv)
                      : std::max<Sz>((2 * nev) + 10, 30);
  m = std::min(m, n);
  m = std::max(m, std::min(n, nev + 2));
  const double nj = sparse_norm1(j);
  const double ne = sparse_norm1(e);
  EigsResult res;
  res.shift = sigma;
  const double scale = ne > 0.0 ? nj / ne : nj;
  auto used = factor_at(solver,
                        sigma,
                        scale,
                        opts.perturb_singular_shift,
                        res.shift_perturbations,
                        res.factorizations);
  if (!used) {
    return std::unexpected(used.error());
  }
  res.shift_used = *used;
  const Complex s0 = *used;

  std::vector<Complex> ex(n);
  const auto op = [&](std::span<const Complex> in,
                      std::span<Complex> out) -> Expected<>
  {
    sparse_multiply(e, in, ex);
    std::ranges::copy(ex, out.begin());
    ++res.op_applies;
    return solver.solve(out);
  };

  std::mt19937_64 rng(opts.seed);
  std::uniform_real_distribution<double> uni(-1.0, 1.0);
  const auto random_vec = [&](std::span<Complex> v)
  {
    for (auto& x : v) {
      x = Complex {uni(rng), uni(rng)};
    }
  };

  // V: m + 1 basis vectors; R: (m+1) x m Rayleigh matrix, column-major,
  // last row = b^H of the Krylov–Schur relation Op V = V B + v b^H
  std::vector<std::vector<Complex>> v(m + 1, std::vector<Complex>(n));
  const Sz ld = m + 1;
  std::vector<Complex> rq(ld * m, Complex {});
  std::vector<Complex> w(n);
  std::vector<Complex> tmp(n);
  std::vector<Complex> h(m + 1);
  std::vector<Complex> h2(m + 1);
  std::vector<Complex> hp(m + 1);

  // orthogonalise w against v[0..j] twice (classical Gram–Schmidt with
  // one re-orthogonalisation, DGKS); returns ‖w‖ after, h += coefficients
  const auto orthogonalize = [&](Sz jj, std::span<Complex> coef) -> double
  {
    std::ranges::fill(coef, Complex {});
    for (int pass = 0; pass < 2; ++pass) {
      for (Sz i = 0; i <= jj; ++i) {
        Complex c {};
        for (Sz r = 0; r < n; ++r) {
          c += std::conj(v[i][r]) * w[r];
        }
        hp[i] = c;
        coef[i] += c;
      }
      for (Sz i = 0; i <= jj; ++i) {
        for (Sz r = 0; r < n; ++r) {
          w[r] -= hp[i] * v[i][r];
        }
      }
    }
    return norm2_complex(w);
  };

  // start: Op applied to a random vector (purified start)
  random_vec(tmp);
  if (auto r = op(tmp, w); !r) {
    return std::unexpected(r.error());
  }
  const double nw = norm2_complex(w);
  if (!(nw > 0.0) || !std::isfinite(nw)) {
    return std::unexpected(
        eig_error(Status::failed,
                  "eigs_shift_invert: the start vector vanished (E = 0?)"));
  }
  for (Sz r = 0; r < n; ++r) {
    v[0][r] = w[r] / nw;
  }

  Sz k = 0;  // current Krylov–Schur size
  Sz m_eff = m;  // shrinks when the reachable space is exhausted
  std::vector<Complex> t;
  std::vector<Complex> q;
  std::vector<double> ritz(m, 0.0);
  bool converged = false;
  for (int restart = 0;; ++restart) {
    // expand the decomposition from k to m_eff
    for (Sz jj = k; jj < m_eff; ++jj) {
      if (auto r = op(v[jj], w); !r) {
        return std::unexpected(r.error());
      }
      const double wn0 = norm2_complex(w);
      const double beta = orthogonalize(jj, h);
      for (Sz i = 0; i <= jj; ++i) {
        rq[i + (jj * ld)] = h[i];
      }
      if (beta <= 1e3 * k_eps * std::max(wn0, 1e-300)) {
        // invariant subspace: continue with a fresh purified direction
        rq[(jj + 1) + (jj * ld)] = Complex {};
        bool fresh = false;
        for (int attempt = 0; attempt < 3 && !fresh; ++attempt) {
          // random, orthogonalised first (so Op does not just return
          // the dominant directions already in the basis), then Op
          // (purified), orthogonalised again
          random_vec(w);
          (void)orthogonalize(jj, h2);
          std::ranges::copy(w, tmp.begin());
          if (auto r = op(tmp, w); !r) {
            return std::unexpected(r.error());
          }
          const double w0 = norm2_complex(w);
          const double b2 = orthogonalize(jj, h2);
          if (b2 > 1e-8 * std::max(w0, 1e-300)) {
            for (Sz r = 0; r < n; ++r) {
              v[jj + 1][r] = w[r] / b2;
            }
            fresh = true;
          }
        }
        if (!fresh) {
          m_eff = jj + 1;  // the reachable space is spanned
          break;
        }
      } else {
        rq[(jj + 1) + (jj * ld)] = beta;
        for (Sz r = 0; r < n; ++r) {
          v[jj + 1][r] = w[r] / beta;
        }
      }
    }
    const Sz mm = m_eff;
    // Schur form of B = R[0..mm-1, 0..mm-1]
    t.assign(mm * mm, Complex {});
    for (Sz c = 0; c < mm; ++c) {
      for (Sz r = 0; r < mm; ++r) {
        t[r + (c * mm)] = rq[r + (c * ld)];
      }
    }
    if (auto r = complex_schur(t, q, static_cast<Index>(mm)); !r) {
      return std::unexpected(r.error());
    }
    // order by decreasing |θ| (the eigenvalues nearest σ first)
    for (Sz p = 0; p < mm; ++p) {
      Sz best = p;
      for (Sz i = p + 1; i < mm; ++i) {
        if (std::abs(t[i + (i * mm)]) > std::abs(t[best + (best * mm)])) {
          best = i;
        }
      }
      for (Sz i = best; i > p; --i) {
        schur_swap(t, q, static_cast<Index>(mm), static_cast<Index>(i - 1));
      }
    }
    // b^H Q
    std::vector<Complex> bq(mm, Complex {});
    for (Sz c = 0; c < mm; ++c) {
      for (Sz l = 0; l < mm; ++l) {
        bq[c] += rq[mm + (l * ld)] * q[l + (c * mm)];
      }
    }
    if (mm < m) {
      std::ranges::fill(bq, Complex {});  // exact invariant subspace
    }
    // Ritz estimates of the wanted ones
    const Sz want = std::min(nev, mm);
    Sz nconv = 0;
    for (Sz i = 0; i < want; ++i) {
      const auto y =
          triangular_eigvec(t, static_cast<Index>(mm), static_cast<Index>(i));
      Complex s {};
      for (Sz l = 0; l <= i; ++l) {
        s += bq[l] * y[l];
      }
      const double th = std::abs(t[i + (i * mm)]);
      ritz[i] = th > 0.0 ? std::abs(s) / (norm2_complex(y) * th)
                         : std::numeric_limits<double>::infinity();
      if (ritz[i] <= opts.tol) {
        ++nconv;
      }
    }
    res.restarts = restart;
    converged = nconv == want && want == nev;
    if (converged || restart >= opts.max_restarts || mm < m) {
      // extract the wanted Ritz pairs
      for (Sz i = 0; i < want; ++i) {
        const Complex theta = t[i + (i * mm)];
        if (theta == Complex {}) {
          continue;  // an infinite eigenvalue: not wanted
        }
        const auto y =
            triangular_eigvec(t, static_cast<Index>(mm), static_cast<Index>(i));
        std::vector<Complex> qy(mm, Complex {});
        for (Sz c = 0; c <= i; ++c) {
          for (Sz l = 0; l < mm; ++l) {
            qy[l] += q[l + (c * mm)] * y[c];
          }
        }
        EigPair ep;
        ep.x.assign(n, Complex {});
        for (Sz l = 0; l < mm; ++l) {
          for (Sz r = 0; r < n; ++r) {
            ep.x[r] += v[l][r] * qy[l];
          }
        }
        double nx = norm2_complex(ep.x);
        for (auto& xv : ep.x) {
          xv /= nx;
        }
        ep.ritz_estimate = ritz[i];
        ep.lambda = s0 + (1.0 / theta);
        ep.residual = pencil_residual(j, e, nj, ne, ep.lambda, ep.x, tmp, w);
        // purification / refinement: x <- Op x, θ = x^H Op x
        const double floor = opts.residual_c * k_eps;
        for (int it = 0; it < 2 && ep.residual > floor; ++it) {
          std::vector<Complex> y2(n);
          if (auto r = op(ep.x, y2); !r) {
            return std::unexpected(r.error());
          }
          Complex xy {};
          for (Sz r = 0; r < n; ++r) {
            xy += std::conj(ep.x[r]) * y2[r];
          }
          nx = norm2_complex(y2);
          if (!(nx > 0.0) || xy == Complex {}) {
            break;
          }
          std::vector<Complex> xnew(n);
          for (Sz r = 0; r < n; ++r) {
            xnew[r] = y2[r] / nx;
          }
          const Complex lnew = s0 + (1.0 / xy);
          const double rnew = pencil_residual(j, e, nj, ne, lnew, xnew, tmp, w);
          if (!(rnew < ep.residual)) {
            break;
          }
          ep.x = std::move(xnew);
          ep.lambda = lnew;
          ep.residual = rnew;
        }
        ep.accurate = ep.residual <= floor;
        res.pairs.push_back(std::move(ep));
      }
      break;
    }
    // truncate to kk and restart
    const Sz kk = std::clamp((nev + mm) / 2, nev + 1, mm - 1);
    std::vector<std::vector<Complex>> vn(kk, std::vector<Complex>(n));
    for (Sz c = 0; c < kk; ++c) {
      for (Sz l = 0; l < mm; ++l) {
        const Complex ql = q[l + (c * mm)];
        if (ql == Complex {}) {
          continue;
        }
        for (Sz r = 0; r < n; ++r) {
          vn[c][r] += v[l][r] * ql;
        }
      }
    }
    for (Sz c = 0; c < kk; ++c) {
      v[c] = std::move(vn[c]);
    }
    v[kk] = v[mm];
    std::ranges::fill(rq, Complex {});
    for (Sz c = 0; c < kk; ++c) {
      for (Sz r = 0; r <= c; ++r) {
        rq[r + (c * ld)] = t[r + (c * mm)];
      }
      rq[kk + (c * ld)] = bq[c];
    }
    k = kk;
  }
  std::ranges::sort(
      res.pairs,
      [&](const EigPair& a, const EigPair& b)
      { return std::abs(a.lambda - s0) < std::abs(b.lambda - s0); });
  res.converged = converged;
  for (const auto& p : res.pairs) {
    res.radius = std::max(res.radius, std::abs(p.lambda - s0));
    res.max_residual = std::max(res.max_residual, p.residual);
  }
  res.seconds = seconds_since(t0);
  return res;
}

// ---------------------------------------------------------------------
// Thick-restart Lanczos (symmetric, M inner product)
// ---------------------------------------------------------------------

namespace
{

void real_multiply(const SparseMatrix& a,
                   std::span<const double> x,
                   std::span<double> y) noexcept
{
  multiply(a.pattern, a.values, x, y, /*transpose=*/false);
}

double real_residual(const SparseMatrix& k,
                     const SparseMatrix& m,
                     double nk,
                     double nm,
                     double lambda,
                     std::span<const double> x,
                     std::vector<double>& kx,
                     std::vector<double>& mx)
{
  real_multiply(k, x, kx);
  real_multiply(m, x, mx);
  double r = 0.0;
  double nx = 0.0;
  for (Sz i = 0; i < x.size(); ++i) {
    r += std::abs(kx[i] - (lambda * mx[i]));
    nx += std::abs(x[i]);
  }
  const double den = (nk + (std::abs(lambda) * nm)) * nx;
  if (den > 0.0) {
    return r / den;
  }
  return r == 0.0 ? 0.0 : 1.0;
}

}  // namespace

Expected<SymEigsResult> lanczos_shift_invert(const SparseMatrix& k,
                                             const SparseMatrix& mass,
                                             double sigma,
                                             RealShiftSolver& solver,
                                             const EigsOptions& opts)
{
  const auto t0 = Clock::now();
  if (!same_size(k, mass)) {
    return std::unexpected(eig_error(
        Status::invalid, "lanczos_shift_invert: K and M sizes differ"));
  }
  const auto n = static_cast<Sz>(k.pattern.n);
  if (opts.nev < 1 || std::cmp_greater_equal(opts.nev, n)) {
    return std::unexpected(eig_error(
        Status::invalid,
        std::format("lanczos_shift_invert: nev = {} needs 1 <= nev < n = {}",
                    opts.nev,
                    n)));
  }
  const auto nev = static_cast<Sz>(opts.nev);
  Sz m = opts.ncv > 0 ? static_cast<Sz>(opts.ncv)
                      : std::max<Sz>((2 * nev) + 10, 30);
  m = std::clamp(m, std::min(n, nev + 2), n);
  const double nk = sparse_norm1(k);
  const double nm = sparse_norm1(mass);
  SymEigsResult res;
  auto used = factor_at(solver,
                        sigma,
                        nm > 0.0 ? nk / nm : nk,
                        opts.perturb_singular_shift,
                        res.shift_perturbations,
                        res.factorizations);
  if (!used) {
    return std::unexpected(used.error());
  }
  res.shift_used = *used;
  const double s0 = *used;

  std::vector<double> mx(n);
  std::vector<double> kx(n);
  const auto op = [&](std::span<const double> in,
                      std::span<double> out) -> Expected<>
  {
    real_multiply(mass, in, out);
    ++res.op_applies;
    return solver.solve(out);
  };
  // M inner product
  const auto mdot = [&](std::span<const double> a, std::span<const double> b)
  {
    real_multiply(mass, b, mx);
    double s = 0.0;
    for (Sz i = 0; i < n; ++i) {
      s += a[i] * mx[i];
    }
    return s;
  };

  std::mt19937_64 rng(opts.seed);
  std::uniform_real_distribution<double> uni(-1.0, 1.0);
  std::vector<std::vector<double>> v(m + 1, std::vector<double>(n));
  // M v for each basis vector (the M inner products cost one product)
  std::vector<std::vector<double>> mv(m + 1, std::vector<double>(n));
  const Sz ld = m + 1;
  std::vector<double> rq(ld * m, 0.0);
  std::vector<double> w(n);
  std::vector<double> tmp(n);
  std::vector<double> h(m + 1);

  const auto set_basis = [&](Sz i, std::span<const double> x, double nrm)
  {
    for (Sz r = 0; r < n; ++r) {
      v[i][r] = x[r] / nrm;
    }
    real_multiply(mass, v[i], mv[i]);
  };
  const auto orthogonalize = [&](Sz jj) -> double
  {
    std::ranges::fill(h, 0.0);
    for (int pass = 0; pass < 2; ++pass) {
      for (Sz i = 0; i <= jj; ++i) {
        double c = 0.0;
        for (Sz r = 0; r < n; ++r) {
          c += mv[i][r] * w[r];
        }
        h[i] += c;
        for (Sz r = 0; r < n; ++r) {
          w[r] -= c * v[i][r];
        }
      }
    }
    const double nn = mdot(w, w);
    return nn > 0.0 ? std::sqrt(nn) : 0.0;
  };

  for (auto& x : tmp) {
    x = uni(rng);
  }
  if (auto r = op(tmp, w); !r) {
    return std::unexpected(r.error());
  }
  const double nw = std::sqrt(std::max(mdot(w, w), 0.0));
  if (!(nw > 0.0) || !std::isfinite(nw)) {
    return std::unexpected(eig_error(
        Status::failed, "lanczos_shift_invert: the start vector vanished"));
  }
  set_basis(0, w, nw);

  Sz kcur = 0;
  Sz m_eff = m;
  DenseSymEig se;
  std::vector<Sz> ord;
  std::vector<double> ritz(m, 0.0);
  bool converged = false;
  for (int restart = 0;; ++restart) {
    for (Sz jj = kcur; jj < m_eff; ++jj) {
      if (auto r = op(v[jj], w); !r) {
        return std::unexpected(r.error());
      }
      const double w0 = std::sqrt(std::max(mdot(w, w), 0.0));
      const double beta = orthogonalize(jj);
      for (Sz i = 0; i <= jj; ++i) {
        rq[i + (jj * ld)] = h[i];
      }
      if (beta <= 1e3 * k_eps * std::max(w0, 1e-300)) {
        rq[(jj + 1) + (jj * ld)] = 0.0;
        bool fresh = false;
        for (int attempt = 0; attempt < 3 && !fresh; ++attempt) {
          const auto save = h;
          for (auto& x : w) {
            x = uni(rng);
          }
          (void)orthogonalize(jj);
          std::ranges::copy(w, tmp.begin());
          if (auto r = op(tmp, w); !r) {
            return std::unexpected(r.error());
          }
          const double a0 = std::sqrt(std::max(mdot(w, w), 0.0));
          const double b2 = orthogonalize(jj);
          h = save;
          if (b2 > 1e-8 * std::max(a0, 1e-300)) {
            set_basis(jj + 1, w, b2);
            fresh = true;
          }
        }
        if (!fresh) {
          m_eff = jj + 1;
          break;
        }
      } else {
        rq[(jj + 1) + (jj * ld)] = beta;
        set_basis(jj + 1, w, beta);
      }
    }
    const Sz mmm = m_eff;
    // symmetric projected matrix (rounding asymmetry averaged out)
    std::vector<double> b(mmm * mmm);
    for (Sz c = 0; c < mmm; ++c) {
      for (Sz r = 0; r < mmm; ++r) {
        b[r + (c * mmm)] = 0.5 * (rq[r + (c * ld)] + rq[c + (r * ld)]);
      }
    }
    auto e = dense_sym_eig(b, static_cast<Index>(mmm), /*want_vectors=*/true);
    if (!e) {
      return std::unexpected(e.error());
    }
    se = std::move(*e);
    ord.resize(mmm);
    for (Sz i = 0; i < mmm; ++i) {
      ord[i] = i;
    }
    std::ranges::sort(
        ord,
        [&](Sz a, Sz c)
        { return std::abs(se.values[a]) > std::abs(se.values[c]); });
    std::vector<double> by(mmm, 0.0);  // b^T y_i, b = last row of R
    for (Sz i = 0; i < mmm; ++i) {
      double s = 0.0;
      for (Sz l = 0; l < mmm; ++l) {
        s += rq[mmm + (l * ld)] * se.vectors[l + (ord[i] * mmm)];
      }
      by[i] = mmm < m ? 0.0 : s;
    }
    const Sz want = std::min(nev, mmm);
    Sz nconv = 0;
    for (Sz i = 0; i < want; ++i) {
      const double th = std::abs(se.values[ord[i]]);
      ritz[i] = th > 0.0 ? std::abs(by[i]) / th
                         : std::numeric_limits<double>::infinity();
      nconv += ritz[i] <= opts.tol ? 1 : 0;
    }
    res.restarts = restart;
    converged = nconv == want && want == nev;
    if (converged || restart >= opts.max_restarts || mmm < m) {
      // Ritz vectors of the wanted ones (nearest σ first)
      std::vector<std::vector<double>> xs;
      std::vector<double> lam;
      for (Sz i = 0; i < want; ++i) {
        const double theta = se.values[ord[i]];
        if (theta == 0.0) {
          continue;
        }
        std::vector<double> x(n, 0.0);
        for (Sz l = 0; l < mmm; ++l) {
          const double c = se.vectors[l + (ord[i] * mmm)];
          for (Sz r = 0; r < n; ++r) {
            x[r] += c * v[l][r];
          }
        }
        xs.push_back(std::move(x));
        lam.push_back(s0 + (1.0 / theta));
      }
      const auto residuals = [&](const std::vector<std::vector<double>>& xx,
                                 const std::vector<double>& ll)
      {
        std::vector<double> rr(xx.size());
        for (Sz i = 0; i < xx.size(); ++i) {
          rr[i] = real_residual(k, mass, nk, nm, ll[i], xx[i], kx, tmp);
        }
        return rr;
      };
      auto rr = residuals(xs, lam);
      const double floor = opts.residual_c * k_eps;
      // refinement that keeps the M-orthogonality of the block (a pair
      // 1e-14 apart, Wilkinson's W+, is never mixed): one step of
      // subspace iteration Y = Op X, M-orthonormalised, and a
      // Rayleigh–Ritz projection of K on span(Y)
      for (int it = 0; it < 2 && !xs.empty() && std::ranges::max(rr) > floor;
           ++it)
      {
        const Sz p = xs.size();
        std::vector<std::vector<double>> yq(p, std::vector<double>(n));
        std::vector<std::vector<double>> myq(p, std::vector<double>(n));
        bool ok = true;
        for (Sz i = 0; i < p && ok; ++i) {
          if (auto r = op(xs[i], yq[i]); !r) {
            return std::unexpected(r.error());
          }
          for (int pass = 0; pass < 2; ++pass) {
            for (Sz l = 0; l < i; ++l) {
              double c = 0.0;
              for (Sz r = 0; r < n; ++r) {
                c += myq[l][r] * yq[i][r];
              }
              for (Sz r = 0; r < n; ++r) {
                yq[i][r] -= c * yq[l][r];
              }
            }
          }
          const double nn = std::sqrt(std::max(mdot(yq[i], yq[i]), 0.0));
          ok = nn > 0.0 && std::isfinite(nn);
          if (ok) {
            for (auto& yv : yq[i]) {
              yv /= nn;
            }
            real_multiply(mass, yq[i], myq[i]);
          }
        }
        if (!ok) {
          break;
        }
        std::vector<double> hk(p * p);
        for (Sz c = 0; c < p; ++c) {
          real_multiply(k, yq[c], kx);
          for (Sz r = 0; r < p; ++r) {
            double s = 0.0;
            for (Sz q = 0; q < n; ++q) {
              s += yq[r][q] * kx[q];
            }
            hk[r + (c * p)] = s;
          }
        }
        for (Sz c = 0; c < p; ++c) {
          for (Sz r = c + 1; r < p; ++r) {
            const double s = 0.5 * (hk[r + (c * p)] + hk[c + (r * p)]);
            hk[r + (c * p)] = s;
            hk[c + (r * p)] = s;
          }
        }
        auto he =
            dense_sym_eig(hk, static_cast<Index>(p), /*want_vectors=*/true);
        if (!he) {
          break;
        }
        std::vector<std::vector<double>> xn(p, std::vector<double>(n, 0.0));
        std::vector<double> ln(p);
        for (Sz c = 0; c < p; ++c) {
          ln[c] = he->values[c];
          for (Sz l = 0; l < p; ++l) {
            const double y = he->vectors[l + (c * p)];
            for (Sz r = 0; r < n; ++r) {
              xn[c][r] += y * yq[l][r];
            }
          }
        }
        auto rn = residuals(xn, ln);
        if (!(std::ranges::max(rn) < std::ranges::max(rr))) {
          break;
        }
        xs = std::move(xn);
        lam = std::move(ln);
        rr = std::move(rn);
      }
      for (Sz i = 0; i < xs.size(); ++i) {
        SymEigPair p;
        p.lambda = lam[i];
        p.x = std::move(xs[i]);
        p.residual = rr[i];
        p.accurate = p.residual <= floor;
        res.pairs.push_back(std::move(p));
      }
      break;
    }
    const Sz kk = std::clamp((nev + mmm) / 2, nev + 1, mmm - 1);
    std::vector<std::vector<double>> vn(kk, std::vector<double>(n, 0.0));
    for (Sz c = 0; c < kk; ++c) {
      for (Sz l = 0; l < mmm; ++l) {
        const double y = se.vectors[l + (ord[c] * mmm)];
        for (Sz r = 0; r < n; ++r) {
          vn[c][r] += y * v[l][r];
        }
      }
    }
    for (Sz c = 0; c < kk; ++c) {
      v[c] = std::move(vn[c]);
      real_multiply(mass, v[c], mv[c]);
    }
    v[kk] = v[mmm];
    mv[kk] = mv[mmm];
    std::ranges::fill(rq, 0.0);
    for (Sz c = 0; c < kk; ++c) {
      rq[c + (c * ld)] = se.values[ord[c]];
      rq[kk + (c * ld)] = by[c];
    }
    kcur = kk;
  }
  std::ranges::sort(
      res.pairs,
      [&](const SymEigPair& a, const SymEigPair& c)
      { return std::abs(a.lambda - s0) < std::abs(c.lambda - s0); });
  res.converged = converged;
  for (const auto& p : res.pairs) {
    res.max_residual = std::max(res.max_residual, p.residual);
  }
  res.seconds = seconds_since(t0);
  return res;
}

// ---------------------------------------------------------------------
// Spectral abscissa: shifts along Re σ = a
// ---------------------------------------------------------------------

namespace
{

/// Uncovered parts of [lo, hi] given covered intervals.
[[nodiscard]] std::vector<std::pair<double, double>> uncovered(
    std::vector<std::pair<double, double>> cov, double lo, double hi)
{
  std::vector<std::pair<double, double>> gaps;
  std::ranges::sort(cov);
  double reach = lo;
  for (const auto& [a, b] : cov) {
    if (b <= reach) {
      continue;
    }
    if (a > reach) {
      gaps.emplace_back(reach, std::min(a, hi));
    }
    reach = std::max(reach, b);
    if (reach >= hi) {
      break;
    }
  }
  if (reach < hi) {
    gaps.emplace_back(reach, hi);
  }
  std::erase_if(gaps, [](const auto& g) { return g.second <= g.first; });
  return gaps;
}

struct AbscissaTodo
{
  Complex sigma {};
  std::int32_t nev {0};
  bool real {false};
};

}  // namespace

Expected<AbscissaResult> spectral_abscissa(const SparseMatrix& j,
                                           const SparseMatrix& e,
                                           ShiftSolver& solver,
                                           const AbscissaOptions& opts)
{
  const auto t0 = Clock::now();
  const double h = opts.strip_halfwidth;
  const double rmin =
      std::isnan(opts.real_min) ? opts.shift_real - h : opts.real_min;
  const double rmax =
      std::isnan(opts.real_max) ? opts.shift_real + h : opts.real_max;
  const auto n = static_cast<std::int32_t>(j.n());
  const std::int32_t nev_cap = std::min(opts.nev_max, n - 2);
  if (opts.initial_shifts < 1 || opts.max_shifts < opts.initial_shifts
      || !(opts.omega_max >= 0.0) || !(h >= 0.0) || opts.eigs.nev < 1
      || nev_cap < opts.eigs.nev
      || (opts.real_axis && (opts.initial_real_shifts < 1 || !(rmax > rmin))))
  {
    return std::unexpected(
        eig_error(Status::invalid, "spectral_abscissa: bad options"));
  }
  AbscissaResult res;
  // no shift on (or next to) the reference-angle eigenvalue: a defective
  // zero; a shift there costs every other eigenvalue of the run its
  // accuracy (the Krylov basis carries ‖Op‖ ~ 1/δ²)
  const double keep_off = 10.0 * opts.zero_tol;
  const auto place = [&](double x, double lo, double hi, bool real)
  {
    const Complex s = real ? Complex {x, 0.0} : Complex {opts.shift_real, x};
    if (std::abs(s) >= keep_off) {
      return x;
    }
    // move inside the cell, a quarter width towards its far end
    const double y = x + (0.25 * (hi - lo) * (x <= 0.5 * (lo + hi) ? 1 : -1));
    return y;
  };
  std::vector<AbscissaTodo> todo;
  todo.reserve(static_cast<Sz>(opts.initial_shifts)
               + static_cast<Sz>(opts.initial_real_shifts));
  if (opts.real_axis) {
    const double w = (rmax - rmin) / opts.initial_real_shifts;
    for (std::int32_t i = 0; i < opts.initial_real_shifts; ++i) {
      const double lo = rmin + (w * i);
      todo.push_back({.sigma = {place(lo + (0.5 * w), lo, lo + w, true), 0.0},
                      .nev = opts.eigs.nev,
                      .real = true});
    }
  }
  {
    const double w = opts.omega_max / opts.initial_shifts;
    for (std::int32_t i = 0; i < opts.initial_shifts; ++i) {
      const double lo = w * i;
      todo.push_back(
          {.sigma = {opts.shift_real, place(lo + (0.5 * w), lo, lo + w, false)},
           .nev = opts.eigs.nev,
           .real = false});
    }
  }
  std::vector<std::pair<double, double>> covered;
  std::vector<std::pair<double, double>> real_covered;
  bool all_converged = true;
  const auto add_mode = [&](EigPair p)
  {
    if (p.lambda.imag() < 0.0) {
      p.lambda = std::conj(p.lambda);
      for (auto& x : p.x) {
        x = std::conj(x);
      }
    }
    // the same eigenvalue from two shifts: the far one is less accurate
    // (shift-invert accuracy decays with |λ − σ|), keep the better
    // residual.  Within zero_tol of 0 every value is one cluster (a
    // defective reference-angle eigenvalue spreads to ~sqrt(eps ‖J‖)).
    const double tol = 1e-6 * std::max(1.0, std::abs(p.lambda));
    for (auto& q : res.modes) {
      const bool zero = std::abs(p.lambda) <= opts.zero_tol
          && std::abs(q.lambda) <= opts.zero_tol;
      if (zero || std::abs(q.lambda - p.lambda) <= tol) {
        if (p.residual < q.residual) {
          q = std::move(p);
        }
        return;
      }
    }
    res.modes.push_back(std::move(p));
  };
  const auto st0 = solver.stats();
  std::int32_t done = 0;
  std::int32_t round = 0;
  while (!todo.empty()) {
    std::vector<AbscissaTodo> retry;
    for (const auto& t : todo) {
      const auto before = solver.stats();
      EigsOptions eo = opts.eigs;
      eo.nev = std::min(t.nev, nev_cap);
      auto r = eigs_shift_invert(j, e, t.sigma, solver, eo);
      if (!r) {
        return std::unexpected(r.error());
      }
      ++done;
      ShiftRun run;
      run.shift = t.sigma;
      run.shift_used = r->shift_used;
      run.radius = r->radius;
      run.converged = r->converged;
      run.nev = eo.nev;
      run.found = static_cast<std::int32_t>(r->pairs.size());
      run.seconds = r->seconds;
      run.refactored = solver.stats().refactors > before.refactors;
      run.real_shift = t.real;
      (t.real ? res.real_seconds : res.complex_seconds) += r->seconds;
      res.nev_used = std::max(res.nev_used, eo.nev);
      res.shifts.push_back(run);
      res.op_applies += r->op_applies;
      for (auto& p : r->pairs) {
        add_mode(std::move(p));
      }
      if (!r->converged) {
        // adaptive nev: a larger basis, same shift
        if (eo.nev < nev_cap) {
          retry.push_back(
              {.sigma = t.sigma, .nev = 2 * eo.nev, .real = t.real});
        } else {
          all_converged = false;
        }
        continue;
      }
      const double rad = r->radius;
      const Complex c = r->shift_used;
      // chord of the open disk across the full strip width
      const double dx = std::abs(c.real() - opts.shift_real) + h;
      if (rad > dx) {
        const double half = std::sqrt((rad * rad) - (dx * dx));
        covered.emplace_back(std::abs(c.imag()) - half,
                             std::abs(c.imag()) + half);
      }
      // its trace on the real axis
      if (rad > std::abs(c.imag())) {
        const double half = std::sqrt((rad * rad) - (c.imag() * c.imag()));
        real_covered.emplace_back(c.real() - half, c.real() + half);
      }
    }
    ++round;
    todo = std::move(retry);
    res.gaps = uncovered(covered, 0.0, opts.omega_max);
    res.real_gaps.clear();
    if (opts.real_axis) {
      res.real_gaps = uncovered(real_covered, rmin, rmax);
    }
    // refine: a shift in the middle of every gap, with a larger nev (a
    // gap between two converged disks means the eigenvalues are denser
    // there than nev covers)
    std::int32_t nev_next = opts.eigs.nev;
    for (std::int32_t q = 0; q < round && nev_next < nev_cap; ++q) {
      nev_next *= 2;
    }
    nev_next = std::min(nev_cap, nev_next);
    const auto budget = [&]
    { return done + static_cast<std::int32_t>(todo.size()) < opts.max_shifts; };
    for (const auto& [lo, hi] : res.real_gaps) {
      if (!budget()) {
        break;
      }
      todo.push_back({.sigma = {place(0.5 * (lo + hi), lo, hi, true), 0.0},
                      .nev = nev_next,
                      .real = true});
    }
    for (const auto& [lo, hi] : res.gaps) {
      if (!budget()) {
        break;
      }
      todo.push_back(
          {.sigma = {opts.shift_real, place(0.5 * (lo + hi), lo, hi, false)},
           .nev = nev_next,
           .real = false});
    }
    if (!budget()) {
      todo.clear();
    }
  }
  res.certified = all_converged && res.gaps.empty() && res.real_gaps.empty();
  const auto st1 = solver.stats();
  res.factorizations = st1.factors - st0.factors;
  res.refactorizations = st1.refactors - st0.refactors;
  std::ranges::sort(res.modes,
                    [](const EigPair& a, const EigPair& b)
                    { return a.lambda.real() > b.lambda.real(); });
  for (const auto& p : res.modes) {
    // the zero cluster is reported but, defective, sits at ~sqrt(eps)
    if (std::abs(p.lambda) > opts.zero_tol) {
      res.max_residual = std::max(res.max_residual, p.residual);
    }
  }
  res.abscissa = -std::numeric_limits<double>::infinity();
  res.min_damping = std::numeric_limits<double>::infinity();
  for (const auto& p : res.modes) {
    if (std::abs(p.lambda) > opts.zero_tol && p.lambda.real() > res.abscissa) {
      res.abscissa = p.lambda.real();
      res.rightmost = p.lambda;
    }
    if (p.lambda.imag() > opts.zero_tol) {
      res.min_damping = std::min(res.min_damping, damping_ratio(p.lambda));
    }
  }
  res.seconds = seconds_since(t0);
  return res;
}

}  // namespace gtlu
