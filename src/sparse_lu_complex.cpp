// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_lu_complex.cpp
 * @brief     ComplexNumeric: the builtin kernels on std::complex<double>
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * The facade of the complex factors: the checks, the counters and the
 * error messages of `Numeric` (sparse_lu.cpp), with the builtin kernels
 * of sparse_lu_kernels.hpp instantiated for `Complex` and called
 * directly (the backend tables are real-only).
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>
#include <gtlu/sparse_lu_complex.hpp>

#include "sparse_lu_builtin.hpp"
#include "sparse_lu_kernels.hpp"

namespace gtlu
{

/// The complex factors and the refinement workspace (sized on the first
/// refined solve).
struct ComplexNumeric::Impl
{
  detail::LuNumeric<Complex> lu {};
  std::vector<Complex> ref_b {}, ref_r {}, ref_x {};
  std::vector<double> ref_den {};
};

namespace
{

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0)
{
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

std::string_view complex_status_text(Status s)
{
  switch (s) {
    case Status::ok:
      return "ok";
    case Status::singular:
      return "singular matrix";
    case Status::tiny_pivot:
      return "pivot below the tolerance or non-finite";
    case Status::growth:
      return "element growth above the limit (re-pivot or dense LU)";
    case Status::invalid_value:
      return "NaN or Inf in the input values";
    case Status::not_positive_definite:
      return "matrix not positive definite";
    case Status::invalid:
      return "invalid input";
    case Status::unavailable:
      return "backend unavailable";
    case Status::out_of_memory:
      return "out of memory";
    case Status::failed:
      return "library error";
  }
  return "?";
}

Error complex_error(Backend b, Status s, Index index, std::string_view what)
{
  const auto col = MaybeIdx<LuColTag>::from_raw(index);
  return Error {
      .status = s,
      .col = col,
      .message = std::format(
          "sparse LU ({}, complex): {}{}",
          backend_name(b),
          what,
          col ? std::format(" at column {}", col.value_of()) : std::string {}),
  };
}

std::unexpected<Error> invalid_call(std::string_view what)
{
  return std::unexpected(Error {
      .status = Status::invalid,
      .message = std::format("sparse LU (complex): {}", what),
  });
}

/// The first non-finite entry of `x`, -1 when all are finite.
[[nodiscard]] Index first_non_finite(std::span<const Complex> x) noexcept
{
  const auto it = std::ranges::find_if(
      x, [](const Complex& v) { return !detail::Arith<Complex>::finite(v); });
  return it == x.end() ? -1 : static_cast<Index>(it - x.begin());
}

}  // namespace

ComplexNumeric::ComplexNumeric(SymbolicPtr symbolic) noexcept
    : m_symbolic_(std::move(symbolic))
{
}

ComplexNumeric::~ComplexNumeric() = default;
ComplexNumeric::ComplexNumeric(ComplexNumeric&&) noexcept = default;
ComplexNumeric& ComplexNumeric::operator=(ComplexNumeric&&) noexcept = default;

bool ComplexNumeric::factored() const noexcept
{
  return m_factored_ && m_impl_ != nullptr;
}

Expected<> ComplexNumeric::factor(std::span<const Complex> values)
{
  return run_factor(values, /*refactor=*/false);
}

Expected<> ComplexNumeric::refactor(std::span<const Complex> values)
{
  if (!factored()) {
    return run_factor(values, /*refactor=*/false);
  }
  return run_factor(values, /*refactor=*/true);
}

Expected<> ComplexNumeric::run_factor(std::span<const Complex> values,
                                      bool refactor)
{
  if (!m_symbolic_
      || std::cmp_not_equal(values.size(), m_symbolic_->pattern().nnz()))
  {
    return invalid_call(refactor ? "refactor with a wrong value count"
                                 : "factor without a symbolic / wrong value "
                                   "count");
  }
  const auto& sym = *m_symbolic_;
  const auto* s = detail::builtin_symbolic(sym);
  if (s == nullptr) {
    m_factored_ = false;
    return std::unexpected(complex_error(
        sym.backend(),
        Status::unavailable,
        -1,
        std::format("complex values need the builtin backend (the {} table "
                    "is real-only)",
                    backend_name(sym.backend()))));
  }
  if (s->block != nullptr) {
    // the block path (Options::block_size / block_partition) has real
    // dense block kernels only; its analysis leaves the scalar rows empty
    m_factored_ = false;
    return std::unexpected(complex_error(
        sym.backend(),
        Status::unavailable,
        -1,
        "complex values do not take the block path (Options::block_size / "
        "block_partition)"));
  }
  if (m_impl_ == nullptr) {
    try {
      auto impl = std::make_unique<Impl>();
      detail::lu_create<Complex>(*s, sym.options(), impl->lu);
      m_impl_ = std::move(impl);
    } catch (const std::bad_alloc&) {
      return std::unexpected(
          complex_error(sym.backend(),
                        Status::out_of_memory,
                        -1,
                        complex_status_text(Status::out_of_memory)));
    } catch (...) {
      return std::unexpected(
          complex_error(sym.backend(),
                        Status::failed,
                        -1,
                        complex_status_text(Status::failed)));
    }
  }
  auto& f = m_impl_->lu;
  const bool prof = sym.options().profile;
  const auto t0 = prof ? Clock::now() : Clock::time_point {};
  Index index = -1;
  const auto st = refactor
      ? detail::lu_refactor<Complex>(*s, f, values.data(), &index)
      : detail::lu_factor<Complex>(*s, f, values.data(), &index);
  if (refactor) {
    ++m_stats_.refactors;
  } else {
    ++m_stats_.factors;
  }
  if (prof) {
    m_stats_.factor_seconds += seconds_since(t0);
  }
  m_factored_ = st == Status::ok;
  m_stats_.last_perturbations = f.perturbations;
  m_stats_.perturbations += f.perturbations;
  m_stats_.last_block_pivots = f.nblocks;
  m_stats_.block_pivots += f.nblocks;
  m_stats_.last_growth = f.growth;
  m_stats_.last_row_growth = f.row_growth;
  m_stats_.last_row_growth_row = f.row_growth_row;
  m_stats_.max_growth = std::max(m_stats_.max_growth, f.growth);
  m_stats_.last_pivot_ratio = f.pivot_ratio;
  m_stats_.last_threshold_fallback = f.fell_back ? 1 : 0;
  m_stats_.threshold_fallbacks += f.fell_back ? 1 : 0;
  m_stats_.last_threshold_retry = f.retried ? 1 : 0;
  m_stats_.threshold_retries += f.retried ? 1 : 0;
  if (f.threshold) {
    m_stats_.last_off_preferred = f.tf.off_preferred;
    m_stats_.btf_blocks = s->order.blocks;
    m_stats_.btf_largest_block = s->order.largest_block;
  }
  if (st != Status::ok) {
    return std::unexpected(
        complex_error(sym.backend(), st, index, complex_status_text(st)));
  }
  return {};
}

Status ComplexNumeric::raw_solve(SolveOp op, std::span<Complex> rhs) noexcept
{
  const auto& sym = *m_symbolic_;
  const bool prof = sym.options().profile;
  const auto t0 = prof ? Clock::now() : Clock::time_point {};
  detail::lu_solve<Complex>(
      *detail::builtin_symbolic(sym), m_impl_->lu, rhs.data(), op);
  ++m_stats_.solves;
  if (prof) {
    m_stats_.solve_seconds += seconds_since(t0);
  }
  return Status::ok;
}

Expected<> ComplexNumeric::solve(SolveOp op, std::span<Complex> rhs)
{
  if (!factored() || std::cmp_not_equal(rhs.size(), m_symbolic_->pattern().n)) {
    return invalid_call("solve before a factor / wrong rhs size");
  }
  // the contract of a solve: never ok with a NaN / Inf solution
  if (const auto i = first_non_finite(rhs); i >= 0) {
    return std::unexpected(Error {
        .status = Status::invalid_value,
        .message = std::format(
            "sparse LU (complex): NaN or Inf in the right-hand side (entry "
            "{})",
            i),
    });
  }
  (void)raw_solve(op, rhs);
  if (const auto i = first_non_finite(rhs); i >= 0) {
    return std::unexpected(Error {
        .status = Status::failed,
        .message = std::format(
            "sparse LU (complex): the solution is not finite (entry {}; "
            "overflow)",
            i),
    });
  }
  return {};
}

Expected<> ComplexNumeric::solve(std::span<Complex> rhs)
{
  return solve(SolveOp::none, rhs);
}

Expected<> ComplexNumeric::solve_transpose(std::span<Complex> rhs)
{
  return solve(SolveOp::transpose, rhs);
}

Expected<> ComplexNumeric::solve_conjugate_transpose(std::span<Complex> rhs)
{
  return solve(SolveOp::conjugate_transpose, rhs);
}

Expected<> ComplexNumeric::solve(std::span<const Complex> values,
                                 std::span<Complex> rhs)
{
  return refined_solve(SolveOp::none, values, rhs);
}

Expected<> ComplexNumeric::solve_transpose(std::span<const Complex> values,
                                           std::span<Complex> rhs)
{
  return refined_solve(SolveOp::transpose, values, rhs);
}

Expected<> ComplexNumeric::solve_conjugate_transpose(
    std::span<const Complex> values, std::span<Complex> rhs)
{
  return refined_solve(SolveOp::conjugate_transpose, values, rhs);
}

Expected<> ComplexNumeric::solve(SolveOp op,
                                 std::span<const Complex> values,
                                 std::span<Complex> rhs)
{
  return refined_solve(op, values, rhs);
}

Expected<> ComplexNumeric::refined_solve(SolveOp op,
                                         std::span<const Complex> values,
                                         std::span<Complex> rhs)
{
  if (!m_symbolic_
      || std::cmp_not_equal(values.size(), m_symbolic_->pattern().nnz()))
  {
    return invalid_call("refined solve with a wrong value count");
  }
  const auto& sym = *m_symbolic_;
  const auto max_iter = sym.options().refine_max_iter;
  const auto n = static_cast<std::size_t>(sym.pattern().n);
  if (max_iter <= 0 || !factored() || rhs.size() != n) {
    return solve(op, rhs);  // off: the plain solve; else its error
  }
  auto& w = *m_impl_;
  if (w.ref_b.size() != n) {
    w.ref_b.assign(n, Complex {});
    w.ref_r.assign(n, Complex {});
    w.ref_x.assign(n, Complex {});
    w.ref_den.assign(n, 0.0);
  }
  std::ranges::copy(rhs, w.ref_b.begin());
  if (auto r = solve(op, rhs); !r) {
    return r;
  }
  const auto& p = sym.pattern();
  const auto berr_of = [&]
  {
    return detail::residual_berr_t<Complex>(p,
                                            values.data(),
                                            rhs.data(),
                                            w.ref_b.data(),
                                            w.ref_r.data(),
                                            w.ref_den.data(),
                                            op);
  };
  double best = berr_of();
  ++m_stats_.refined_solves;
  m_stats_.last_berr_initial = best;
  std::int32_t steps = 0;
  const double tol = sym.options().refine_tol;
  while (steps < max_iter && best > tol) {
    std::ranges::copy(rhs, w.ref_x.begin());
    (void)raw_solve(op, w.ref_r);  // the correction, in place
    for (std::size_t i = 0; i < n; ++i) {
      rhs[i] += w.ref_r[i];
    }
    ++steps;
    const double berr = berr_of();
    if (!(berr < best)) {
      std::ranges::copy(w.ref_x, rhs.begin());  // no progress: undo
      break;
    }
    const bool stagnating = berr > 0.5 * best;
    best = berr;
    if (stagnating) {
      break;
    }
  }
  m_stats_.refine_steps += steps;
  m_stats_.last_refine_steps = steps;
  m_stats_.last_berr = best;
  return {};
}

Expected<double> ComplexNumeric::condest(std::span<const Complex> values)
{
  if (!m_symbolic_
      || std::cmp_not_equal(values.size(), m_symbolic_->pattern().nnz()))
  {
    return invalid_call("condest with a wrong value count");
  }
  if (!factored()) {
    return invalid_call("condest before a factor");
  }
  const auto& p = m_symbolic_->pattern();
  const auto n = static_cast<std::size_t>(p.n);
  if (n == 0) {
    m_stats_.last_condest = 0.0;
    return 0.0;
  }
  double anorm = 0.0;
  for (Index j = 0; j < p.n; ++j) {
    double sum = 0.0;
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      sum += detail::Arith<Complex>::abs(values[static_cast<std::size_t>(q)]);
    }
    anorm = std::max(anorm, sum);
  }
  std::vector<Complex> x(n);
  std::vector<Complex> z(n);
  std::vector<Complex> sgn(n);
  const double est = detail::norm1_inverse_estimate<Complex>(
      n,
      x,
      z,
      sgn,
      [&](SolveOp op, std::vector<Complex>& v)
      { return raw_solve(op, v) == Status::ok; });
  const double kappa = anorm * est;
  m_stats_.last_condest = kappa;
  return kappa;
}

std::size_t ComplexNumeric::memory_bytes() const noexcept
{
  std::size_t bytes = sizeof(*this);
  if (m_impl_ != nullptr) {
    bytes += sizeof(Impl) - sizeof(m_impl_->lu) + detail::lu_bytes(m_impl_->lu)
        + (sizeof(Complex)
           * (m_impl_->ref_b.capacity() + m_impl_->ref_r.capacity()
              + m_impl_->ref_x.capacity()))
        + (sizeof(double) * m_impl_->ref_den.capacity());
  }
  return bytes;
}

std::size_t ComplexNumeric::fill_nnz() const noexcept
{
  return factored() ? detail::lu_fill(m_impl_->lu) : 0;
}

void multiply(const Pattern& p,
              std::span<const Complex> values,
              std::span<const Complex> x,
              std::span<Complex> y,
              SolveOp op) noexcept
{
  detail::multiply_t<Complex>(p, values.data(), x.data(), y.data(), op);
}

std::optional<double> backward_error(const Pattern& p,
                                     std::span<const Complex> values,
                                     std::span<const Complex> x,
                                     std::span<const Complex> b,
                                     SolveOp op)
{
  const auto n = static_cast<std::size_t>(std::max<Index>(p.n, 0));
  if (p.col_ptr.size() != p.n + 1 || std::cmp_not_equal(values.size(), p.nnz())
      || x.size() != n || b.size() != n)
  {
    return std::nullopt;
  }
  std::vector<Complex> r(n);
  std::vector<double> den(n, 0.0);
  return detail::residual_berr_t<Complex>(
      p, values.data(), x.data(), b.data(), r.data(), den.data(), op);
}

}  // namespace gtlu
