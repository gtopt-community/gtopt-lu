// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      fgmres.cpp
 * @brief     Restarted, right-preconditioned flexible GMRES (fgmres.hpp)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <format>
#include <span>
#include <string>
#include <utility>

#include <gtlu/fgmres.hpp>

namespace gtlu
{

namespace
{

double fgmres_norm2(std::span<const double> v) noexcept
{
  double s = 0.0;
  for (const double x : v) {
    s += x * x;
  }
  return std::sqrt(s);
}

double fgmres_dot(std::span<const double> a, std::span<const double> b) noexcept
{
  double s = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    s += a[i] * b[i];
  }
  return s;
}

std::unexpected<Error> fgmres_error(Status status, std::string message)
{
  return std::unexpected(Error {
      .status = status,
      .message = std::move(message),
  });
}

}  // namespace

Expected<FgmresResult> fgmres(std::span<const double> b,
                              std::span<double> x,
                              const FgmresMatvec& apply_a,
                              const FgmresPrecond& apply_m,
                              const FgmresOptions& opts,
                              FgmresWorkspace& ws)
{
  if (opts.restart < 1 || opts.max_iter < 1 || !std::isfinite(opts.rtol)
      || opts.rtol < 0.0)
  {
    return fgmres_error(
        Status::invalid,
        std::format("fgmres: restart and max_iter must be >= 1 and rtol "
                    "finite >= 0 (got {}, {}, {})",
                    opts.restart,
                    opts.max_iter,
                    opts.rtol));
  }
  if (!apply_a || !apply_m) {
    return fgmres_error(Status::invalid, "fgmres: empty product callable");
  }
  const std::size_t n = b.size();
  if (x.size() != n) {
    return fgmres_error(
        Status::invalid,
        std::format("fgmres: x has {} entries, b has {}", x.size(), n));
  }
  const auto m = static_cast<std::size_t>(opts.restart);
  if (ws.r.size() != n || ws.z.size() != m * n) {
    ws.v.assign((m + 1) * n, 0.0);
    ws.z.assign(m * n, 0.0);
    ws.h.assign((m + 1) * m, 0.0);
    ws.cs.assign(m, 0.0);
    ws.sn.assign(m, 0.0);
    ws.g.assign(m + 1, 0.0);
    ws.y.assign(m, 0.0);
    ws.r.assign(n, 0.0);
  }
  const auto vcol = [&](std::size_t j)
  { return std::span<double> {ws.v}.subspan(j * n, n); };
  const auto zcol = [&](std::size_t j)
  { return std::span<double> {ws.z}.subspan(j * n, n); };
  // h(i, j), column-major with m + 1 rows
  const auto hij = [&](std::size_t i, std::size_t j) -> double&
  { return ws.h[(j * (m + 1)) + i]; };

  FgmresResult out;
  const double bnorm = fgmres_norm2(b);
  if (bnorm == 0.0) {
    std::ranges::fill(x, 0.0);
    out.converged = true;
    return out;
  }
  const double target = opts.rtol * bnorm;
  // r = b - A x and its 2-norm
  const auto residual = [&] -> Expected<double>
  {
    if (!apply_a(x, ws.r)) {
      return fgmres_error(Status::failed, "fgmres: matrix product failed");
    }
    for (std::size_t i = 0; i < n; ++i) {
      ws.r[i] = b[i] - ws.r[i];
    }
    return fgmres_norm2(ws.r);
  };
  auto beta = residual();
  if (!beta) {
    return std::unexpected(beta.error());
  }
  for (bool first = true;; first = false) {
    if (*beta <= target || out.iterations >= opts.max_iter) {
      break;
    }
    if (!first) {
      ++out.restarts;
    }
    {
      const auto v0 = vcol(0);
      for (std::size_t i = 0; i < n; ++i) {
        v0[i] = ws.r[i] / *beta;
      }
    }
    std::ranges::fill(ws.g, 0.0);
    ws.g[0] = *beta;
    std::size_t k = 0;  // columns of this cycle
    while (k < m && out.iterations < opts.max_iter) {
      const std::size_t j = k;
      // z_j = M^-1 v_j, w = A z_j (w stored in v_{j+1})
      const auto zj = zcol(j);
      std::ranges::copy(vcol(j), zj.begin());
      if (!apply_m(zj)) {
        return fgmres_error(Status::failed, "fgmres: preconditioner failed");
      }
      const auto w = vcol(j + 1);
      if (!apply_a(zj, w)) {
        return fgmres_error(Status::failed, "fgmres: matrix product failed");
      }
      ++out.iterations;
      // modified Gram–Schmidt
      for (std::size_t i = 0; i <= j; ++i) {
        const auto vi = vcol(i);
        const double hv = fgmres_dot(w, vi);
        hij(i, j) = hv;
        for (std::size_t q = 0; q < n; ++q) {
          w[q] -= hv * vi[q];
        }
      }
      const double hnext = fgmres_norm2(w);
      hij(j + 1, j) = hnext;
      if (hnext > 0.0) {
        for (std::size_t q = 0; q < n; ++q) {
          w[q] /= hnext;
        }
      }
      // the previous rotations on column j, then the new one
      for (std::size_t i = 0; i < j; ++i) {
        const double hi = hij(i, j);
        const double hi1 = hij(i + 1, j);
        hij(i, j) = (ws.cs[i] * hi) + (ws.sn[i] * hi1);
        hij(i + 1, j) = (-ws.sn[i] * hi) + (ws.cs[i] * hi1);
      }
      const double hjj = hij(j, j);
      const double hj1 = hij(j + 1, j);
      const double rr = std::hypot(hjj, hj1);
      ws.cs[j] = rr > 0.0 ? hjj / rr : 1.0;
      ws.sn[j] = rr > 0.0 ? hj1 / rr : 0.0;
      hij(j, j) = rr;
      hij(j + 1, j) = 0.0;
      ws.g[j + 1] = -ws.sn[j] * ws.g[j];
      ws.g[j] = ws.cs[j] * ws.g[j];
      ++k;
      // |g_{j+1}| is the least-squares residual; a happy breakdown
      // (hnext = 0) makes the iterate exact
      if (std::abs(ws.g[j + 1]) <= target || hnext == 0.0) {
        break;
      }
    }
    // y = H(0:k, 0:k)^-1 g, x += Z y
    for (std::size_t i = k; i-- > 0;) {
      double acc = ws.g[i];
      for (std::size_t q = i + 1; q < k; ++q) {
        acc -= hij(i, q) * ws.y[q];
      }
      const double d = hij(i, i);
      ws.y[i] = d != 0.0 ? acc / d : 0.0;
    }
    for (std::size_t q = 0; q < k; ++q) {
      const auto zq = zcol(q);
      const double yq = ws.y[q];
      for (std::size_t i = 0; i < n; ++i) {
        x[i] += yq * zq[i];
      }
    }
    beta = residual();
    if (!beta) {
      return std::unexpected(beta.error());
    }
    if (!std::isfinite(*beta)) {
      break;
    }
  }
  out.residual = *beta / bnorm;
  out.converged = *beta <= target;
  return out;
}

Expected<FgmresResult> fgmres(std::span<const double> b,
                              std::span<double> x,
                              const FgmresMatvec& apply_a,
                              Numeric& m,
                              const FgmresOptions& opts,
                              FgmresWorkspace& ws)
{
  if (!m.factored()) {
    return fgmres_error(Status::invalid,
                        "fgmres: the preconditioner LU is not factored");
  }
  const auto& sym = m.symbolic();
  if (!sym || std::cmp_not_equal(sym->pattern().n, b.size())) {
    return fgmres_error(Status::invalid,
                        "fgmres: the preconditioner LU has another size");
  }
  return fgmres(
      b,
      x,
      apply_a,
      [&m](std::span<double> v) { return m.solve(v).has_value(); },
      opts,
      ws);
}

}  // namespace gtlu
