// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      fgmres.hpp
 * @brief     Restarted, right-preconditioned flexible GMRES (FGMRES),
 *            typically with a frozen LU as the preconditioner
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Y. Saad, "A flexible inner-outer preconditioned GMRES algorithm", SIAM
 * J. Sci. Comput. 14(2):461-469, 1993: A x = b with x = x0 + Z y,
 * z_j = M^-1 v_j kept (so M may change between iterations), the Arnoldi
 * basis V by modified Gram–Schmidt, the Hessenberg least-squares problem
 * by Givens rotations, restarted every `restart` iterations.
 *
 * The intended use: A a Newton matrix that moved, M^-1 the LU factors
 * of an older one (a frozen factorization, `Numeric::solve`); with
 * M = A the first iteration is exact.  M. Arioli, I. S. Duff, S. Gratton,
 * S. Pralet, "A note on GMRES preconditioned by a perturbed LDL^T
 * decomposition with static pivoting", SIAM J. Sci. Comput. 29(5), 2007:
 * FGMRES preconditioned by a perturbed / stale LU is backward stable
 * under mild conditions, and converges where the simplified Newton
 * (Richardson on M^-1 A) diverges (spectral radius of I - M^-1 A > 1).
 *
 * The workspace is sized by the first call and reused: nothing is
 * allocated while n and `restart` stay the same.
 */

#pragma once

#include <functional>
#include <span>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

struct FgmresOptions
{
  /// Krylov vectors per cycle (memory 2·restart·n doubles); >= 1.
  int restart {20};
  /// Iterations (products with A) over all cycles; >= 1.
  int max_iter {50};
  /// Converged when ||b - A x||_2 <= rtol·||b||_2 (the true residual,
  /// recomputed at every restart and at the end); finite, >= 0.
  double rtol {1e-8};
};

struct FgmresResult
{
  int iterations {0};  ///< products with A of the Arnoldi steps
  int restarts {0};  ///< cycles after the first
  /// ||b - A x||_2 / ||b||_2 of the returned x (0 for b = 0)
  double residual {0.0};
  bool converged {false};
};

/// The vectors of one solve, sized by `fgmres` on first use and reused.
struct FgmresWorkspace
{
  std::vector<double> v {};  ///< (restart + 1) x n, Arnoldi basis
  std::vector<double> z {};  ///< restart x n, preconditioned directions
  std::vector<double> h {};  ///< (restart + 1) x restart, Hessenberg
  std::vector<double> cs {}, sn {}, g {}, y {};  ///< Givens, rhs, coeffs
  std::vector<double> r {};  ///< n, residual
};

/// y = A x (x and y of size n, distinct); false: the product failed.
using FgmresMatvec =
    std::function<bool(std::span<const double> x, std::span<double> y)>;
/// v := M^-1 v in place; false: the preconditioner failed.
using FgmresPrecond = std::function<bool(std::span<double> v)>;

/// Solve A x = b; `x` holds the initial guess on entry (zeros for a
/// Newton correction) and the last iterate on exit, converged or not
/// (not converged is a result, not an error: the residual says how far).
/// Errors: `invalid` for bad options or sizes or an empty callable,
/// `failed` for a failed product or preconditioner (x then holds the
/// last complete cycle's iterate).
[[nodiscard]] Expected<FgmresResult> fgmres(std::span<const double> b,
                                            std::span<double> x,
                                            const FgmresMatvec& apply_a,
                                            const FgmresPrecond& apply_m,
                                            const FgmresOptions& opts,
                                            FgmresWorkspace& ws);

/// The same with M^-1 = the factors held by `m` (`Numeric::solve`; it
/// must be factored, of the same n): FGMRES on a frozen LU.
[[nodiscard]] Expected<FgmresResult> fgmres(std::span<const double> b,
                                            std::span<double> x,
                                            const FgmresMatvec& apply_a,
                                            Numeric& m,
                                            const FgmresOptions& opts,
                                            FgmresWorkspace& ws);

}  // namespace gtlu
