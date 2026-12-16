// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      kronecker.hpp
 * @brief     Kronecker products and sums with exact references at scale
 *            (docs/benchmarks.md, "Kronecker")
 *
 * (A ⊗ B)^-1 = A^-1 ⊗ B^-1 and κ1(A ⊗ B) = κ1(A) κ1(B) (‖A ⊗ B‖1 =
 * ‖A‖1 ‖B‖1), and (A ⊗ B) vec(X) = vec(B X A^T): x_true of a 1e5-size
 * product from two small quad-precision solves (Van Loan, "The ubiquitous
 * Kronecker product", J. Comput. Appl. Math. 123 (2000) 85–100).  The
 * 2-D Laplacian T ⊗ I + I ⊗ T belongs to feat/banded.
 */

#pragma once

#include <optional>
#include <vector>

#include "matrix.hpp"

namespace gtlu_bench
{

/// A ⊗ B (index (iA·nB + iB, jA·nB + jB)).
[[nodiscard]] Matrix kron(const Matrix& a, const Matrix& b);
/// A ⊗ I_nB + I_nA ⊗ B.
[[nodiscard]] Matrix kron_sum(const Matrix& a, const Matrix& b);
/// T decoupled periods of `a` (I_T ⊗ A), plus `coupling` · (S ⊗ I) with
/// S the period chain (sub- and superdiagonal ones): time-coupled
/// networks; coupling 0 gives T exact BTF blocks.
[[nodiscard]] Matrix periods(const Matrix& a, int t, double coupling);

/// x of (A ⊗ B) x = b by vec(B^-1 X A^-T), the two small solves in quad
/// precision; κ1 = κ1(A) κ1(B) in `kappa1` when given.
[[nodiscard]] std::optional<std::vector<double>> kron_solve(
    const Matrix& a,
    const Matrix& b,
    const std::vector<double>& rhs,
    double* kappa1 = nullptr);

}  // namespace gtlu_bench
