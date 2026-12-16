// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      dense_eig.hpp
 * @brief     Dense reference eigensolvers (symmetric and non-symmetric)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Small / medium dense eigenproblems, O(n^3), written from the
 * textbooks (no LAPACK / Eigen code is used or translated):
 *
 * - `dense_sym_eig`: Householder tridiagonalisation and the implicit
 *   symmetric QR step with the Wilkinson shift (Golub & Van Loan,
 *   *Matrix Computations*, 4th ed., 2013, Alg. 8.3.1 and 8.3.2).
 * - `dense_sym_eig_jacobi`: the cyclic Jacobi method (Golub & Van Loan
 *   §8.5.3; Demmel & Veselić 1992 for its high relative accuracy), an
 *   independent cross-check of the QR path.
 * - `dense_eigvals`: Parlett–Reinsch balancing (G&VL §7.5.7), Householder
 *   reduction to upper Hessenberg form (Alg. 7.4.2) and the Francis
 *   double-shift QR iteration (Alg. 7.5.1 / 7.5.2) to the real Schur
 *   form, eigenvalues read off its 1x1 and 2x2 diagonal blocks.
 * - `dense_eigvec`: the right (or left) eigenvector of an eigenvalue by
 *   inverse iteration with a complex dense LU (G&VL §7.6.1);
 *   `dense_eig_condition` the eigenvalue condition number
 *   1/|y^H x| with unit x, y (G&VL §7.2.2), the factor of the
 *   first-order perturbation bound |δλ| <= κ(λ) ‖δA‖₂ + O(‖δA‖²).
 * - `complex_schur`, `schur_swap`, `triangular_eigvec`: the complex
 *   Schur form of a small complex matrix (Hessenberg reduction and the
 *   single-shift QR iteration with Wilkinson shifts, G&VL §7.5), its
 *   reordering by Givens swaps of adjacent diagonal entries (G&VL
 *   §7.6.2) and the eigenvectors of the triangular factor.  These are
 *   the inner kernels of the Krylov–Schur restart (eigs.hpp).
 *
 * Matrices are column-major, `a[i + j*n]`.  The routines are meant as
 * ground truth for tests and for the small projected problems of the
 * Krylov methods; for n beyond a few thousand use the sparse solvers.
 */

#pragma once

#include <complex>
#include <span>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

using Complex = std::complex<double>;

struct DenseSymEig
{
  std::vector<double> values {};  ///< ascending
  /// n x n column-major, column k the unit eigenvector of values[k]
  /// (empty unless asked for).
  std::vector<double> vectors {};
  int iterations {0};  ///< QR steps / Jacobi sweeps
};

/// All eigenvalues (and optionally eigenvectors) of the symmetric n x n
/// matrix `a` (column-major, only the lower triangle is read):
/// tridiagonal QR.  `invalid` on a size mismatch or a NaN / Inf entry,
/// `failed` when an eigenvalue takes more than 30 n QR steps.
[[nodiscard]] Expected<DenseSymEig> dense_sym_eig(std::span<const double> a,
                                                  Index n,
                                                  bool want_vectors = true);

/// The same by cyclic Jacobi rotations (slower, an independent check).
[[nodiscard]] Expected<DenseSymEig> dense_sym_eig_jacobi(
    std::span<const double> a, Index n, bool want_vectors = true);

/// Every eigenvalue of the real n x n matrix `a` (column-major), complex
/// pairs adjacent with the positive imaginary part first, otherwise in
/// the order the QR iteration deflates them.  `balance` applies the
/// Parlett–Reinsch diagonal scaling first (similarity, spectrum
/// unchanged; better accuracy on badly scaled matrices).
[[nodiscard]] Expected<std::vector<Complex>> dense_eigvals(
    std::span<const double> a, Index n, bool balance = true);

/// Unit (2-norm) eigenvector of the real matrix `a` for the eigenvalue
/// `lambda` (from `dense_eigvals`): right A x = λ x, or with `left` the
/// left one y^H A = λ y^H.  One step of inverse iteration from a fixed
/// generic vector.
[[nodiscard]] Expected<std::vector<Complex>> dense_eigvec(
    std::span<const double> a, Index n, Complex lambda, bool left = false);

/// κ(λ) = 1 / |y^H x| (unit right x and left y): the absolute condition
/// number of a simple eigenvalue in the 2-norm (Wilkinson; G&VL
/// §7.2.2).  +Inf for a (numerically) defective eigenvalue.
[[nodiscard]] Expected<double> dense_eig_condition(std::span<const double> a,
                                                   Index n,
                                                   Complex lambda);

/// The smallest singular value of the complex n x n matrix A − λ I
/// (A real), the distance of λ to the spectrum in the pseudospectral
/// sense, from the eigenvalues of (A − λI)^H (A − λI) (real 2n x 2n
/// symmetric form).  Test support for the Bauer–Fike checks.
[[nodiscard]] Expected<double> dense_sigma_min_shifted(
    std::span<const double> a, Index n, Complex lambda);

/// Complex Schur form in place: `t` (n x n, column-major) becomes the
/// upper triangular T and `z` (resized to n x n) the unitary Z with
/// A = Z T Z^H.  `failed` when the QR iteration does not converge.
[[nodiscard]] Expected<> complex_schur(std::span<Complex> t,
                                       std::vector<Complex>& z,
                                       Index n);

/// Swap the diagonal entries k and k+1 of the upper triangular `t` by a
/// Givens rotation G (T <- G^H T G), accumulated into `z` (Z <- Z G):
/// the Schur form stays a Schur form, its diagonal order changes.
void schur_swap(std::span<Complex> t, std::span<Complex> z, Index n, Index k);

/// Eigenvector of the upper triangular `t` for its diagonal entry k:
/// y with y_j = 0 for j > k, y_k = 1, back substitution (a tiny
/// denominator is floored at eps‖T‖).  Not normalised.
[[nodiscard]] std::vector<Complex> triangular_eigvec(std::span<const Complex> t,
                                                     Index n,
                                                     Index k);

/// Solve the complex dense system A x = b in place by LU with partial
/// pivoting (an exactly zero pivot is replaced by eps‖A‖, so it never
/// fails: the inverse-iteration use).  `a` is overwritten.
void dense_complex_solve(std::span<Complex> a,
                         std::span<Complex> b,
                         Index n) noexcept;

}  // namespace gtlu
