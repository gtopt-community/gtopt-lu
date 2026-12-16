// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      gallery.hpp
 * @brief     Classic ill-conditioned test matrices from closed formulas,
 *            with high-precision references (docs/benchmarks.md,
 *            "Gallery")
 *
 * Formulas after N. J. Higham, Accuracy and Stability of Numerical
 * Algorithms, 2nd ed., SIAM 2002, ch. 22 (Vandermonde), ch. 28 (test
 * matrices), and N. J. Higham, "The Test Matrix Toolbox for MATLAB",
 * Numerical Analysis Report 276, Manchester 1995.  Björck–Pereyra after
 * Å. Björck and V. Pereyra, "Solution of Vandermonde systems of
 * equations", Math. Comp. 24 (1970) 893–903, and Higham §22.2.  Written
 * from the formulas; no code copied.
 *
 * References: x_true by Gaussian elimination with partial pivoting in
 * quad precision (__float128, 113-bit significand; long double where it
 * is missing), rounded once to double -- error ~ κ·1e-34, far below the
 * double errors measured.  Hilbert: exact, the integer inverse in
 * 128-bit integers (n <= 16).
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "matrix.hpp"

namespace gtlu_bench
{

/// Node sets of the Vandermonde family.
[[nodiscard]] std::vector<double> vandermonde_nodes(const std::string& set,
                                                    int n,
                                                    std::uint32_t seed = 1);

/// The gallery matrix `name` of order n (row-major dense values, exact
/// formulas).  Names: hilbert, invhilbert, cauchy, pascal, kahan,
/// wilkinson (GEPP growth 2^(n-1)), frank, lehmer, minij, lotkin,
/// vandermonde:<nodes>[:dual] (V(i,j) = x_i^j; dual: V^T),
/// confluent_vandermonde:<nodes>[:<mult>][:dual] (each node `mult`
/// times, default 2: the scaled derivative rows C(j, d) x^(j−d)),
/// naive_confluent:<nodes> (each node twice, value rows: exactly
/// singular), node set nearconf<δ> (two Chebyshev nodes δ apart),
/// cauchy_like[:<r>:<nodes>[:<seed>]] (structured.hpp), dft (the real 2n form
/// of the unitary DFT, κ = 1), and the sparse analogues sparse_wilkinson,
/// hilbert_blocks, sparse_kahan.
[[nodiscard]] std::optional<Matrix> make_gallery(const std::string& name,
                                                 int n);

/// Cauchy node sets x, y (x_i − y_j != 0): "interlaced" (y < 0 < x,
/// totally positive), "clustered", "random", "hilbert" (x_i = i,
/// y_j = 1 − j).
[[nodiscard]] std::pair<std::vector<double>, std::vector<double>> cauchy_nodes(
    const std::string& set, int n, std::uint32_t seed = 1);

/// The structured O(n²) LDU solve of C(i, j) = 1 / (x_i − y_j) (Boros,
/// Kailath & Olshevsky 1999; accuracy: Demmel 1999).  nullopt (refused)
/// when its substitutions cannot keep 6 digits (n·eps·cond_b > 1e-6, the
/// conditioning of x on b from the explicit inverse): never a wrong x.
[[nodiscard]] std::optional<std::vector<double>> cauchy_ldu_solve(
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<double>& b);

/// The quad-precision reference x = A^-1 b of a matrix by entries;
/// nullopt when singular in quad precision.  kappa1 (if not null): κ1(A)
/// from the quad inverse.
[[nodiscard]] std::optional<std::vector<double>> reference_solve(
    const Matrix& m,
    const std::vector<double>& b,
    bool transpose = false,
    double* kappa1 = nullptr);

/// x of the exact Cauchy matrix 1 / (x_i − y_j) on the given nodes, by
/// the explicit inverse in quad (node differences only): right at any κ,
/// unlike a quad GEPP (limited to κ·eps_quad).  kappa1 (if not null):
/// the exact κ1 (set even when x is refused).  nullopt for repeated
/// nodes, and when the quad sum C^-1 b cannot hold 12 digits.
[[nodiscard]] std::optional<std::vector<double>> cauchy_reference(
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<double>& b,
    double* kappa1 = nullptr);

/// Whether a quad GEPP reference (reference_solve) can be trusted: κ1
/// below 1e-3 / eps_quad.  A κ reported near or above that is itself a
/// lower bound, and the x is not a reference.
[[nodiscard]] bool reference_trusted(double kappa1) noexcept;

/// The exact x = H_n^-1 b of the Hilbert matrix for b = ones (e1 =
/// false) or e_1 (e1 = true), from the integer inverse, rounded once.
[[nodiscard]] std::vector<double> hilbert_exact(int n, bool e1);

/// Björck–Pereyra: the interpolation coefficients a of V a = f
/// (V(i,j) = x_i^j), O(n²).
[[nodiscard]] std::vector<double> bjorck_pereyra_primal(
    const std::vector<double>& x, std::vector<double> f);
/// Björck–Pereyra: the weights w of V^T w = m (moments), O(n²).
[[nodiscard]] std::vector<double> bjorck_pereyra_dual(
    const std::vector<double>& x, std::vector<double> m);

/// The same in quad precision (the reference for larger n), rounded once.
[[nodiscard]] std::vector<double> bjorck_pereyra_primal_quad(
    const std::vector<double>& x, const std::vector<double>& f);
[[nodiscard]] std::vector<double> bjorck_pereyra_dual_quad(
    const std::vector<double>& x, const std::vector<double>& m);

/// The confluent Vandermonde solve (Björck–Elfving 1973, Higham 1988),
/// O(n²): k = nodes.size() nodes of multiplicity `mult`, the system of
/// `confluent_vandermonde:<nodes>:<mult>` (dual: its transpose), in
/// double or (quad) in quad precision rounded once.
[[nodiscard]] std::vector<double> confluent_bp(const std::vector<double>& nodes,
                                               int mult,
                                               const std::vector<double>& f,
                                               bool dual,
                                               bool quad = false);

/// Levinson's algorithm for a symmetric Toeplitz T(i, j) = r_{|i-j|}
/// (N. Levinson, J. Math. Phys. 25 (1947) 261–278; J. Durbin, Rev. Int.
/// Stat. Inst. 28 (1960) 233–244; Golub & Van Loan, Matrix Computations,
/// §4.7), O(n²): the structured reference of the Toeplitz family.  Only
/// weakly stable (G. Cybenko, SIAM J. Sci. Stat. Comput. 1 (1980)
/// 303–319): accurate for SPD T, unreliable otherwise.  nullopt
/// (refused) on a breakdown (a singular leading principal minor: an
/// indefinite T) and when the recursion cannot keep 6 digits (checked
/// against the same recursion in long double): never a wrong x.
[[nodiscard]] std::optional<std::vector<double>> levinson(
    const std::vector<double>& r, const std::vector<double>& b);

struct CholeskyResult
{
  bool ok {false};
  int failed_at {-1};  ///< the pivot that was not positive (0-based)
  std::vector<double> l {};  ///< the factor L (row-major), when ok
};

/// A dense Cholesky in double (the local reference until feat/cholesky
/// lands): reports the first non-positive pivot ("not PD").
[[nodiscard]] CholeskyResult dense_cholesky(const Matrix& m);

/// A tall Vandermonde (m nodes, degree n − 1) for polynomial fitting.
[[nodiscard]] Tall vandermonde_tall(const std::string& nodes, int m, int n);

}  // namespace gtlu_bench
