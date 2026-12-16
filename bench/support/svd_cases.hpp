// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      svd_cases.hpp
 * @brief     Prescribed-spectrum matrices and the dense / sparse
 *            reference solvers of the SVD checks, shared by gtlu_tests
 *            and gtlu_svd_ref
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Matrices with known singular values: A = U Σ V^T with U, V random
 * orthogonal (products of Householder reflectors with Gaussian vectors,
 * G. W. Stewart, "The efficient generation of random orthogonal
 * matrices with an application to condition estimators", SIAM J.
 * Numer. Anal. 17 (1980) 403-409), dense; or A = G Σ H with G, H
 * products of a few levels of random plane rotations (sparse, the fill
 * bounded by the level count: at most 4^levels entries per row).  Σ
 * comes from a named spectrum with a prescribed κ2
 * (geometric, arithmetic, clustered, ...) and an optional exact rank.
 * Stored in double, A carries the rounding of its construction: its
 * singular values match Σ to about eps · σ_max absolutely, so a
 * prescribed κ2 beyond ~1 / (n eps) is only a lower bound of the stored
 * matrix's; the checks take the dense Jacobi SVD of the stored A as the
 * truth.
 *
 * The solvers: the gtlu LU of A, of A^T A (normal equations) and of the
 * augmented system [I A; A^T −δ² I]; dense Householder QR, QR with
 * column pivoting, the complete orthogonal decomposition (minimum-norm
 * least squares) and Cholesky / pivoted Cholesky of A^T A, written from
 * Golub–Van Loan (4th ed.) §5.1-5.5, 4.2 — the references for the QR and
 * Cholesky of gtlu until those land.
 */

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <gtlu/dense_svd.hpp>
#include <gtlu/sparse_lu.hpp>

namespace gtlu_svd
{

using gtlu::Index;

/// Column-major dense matrix.
struct Dense
{
  Index rows {0};
  Index cols {0};
  std::vector<double> a {};

  [[nodiscard]] static Dense zeros(Index m, Index n);
  [[nodiscard]] static Dense identity(Index n);
  [[nodiscard]] double& operator()(Index i, Index j) noexcept
  {
    return a[(static_cast<std::size_t>(j) * static_cast<std::size_t>(rows))
             + static_cast<std::size_t>(i)];
  }
  [[nodiscard]] double operator()(Index i, Index j) const noexcept
  {
    return a[(static_cast<std::size_t>(j) * static_cast<std::size_t>(rows))
             + static_cast<std::size_t>(i)];
  }
};

[[nodiscard]] Dense matmul(const Dense& x, const Dense& y);
[[nodiscard]] Dense transpose(const Dense& x);
/// y = A x (rows), or A^T x (cols) with `trans`.
[[nodiscard]] std::vector<double> matvec(const Dense& a,
                                         std::span<const double> x,
                                         bool trans = false);
[[nodiscard]] double norm2(std::span<const double> x) noexcept;
[[nodiscard]] double norm_inf(std::span<const double> x) noexcept;
/// ‖x − y‖2 / ‖y‖2 (‖x − y‖2 when y = 0).
[[nodiscard]] double rel_err(std::span<const double> x,
                             std::span<const double> y) noexcept;
/// Max column sum (‖A‖1).
[[nodiscard]] double norm1(const Dense& a) noexcept;

/// splitmix64 + Box–Muller: one fixed stream on every platform.
class Rng
{
public:
  explicit Rng(std::uint64_t seed) noexcept
      : m_state_(seed)
  {
  }
  [[nodiscard]] std::uint64_t next() noexcept;
  /// uniform in [0, 1)
  [[nodiscard]] double unit() noexcept;
  /// uniform in [-1, 1)
  [[nodiscard]] double uniform() noexcept { return (2.0 * unit()) - 1.0; }
  [[nodiscard]] double normal() noexcept;
  /// uniform in [0, n)
  [[nodiscard]] Index index(Index n) noexcept;

private:
  std::uint64_t m_state_;
  bool m_has_spare_ {false};
  double m_spare_ {0.0};
};

/// A random n x n orthogonal matrix: the product of n Householder
/// reflectors I − 2 w w^T / w^T w, w Gaussian (Stewart 1980).
[[nodiscard]] Dense random_orthogonal(Index n, Rng& rng);

enum class Spectrum : std::uint8_t
{
  geometric,  ///< σ_i = κ^{−i/(k−1)}: graded, evenly in log
  arithmetic,  ///< σ_i from 1 to 1/κ evenly
  one_small,  ///< k − 1 at 1, one at 1/κ (a single near-dependency)
  one_large,  ///< one at 1, k − 1 at 1/κ (clustered at the bottom)
  two_clusters,  ///< half at 1, half at 1/κ
  random_log,  ///< log10 σ uniform in [−log10 κ, 0], ends pinned
};

[[nodiscard]] std::string_view spectrum_name(Spectrum s) noexcept;
[[nodiscard]] std::optional<Spectrum> parse_spectrum(std::string_view s);
inline constexpr std::array all_spectra {
    Spectrum::geometric,
    Spectrum::arithmetic,
    Spectrum::one_small,
    Spectrum::one_large,
    Spectrum::two_clusters,
    Spectrum::random_log,
};

/// k singular values, non-increasing, σ_1 = 1, σ_r = 1/κ over the first
/// `rank` (default k), the rest exactly 0.
[[nodiscard]] std::vector<double> make_spectrum(
    Spectrum s, Index k, double kappa, Rng& rng, Index rank = -1);

/// A = U Σ V^T (m x n), U and V kept.
struct Prescribed
{
  Dense a {};
  Dense u {};  ///< m x m
  Dense v {};  ///< n x n
  std::vector<double> sigma {};
};
[[nodiscard]] Prescribed prescribed_dense(Index m,
                                          Index n,
                                          std::span<const double> sigma,
                                          std::uint64_t seed);

struct Triplet
{
  Index row;
  Index col;
  double value;
};
/// A rectangular sparse matrix by triplets (no duplicates).
struct Sparse
{
  Index rows {0};
  Index cols {0};
  std::vector<Triplet> entries {};
};

/// A = G Σ H, n x n: Σ randomly permuted on the diagonal, then
/// `levels` rounds of plane rotations on each side, each round on the
/// pairs of a random perfect matching (random angles): at most
/// 4^levels entries per row.  Exact orthogonal factors in exact
/// arithmetic, so the singular values are `sigma` up to the rounding
/// of the rotations.
[[nodiscard]] Sparse prescribed_sparse(std::span<const double> sigma,
                                       std::uint64_t seed,
                                       int levels = 2);

[[nodiscard]] Dense to_dense(const Sparse& s);
[[nodiscard]] Sparse to_sparse(const Dense& d);

/// A square sparse matrix in gtlu form; the diagonal is always in the
/// pattern (explicit zeros when absent), so the static order can run.
struct Square
{
  gtlu::Pattern pattern {};
  std::vector<double> values {};
};
[[nodiscard]] Square to_square(const Sparse& s);
[[nodiscard]] Square to_square(const Dense& d);

/// What a solver reports (gtlu: the factor's status and counters).
struct SolveReport
{
  bool ok {false};
  gtlu::Status status {gtlu::Status::ok};
  std::vector<double> x {};
  std::int32_t perturbations {0};
  std::int32_t threshold_fallbacks {0};
  double pivot_ratio {-1.0};
  double growth {-1.0};
};

/// Options for the solvers below.
[[nodiscard]] gtlu::Options threshold_options();
[[nodiscard]] gtlu::Options perturbation_options();

/// gtlu LU of a square matrix, then solve (refined with the options').
[[nodiscard]] SolveReport lu_solve(const Square& a,
                                   std::span<const double> b,
                                   const gtlu::Options& opts);
/// Normal equations A^T A x = A^T b through the gtlu LU (threshold).
[[nodiscard]] SolveReport normal_lu_solve(const Dense& a,
                                          std::span<const double> b);
/// The augmented system [αI A; A^T −(δ²/α) I] [r/α; x] = [b; 0]
/// through the gtlu LU (threshold): x = (A^T A + δ² I)^-1 A^T b, the
/// least-squares solution at δ = 0 and its Tikhonov regularisation
/// otherwise (→ the minimum-norm solution as δ → 0).  α scales the
/// identity block: the matrix has the eigenvalues α/2 ± sqrt(α²/4 +
/// σ_i²), so α = 1 >> σ_min squares κ(A), and α = σ_min / √2 (Björck,
/// BIT 7, 1967) keeps it about 2 κ(A).
[[nodiscard]] SolveReport augmented_lu_solve(const Dense& a,
                                             std::span<const double> b,
                                             double delta = 0.0,
                                             double alpha = 1.0);

/// Householder QR (Golub–Van Loan Alg. 5.2.1): R in the upper triangle,
/// the reflector vectors below it (v_k(k) = 1 implicit), tau the
/// scalars; with `pivot`, column pivoting by largest remaining norm
/// (Businger–Golub, GVL §5.4.2) and `perm` the column order.
struct Qr
{
  Dense qr {};
  std::vector<double> tau {};
  std::vector<Index> perm {};  ///< column k of A P = column perm[k] of A
};
[[nodiscard]] Qr householder_qr(const Dense& a, bool pivot);
/// Q^T b in place (b of size rows).
void apply_qt(const Qr& f, std::span<double> b);
/// The least-squares solution by Householder QR (full column rank,
/// m >= n); nullopt on a zero diagonal of R.
[[nodiscard]] std::optional<std::vector<double>> qr_solve(
    const Dense& a, std::span<const double> b);
/// Numerical rank from QR with column pivoting: the |r_kk| > tol.
[[nodiscard]] Index qrcp_rank(const Dense& a, double tol);
/// The minimum-norm least-squares solution by the complete orthogonal
/// decomposition A P = Q [T 0; 0 0] Z (GVL §5.5.2), rank by |r_kk| >
/// tol on the column-pivoted R.
[[nodiscard]] std::vector<double> cod_solve(const Dense& a,
                                            std::span<const double> b,
                                            double tol);
/// Dense Cholesky of A^T A, then the normal equations; nullopt when a
/// pivot is not positive.
[[nodiscard]] std::optional<std::vector<double>> cholesky_normal_solve(
    const Dense& a, std::span<const double> b);
/// Numerical rank from the diagonally pivoted Cholesky of G = A^T A
/// (GVL §4.2.8): steps while the largest remaining diagonal > tol.
[[nodiscard]] Index pivoted_cholesky_rank(const Dense& g, double tol);

/// The pseudo-inverse V Σ⁺ U^T (n x m) of a full SVD result.
[[nodiscard]] Dense pseudo_inverse(const gtlu::DenseSvd& svd, double tol = -1);

/// κ1 = ‖A‖1 ‖A^-1‖1 with A^-1 = V Σ^-1 U^T from the SVD (square);
/// +Inf for a singular A.
[[nodiscard]] double kappa1_from_svd(const Dense& a, const gtlu::DenseSvd& svd);

/// The full SVD of `a` (U and V), or an exception-free nullopt.
[[nodiscard]] std::optional<gtlu::DenseSvd> full_svd(const Dense& a);

/// "geometric", ... as in the index generator "svd": the n x n sparse
/// prescribed-spectrum case of `spectrum`, κ and rank.
struct SvdCase
{
  std::string name {};
  Index n {0};
  double kappa {1.0};
  Spectrum spectrum {Spectrum::geometric};
  Index rank {-1};
  int levels {2};
  std::uint64_t seed {1};
};
[[nodiscard]] Sparse make_case(const SvdCase& c,
                               std::vector<double>* sigma = nullptr);

}  // namespace gtlu_svd
