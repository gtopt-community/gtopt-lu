// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      structured.hpp
 * @brief     Structured families with exact references: Toeplitz /
 *            Hankel / circulant / Toeplitz-plus-Hankel, signal and
 *            moment Hankel, Cauchy-like and Loewner, transposed lines
 *            and ring networks
 *
 * One family per structure, with variants (docs/benchmarks.md,
 * "Structured families"):
 *
 * - Toeplitz / Hankel / circulant / T+H.  A Hankel matrix is a
 *   row-flipped Toeplitz (`hankel:<toeplitz>`); Hilbert is one (moment
 *   Hankel of w = 1 on [0, 1]).  A circulant is diagonalised by the DFT:
 *   λ_k = Σ_j c_j ω^(jk), ω = e^(-2πi/n) (Davis, *Circulant Matrices*,
 *   Wiley 1979); exact spectrum, κ1, κ2, rank and x at any n.  The
 *   Toeplitz-plus-Hankel Neumann Laplacian is diagonalised by the
 *   DCT-II (Strang, SIAM Review 41 (1999) 135–147): λ_k = s + 2 − 2
 *   cos(πk/n).
 * - Signal Hankel H_ij = y_(i+j), y_k = Σ r_i z_i^k + noise: rank = the
 *   number of modes (matrix pencil: Hua & Sarkar, IEEE Trans. ASSP 38
 *   (1990) 814–824; ERA: Kung 1978, Juang & Pappa 1985).  A double pole
 *   (k z^k term) gives a Jordan block.
 * - Moment Hankel H_ij = ∫ x^(i+j) w(x) dx: SPD, κ exponential in n
 *   (Tyrtyshnikov 1994; Beckermann, Numer. Math. 85 (2000) 553–577);
 *   the same moments in the Chebyshev basis, M_ij = ∫ T_i T_j w =
 *   (μ_(i+j) + μ_|i-j|) / 2, are Toeplitz-plus-Hankel and well
 *   conditioned (Gautschi, *Orthogonal Polynomials*, OUP 2004, §2.1).
 * - Cauchy-like C_ij = g_i^T h_j / (x_i − y_j), displacement rank r; the
 *   Loewner matrix 𝕃_ij = (v_i − w_j) / (μ_i − λ_j) of a transfer
 *   function is one with r = 2, its rank = the McMillan degree (Mayo &
 *   Antoulas, Linear Algebra Appl. 425 (2007) 634–662).  GKO: the
 *   O(n² r) Gaussian elimination with partial pivoting on the
 *   generators (Gohberg, Kailath & Olshevsky, Math. Comp. 64 (1995)
 *   1557–1576), also the fast Toeplitz solver through the DFT transform
 *   to a Cauchy-like matrix (ibid. §3; Heinig 1994).
 * - Power systems: the series impedance of a fully transposed line is
 *   circulant and Fortescue's transform its DFT (Z0 = Zs + 2 Zm,
 *   Z1 = Z2 = Zs − Zm; Anderson, *Analysis of Faulted Power Systems*,
 *   1973, ch. 4); a ring of identical sections is block circulant.
 *   gtlu is real: the complex Z is stored in the real form
 *   [[R, −X], [X, R]] (order 2n); the complex case goes to
 *   feat/complex-lu through the index.
 *
 * Written from the cited formulas.  References in long double /
 * complex<long double>.
 */

#pragma once

#include <complex>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "matrix.hpp"

namespace gtlu_bench
{

using Cld = std::complex<long double>;

/// The structured matrix `name` of order n (or the nearest valid order:
/// the line cases are fixed, the ring rounds n to whole sections).
/// Names:
///  - circulant:laplacian[:<shift>]   periodic 1-D Laplacian (+ shift),
///                                    sparse; shift 0: singular, ones
///  - circulant:band<w>[:<seed>]      banded periodic, diagonally dominant
///  - circulant:random[:<seed>]       dense, integer, nonsingular
///  - circulant:zero_sum[:<seed>]     dense, integer, λ_0 = 0 (rank n−1)
///  - circulant:zero_sum2[:<seed>]    also λ_(n/2) = 0 (rank n−2, n even)
///  - toeplitz:<gallery Toeplitz>     kms | prolate | toeplitz_bidiag
///  - hankel:<any of the above>       the row flip of that Toeplitz
///  - th:neumann[:<shift>]            T+H Neumann Laplacian (+ shift)
///  - moment_hankel:legendre|laguerre|chebyshev   ∫ x^(i+j) w
///  - th:chebyshev_moments            ∫ T_i T_j dx on [−1, 1] (T+H)
///  - signal_hankel:<case>:<snr dB | clean>       square, 2n − 1 samples
///  - cauchy_like:<r>:<nodes>[:<seed>]            r = 1 is plain Cauchy
///  - loewner:<model>[:shifted]       𝕃 (or 𝕃_s), n sample pairs
///  - line:transposed3 | line:double6 real form of the complex Z
///  - ring:<b>                        block-circulant ring, sections of b
[[nodiscard]] std::optional<Matrix> make_structured(const std::string& name,
                                                    int n);

// ---- circulant -------------------------------------------------------

/// The first column c of a circulant variant (see make_structured).
[[nodiscard]] std::optional<std::vector<double>> circulant_column(
    const std::string& variant, int n);

struct CirculantSpectrum
{
  std::vector<Cld> lambda {};  ///< λ_k, k = 0..n−1
  std::vector<double> sigma {};  ///< |λ_k|, descending (the singular values)
  double kappa1 {0};  ///< ‖C‖1 ‖C^-1‖1 (inf when singular)
  double kappa2 {0};  ///< max |λ| / min |λ| (inf when singular)
  int rank {0};  ///< n − #{λ_k = 0} (|λ_k| <= 1e3 eps_ld Σ|c_j|)
};

/// The exact spectrum of the circulant with first column c.
[[nodiscard]] CirculantSpectrum circulant_spectrum(
    const std::vector<double>& c);

/// x = C^-1 b by the DFT (O(n²), long double); nullopt when singular.
[[nodiscard]] std::optional<std::vector<double>> circulant_solve(
    const std::vector<double>& c, const std::vector<double>& b);

// ---- Toeplitz-plus-Hankel (DCT) --------------------------------------

/// The eigenvalues s + 2 − 2 cos(πk/n) of the Neumann Laplacian + s.
[[nodiscard]] std::vector<long double> neumann_eigenvalues(int n, double shift);
/// x of (Neumann Laplacian + s) x = b by the DCT-II; nullopt if singular.
[[nodiscard]] std::optional<std::vector<double>> neumann_solve(
    double shift, const std::vector<double>& b);

// ---- signals and Hankel ----------------------------------------------

struct Mode
{
  double f_hz {0};
  double zeta {0};  ///< damping ratio
  double amp {1};
  double phase {0};
  bool double_pole {false};  ///< adds amp·k·z^k (a Jordan block)
};

struct SignalCase
{
  std::vector<Mode> modes {};
  double dt {0.1};  ///< sampling step [s]
};

/// "inter_area" (0.3 Hz 5 %), "two_area" (+ 1.1 Hz 8 % local),
/// "three_mode" (+ 2.5 Hz 15 %), "double_pole" (0.3 Hz 5 %, double).
[[nodiscard]] std::optional<SignalCase> signal_case(const std::string& name);

/// The rank of the clean signal Hankel: 2 per mode, 4 per double pole.
[[nodiscard]] int signal_rank(const SignalCase& s);

/// The discrete poles z = exp((−ζω ± iω√(1−ζ²)) dt), with multiplicity
/// (the matrix-pencil / ERA reference for feat/eigen).
[[nodiscard]] std::vector<Cld> signal_poles(const SignalCase& s);

/// y_0..y_(count−1); snr_db < 0: clean, else white noise at that SNR
/// (power ratio of the clean record), seeded.
[[nodiscard]] std::vector<double> signal_samples(const SignalCase& s,
                                                 int count,
                                                 double snr_db,
                                                 std::uint32_t seed = 1);

/// The L x (N − L + 1 − shift) Hankel H_ij = y_(i+j+shift) of y (shift 1:
/// the shifted matrix of the pencil).  Dense, as a Tall (any shape).
[[nodiscard]] Tall hankel_of(const std::vector<double>& y, int rows, int shift);

/// The square Hankel of y (order (y.size() + 1) / 2) as a Matrix.
[[nodiscard]] Matrix square_hankel(const std::vector<double>& y);

// ---- Cauchy-like, Loewner, GKO ---------------------------------------

struct CauchyLike
{
  std::vector<double> x {};
  std::vector<double> y {};
  std::vector<std::vector<double>> g {};  ///< n rows of r
  std::vector<std::vector<double>> h {};  ///< n rows of r
};

/// The generators of `cauchy_like:<r>:<nodes>[:<seed>]` / `loewner:*`.
[[nodiscard]] std::optional<CauchyLike> cauchy_like_generators(
    const std::string& name, int n);

/// The poles of a Loewner model ("rlc6": three damped pairs; "em2": two
/// electromechanical modes), i.e. the reference of the pencil (𝕃s, 𝕃).
[[nodiscard]] std::vector<Cld> loewner_poles(const std::string& model);

struct GkoResult
{
  std::vector<double> x {};
  double growth {0};  ///< max |l_ij u_jk| over max |c_ij| (generators)
  /// a-posteriori: ‖b − A x‖∞ / (‖A‖∞ ‖x‖∞ + ‖b‖∞) and the forward-error
  /// estimate of one refinement step (-1: not computed)
  double berr {-1};
  double fwd_est {-1};
  double kappa1_est {-1};  ///< Hager–Higham κ1 estimate (GKO solves)
  /// false also when refused by the a-posteriori check (berr above
  /// 1e3 eps, kappa1_est max(berr, eps) or fwd_est above 1e-6): x is
  /// then kept for diagnostics
  /// only, never an answer
  bool ok {false};
};

/// GKO: C x = b for the Cauchy-like C by Gaussian elimination with
/// partial pivoting on the generators, O(n² r) (Gohberg, Kailath &
/// Olshevsky 1995, Alg. 2.2), complex<double> arithmetic.
[[nodiscard]] GkoResult gko_solve(const CauchyLike& c,
                                  const std::vector<double>& b);

/// The Toeplitz solve T x = b through the DFT transform to a
/// Cauchy-like matrix and GKO (ibid. §3), O(n²): T(i, j) = col[i − j]
/// (i >= j), row[j − i] (j >= i), col[0] = row[0].
[[nodiscard]] GkoResult gko_toeplitz_solve(const std::vector<double>& col,
                                           const std::vector<double>& row,
                                           const std::vector<double>& b);

/// First column and row of a Toeplitz-family Matrix (empty if it is not
/// Toeplitz): the input of gko_toeplitz_solve.
[[nodiscard]] std::optional<std::pair<std::vector<double>, std::vector<double>>>
toeplitz_vectors(const Matrix& m);

// ---- power systems ---------------------------------------------------

struct SequenceImpedance
{
  Cld z0 {};  ///< zero sequence (of the circuit pair: z0 ± 3 Zm')
  Cld z1 {};  ///< positive = negative sequence
  Cld z0_other {};  ///< double circuit: the second zero-sequence value
};

/// The sequence impedances of `line:transposed3` / `line:double6`.
[[nodiscard]] SequenceImpedance line_sequence(const std::string& name);

/// The exact solve of `ring:<b>` (block DFT: one b x b complex system per
/// Fourier mode), O(K b³ + K² b).
[[nodiscard]] std::optional<std::vector<double>> ring_solve(
    int block, int sections, const std::vector<double>& rhs);

// ---- block Toeplitz: multichannel Yule–Walker, BTTB / BCCB ----

/// A stable VAR(p) on b sites with known coefficients and its exact
/// autocovariances, the multichannel Yule–Walker system R X = Y:
/// R(i, j) = Γ(j − i) (block Toeplitz, pb x pb, symmetric positive
/// definite), X = [A_1ᵀ; ..; A_pᵀ], Y = [Γ(1)ᵀ; ..; Γ(p)ᵀ], with
/// Γ(k) = E[y_t y_(t−k)ᵀ].  Spec `<b>:<p>[:<rho>[:<seed>]]`: rho the
/// correlation of the site innovations, Q = (1 − rho) I + rho 11ᵀ
/// (rho -> 1: near-collinear sites, κ ~ 1 / (1 − rho)).  Γ from the
/// companion Lyapunov equation (doubling) in long double, rounded once.
struct VarCase
{
  int b {0};
  int p {0};
  std::vector<double> a {};  ///< X, pb x b row-major (the true A_jᵀ)
  std::vector<double> gamma {};  ///< Γ(0..p), (p+1) b x b blocks, row-major
  std::vector<double> rhs {};  ///< Y, pb x b row-major
};
[[nodiscard]] std::optional<VarCase> var_case(const std::string& spec);

/// The block Levinson (Whittle 1963; Wiggins & Robinson 1965) solve of
/// the multichannel Yule–Walker equations from Γ(0..p), O(p² b³):
/// X = [A_1ᵀ; ..; A_pᵀ] (pb x b row-major); nullopt when a prediction
/// error covariance is singular, or when the recursion cannot keep 6
/// digits (checked against the same recursion in long double).
[[nodiscard]] std::optional<std::vector<double>> block_levinson(
    const std::vector<double>& gamma, int b, int p);

// ---- Yule–Walker on real inflows (CEN PLP, plpaflce.dat) ----

/// Monthly inflow series of the PLP hydro plants, from `plpaflce.dat`
/// (CEN PLP input set; 171 plants x 68 historical hydrologies, inflow
/// per block in m³/s): hydrology h covers February of its year to
/// January of the next, so h = 0..67 in order is one consecutive monthly
/// record (68 · 12 − 1 = 815 months; the last January wraps to year 1
/// and is dropped).  Block inflows are averaged per month.  Each series
/// is standardised per calendar month (the PAR(p) deseasonalisation,
/// z = (q − μ_m) / σ_m); plants with σ_m = 0 in some month are left out,
/// the rest sorted by mean inflow, largest first.
struct InflowSeries
{
  std::vector<std::string> names {};
  std::vector<double> mean {};  ///< m³/s
  std::vector<std::vector<double>> z {};  ///< standardised, one per plant
};
[[nodiscard]] std::optional<InflowSeries> plp_inflows(
    const std::filesystem::path& plpaflce);

/// The multichannel Yule–Walker system of the first b plants, order p,
/// from the biased sample autocovariances Γ̂(k) = (1/N) Σ_t z_t z_(t−k)ᵀ
/// (so R is positive semidefinite, definite on these records): the
/// VarCase layout with `a` empty (no true coefficients; the references
/// are block Levinson and the quad GEPP).  b = 1 is the scalar PAR(p)
/// fit of one plant (`first` selects it by rank).
[[nodiscard]] std::optional<VarCase> inflow_yule_walker(const InflowSeries& s,
                                                        int b,
                                                        int p,
                                                        int first = 0);

/// The dense Yule–Walker matrix R (pb x pb) of a VarCase, finished.
[[nodiscard]] Matrix var_matrix(const VarCase& v);

// ---- symmetric Toeplitz: scalar Yule–Walker, indefinite, tridiagonal ----

/// A stable AR(p) x_t = Σ φ_j x_(t−j) + e_t (unit innovation variance)
/// and the Yule–Walker system of order n >= p: T_n(i, j) = γ(|i − j|),
/// rhs y_i = γ(i + 1), exact x = (φ_1..φ_p, 0..0) (the partial
/// autocorrelations past p vanish).  Spec `<p>:<rmax>[:<seed>]`: one
/// complex pole pair (one real pole for p = 1) at radius rmax, the rest
/// at 0.6; rmax -> 1 is the near-unit-root case (κ ~ max S / min S of
/// the spectral density S(ω) = 1 / |φ(e^iω)|²).  γ in long double from
/// the (p+1) x (p+1) inverse Yule–Walker system, rounded once.
struct ArCase
{
  std::vector<double> phi {};  ///< φ_1..φ_p
  std::vector<double> gamma {};  ///< γ(0..n)
  std::vector<double> rhs {};  ///< γ(1..n)
  std::vector<double> x {};  ///< (φ, 0..0), length n
  double spectral_ratio {0};  ///< max S / min S, the bound of κ2(T_n)
};
[[nodiscard]] std::optional<ArCase> ar_case(const std::string& spec, int n);

/// λ_k = a + 2 b cos(kπ / (n + 1)), k = 1..n: the exact spectrum of the
/// symmetric tridiagonal Toeplitz `toeplitz:tridiag:<a>:<b>` (eigenvectors
/// sin(jkπ / (n + 1))).
[[nodiscard]] std::vector<double> tridiag_toeplitz_eigenvalues(int n,
                                                               double a,
                                                               double b);

// ---- non-symmetric Toeplitz ----
// Matrices (make_structured): toeplitz:grcar[:<k>] (Grcar: −1 below, 1 on
// the diagonal and k superdiagonals, non-normal), toeplitz:convdiff:<Pe>
// (upwind 1-D convection–diffusion, tridiag(−1 − Pe/2, 2, −1 + Pe/2)),
// toeplitz:lower|upper:<rho>[:<w>] (triangular, the coefficients of
// a(z) = (1 − rho z)(1 + z/2)^(w−1), banded of width w, w = 2 by
// default; w = 0: a(z) = (1 − rho z)/(1 + z/2), full: polynomial
// division and series inversion, the inverse grows like rho^n for
// rho > 1, a root 1/rho inside the unit circle), and
// toeplitz:deconv:<s+>[:<s−>] (a Gaussian blur, h_k = exp(−k² / 2 s±²),
// s− = s+ by default; s− != s+ a skewed, sensor-like response: the
// ill-posed deconvolution, κ1 1.7e8 at s = 2, 8.5e16 at s = 3, n = 64).

/// The eigenvalues of the tridiagonal Toeplitz with diagonal a, sub-
/// diagonal c and superdiagonal b: a + 2 √(b c) cos(kπ / (n + 1)), complex
/// when b c < 0.
[[nodiscard]] std::vector<Cld> tridiag_toeplitz_eigenvalues_c(int n,
                                                              double a,
                                                              double c,
                                                              double b);

/// The first column (lower) / row (upper) of toeplitz:lower|upper:<rho>:<w>.
[[nodiscard]] std::vector<double> triangular_toeplitz_coeffs(double rho,
                                                             int band,
                                                             int n);

/// The exact solve of a lower triangular Toeplitz L x = b, L(i, j) =
/// a_(i−j): x = S b with S the lower triangular Toeplitz of the power
/// series 1 / a(z) (s_0 = 1 / a_0, s_k = −Σ_j a_j s_(k−j) / a_0), in long
/// double: right at any n, also when the s_k grow geometrically.
/// nullopt when a_0 = 0.
[[nodiscard]] std::optional<std::vector<double>> lower_toeplitz_solve(
    const std::vector<double>& a, const std::vector<double>& b);

/// The non-symmetric Levinson solve of T x = b, T(i, j) = col[i − j]
/// (i >= j), row[j − i] (j >= i), O(n²) (W. F. Trench, J. SIAM 12 (1964)
/// 515–522; S. Zohar, J. ACM 21 (1974) 272–276): the forward and backward
/// vectors of the leading minors grown one order a step.  nullopt
/// (refused: fall back to GKO) on a breakdown (a singular leading
/// principal minor) and when it cannot keep 6 digits (checked against
/// the same recursion in long double).
[[nodiscard]] std::optional<std::vector<double>> toeplitz_levinson(
    const std::vector<double>& col,
    const std::vector<double>& row,
    const std::vector<double>& b);

// ---- block lower-triangular Toeplitz: the all-at-once BDF system ----

/// The all-at-once (space-time) matrix of T constant steps of BDF-k
/// (k = 1, 2) on a linearised DAE  Mass ż + φ(z) = 0, from one Newton
/// matrix M = α_d Mass + ∂φ/∂z dumped by gtopt-dynamics (DaeProblem::
/// combine) and its algebraic re-initialisation matrix R (the
/// differential rows are unit rows there, the algebraic rows those of M).
/// BDF-k, Σ_j a_j z_(t−j) = h β_0 ż_t (BDF-1: a = (1, −1), β_0 = 1;
/// BDF-2: a = (1, −4/3, 1/3), β_0 = 2/3), divided by h β_0 gives
///   diagonal block    D   = M + (r − 1) α_d Mass,
///   block (t, t − j)  S_j = a_j r α_d Mass,      r = 1 / (h β_0 α_d),
/// block lower triangular Toeplitz.  Only M is dumped, so α_d Mass is
/// taken as the diagonal of M on the differential rows (exact where
/// ∂φ_i/∂z_i = 0, the rotor angles; elsewhere off by that entry, small
/// against α_d m_i at the dumped step).  h = 0: the dumped step itself
/// (r = 1, D = M); else h and α_d (1 / h_init = 1e4 for the prefault
/// dumps, the first BDF-1 step) give r.  alpha_circ > 0 adds the wrapped
/// blocks alpha_circ S_j at (t, t − j + T): the block α-circulant of
/// ParaDiag (M. J. Gander, J. Liu, S.-L. Wu, X. Yue, T. Zhou,
/// arXiv:2005.09158; E. McDonald, J. Pestana, A. Wathen, SIAM J. Sci.
/// Comput. 40 (2018) A1012), the preconditioner.
struct SpaceTime
{
  Matrix diag {};  ///< D, the diagonal block
  std::vector<double> mass_alpha {};  ///< α_d Mass (0 on algebraic rows)
  std::vector<double> sub {};  ///< a_j r, j = 1..k (S_j = sub[j−1] α_d Mass)
  int blocks {0};  ///< T
  int differential {0};  ///< differential rows found
};
[[nodiscard]] std::optional<SpaceTime> spacetime_blocks(const Matrix& newton,
                                                        const Matrix& reinit,
                                                        int blocks,
                                                        int order,
                                                        double h,
                                                        double alpha_dump);
/// The assembled space-time matrix (n = T · n_block).
[[nodiscard]] Matrix spacetime_matrix(const SpaceTime& st,
                                      double alpha_circ = 0.0);
/// The reference solve: block forward substitution, one LU of D and T
/// block solves (exact up to them).  nullopt when D does not factor.
[[nodiscard]] std::optional<std::vector<double>> spacetime_forward_solve(
    const SpaceTime& st, const std::vector<double>& b);

/// The exact spectrum of the block-circulant-with-circulant-blocks
/// matrix (m² x m²) whose first column is the field c (c[a m + e] =
/// C((a, e), (0, 0))), by the separable 2-D DFT, O(m³).
[[nodiscard]] CirculantSpectrum bccb_spectrum(const std::vector<double>& c,
                                              int m);

}  // namespace gtlu_bench
