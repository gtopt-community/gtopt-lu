// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      eigs.hpp
 * @brief     Sparse eigensolvers on gtlu factorisations: shift-invert
 *            Krylov–Schur, shift-invert Lanczos, rightmost-eigenvalue
 *            search
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * The generalized problem J x = λ E x, J and E sparse n x n, E possibly
 * singular (a descriptor / DAE system: E = diag(1 for the differential
 * unknowns, 0 for the algebraic ones), the small-signal pencil of a
 * power system).  Nothing is eliminated: every operation works on the
 * pencil itself.
 *
 * Shift-invert.  For a shift σ (complex in general),
 *
 *     (J − σE)^{-1} E x = θ x,     λ = σ + 1/θ,
 *
 * so the eigenvalues nearest σ become the largest |θ| and converge
 * first; the infinite eigenvalues of a singular E map to θ = 0 and stay
 * out of the way.  The start vector is one application of the operator
 * to a random vector and each returned vector one more ("purification":
 * the components along the infinite eigenvectors are removed; Meerbergen
 * & Spence, SIAM J. Matrix Anal. Appl. 18 (1997) 1055-1074,
 * doi:10.1137/S0895479895281484).
 *
 * The factorisation is behind `ShiftSolver`, a small interface: factor
 * J − σE, solve with it.  `LuShiftSolver` is gtlu's builtin LU; a real
 * σ factors the n x n real J − σE, a complex σ = α + iβ the real 2n x 2n
 * form of the complex matrix, the real and imaginary parts of each
 * unknown interleaved,
 *
 *     [ J − αE   βE   ]  on (Re x_i, Im x_i) pairs:  each entry z = a + ib
 *     [ −βE     J − αE]  becomes the 2x2 block [a −b; b a],
 *
 * one pattern for every complex shift, so a sweep of shifts refactors
 * the same pattern (`Numeric::refactor`).  A complex-valued LU (when it
 * lands) plugs in through the same interface.
 *
 * Krylov–Schur.  `eigs_shift_invert` runs Stewart's Krylov–Schur method
 * in complex arithmetic (G. W. Stewart, "A Krylov–Schur algorithm for
 * large eigenproblems", SIAM J. Matrix Anal. Appl. 23 (2001) 601-614,
 * doi:10.1137/S0895479800371529), mathematically equivalent to
 * Sorensen's implicitly restarted Arnoldi (D. C. Sorensen, "Implicit
 * application of polynomial filters in a k-step Arnoldi method", SIAM
 * J. Matrix Anal. Appl. 13 (1992) 357-385, doi:10.1137/0613025) but
 * restarted through a reordered Schur form instead of implicit QR shifts.
 * Arnoldi with classical Gram–Schmidt and one re-orthogonalisation
 * (Daniel, Gragg, Kaufman & Stewart 1976, "twice is enough"); see also
 * Y. Saad, *Numerical Methods for Large Eigenvalue Problems*, 2nd ed.,
 * SIAM, 2011, ch. 6-7.
 *
 * Lanczos.  `lanczos_shift_invert`: symmetric J (= K) and E (= M)
 * symmetric positive definite (identity, a positive diagonal, a mass
 * matrix): (K − σM)^{-1} M is self-adjoint in the M inner product, the
 * projected matrix is symmetric; thick restart (K. Wu & H. Simon,
 * "Thick-restart Lanczos method for large symmetric eigenvalue
 * problems", SIAM J. Matrix Anal. Appl. 22 (2000) 602-616,
 * doi:10.1137/S0895479898334605) with full re-orthogonalisation.  The
 * factorisation is a `RealShiftSolver` (the LU today; a Cholesky / LDLᵀ
 * when that lands, with inertia counts).
 *
 * Accuracy.  Every returned pair carries its true relative residual
 * (a backward error, Higham & Higham 1998, doi:10.1137/S0895479896313188)
 *
 *     η = ‖J x − λ E x‖₁ / ((‖J‖₁ + |λ| ‖E‖₁) ‖x‖₁),
 *
 * computed with J and E themselves, not with the factors; the pair is
 * `accurate` when η <= c·eps, c = `EigsOptions::residual_c` (1e3).
 *
 * A shift on (or numerically on) an eigenvalue makes J − σE singular:
 * the factorisation fails with `singular` / `tiny_pivot`.  With
 * `perturb_singular_shift` (default) the shift moves by a growing
 * relative amount (1e-8, 1e-6, 1e-4 of max(|σ|, ‖J‖₁/‖E‖₁)) in a fixed
 * complex direction and the move is reported (`EigsResult::shift_used`,
 * `shift_perturbations`); without it, or when every move fails, the
 * call returns the factorisation error.  Never garbage: every eigenvalue
 * returned has passed the true-residual check, or is flagged.
 */

#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include <gtlu/dense_eig.hpp>
#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

/// A square sparse matrix: CSC pattern and its values (same order).
struct SparseMatrix
{
  Pattern pattern {};
  std::vector<double> values {};

  [[nodiscard]] Index n() const noexcept { return pattern.n; }
};

/// From triplets (duplicates summed, explicit zeros kept).  `invalid`
/// on mismatched sizes or an index outside [0, n).
[[nodiscard]] Expected<SparseMatrix> sparse_from_triplets(
    Index n,
    std::span<const Index> rows,
    std::span<const Index> cols,
    std::span<const double> vals);

/// diag(d) as a sparse matrix (every diagonal slot present, zeros too).
[[nodiscard]] SparseMatrix sparse_diagonal(std::span<const double> d);

/// y = A x (complex x, real A).
void sparse_multiply(const SparseMatrix& a,
                     std::span<const Complex> x,
                     std::span<Complex> y) noexcept;

/// ‖A‖₁ (largest column sum of |a_ij|).
[[nodiscard]] double sparse_norm1(const SparseMatrix& a) noexcept;

/// Dense column-major copy (tests, references).
[[nodiscard]] std::vector<double> sparse_to_dense(const SparseMatrix& a);

// ---------------------------------------------------------------------
// The factorisation interface
// ---------------------------------------------------------------------

struct ShiftSolverStats
{
  std::int32_t factors {0};  ///< full factorisations (with pivoting)
  std::int32_t refactors {0};  ///< same pattern, same pivots
  std::int32_t threshold_switches {0};  ///< static order -> threshold
  /// threshold u -> 1 after a numeric failure of a threshold factor
  std::int32_t partial_pivot_switches {0};
  std::int64_t solves {0};
  double factor_seconds {0.0};
  double solve_seconds {0.0};
  /// The dimension of the factored real system (n, or 2n for a complex
  /// shift in the real form) and its nnz(L + U).
  Index dim {0};
  std::size_t fill_nnz {0};
  std::size_t memory_bytes {0};
  /// Builtin: min |d_k| / max |d_k| of the last factor, -1 unknown.
  double last_pivot_ratio {-1.0};
  /// The largest componentwise backward error seen by a refined solve
  /// (Oettli–Prager), -1 when refinement is off.
  double max_berr {-1.0};
};

/// Factor J − σE for a complex σ and solve with it.
class ShiftSolver
{
public:
  ShiftSolver() = default;
  ShiftSolver(const ShiftSolver&) = delete;
  ShiftSolver& operator=(const ShiftSolver&) = delete;
  ShiftSolver(ShiftSolver&&) = delete;
  ShiftSolver& operator=(ShiftSolver&&) = delete;
  virtual ~ShiftSolver() = default;

  /// Factor J − σE (refactor when the pattern allows it).
  [[nodiscard]] virtual Expected<> factor(Complex sigma) = 0;
  /// x <- (J − σE)^{-1} x, in place.
  [[nodiscard]] virtual Expected<> solve(std::span<Complex> x) = 0;
  [[nodiscard]] virtual const ShiftSolverStats& stats() const noexcept = 0;
  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  [[nodiscard]] virtual Complex sigma() const noexcept = 0;
};

/// The LU strategy of `LuShiftSolver`.
enum class ShiftLu : std::uint8_t
{
  /// Static order with 2x2 block pivots on the (Re, Im) pairs, switching
  /// for good to threshold pivoting when a static factor fails.
  static_blocks,
  /// Threshold partial pivoting (BTF + minimum degree) from the start.
  threshold,
};

/// How `LuShiftSolver` factors J − σE for a complex σ.
enum class ComplexForm : std::uint8_t
{
  /// gtlu's complex LU (`ComplexNumeric`, <gtlu/sparse_lu_complex.hpp>)
  /// on the n x n pattern: threshold pivoting.  When the library is built
  /// without it, `create` falls back to `real2n` (`native_complex` false).
  native,
  /// The interleaved real 2n x 2n form [a −b; b a] per entry, factored
  /// with `strategy` (always available).
  real2n,
};

/// Whether this build has the complex LU (`ComplexForm::native`).
[[nodiscard]] bool native_complex_available() noexcept;

struct ShiftSolverOptions
{
  /// Complex σ: the complex LU when the build has it, else the real 2n
  /// form (2.4–5.2x slower factors, 2.2–2.5x the memory, measured on
  /// feat/complex-lu).
  ComplexForm complex_form {ComplexForm::native};
  /// The pivot strategy of the real 2n form.
  ShiftLu strategy {ShiftLu::static_blocks};
  /// Iterative-refinement steps of each solve (`Options::
  /// refine_max_iter`); 0 = the plain triangular solves.
  std::int32_t refine_steps {1};
  /// Time the factorisations and solves.
  bool profile {true};
  /// `Options::pivot_tolerance` of the factorisations.  0 fails only
  /// exact-zero pivots: a shift deliberately placed between two
  /// eigenvalues 1e-14 apart (Wilkinson's W+) then stays where it is,
  /// the nearly singular factor being harmless for shift-invert (its
  /// error lies along the wanted eigenvectors).
  double pivot_tolerance {1e-12};
};

/// gtlu's builtin LU behind `ShiftSolver` (real n x n for a real σ, the
/// interleaved real 2n x 2n form for a complex one).
class LuShiftSolver final : public ShiftSolver
{
public:
  /// `j`, `e`: n x n, held by reference (must outlive the solver).
  [[nodiscard]] static Expected<std::unique_ptr<LuShiftSolver>> create(
      const SparseMatrix& j,
      const SparseMatrix& e,
      ShiftSolverOptions opts = {});

  [[nodiscard]] Expected<> factor(Complex sigma) override;
  [[nodiscard]] Expected<> solve(std::span<Complex> x) override;
  [[nodiscard]] const ShiftSolverStats& stats() const noexcept override
  {
    return m_stats_;
  }
  /// "gtlu-builtin-complex" (native complex LU for complex σ) or
  /// "gtlu-builtin-real2n".
  [[nodiscard]] std::string_view name() const noexcept override;
  /// The complex σ path in use (`native` only when the build has it).
  [[nodiscard]] ComplexForm complex_form() const noexcept;
  [[nodiscard]] Complex sigma() const noexcept override { return m_sigma_; }

  struct Impl;
  explicit LuShiftSolver(std::unique_ptr<Impl> impl) noexcept;
  ~LuShiftSolver() override;
  LuShiftSolver(const LuShiftSolver&) = delete;
  LuShiftSolver& operator=(const LuShiftSolver&) = delete;
  LuShiftSolver(LuShiftSolver&&) = delete;
  LuShiftSolver& operator=(LuShiftSolver&&) = delete;

private:
  std::unique_ptr<Impl> m_impl_;
  ShiftSolverStats m_stats_ {};
  Complex m_sigma_ {};
};

// ---------------------------------------------------------------------
// Shift-invert Krylov–Schur
// ---------------------------------------------------------------------

struct EigsOptions
{
  /// Eigenvalues wanted (the nearest to the shift).
  Index nev {6};
  /// Krylov subspace dimension (0: max(2 nev + 10, 30), capped at n).
  Index ncv {0};
  std::int32_t max_restarts {300};
  /// Ritz convergence: ‖Op u − θ u‖ <= tol |θ|.
  double tol {1e-12};
  /// The `accurate` flag: η <= residual_c · eps.
  double residual_c {1e3};
  /// Move a shift that makes J − σE singular (see the file comment).
  bool perturb_singular_shift {true};
  /// Seed of the random start vector (reproducible runs).
  std::uint64_t seed {0x9E3779B97F4A7C15ULL};
};

struct EigPair
{
  Complex lambda {};
  std::vector<Complex> x {};  ///< unit 2-norm
  /// η = ‖J x − λ E x‖₁ / ((‖J‖₁ + |λ| ‖E‖₁) ‖x‖₁)
  double residual {0.0};
  /// The Ritz estimate ‖Op u − θ u‖ / |θ| at convergence.
  double ritz_estimate {0.0};
  bool accurate {false};
};

struct EigsResult
{
  /// The `nev` eigenpairs nearest the shift, nearest first.
  std::vector<EigPair> pairs {};
  Complex shift {};  ///< the shift asked for
  Complex shift_used {};  ///< after any perturbation
  std::int32_t shift_perturbations {0};
  std::int32_t restarts {0};
  std::int64_t op_applies {0};  ///< solves with J − σE
  std::int32_t factorizations {0};  ///< factor + refactor calls
  bool converged {false};  ///< every wanted pair met `tol`
  double seconds {0.0};
  /// max over the pairs of |λ − σ_used|: with `converged`, no eigenvalue
  /// was missed in the open disk of this radius (Krylov heuristics
  /// aside: an eigenvector orthogonal to the start vector stays hidden).
  double radius {0.0};
  double max_residual {0.0};
};

/// The `opts.nev` eigenvalues of J x = λ E x nearest σ, with vectors.
/// `solver` is factored at σ (and kept factored there).  Errors:
/// `invalid` (sizes), the factorisation's status, `failed` (Krylov
/// breakdown with nothing found).  Not converging within
/// `max_restarts` is not an error: `converged` false, the best pairs
/// returned with their residuals.
[[nodiscard]] Expected<EigsResult> eigs_shift_invert(const SparseMatrix& j,
                                                     const SparseMatrix& e,
                                                     Complex sigma,
                                                     ShiftSolver& solver,
                                                     const EigsOptions& opts);

// ---------------------------------------------------------------------
// Symmetric: shift-invert Lanczos
// ---------------------------------------------------------------------

/// Factor K − σM (real σ) and solve with it: the symmetric counterpart
/// of `ShiftSolver`, for an LU now and a Cholesky / LDLᵀ later.
class RealShiftSolver
{
public:
  RealShiftSolver() = default;
  RealShiftSolver(const RealShiftSolver&) = delete;
  RealShiftSolver& operator=(const RealShiftSolver&) = delete;
  RealShiftSolver(RealShiftSolver&&) = delete;
  RealShiftSolver& operator=(RealShiftSolver&&) = delete;
  virtual ~RealShiftSolver() = default;

  [[nodiscard]] virtual Expected<> factor(double sigma) = 0;
  [[nodiscard]] virtual Expected<> solve(std::span<double> x) = 0;
  [[nodiscard]] virtual const ShiftSolverStats& stats() const noexcept = 0;
};

/// gtlu's builtin LU behind `RealShiftSolver` (threshold pivoting: a
/// shift inside the spectrum makes K − σM indefinite).
class LuRealShiftSolver final : public RealShiftSolver
{
public:
  [[nodiscard]] static Expected<std::unique_ptr<LuRealShiftSolver>> create(
      const SparseMatrix& k,
      const SparseMatrix& m,
      ShiftSolverOptions opts = {});

  [[nodiscard]] Expected<> factor(double sigma) override;
  [[nodiscard]] Expected<> solve(std::span<double> x) override;
  [[nodiscard]] const ShiftSolverStats& stats() const noexcept override
  {
    return m_stats_;
  }

  struct Impl;
  explicit LuRealShiftSolver(std::unique_ptr<Impl> impl) noexcept;
  ~LuRealShiftSolver() override;
  LuRealShiftSolver(const LuRealShiftSolver&) = delete;
  LuRealShiftSolver& operator=(const LuRealShiftSolver&) = delete;
  LuRealShiftSolver(LuRealShiftSolver&&) = delete;
  LuRealShiftSolver& operator=(LuRealShiftSolver&&) = delete;

private:
  std::unique_ptr<Impl> m_impl_;
  ShiftSolverStats m_stats_ {};
};

struct SymEigPair
{
  double lambda {0.0};
  std::vector<double> x {};  ///< M-normalised: x^T M x = 1
  /// η = ‖K x − λ M x‖₁ / ((‖K‖₁ + |λ| ‖M‖₁) ‖x‖₁)
  double residual {0.0};
  bool accurate {false};
};

struct SymEigsResult
{
  std::vector<SymEigPair> pairs {};  ///< nearest σ first
  double shift_used {0.0};
  std::int32_t shift_perturbations {0};
  std::int32_t restarts {0};
  std::int64_t op_applies {0};
  std::int32_t factorizations {0};
  bool converged {false};
  double seconds {0.0};
  double max_residual {0.0};
};

/// The `opts.nev` eigenvalues of K x = λ M x nearest the real σ (K
/// symmetric, M symmetric positive definite; symmetry is the caller's
/// promise, checked only in the residuals).
[[nodiscard]] Expected<SymEigsResult> lanczos_shift_invert(
    const SparseMatrix& k,
    const SparseMatrix& mass,
    double sigma,
    RealShiftSolver& solver,
    const EigsOptions& opts);

// ---------------------------------------------------------------------
// Rightmost eigenvalues: shifts along a vertical line
// ---------------------------------------------------------------------

struct AbscissaOptions
{
  /// The complex shifts lie on Re σ = `shift_real` ...
  double shift_real {0.0};
  /// ... from Im σ = 0 to `omega_max` [rad/s for a power system].
  double omega_max {20.0};
  /// The first grid (refined where the disks leave gaps).
  std::int32_t initial_shifts {8};
  /// The certified region: the strip |Re λ − shift_real| <= h,
  /// 0 <= Im λ <= omega_max (h = `strip_halfwidth`), covered by the open
  /// disks of the converged shifts, plus the real segment below.
  double strip_halfwidth {0.5};
  /// Upper bound on the shifts of both passes (refinements included).
  std::int32_t max_shifts {64};
  /// Real-axis pass: real shifts (an n x n factorisation, no 2n form)
  /// over [real_min, real_max]; NaN means shift_real ∓ strip_halfwidth.
  /// Clusters of real eigenvalues near the axis (flux decay, slow
  /// coupling modes of a power system) shrink the disks of the complex
  /// shifts there; the real pass certifies that end of the strip.
  bool real_axis {true};
  double real_min {std::numeric_limits<double>::quiet_NaN()};
  double real_max {std::numeric_limits<double>::quiet_NaN()};
  std::int32_t initial_real_shifts {4};
  /// Adaptive nev: a shift that does not converge is repeated with twice
  /// the nev, and every refinement round doubles the nev of the shifts it
  /// adds, up to `nev_max` (and n − 2).
  std::int32_t nev_max {64};
  /// Eigenvalues with |λ| below this are reported but not used for the
  /// abscissa (rigid-body / reference-angle modes of a power system).
  /// The reference-angle eigenvalue is a defective zero: computed, it
  /// spreads to ~sqrt(eps ‖J‖) (1.7e-6 on Kundur), so the default is
  /// 1e-4 (time constants above ~3 h do not matter to a small-signal
  /// check).  No shift is placed within 10 · zero_tol of 0.
  double zero_tol {1e-4};
  EigsOptions eigs {.nev = 8};
};

struct ShiftRun
{
  Complex shift {};
  Complex shift_used {};
  double radius {0.0};
  bool converged {false};
  std::int32_t nev {0};
  std::int32_t found {0};
  double seconds {0.0};
  bool refactored {false};  ///< same pivots as the previous shift
  bool real_shift {false};  ///< n x n factorisation
};

struct AbscissaResult
{
  /// Every distinct eigenvalue found, Im >= 0 (one of each conjugate
  /// pair of a real pencil), sorted by decreasing real part.
  std::vector<EigPair> modes {};
  /// max Re λ over `modes` with |λ| > zero_tol (−Inf when none).  Exact
  /// (to the residual) only when `certified` and no eigenvalue lies
  /// right of the region; otherwise a lower bound.
  double abscissa {0.0};
  Complex rightmost {};
  /// min ζ = −Re λ / |λ| over the oscillatory modes (Im λ > zero_tol).
  double min_damping {0.0};
  std::vector<ShiftRun> shifts {};
  /// Parts of [0, omega_max] the strip coverage could not certify.
  std::vector<std::pair<double, double>> gaps {};
  /// Parts of [real_min, real_max] the real-axis coverage could not
  /// certify (empty when the real pass is off: then `gaps` decides).
  std::vector<std::pair<double, double>> real_gaps {};
  /// No gap in either pass: every eigenvalue in the region is in `modes`
  /// (up to the Krylov caveat of EigsResult::radius).  Never true when a
  /// part of the region was not covered by a converged disk.
  bool certified {false};
  std::int32_t nev_used {0};  ///< largest nev of a shift
  std::int32_t factorizations {0};
  std::int32_t refactorizations {0};
  std::int64_t op_applies {0};
  double seconds {0.0};
  double real_seconds {0.0};  ///< of it, the real shifts (n x n)
  double complex_seconds {0.0};  ///< of it, the complex shifts (2n)
  /// over `modes` outside the zero cluster (|λ| > zero_tol)
  double max_residual {0.0};
};

/// Rightmost-eigenvalue (spectral abscissa) search for the small-signal
/// check: shift-invert Krylov–Schur at σ_k = shift_real + i ω_k, the
/// grid refined where consecutive disks leave the strip uncovered; one
/// pattern for all complex shifts (refactor).
[[nodiscard]] Expected<AbscissaResult> spectral_abscissa(
    const SparseMatrix& j,
    const SparseMatrix& e,
    ShiftSolver& solver,
    const AbscissaOptions& opts);

/// ζ = −Re λ / |λ| (1 for λ = 0).
[[nodiscard]] double damping_ratio(Complex lambda) noexcept;

}  // namespace gtlu
