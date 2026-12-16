// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_chol.hpp
 * @brief     Sparse symmetric factorisations: Cholesky L L^T (SPD) and
 *            L D L^T (quasi-definite / indefinite, static pivots)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * A symmetric sparse system A x = b, A given by ONE triangle (lower or
 * upper) of its pattern, is solved in the three steps of the LU
 * (sparse_lu.hpp), in namespace `gtlu::chol`:
 *
 * - `chol::analyze(pattern, opts)` -> `chol::SymbolicPtr`: a fill-
 *   reducing symmetric order P (approximate minimum degree by default),
 *   the elimination tree of P A P^T, its postorder, the column counts and
 *   the whole pattern of L.  Immutable and shared read-only across
 *   threads (`std::shared_ptr<const Symbolic>`).
 * - `chol::Numeric(symbolic)`: per-thread values of L (and D) plus every
 *   workspace, sized once by the constructor: `factor`, `refactor`,
 *   `solve` and the refined solve allocate nothing after the first call.
 * - values are passed in the pattern's own CSC order (the stored
 *   triangle only), as for the LU: assemble with `PatternBuilder`.
 *
 * Two factorisations (`Options::factorization`):
 *
 * - `llt`: P A P^T = L L^T for a symmetric positive definite A.  A
 *   pivot d_k <= `pivot_tolerance` · a_kk (exactly: d_k <= 0 by
 *   default) or a non-finite one stops the factor with
 *   `Status::not_positive_definite` at the failing column of A in the
 *   caller's order; no NaN ever reaches the factors or the solution.
 * - `ldlt`: P A P^T = L D L^T, L unit lower triangular, D diagonal,
 *   1x1 pivots in the static order (no pivoting, so no 2x2 Bunch–
 *   Kaufman pivots: an indefinite matrix whose order meets a zero or
 *   tiny pivot needs the regularisation below, or symmetric pivoting).
 *   Exact for
 *   symmetric quasi-definite matrices [H A^T; A -D], H and D positive
 *   definite, in ANY symmetric order (Vanderbei, SIAM J. Optim. 5(1),
 *   1995).  Static regularisation (`Options::regularization`) makes the
 *   KKT systems of interior point methods, where D (or H) is only
 *   semidefinite, quasi-definite: pivots of the declared sign
 *   (`pivot_signs`) that are tiny or of the wrong sign are replaced by
 *   ±delta (dynamic) or every pivot is shifted by ±delta (static shift),
 *   delta relative to max|A|; the perturbed pivots, the largest
 *   perturbation and the inertia go to `NumericStats`.  The refined
 *   solve against the true A then recovers the accuracy (Saunders and
 *   Tomlin; Altman and Gondzio, Optim. Methods Softw. 11, 1999).
 *
 * Algorithms (written from the literature, no code of any other
 * library; see the references in the sources):
 *
 * - ordering: approximate minimum degree on the quotient graph, with
 *   element absorption, aggressive absorption, supervariables, mass
 *   elimination and dense-row postponing (Amestoy, Davis and Duff,
 *   SIAM J. Matrix Anal. Appl. 17(4), 1996; George and Liu, SIAM Rev.
 *   31(1), 1989), followed by a postorder of the elimination tree;
 * - elimination tree: Liu's algorithm with path compression (Liu, SIAM
 *   J. Matrix Anal. Appl. 11(1), 1990); row patterns of L as row
 *   subtrees of the etree, column counts from them (George and Liu,
 *   "Computer Solution of Large Sparse Positive Definite Systems",
 *   1981; T. A. Davis, "Direct Methods for Sparse Linear Systems",
 *   SIAM 2006, ch. 4, used as a description);
 * - numeric: up-looking row-by-row factorisation (each row of L a
 *   sparse triangular solve on its precomputed row pattern), scalar,
 *   no supernodes, no BLAS.
 *
 * Solves, refinement and condition estimate as in the LU: iterative
 * refinement judged by the componentwise backward error (Oettli–
 * Prager), Hager–Higham 1-norm estimate (A^-T = A^-1 here, so only
 * forward solves).
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <gtlu/index_type.hpp>
#include <gtlu/index_vector.hpp>
#include <gtlu/sparse_lu.hpp>

namespace gtlu::chol
{

/// Which triangle of A the pattern holds (`Options::triangle`).  An
/// entry of the other triangle is `invalid` (a full symmetric pattern
/// must be cut to one triangle first, `triangle_of`).
enum class Triangle : std::uint8_t
{
  lower,  ///< rows >= column (default)
  upper,  ///< rows <= column
};

enum class Factorization : std::uint8_t
{
  llt,  ///< Cholesky L L^T, symmetric positive definite A (default)
  ldlt,  ///< L D L^T, 1x1 static pivots (quasi-definite, regularised)
};

enum class Ordering : std::uint8_t
{
  natural,  ///< the caller's order
  amd,  ///< approximate minimum degree + etree postorder (default)
  given,  ///< `Options::permutation`, then nothing else
};

/// LDL^T pivot regularisation (`Options::regularization`).
enum class Regularization : std::uint8_t
{
  none,  ///< a zero pivot fails (`singular`), a tiny one `tiny_pivot`
  /// a pivot d_k with s_k·d_k <= delta·max|A| (s_k = `pivot_signs[k]`;
  /// for s_k = 0, |d_k| <= delta·max|A|) is replaced by s_k·delta·max|A|
  /// (s_k = 0: by the sign of d_k, + for 0): the dynamic regularisation
  /// of interior point codes; only the failing pivots move.
  dynamic,
  /// every pivot is shifted: the factor is that of A + delta·max|A|·S,
  /// S = diag(s_k) (s_k = 0 -> no shift): primal-dual static
  /// regularisation, quasi-definite by construction when H and D are
  /// semidefinite.  Then the dynamic test as a safety net.
  static_shift,
};

/// LDL^T symmetric pivoting (`Options::pivoting`).
enum class SymmetricPivoting : std::uint8_t
{
  /// `none` when a regularisation or `pivot_signs` declare the matrix
  /// quasi-definite, else `rook`.  The default.
  automatic,
  /// static 1x1 pivots in the analysis order (the quasi-definite path,
  /// with or without regularisation); the up-looking kernel.
  none,
  /// Bunch–Kaufman 1x1 / 2x2 pivots with threshold alpha (Bunch and
  /// Kaufman, Math. Comp. 31, 1977), restricted to the candidate's
  /// supernode; a pivot that needs a partner outside it is delayed to the
  /// parent supernode (Duff and Reid, ACM TOMS 9, 1983).
  bunch_kaufman,
  /// rook pivoting, bounded Bunch–Kaufman (Ashcraft, Grimes and Lewis,
  /// SIAM J. Matrix Anal. Appl. 20(2), 1998): |L| <= 1 / alpha.  Same
  /// supernode window and delays.
  rook,
};

/// "lower", "upper" / "llt", "ldlt" / "natural", "amd", "given" /
/// "none", "dynamic", "static_shift" / "automatic", "none",
/// "bunch_kaufman", "rook".
[[nodiscard]] std::string_view triangle_name(Triangle t) noexcept;
[[nodiscard]] std::string_view factorization_name(Factorization f) noexcept;
[[nodiscard]] std::string_view ordering_name(Ordering o) noexcept;
[[nodiscard]] std::string_view regularization_name(Regularization r) noexcept;
[[nodiscard]] std::string_view pivoting_name(SymmetricPivoting p) noexcept;
/// By name (ASCII case-insensitive), or nullopt.
[[nodiscard]] std::optional<Factorization> parse_factorization(
    std::string_view name) noexcept;
[[nodiscard]] std::optional<Ordering> parse_ordering(
    std::string_view name) noexcept;
[[nodiscard]] std::optional<Regularization> parse_regularization(
    std::string_view name) noexcept;
[[nodiscard]] std::optional<SymmetricPivoting> parse_pivoting(
    std::string_view name) noexcept;

/// Every field is validated by `analyze` (`Status::invalid` with the
/// reason in the message).
struct Options
{
  Factorization factorization {Factorization::llt};
  Triangle triangle {Triangle::lower};
  Ordering ordering {Ordering::amd};
  /// `Ordering::given`: P as new -> old, a permutation of [0, n)
  /// (`invalid` otherwise); must be empty for the other orderings.
  std::vector<Index> permutation {};
  /// AMD: a row with more than max(16, dense_alpha·sqrt(n)) entries is
  /// "dense" and ordered last (the dense columns of A D A^T, a KKT row of
  /// an aggregate constraint).  < 0: no dense rows.  Finite.
  double dense_alpha {10.0};
  /// `llt`: pivot k fails (`not_positive_definite`) when d_k <=
  /// pivot_tolerance · a_kk (a_kk the diagonal of A, invariant under
  /// symmetric diagonal scaling).  `ldlt` without regularisation:
  /// |d_k| <= pivot_tolerance · max|A| fails with `tiny_pivot` (exactly
  /// 0: `singular`).  Finite, in [0, 1).  Always on top of it: the
  /// roundoff floor, |d_k| <= 1e3·eps·m (m the largest partial sum d_k
  /// was accumulated through; `llt`: m = a_kk; a 2x2 block: |det| <=
  /// 1e3·eps·max(|a c|, b²)) is cancellation noise and is treated as a
  /// zero pivot (`tiny_pivot`, regularised, or n0 with
  /// `allow_zero_pivots`).  0 means no tolerance above roundoff.
  double pivot_tolerance {0.0};
  /// `ldlt`: the pivoting (`llt`: automatic or none only).  The
  /// defaults per matrix kind: SPD -> `llt`; quasi-definite KKT
  /// [H A^T; A -D] -> `ldlt` + `pivot_signs` (+ a regularisation when H
  /// or D is only semidefinite), i.e. `none`; general symmetric
  /// indefinite -> `ldlt` alone, i.e. `rook`.
  SymmetricPivoting pivoting {SymmetricPivoting::automatic};
  /// Bunch–Kaufman / rook: the threshold alpha in (0, 1): a 1x1 pivot
  /// a_kk is taken when |a_kk| >= alpha · max_{i != k} |a_ik|.  The dense
  /// optimum (1 + sqrt(17)) / 8 = 0.6404 bounds the growth best; smaller
  /// values keep the fill-reducing order (fewer 2x2 and delayed pivots)
  /// for some growth (rook: |L| <= 1 / alpha).  Default 0.1 (the LU's
  /// threshold_u).
  double pivot_threshold {0.1};
  /// Bunch–Kaufman / rook: a zero pivot (exactly 0, or a column of the
  /// Schur complement all below pivot_tolerance · max|A|) is counted in
  /// the inertia as n0 and solved as 0 (a pseudo-inverse on that
  /// direction) instead of failing with `singular`.  Inertia queries of
  /// a singular matrix need it.
  bool allow_zero_pivots {false};
  /// `ldlt` only (`invalid` with `llt`); static pivots and Bunch–Kaufman
  /// / rook alike.  The documented answer to a numerically singular
  /// symmetric matrix (an IPM KKT near the optimum): a pivot at the
  /// roundoff floor, below delta, or of the wrong declared sign becomes
  /// ±delta·max|A| (`NumericStats::last_regularized`, the largest
  /// perturbation, the inertia of the regularised D); with symmetric
  /// pivoting a numerically singular 2x2 block falls back to its first
  /// node as a regularised 1x1.
  Regularization regularization {Regularization::none};
  /// The regularisation size, relative to max|A| of every factor.
  /// Finite, > 0 with a regularisation; e.g. 1e-8..1e-12 for an IPM.
  double delta {1e-10};
  /// `ldlt`: the expected sign of every pivot in the caller's order
  /// (+1 for the H block of [H A^T; A -D], -1 for the -D block, 0 =
  /// unknown); empty = all 0.  Size n, values in {-1, 0, +1}.
  std::vector<std::int8_t> pivot_signs {};
  /// Refinement of `Numeric::solve(values, rhs)`, as in `gtlu::Options`:
  /// at most `refine_max_iter` corrections judged by the componentwise
  /// backward error; 0 = off (the plain solve bit for bit).  >= 0.
  std::int32_t refine_max_iter {0};
  double refine_tol {4.0 * std::numeric_limits<double>::epsilon()};
  /// With a regularisation the factors are those of a perturbed A: the
  /// solves need refinement, so `refine_max_iter` >= 1 is required unless
  /// the caller corrects every solve itself (`caller_refines`).
  bool caller_refines {false};
  /// Time every factor / solve (`NumericStats`).
  bool profile {false};

  [[nodiscard]] bool operator==(const Options&) const = default;
};

/// The immutable, shareable analysis of one triangle pattern.
class Symbolic
{
public:
  /// Built by `analyze` only (public for std::make_shared).
  struct Data;
  explicit Symbolic(std::unique_ptr<const Data> data) noexcept;
  ~Symbolic();
  Symbolic(const Symbolic&) = delete;
  Symbolic& operator=(const Symbolic&) = delete;
  Symbolic(Symbolic&&) = delete;
  Symbolic& operator=(Symbolic&&) = delete;

  [[nodiscard]] Index n() const noexcept;
  [[nodiscard]] const Pattern& pattern() const noexcept;
  [[nodiscard]] const Options& options() const noexcept;
  /// P as new -> old: row / column k of P A P^T is perm()[k] of A.
  [[nodiscard]] std::span<const Index> perm() const noexcept;
  /// The elimination tree of P A P^T: parent of node k (-1 at a root).
  [[nodiscard]] std::span<const Index> etree() const noexcept;
  /// nnz of column k of L (P A P^T order), the diagonal included.
  [[nodiscard]] std::span<const Index> col_counts() const noexcept;
  /// nnz(L), the diagonal included (the LU's fill counts L + U).
  [[nodiscard]] std::size_t nnz_l() const noexcept;
  /// Multiply-adds of one numeric factor: sum_k (c_k − 1)(c_k + 2)/2,
  /// c_k = col_counts()[k] (George and Liu); the LU of the same order
  /// needs about twice as many.
  [[nodiscard]] double flops() const noexcept;
  /// AMD: the rows postponed as dense.
  [[nodiscard]] Index dense_rows() const noexcept;
  /// The pivoting `Options::pivoting` resolves to (`none` for `llt`).
  [[nodiscard]] SymmetricPivoting pivoting() const noexcept;
  /// Fundamental supernodes of the etree (the windows of the symmetric
  /// pivoting; computed for every analysis).
  [[nodiscard]] Index supernodes() const noexcept;
  /// Bytes of the ordering, etree, counts and the pattern of L.
  [[nodiscard]] std::size_t memory_bytes() const noexcept;

  [[nodiscard]] const Data& data() const noexcept { return *m_data_; }

private:
  std::unique_ptr<const Data> m_data_;
};

using SymbolicPtr = std::shared_ptr<const Symbolic>;

/// Analyse the triangle `pattern` (`opts.triangle`).  `invalid` for a
/// malformed pattern, an entry of the other triangle, or bad options.
[[nodiscard]] Expected<SymbolicPtr> analyze(Pattern pattern,
                                            const Options& opts = {});

struct NumericStats
{
  std::int32_t factors {0};  ///< `factor` calls that succeeded or failed
  std::int32_t refactors {0};
  std::int32_t solves {0};  ///< triangular solve pairs (refinement too)
  double factor_seconds {0.0};  ///< `profile` only
  double solve_seconds {0.0};
  /// refinement (as `gtlu::NumericStats`)
  std::int32_t refined_solves {0};
  std::int32_t refine_steps {0};
  std::int32_t last_refine_steps {0};
  double last_berr_initial {-1.0};
  double last_berr {-1.0};
  /// `ldlt` regularisation: pivots replaced / shifted by the last factor
  /// and over all of them; the largest |d_k(new) − d_k(computed)| of the
  /// last factor (absolute) and the delta·max|A| it used.
  std::int32_t last_regularized {0};
  std::int32_t regularized {0};
  double last_max_perturbation {0.0};
  double last_delta {0.0};
  /// The inertia (n+, n-, n0) of D (`ldlt`; a 2x2 block by its
  /// determinant and trace) or (n, 0, 0) (`llt`) of the last successful
  /// factor.  By Sylvester's law of inertia, that of A (+ the
  /// regularisation, when one is on).  n0 > 0 only with
  /// `allow_zero_pivots`.
  Index last_positive {0};
  Index last_negative {0};
  Index last_zero {0};
  /// Symmetric pivoting: 2x2 pivots and delayed pivots (a candidate moved
  /// to its parent supernode) of the last factor and over all of them.
  std::int32_t last_two_by_two {0};
  std::int32_t two_by_two {0};
  std::int32_t last_delayed {0};
  std::int32_t delayed {0};
  /// Symmetric pivoting: growth = max |S| over every Schur-complement
  /// column formed / max|A|, and max |L|, of the last factor (-1 none).
  double last_growth {-1.0};
  double last_max_l {-1.0};
  /// nnz(L) of the last factor (symmetric pivoting: the dynamic fill,
  /// which may differ from `Symbolic::nnz_l`).
  std::size_t last_nnz_l {0};
  /// min_k |d_k| / max_k |d_k| (`llt`: of the squared diagonal of L) of
  /// the last successful factor, a free warning of ill-conditioning.
  double last_pivot_ratio {-1.0};
  /// `Numeric::condest`: the last 1-norm estimate, -1 none.
  double last_condest {-1.0};
};

/// Per-thread numeric factors of one `chol::Symbolic`.
class Numeric
{
public:
  /// Sizes the factors and every workspace (nnz(L) values, a few
  /// vectors of n): the first and every later factor / solve allocate
  /// nothing (the refined solve: its 4 vectors on the first call only).
  explicit Numeric(SymbolicPtr symbolic);
  ~Numeric();
  Numeric(Numeric&&) noexcept;
  Numeric& operator=(Numeric&&) noexcept;
  Numeric(const Numeric&) = delete;
  Numeric& operator=(const Numeric&) = delete;

  /// Factor A = `values` (the pattern's CSC order).  `llt`:
  /// `not_positive_definite` at the failing column (caller's order);
  /// `ldlt`: `singular` / `tiny_pivot`.  A NaN / Inf value:
  /// `invalid_value` at its column.  On failure `factored()` is false.
  [[nodiscard]] Expected<> factor(std::span<const double> values);
  /// The same as `factor` (the order is static: no pivot sequence to
  /// keep); counted apart, for the LU's call pattern.
  [[nodiscard]] Expected<> refactor(std::span<const double> values);
  /// Solve A x = rhs in place on the factors.
  [[nodiscard]] Expected<> solve(std::span<double> rhs);
  /// The refined solve against A = `values` (`Options::refine_max_iter`;
  /// off: `solve(rhs)` bit for bit).
  [[nodiscard]] Expected<> solve(std::span<const double> values,
                                 std::span<double> rhs);
  /// Hager–Higham estimate of κ1(A) on the factors of A = `values`
  /// (forward solves only: A is symmetric).  Allocates 3 vectors of n.
  [[nodiscard]] Expected<double> condest(std::span<const double> values);

  [[nodiscard]] bool factored() const noexcept { return m_factored_; }
  /// The factors (P A P^T order) for inspection and tests: L in CSC, the
  /// diagonal first in every column (`llt`: L(k,k); `ldlt`: 1), D
  /// (`ldlt` only; empty for `llt`).  Static pivots only: empty with
  /// symmetric pivoting.
  [[nodiscard]] std::span<const double> l_values() const noexcept
  {
    return m_lx_;
  }
  [[nodiscard]] std::span<const double> d_values() const noexcept
  {
    return m_d_;
  }
  [[nodiscard]] std::size_t memory_bytes() const noexcept;
  /// nnz(L), the diagonal included.
  [[nodiscard]] std::size_t fill_nnz() const noexcept;
  [[nodiscard]] const NumericStats& stats() const noexcept { return m_stats_; }
  [[nodiscard]] const SymbolicPtr& symbolic() const noexcept
  {
    return m_symbolic_;
  }

  /// The dynamic factor of the symmetric pivoting (sparse_ldlt_pivot.cpp).
  struct Pivoted;

private:
  [[nodiscard]] Expected<> run_factor(std::span<const double> values);
  [[nodiscard]] Expected<> run_pivoted(std::span<const double> values);
  void raw_solve(std::span<double> rhs) noexcept;
  void pivoted_solve(std::span<double> rhs) noexcept;

  SymbolicPtr m_symbolic_;
  bool m_factored_ {false};
  NumericStats m_stats_ {};
  std::vector<double> m_lx_ {};  ///< L values, CSC of the symbolic
  std::vector<double> m_d_ {};  ///< D (ldlt)
  std::vector<double> m_x_ {};  ///< dense row / rhs workspace
  std::vector<Index> m_next_ {};  ///< next free slot per column of L
  std::vector<double> m_ref_b_ {}, m_ref_r_ {}, m_ref_den_ {}, m_ref_x_ {};
  std::unique_ptr<Pivoted> m_piv_ {};
};

/// y = A x for the symmetric A given by `triangle` of `p` with `values`
/// (both triangles applied).  Sizes unchecked (values nnz, x and y n).
void multiply(const Pattern& p,
              Triangle triangle,
              std::span<const double> values,
              std::span<const double> x,
              std::span<double> y) noexcept;

/// The componentwise backward error of x for the symmetric A x = b
/// (Oettli–Prager, as `gtlu::backward_error`); nullopt on a size
/// mismatch.
[[nodiscard]] std::optional<double> backward_error(
    const Pattern& p,
    Triangle triangle,
    std::span<const double> values,
    std::span<const double> x,
    std::span<const double> b);

/// One triangle of a full symmetric pattern: the pattern of the entries
/// of `triangle` and, per kept slot, its slot in `full` (`kept`), so the
/// caller gathers values with `tri_values[q] = full_values[kept[q]]`.
/// The other triangle is not checked for symmetry.
[[nodiscard]] Pattern triangle_of(const Pattern& full,
                                  Triangle triangle,
                                  IndexVector<Index>& kept);

/// The approximate minimum degree order of the symmetric pattern whose
/// adjacency is `full` (both triangles; the diagonal ignored): new ->
/// old.  `dense_alpha` as `Options::dense_alpha`; `dense` gets the count
/// of rows postponed.  Exposed for tests and for the LU's users.
[[nodiscard]] std::vector<Index> amd_order(const Pattern& full,
                                           double dense_alpha,
                                           Index* dense = nullptr);

// ---------------------------------------------------------------------
// Routing: KKT (saddle-point) systems go to L D L^T, not to the LU
// ---------------------------------------------------------------------
//
// An interior point KKT system K = [-H A^T; A D] (or [H A^T; A -D]), H
// the primal block (Theta^-1 + Q), D >= 0 the dual regularisation, is
// symmetric indefinite with a near-zero block.  The unsymmetric
// threshold LU loses its symmetry and fills 40-200x past the symmetric
// prediction, scaled or not (an IPM KKT with n = 137,780: L reaches 2e8
// entries against 8e5 predicted, minutes per factor).  The quasi-
// definite L D L^T keeps the symbolic fill exactly (any symmetric
// order, Vanderbei 1995): declared pivot signs, dynamic regularisation
// of the pivots near the optimum (Theta spanning 20+ decades leaves
// numerically zero pivots), refinement against the true K.  Same matrix:
// 0.04-0.1 s, nnz(L) = the prediction, inertia (n_dual, n_primal, 0) or
// its mirror, backward error 1e-11 in 1-3 refinement steps.

/// Pivot signs of a KKT system from the block sizes: `primal_sign` for
/// the first `n_primal` columns (in the caller's order), the opposite
/// for the rest.  `primal_sign` = -1 for [-H A^T; A D], +1 for
/// [H A^T; A -D].  Empty when n_primal is outside [0, n] or the sign is
/// not +-1.
[[nodiscard]] std::vector<std::int8_t> kkt_pivot_signs(Index n,
                                                       Index n_primal,
                                                       int primal_sign);

/// Pivot signs of a KKT system from its diagonal, for a caller that does
/// not know its block structure: a nonzero a_kk gives its own sign, a
/// zero (or absent) one the opposite of the majority sign of the nonzero
/// diagonal (the primal block's).  Wrong when the primal block has zero
/// diagonal entries (free variables without regularisation): pass the
/// block sizes to `kkt_pivot_signs` then.  `p` and `values` as
/// `analyze` (either triangle); empty on a size mismatch.
[[nodiscard]] std::vector<std::int8_t> kkt_pivot_signs_from_diagonal(
    const Pattern& p, std::span<const double> values);

/// The KKT route: L D L^T in AMD order, static pivots with the declared
/// `signs`, dynamic regularisation (delta 1e-10 of max|A|) and up to 10
/// refinement steps against the true matrix.  Count and inertia in
/// `NumericStats` (`last_regularized`, `last_positive`,
/// `last_negative`).
[[nodiscard]] Options kkt_options(std::vector<std::int8_t> signs);

}  // namespace gtlu::chol
