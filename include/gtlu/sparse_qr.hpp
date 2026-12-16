// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_qr.hpp
 * @brief     Sparse QR factorisation: least squares (m >= n) and
 *            minimum-norm solutions (m < n), rank estimate, condest(R)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Same split as the LU (sparse_lu.hpp):
 *
 * - `analyze_qr(pattern, opts)` -> `QrSymbolicPtr`: the column order
 *   (colamd of A^T A without forming it, or natural), the column
 *   elimination tree, the row counts and the full structure of R, and
 *   for the Householder kernel the row order and the structure of the
 *   Householder vectors V.  Immutable, shared read-only across threads.
 * - `QrNumeric(symbolic)`: one per thread; `factor(values)` (values in
 *   the pattern's CSC order), then `solve(b, x)`.  Every array is sized
 *   by the constructor: `factor` and the full-rank solves allocate
 *   nothing.
 *
 * A wide pattern (m < n) is factored as A^T (n x m, tall): `solve`
 * returns the minimum-norm solution of A x = b.
 *
 * Kernels (`QrKernel`):
 *
 * - `householder`: left-looking sparse Householder QR, Q kept as the
 *   Householder vectors V (implicit Q = H_0 H_1 ... H_{n-1}).  Column k
 *   applies the reflections of the rows j < k of column k of R, then
 *   forms its own reflection from the rows "live" at k (the rows whose
 *   leftmost column is k plus the unused rows of its children in the
 *   column elimination tree; George & Liu / George & Ng's row-merge
 *   structure as described in Davis, "Direct Methods for Sparse Linear
 *   Systems", SIAM 2006, ch. 5).  A column with no live row gets a
 *   fictitious zero row (structural rank deficiency).
 * - `givens`: row-wise Givens QR (George & Heath, "Solution of sparse
 *   linear least squares problems using Givens rotations", LAA 34,
 *   1980): every row of A is rotated into the static structure of R
 *   along the column elimination tree.  Q is not kept (Q-less): only R.
 *
 * Solves: with Q, x = R^-1 (Q^T b)_{1:n} (tall) or x = Q [R^-T b; 0]
 * (wide).  Without Q, the corrected seminormal equations (Björck,
 * "Stability analysis of the method of seminormal equations for linear
 * least squares problems", LAA 88/89, 1987; Björck, "Numerical Methods
 * for Least Squares Problems", SIAM 1996, §2.8 and §6.6): R^T R x =
 * A^T b plus `csne_steps` corrections R^T R d = A^T (b - A x).  CSNE is
 * as accurate as a backward-stable solve only while u·κ(A)^2 is well
 * below 1; the report says when it is not (`LsqReport::accurate`).
 *
 * Rank: a column k is dead when |r_kk| <= tol (`QrOptions::
 * rank_tolerance`, default 20 (m + n) eps max_j ||a_j||_2, the formula of
 * Davis, "Algorithm 915, SuiteSparseQR", ACM TOMS 38(1), 2011).  QR
 * without column pivoting is rank-revealing only heuristically: |r_kk|
 * is the distance of column k to the span of the columns before it, so a
 * dead column is truly near-dependent, but a matrix can be nearly rank
 * deficient with no small r_kk (Kahan's matrix).  `condest` exposes that
 * case.  A rank-deficient A is never solved silently: `solve` fails with
 * `Status::singular` (estimated rank in the message), or with
 * `QrRankPolicy::basic` returns the basic solution with the dead columns
 * at zero (wide: the minimum-norm solution of the independent rows),
 * reported in `LsqReport::rank`.  The dead rows of R are merged into the
 * live ones by Givens rotations (Heath, "Some extensions of an algorithm
 * for sparse linear least squares problems", SISC 3(2), 1982), so the
 * reduced triangle is an exact QR of the kept columns.  A dead column
 * gets no Householder reflection (H_k = I), so it does not use up a
 * direction that a later column needs, and the rank is read after the
 * merge (a dead row can revive a later one): in exact arithmetic the
 * result does not depend on the column order.  In floating point it
 * still can: without column pivoting, the r_kk of a dependent column is
 * the roundoff of its projection on the columns before it, amplified by
 * their conditioning, which depends on the order; it can land above tol
 * (up to 136 tol measured on square, sparse, row-duplicated matrices with
 * the Householder kernel and colamd: the rank then reads one too high,
 * 18 of 1344 trials in the tests).  `rank()` is
 * therefore an ESTIMATE; for a rank decision (basis selection, null
 * spaces, structural singularity) use `RectLuNumeric::rank()`
 * (<gtlu/rect_lu.hpp>), which rejects columns against a looser,
 * per-column tolerance, or check `QrStats::r_diag_min` against
 * `rank_tolerance`.
 */

#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include <gtlu/index_type.hpp>
#include <gtlu/index_vector.hpp>
#include <gtlu/rect_pattern.hpp>
#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

enum class QrKernel : std::uint8_t
{
  householder,  ///< left-looking Householder, Q kept as V (default)
  givens,  ///< row-wise Givens (George-Heath), Q-less
};

/// What `solve` does with a rank-deficient A (`QrOptions::rank_policy`).
enum class QrRankPolicy : std::uint8_t
{
  /// `Status::singular`, the estimated rank in the message, the first
  /// dead column in `Error::col` (default)
  report,
  /// the basic solution: dead columns at zero, the least-squares
  /// solution in the others (wide: the minimum-norm solution of the
  /// independent equations), `LsqReport::rank` < n
  basic,
};

/// "householder", "givens" / "report", "basic".
[[nodiscard]] std::string_view qr_kernel_name(QrKernel k) noexcept;
[[nodiscard]] std::string_view qr_rank_policy_name(QrRankPolicy p) noexcept;

struct QrOptions
{
  QrKernel kernel {QrKernel::householder};
  ColumnOrdering ordering {ColumnOrdering::colamd};
  ColamdOptions colamd {};
  /// Dead-column threshold on |r_kk|.  < 0 (default): 20 (m + n) eps
  /// max_j ||a_j||_2, recomputed by every factor; 0: exact zeros only;
  /// > 0: this absolute value.  Must not be NaN.
  double rank_tolerance {-1.0};
  QrRankPolicy rank_policy {QrRankPolicy::report};
  /// Corrections of the seminormal equations (Q-less solves), in
  /// [0, 8].  One is Björck's corrected SNE.
  std::int32_t csne_steps {1};
  /// CSNE is reported accurate while u κ1(R)^2 <= csne_limit (finite,
  /// > 0): one correction then contracts the error by about u κ^2.
  double csne_limit {0.1};
  /// Time factor / solve (`QrStats`).
  bool profile {false};

  [[nodiscard]] bool operator==(const QrOptions&) const = default;
};

class QrSymbolic;
using QrSymbolicPtr = std::shared_ptr<const QrSymbolic>;

/// The analysis of one pattern.  Internally the factored matrix is
/// M = A Q_c (m >= n) or M = A^T Q_c (m < n), mi x ni with mi >= ni.
class QrSymbolic
{
public:
  struct Data;  ///< the arrays (sparse_qr.cpp)
  explicit QrSymbolic(std::unique_ptr<const Data> d) noexcept;
  ~QrSymbolic();
  QrSymbolic(const QrSymbolic&) = delete;
  QrSymbolic& operator=(const QrSymbolic&) = delete;
  QrSymbolic(QrSymbolic&&) = delete;
  QrSymbolic& operator=(QrSymbolic&&) = delete;

  [[nodiscard]] const RectPattern& pattern() const noexcept;
  [[nodiscard]] const QrOptions& options() const noexcept;
  /// true when A is wide (m < n) and A^T is factored (minimum norm).
  [[nodiscard]] bool transposed() const noexcept;
  /// rows / columns of the factored M (mi >= ni)
  [[nodiscard]] Index mi() const noexcept;
  [[nodiscard]] Index ni() const noexcept;
  /// column k of M is column (wide: row) `col_perm()[k]` of A
  [[nodiscard]] std::span<const Index> col_perm() const noexcept;
  /// column elimination tree of M (parent, -1 = root)
  [[nodiscard]] std::span<const Index> etree() const noexcept;
  /// nnz of row k of R (diagonal included), by the Gilbert-Ng-Peyton
  /// row/column count algorithm on A^T A (no A^T A formed)
  [[nodiscard]] std::span<const Index> r_row_counts() const noexcept;
  /// structure of R by rows: row k is r_cols()[r_row_ptr()[k] ..
  /// r_row_ptr()[k+1]), ascending, the diagonal first
  [[nodiscard]] std::span<const Index> r_row_ptr() const noexcept;
  [[nodiscard]] std::span<const Index> r_cols() const noexcept;
  [[nodiscard]] Index nnz_r() const noexcept;
  /// Householder kernel: nnz of V (pivot entries included) and the
  /// fictitious rows added for columns with no live row; 0 for givens
  [[nodiscard]] Index nnz_v() const noexcept;
  [[nodiscard]] Index fictitious_rows() const noexcept;
  [[nodiscard]] std::size_t memory_bytes() const noexcept;
  [[nodiscard]] const Data& data() const noexcept { return *m_d_; }

private:
  std::unique_ptr<const Data> m_d_;
};

/// Analyse `pattern` (any m x n).  `invalid` for a malformed pattern or
/// options (csne_steps outside [0, 8], csne_limit not finite > 0,
/// rank_tolerance NaN).
[[nodiscard]] Expected<QrSymbolicPtr> analyze_qr(RectPattern pattern,
                                                 const QrOptions& opts = {});

struct QrStats
{
  std::int32_t factors {0};
  std::int32_t solves {0};
  std::int32_t csne_solves {0};
  double factor_seconds {0.0};  ///< `profile` only
  double solve_seconds {0.0};  ///< `profile` only
  Index nnz_a {0};
  Index nnz_r {0};  ///< structural nnz of R
  Index nnz_v {0};  ///< structural nnz of V (householder)
  /// Householder reflections with beta != 0 in the last factor
  Index householder_vectors {0};
  /// Givens rotations of the last factor (givens kernel; the dead-row
  /// merge of a rank-deficient factor adds its own to both kernels)
  std::int64_t rotations {0};
  Index fictitious_rows {0};
  Index rank {0};  ///< estimated rank of the last factor
  Index dead_columns {0};
  double rank_tolerance {0.0};  ///< the |r_kk| threshold used
  double max_col_norm {0.0};  ///< max_j ||a_j||_2 of the last factor
  double r_diag_min {0.0};  ///< min |r_kk| over the live columns
  double r_diag_max {0.0};  ///< max |r_kk|
  /// 2-norm of the entries dropped with the dead columns (their
  /// sub-pivot entries, Householder, and their diagonals): the rank is
  /// that of a matrix within this distance of A (Davis 2011, Sec. 2.3)
  double dropped_norm {0.0};
  double last_condest {-1.0};  ///< κ1(R) of the last `condest`, -1 none
};

/// What one least-squares / minimum-norm solve did.
struct LsqReport
{
  Index rank {0};  ///< estimated rank (n, or m for a wide A, when full)
  bool used_q {false};  ///< Q applied (else seminormal equations)
  /// false: the CSNE limit failed (u κ^2 > csne_limit); x may have lost
  /// digits.  Always true with Q.
  bool accurate {true};
  double kappa {-1.0};  ///< κ1(R) estimate (CSNE always; -1 not taken)
  double residual_norm {0.0};  ///< ||b - A x||_2
  double normal_residual {0.0};  ///< ||A^T (b - A x)||_2
  double correction {0.0};  ///< CSNE: ||d||_2 / ||x||_2 of the last step
  std::int32_t refine_steps {0};
};

class QrNumeric
{
public:
  explicit QrNumeric(QrSymbolicPtr symbolic);
  ~QrNumeric();
  QrNumeric(QrNumeric&&) noexcept;
  QrNumeric& operator=(QrNumeric&&) noexcept;
  QrNumeric(const QrNumeric&) = delete;
  QrNumeric& operator=(const QrNumeric&) = delete;

  /// Factor A = `values` (pattern CSC order, copied: the seminormal
  /// solves and the reports need A).  `invalid_value` for a NaN / Inf.
  /// A rank-deficient A factors fine; `rank()` tells.
  [[nodiscard]] Expected<> factor(std::span<const double> values);
  /// m >= n: x = argmin ||A x - b||_2 (b size m, x size n).
  /// m <  n: x = the minimum-norm solution of A x = b.
  /// With Q (householder) Q is applied; else the seminormal equations.
  [[nodiscard]] Expected<LsqReport> solve(std::span<const double> b,
                                          std::span<double> x);
  /// The same through the corrected seminormal equations (never Q).
  [[nodiscard]] Expected<LsqReport> solve_csne(std::span<const double> b,
                                               std::span<double> x);
  /// κ1(R) (Hager-Higham estimate on the live triangle), an estimate of
  /// κ(A) within a factor of order n.  Cached per factor.
  [[nodiscard]] Expected<double> condest();

  [[nodiscard]] bool factored() const noexcept;
  /// The estimated rank (see the header: an estimate; for rank
  /// decisions use `RectLuNumeric::rank()`).
  [[nodiscard]] Index rank() const noexcept;
  /// columns of A (wide: rows of A) whose r_kk fell under the tolerance
  [[nodiscard]] std::span<const Index> dead_columns() const noexcept;
  /// R values in the CSR order of `QrSymbolic::r_cols`
  [[nodiscard]] std::span<const double> r_values() const noexcept;
  /// y := Q^T y (`transpose`) or Q y, y of size mi + fictitious rows
  /// (rows of M first); householder only (`unavailable` else).
  [[nodiscard]] Expected<> apply_q(std::span<double> y, bool transpose);
  [[nodiscard]] const QrStats& stats() const noexcept;
  [[nodiscard]] std::size_t memory_bytes() const noexcept;
  [[nodiscard]] const QrSymbolicPtr& symbolic() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> m_;
};

}  // namespace gtlu
