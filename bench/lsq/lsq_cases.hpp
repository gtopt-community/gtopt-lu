// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      lsq_cases.hpp
 * @brief     Rectangular test / benchmark cases (tall and wide) and the
 *            least-squares routes compared on them, shared by gtlu_tests
 *            and gtlu_bench_lsq
 *
 * Cases: network incidence and DC state-estimation Jacobians (synthetic
 * meshed grids, or the graph of a Bbus Matrix Market file), rows stacked
 * on a square matrix, Läuchli matrices, rank-deficient variants, LP
 * constraint matrices [A | I] read from MPS files (wide).
 *
 * Routes (least squares, m >= n): QR with Q (householder), Q-less QR with
 * the corrected seminormal equations (givens), the normal equations
 * A^T A x = A^T b by the builtin LU, the augmented system [I A; A^T 0]
 * [r; x] = [b; 0] by the builtin LU with threshold pivoting, and the
 * Peters-Wilkinson rectangular LU.  The normal equations by a Cholesky
 * join once gtlu has one.
 */

#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <gtlu/rect_pattern.hpp>
#include <gtlu/sparse_qr.hpp>

namespace gtlu_lsq
{

using gtlu::Index;

struct Entry
{
  Index row;
  Index col;
  double value;
};

/// An m x n matrix by entries, with its CSC pattern and values.
struct Rect
{
  std::string name {};
  std::string family {};
  Index m {0};
  Index n {0};
  std::vector<Entry> entries {};
  gtlu::RectPattern pattern {};
  std::vector<double> values {};  ///< CSC order (duplicates summed)
};

/// Build `pattern` and `values` from `entries`.
void finish(Rect& a);
/// A^T (as a new Rect, name + "^T").
[[nodiscard]] Rect transposed(const Rect& a);
/// y = A x, or A^T x.
[[nodiscard]] std::vector<double> apply(const Rect& a,
                                        const std::vector<double>& x,
                                        bool transpose = false);

/// A branch (i, j) with susceptance b > 0.
struct Branch
{
  Index from;
  Index to;
  double b;
};
struct Graph
{
  Index buses {0};
  std::vector<Branch> branches {};
};

/// A meshed synthetic grid: a ring of `buses` plus `chords` random chords
/// (a connected graph), b in [1, 20].
[[nodiscard]] Graph synthetic_grid(Index buses,
                                   Index chords,
                                   std::uint32_t seed);
/// Two synthetic areas of `per_area` buses joined by one branch of
/// susceptance `tie_b`: a weak tie makes κ(A) of the incidence and SE
/// matrices grow like 1 / tie_b.
[[nodiscard]] Graph two_area_grid(Index per_area,
                                  Index chords,
                                  double tie_b,
                                  std::uint32_t seed);
/// The graph of a symmetric Bbus Matrix Market file (off-diagonals ->
/// branches with b = -B_ij); nullopt when unreadable.
[[nodiscard]] std::optional<Graph> graph_from_mtx(
    const std::filesystem::path& p);

/// Branch-bus incidence C (branches x buses-1; the reference bus 0
/// removed): tall when the grid is meshed.
[[nodiscard]] Rect incidence(const Graph& g);
/// The branch-flow matrix diag(b) C (the B_f of a PTDF = B_f B^-1).
[[nodiscard]] Rect branch_flow(const Graph& g);
/// DC state-estimation Jacobian: rows = injections of every bus (rows of
/// B) and the flows of every branch (b (θ_i - θ_j)), weighted by
/// 1/σ (σ_inj, σ_flow); columns = angles of buses 1..n-1.
[[nodiscard]] Rect se_jacobian(const Graph& g,
                               double sigma_inj = 1e-2,
                               double sigma_flow = 1e-3);
/// [A; D A(rows, :)]: the square A with `extra` rows of A appended,
/// scaled by 0.5..1.5 (seeded).
[[nodiscard]] Rect stacked(const Rect& square, Index extra, std::uint32_t seed);
/// Läuchli: [1 ... 1; δ I] ((n+1) x n), κ ~ sqrt(n) / δ.
[[nodiscard]] Rect lauchli(Index n, double delta);
/// A sparse random tall matrix, `per_col` entries per column, rows m.
[[nodiscard]] Rect random_tall(Index m,
                               Index n,
                               Index per_col,
                               std::uint32_t seed);
/// A with column `dst` := column `src` (rank n - 1 when A had rank n).
[[nodiscard]] Rect duplicate_column(const Rect& a, Index src, Index dst);
/// A with column `j` zeroed (structurally empty).
[[nodiscard]] Rect zero_column(const Rect& a, Index j);
/// A with entries a_ij (1 + eps u_ij), u uniform(-1, 1) (seeded).
[[nodiscard]] Rect perturbed(const Rect& a, double eps, std::uint32_t seed);

/// An LP constraint matrix from a (free or fixed) MPS file: rows = the
/// non-objective rows, columns = the structural columns; `slacks` appends
/// I (m x (n + m)), the logical columns of a simplex basis.
[[nodiscard]] std::optional<Rect> lp_from_mps(const std::filesystem::path& p,
                                              bool slacks);
/// A general coordinate Matrix Market matrix (real / integer / pattern;
/// symmetric expanded); nullopt when unreadable.
[[nodiscard]] std::optional<Rect> read_mtx(const std::filesystem::path& p);

/// Dense reference: one-sided Jacobi SVD (Hestenes; Demmel & Veselić,
/// SIMAX 13(4) 1992) of an m x n matrix, any shape, for small cases.
struct Svd
{
  Index m {0};
  Index n {0};
  std::vector<double> sigma {};  ///< descending, min(m, n)
  std::vector<double> u {};  ///< m x k, column-major
  std::vector<double> v {};  ///< n x k, column-major
  /// numerical rank: sigma_i > tol (default max(m, n) eps sigma_1)
  [[nodiscard]] Index rank(double tol = -1.0) const;
  /// x = A^+ b (minimum-norm least squares), singular values <= tol
  /// treated as 0
  [[nodiscard]] std::vector<double> pinv_solve(const std::vector<double>& b,
                                               double tol = -1.0) const;
  [[nodiscard]] double kappa() const;  ///< sigma_1 / sigma_min (rank)
};
[[nodiscard]] std::optional<Svd> dense_svd(const Rect& a, Index max_dim);

[[nodiscard]] double norm2(const std::vector<double>& x);
/// ||x - y||_2 / ||y||_2 (||x - y|| when y = 0)
[[nodiscard]] double rel_err(const std::vector<double>& x,
                             const std::vector<double>& y);
/// ||A||_F
[[nodiscard]] double fro(const Rect& a);

enum class Route : std::uint8_t
{
  qr,  ///< householder, Q applied
  csne,  ///< givens, Q-less, corrected seminormal equations
  normal_lu,  ///< A^T A by the builtin LU
  augmented_lu,  ///< [αI A; A^T 0] by the builtin LU, Björck's α
  peters_wilkinson,  ///< Peters-Wilkinson rectangular LU
};
[[nodiscard]] const char* route_name(Route r);
[[nodiscard]] std::optional<Route> parse_route(const std::string& s);
[[nodiscard]] std::vector<Route> all_routes();

struct RouteResult
{
  bool ok {false};
  std::string failure {};
  std::vector<double> x {};
  Index rank {-1};  ///< when the route estimates it
  double kappa_route {-1.0};  ///< condest the route reports (-1 none)
  bool accurate {true};  ///< the route's own accuracy flag (CSNE)
  double analyze_s {0.0};
  double factor_s {0.0};
  double solve_s {0.0};
  std::size_t bytes {0};  ///< factor memory (Symbolic + Numeric)
  Index fill {0};  ///< nnz of the factors
  double alpha {-1.0};  ///< augmented routes: the α used
  int factors {0};  ///< numeric factorizations done
};

/// Solve min ||A x - b|| (m >= n) by `route`; `basic`: QR rank policy.
[[nodiscard]] RouteResult solve_route(const Rect& a,
                                      const std::vector<double>& b,
                                      Route route,
                                      bool basic = false);

/// α of the augmented system [αI A; A^T 0] [r/α; x] = [b; 0]
enum class AugmentedScaling : std::uint8_t
{
  unit,  ///< α = 1 (the unscaled system)
  bjorck,  ///< α ≈ σ_min(A) / √2 (Björck 1967), estimated (see below)
};

/// The augmented-system route with an explicit α policy.  `bjorck`:
/// a first factorization at α0 = 2^round(log2(sqrt(eps) ||A||_F)) (for
/// α0 < σ_min, κ(K) ≈ ||A|| / α0 ≈ 1 / sqrt(eps); above it κ(K) grows only
/// like sqrt(eps) κ(A)^2; when that factorization hits tiny pivots α0 is
/// stepped down by 2^-10, at most 4 times), then σ_min from 8 power steps on
/// the x block of K^-1, which is -α (A^T A)^-1, and a second factorization at
/// the power of two nearest σ_min / √2, where κ(K) ≈ √2 κ(A) (Björck, Numerical
/// Methods for Least Squares Problems, 1996, Sec. 2.5.3), unless α0 is
/// already within a factor 4 of it.
[[nodiscard]] RouteResult solve_augmented(const Rect& a,
                                          const std::vector<double>& b,
                                          AugmentedScaling scaling);

/// Accuracy measures of a least-squares x:
struct LsqQuality
{
  double fwd {-1.0};  ///< ||x - x_ref|| / ||x_ref|| (when x_ref given)
  double opt {0.0};  ///< ||A^T r|| / (||A||_F ||r|| + ||A||_F^2 ||x||)
  double resid {0.0};  ///< ||r|| / (||A||_F ||x|| + ||b||)
  /// Karlson-Waldén estimate of the least-squares backward error,
  /// ||(A^T A + α^2 I)^-1/2 A^T r|| / ||x||, α = ||r|| / ||x|| (Karlson &
  /// Waldén, BIT 37(4) 1997; Higham, ASNA 2nd ed., §20.7), through a QR
  /// of [A; α I], relative to ||A||_F; -1 when not computed
  double kw {-1.0};
};
[[nodiscard]] LsqQuality quality(const Rect& a,
                                 const std::vector<double>& b,
                                 const std::vector<double>& x,
                                 const std::vector<double>* x_ref,
                                 bool with_kw);

/// Wedin's bound (Higham, ASNA 2nd ed., Thm 20.1): with ||ΔA|| <= ε ||A||,
/// ||Δb|| <= ε ||b|| and κ ε < 1, ||Δx|| / ||x|| <= κ ε / (1 - κ ε) (2 +
/// (κ + 1) ||r|| / (||A|| ||x||)); NaN when κ ε >= 1.
[[nodiscard]] double wedin_bound(
    double kappa, double eps, double rnorm, double anorm, double xnorm);

}  // namespace gtlu_lsq
