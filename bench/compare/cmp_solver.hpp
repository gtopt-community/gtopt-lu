// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      cmp_solver.hpp
 * @brief     The adapter interfaces of the external LU comparison: a
 *            general sparse direct solver and a simplex basis factor
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Every adapter calls one library through its public API only and is
 * compiled only when that library was found (bench/compare/README.md).
 */

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "cmp_common.hpp"

namespace gtlu_cmp
{

/// The result of one call.  `singular`: the library flagged a zero /
/// tiny pivot or a rank deficiency (it may still have succeeded, e.g. a
/// perturbed pivot); `ok` false: the call failed.
struct Outcome
{
  bool ok {true};
  bool singular {false};
  std::string message {};
};

/// What a matrix is, as far as the adapters care.
struct MatrixClass
{
  bool symmetric {false};  ///< numerically symmetric
  bool spd {false};  ///< declared SPD by the index (kind)
};

/// A general sparse direct solver: analyse once, factor, refactor with
/// new values on the same pattern, solve with A or A^T.
class Solver
{
public:
  Solver() = default;
  virtual ~Solver() = default;
  Solver(const Solver&) = delete;
  Solver& operator=(const Solver&) = delete;
  Solver(Solver&&) = delete;
  Solver& operator=(Solver&&) = delete;

  /// `a` holds both triangles.  `natural`: factor in the order of `a`
  /// (the caller permuted it with the order under comparison); false:
  /// the library's own default ordering.
  [[nodiscard]] virtual Outcome analyze(const Csc& a, bool natural) = 0;
  /// Values in the CSC slots of the analysed pattern.
  [[nodiscard]] virtual Outcome factor(std::span<const double> x) = 0;
  /// New values, same pattern: the library's cheapest valid route (same
  /// pivot sequence where it has one).
  [[nodiscard]] virtual Outcome refactor(std::span<const double> x)
  {
    return factor(x);
  }
  /// In place: b <- A^-1 b (or A^-T b).  No iterative refinement.
  [[nodiscard]] virtual Outcome solve(std::span<double> b, bool transpose) = 0;
  /// Stored entries of the factors, the unit diagonal of L not counted
  /// (LU: nnz(L) + nnz(U) with the pivots once; symmetric: nnz(L) with
  /// D), -1 unknown.
  [[nodiscard]] virtual std::int64_t fill() const = 0;
  /// The library's own peak memory report in bytes, -1 none.
  [[nodiscard]] virtual std::int64_t library_peak_bytes() const { return -1; }
  /// Library-specific statistics (pivots perturbed, growth, ...).
  [[nodiscard]] virtual nlohmann::json stats() const
  {
    return nlohmann::json::object();
  }
};

/// The registry entry of one implementation.
struct SolverEntry
{
  std::string name;  ///< e.g. "klu", "gtlu"
  std::string library;  ///< e.g. "SuiteSparse KLU 2.3.5"
  std::string licence;  ///< SPDX of the library
  bool symmetric_only {false};  ///< factors the lower triangle (sym.)
  bool spd_only {false};
  bool given_order {false};  ///< honours `natural` (an outside order)
  /// only meaningful with an outside order (natural-order variants)
  bool given_only {false};
  bool transpose {true};  ///< solves with A^T
  std::unique_ptr<Solver> (*make)() {nullptr};
};

/// A simplex basis factor: B = columns `basic` of [A | I] (a variable
/// v >= A.cols is the logical e_{v - A.cols}).  Positions are the
/// library's basis slots; `build` may permute `basic` (HFactor and
/// CoinFactorization order it by pivot row).
class BasisSolver
{
public:
  BasisSolver() = default;
  virtual ~BasisSolver() = default;
  BasisSolver(const BasisSolver&) = delete;
  BasisSolver& operator=(const BasisSolver&) = delete;
  BasisSolver(BasisSolver&&) = delete;
  BasisSolver& operator=(BasisSolver&&) = delete;

  /// `pool` = A (m x nc); stays alive and unchanged while the solver
  /// lives.  `basic` has m entries.
  [[nodiscard]] virtual Outcome build(const Csc& pool,
                                      std::vector<int>& basic) = 0;
  /// FTRAN of variable `v`'s column, kept for the next update; returns
  /// the result's nonzero count.  `pivot(p)` reads its entry p.
  [[nodiscard]] virtual int ftran_entering(int v) = 0;
  [[nodiscard]] virtual double pivot(int p) const = 0;
  /// BTRAN of e_p (p a position), kept for the update when the library
  /// needs it; returns the result's nonzero count.
  [[nodiscard]] virtual int btran_unit(int p) = 0;
  /// A further FTRAN / BTRAN (pricing, DSE) that leaves the saved
  /// vectors alone.
  [[nodiscard]] virtual int ftran_other(int v) = 0;
  [[nodiscard]] virtual int btran_other(int p) = 0;
  /// Position p takes the entering column.  `refactor` true: the library
  /// asks for a new factor (or refused the update).
  [[nodiscard]] virtual Outcome update(int p, bool& refactor) = 0;
  /// Dense solves on the current factors for the accuracy check:
  /// rhs by row -> x by position (ftran), rhs by position -> y by row.
  virtual void ftran_dense(std::vector<double>& v) = 0;
  virtual void btran_dense(std::vector<double>& v) = 0;
  [[nodiscard]] virtual std::int64_t fill() const = 0;
};

struct BasisEntry
{
  std::string name;
  std::string library;
  std::string licence;
  std::unique_ptr<BasisSolver> (*make)() {nullptr};
};

[[nodiscard]] std::vector<SolverEntry> solver_registry();
[[nodiscard]] std::vector<BasisEntry> basis_registry();

// Registration functions of the adapters (one per translation unit,
// declared here, called by the registries when compiled in).
void register_gtlu(std::vector<SolverEntry>& s, std::vector<BasisEntry>& b);
void register_suitesparse(std::vector<SolverEntry>& s);
void register_superlu(std::vector<SolverEntry>& s);
void register_eigen(std::vector<SolverEntry>& s);
void register_mumps(std::vector<SolverEntry>& s);
void register_pardiso(std::vector<SolverEntry>& s);
void register_highs(std::vector<SolverEntry>& s, std::vector<BasisEntry>& b);
void register_coin(std::vector<SolverEntry>& s, std::vector<BasisEntry>& b);
void register_glpk(std::vector<SolverEntry>& s);
void register_soplex(std::vector<SolverEntry>& s);

}  // namespace gtlu_cmp
