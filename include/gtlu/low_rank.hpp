// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      low_rank.hpp
 * @brief     Low-rank updates A + U V^T solved without a refactor
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * An N-1 contingency changes the DC susceptance matrix B by a rank-one
 * term (branch l out: B' = B − b_l a_l a_l^T, a_l = e_f − e_t) and an AC
 * Jacobian by a rank-two one.  `LowRankUpdate` solves with A' = A + U
 * V^T (U, V n x r, r <= 8) on the factors of A, by the Sherman–Morrison–
 * Woodbury identity (Woodbury, "Inverting modified matrices", Memo.
 * Rep. 42, Statistical Research Group, Princeton, 1950; Hager,
 * "Updating the inverse of a matrix", SIAM Review 31(2), 1989):
 *
 *   A'^-1 b = x0 − Z C^-1 (V^T x0),  x0 = A^-1 b,  Z = A^-1 U,
 *   C = I_r + V^T Z  (the r x r capacitance matrix),
 *
 * the compensation method of power-system analysis (Alsaç, Stott and
 * Tinney, "Sparsity-oriented compensation methods for modified network
 * solutions", IEEE PAS-102(5), 1983).  Preparing costs r solves (Z, by
 * the sparse right-hand-side path when U is sparse) and an r x r LU;
 * each solve costs one solve with A plus O(n r).  `solve_from_base`
 * skips the solve with A when x0 is known (the base-case angles of a
 * screening): O(n r) per contingency.
 *
 * Singularity: C is singular exactly when A' is (det A' = det A · det
 * C).  An outage that islands the network makes A' singular, so C
 * cancels to roundoff.  The test is relative to the magnitudes C is
 * computed from, S = I + |V|^T |Z| (invariant under the scaling of U
 * and V): rcond = 1 / ‖ |C^-1| S ‖_inf (Skeel's condition of the
 * capacitance, for r = 1 simply |c| / s).  rcond <= `singular_tol`
 * reports `Status::singular` and every solve returns that error, never
 * a value.  The condition of A' itself is estimated on demand
 * (`condest`, Hager–Higham on the update's own solves).
 *
 * Accuracy: with `LowRankOptions::values` (A in CSC order) each solve
 * takes `refine_steps` iterative-refinement steps against A' applied as
 * A x + U (V^T x) (A' is never formed), keeps a step only when it lowers
 * the backward error and reports it: berr = max_i |b − A'x|_i /
 * ((|A| + |U||V|^T)|x| + |b|)_i, the Oettli–Prager error of the
 * entrywise bound |A'| <= |A| + |U||V|^T.
 *
 * Threads: a LowRankUpdate reads the base factors (never writes them)
 * and has its own workspace, so one per contingency may be prepared and
 * used concurrently from one `MultiSolver` (prepare_update is const).
 * The base `Numeric` must not be refactored meanwhile; a call after a
 * refactor returns `invalid` (stale).
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <gtlu/multi_rhs.hpp>
#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

inline constexpr Index k_max_update_rank = 8;

struct LowRankOptions
{
  /// Capacitance rcond (see the file comment) at or below which the
  /// update is `singular`.  1e-10 by measurement: on the DC B matrices
  /// of the real-case bundle every islanding outage has rcond <= 2e-13
  /// and every other one >= 1e-4 (README, "N-1 validation").
  double singular_tol {1e-10};
  /// A's values in the pattern's CSC order, read by `solve` /
  /// `solve_transpose` for the refinement and the backward error; empty:
  /// plain solves, berr not computed (-1).  Must outlive the update.
  std::span<const double> values {};
  /// Refinement steps per solve when `values` is set (>= 0).
  std::int32_t refine_steps {1};
};

/// One DC branch: the reduced indices of its ends (-1 = a reference
/// bus, i.e. a row / column removed from B) and its susceptance b
/// (flow = b (θ_from − θ_to)).
struct DcBranch
{
  Index from {-1};
  Index to {-1};
  double b {0.0};
};

/// What a solve with the update reports.
struct UpdateSolveInfo
{
  double berr_initial {-1.0};  ///< before refinement (-1: no values)
  double berr {-1.0};  ///< returned
  std::int32_t refine_steps {0};  ///< kept refinement steps
};

class LowRankUpdate
{
public:
  /// An empty update (every call `invalid`), to be filled by
  /// `MultiSolver::prepare_update_into` / `prepare_branch_outage_into`,
  /// which reuse its buffers: one per thread, no allocation per
  /// contingency once sized.
  LowRankUpdate() noexcept;
  LowRankUpdate(LowRankUpdate&&) noexcept;
  LowRankUpdate& operator=(LowRankUpdate&&) noexcept;
  LowRankUpdate(const LowRankUpdate&) = delete;
  LowRankUpdate& operator=(const LowRankUpdate&) = delete;
  ~LowRankUpdate();

  [[nodiscard]] Index n() const noexcept { return m_n_; }
  [[nodiscard]] Index rank() const noexcept { return m_r_; }
  /// ok, or singular (A' singular to working precision: an islanding
  /// outage); the solves then fail with that status.
  [[nodiscard]] Status status() const noexcept { return m_status_; }
  /// 1 / ‖ |C^-1| (I + |V|^T|Z|) ‖_inf, in [0, 1]; 0 for an exactly
  /// singular C.
  [[nodiscard]] double capacitance_rcond() const noexcept { return m_rcond_; }
  /// κ1(C) = ‖C‖1 ‖C^-1‖1 (+Inf when singular).
  [[nodiscard]] double capacitance_cond() const noexcept { return m_cond_; }
  /// Z = A^-1 U, n x r column major (e.g. the PTDF of an outaged branch).
  [[nodiscard]] std::span<const double> z() const noexcept { return m_z_; }

  /// x = A'^-1 b (b and x of n; may alias), refined when
  /// `LowRankOptions::values` is set.
  [[nodiscard]] Expected<UpdateSolveInfo> solve(std::span<const double> b,
                                                std::span<double> x);
  /// x = A'^-T b.  The first call computes A^-T V (r transpose solves).
  [[nodiscard]] Expected<UpdateSolveInfo> solve_transpose(
      std::span<const double> b, std::span<double> x);
  /// x = A'^-1 b from x0 = A^-1 b (x and x0 may alias): O(n r), no solve
  /// with A, no refinement.
  [[nodiscard]] Expected<> solve_from_base(std::span<const double> x0,
                                           std::span<double> x) const;
  /// The same for A'^T, from y0 = A^-T b (needs one `solve_transpose`
  /// first, or computes A^-T V now).
  [[nodiscard]] Expected<> solve_transpose_from_base(std::span<const double> y0,
                                                     std::span<double> x);
  /// Hager–Higham estimate of κ1(A') with the update's own solves, ‖A'‖1
  /// computed exactly from A (`LowRankOptions::values`, required) and U
  /// V^T.  +Inf when singular.
  [[nodiscard]] Expected<double> condest();

private:
  friend class MultiSolver;
  friend Expected<> prepare_branch_outage_into(const MultiSolver& b_solver,
                                               std::span<const DcBranch> out,
                                               LowRankUpdate& into,
                                               const LowRankOptions& opts);
  /// The base factors are still those the update was prepared on.
  [[nodiscard]] Expected<> check_current() const;
  /// x -= Zs C^-1 (Ws^T x0) for A (transpose = false: Zs = Z, Ws = V)
  /// or A^T (Zs = A^-T V, Ws = U, C^T).
  void apply_correction(const double* x0,
                        double* x,
                        bool transpose) const noexcept;
  /// t = C^-1 t, or C^-T t (the LU of C)
  void c_solve(double* t, bool transpose) const noexcept;
  [[nodiscard]] Expected<> ensure_transpose();
  [[nodiscard]] Expected<UpdateSolveInfo> solve_impl(std::span<const double> b,
                                                     std::span<double> x,
                                                     bool transpose);

  std::shared_ptr<const detail::MrhsPlan> m_plan_ {};
  std::int64_t m_generation_ {0};
  Index m_n_ {0};
  Index m_r_ {0};
  Status m_status_ {Status::ok};
  double m_rcond_ {0.0};
  double m_cond_ {0.0};
  LowRankOptions m_opts_ {};
  /// U, V, Z = A^-1 U and (lazily) Y = A^-T V, n x r column major
  std::vector<double> m_u_ {}, m_v_ {}, m_z_ {}, m_y_ {};
  /// C = I + V^T Z: its LU with partial pivoting (row-major r x r, the
  /// pivot rows) and its explicit inverse
  std::array<double,
             static_cast<std::size_t>(k_max_update_rank)
                 * static_cast<std::size_t>(k_max_update_rank)>
      m_lu_ {};
  std::array<double,
             static_cast<std::size_t>(k_max_update_rank)
                 * static_cast<std::size_t>(k_max_update_rank)>
      m_cinv_ {};
  std::array<Index, k_max_update_rank> m_piv_ {};
  /// solve workspace: the base solve and the refinement (n each)
  std::unique_ptr<detail::MrhsLane> m_lane_ {};
  std::vector<double> m_b_ {}, m_r0_ {}, m_den_ {}, m_xp_ {};
};

/// B' = B − Σ b_l a_l a_l^T for the branches `out` (1 to 8: an N-k
/// outage), a_l = e_from − e_to: U = −[b_l a_l], V = [a_l].
[[nodiscard]] Expected<LowRankUpdate> prepare_branch_outage(
    const MultiSolver& b_solver,
    std::span<const DcBranch> out,
    const LowRankOptions& opts = {});

/// `prepare_branch_outage` into `into`, reusing its buffers (no
/// allocation once they are sized: N-1 screening with one update per
/// thread).
[[nodiscard]] Expected<> prepare_branch_outage_into(
    const MultiSolver& b_solver,
    std::span<const DcBranch> out,
    LowRankUpdate& into,
    const LowRankOptions& opts = {});

/// Line outage distribution factors (Wood & Wollenberg, "Power
/// Generation, Operation and Control", ch. 11): lodf(m, l) = Δf_m / f_l
/// for the outage of branch `outaged[l]`, monitored branch
/// `monitored[m]`, from z = B^-1 a_l by selected entries (the ends of
/// the branches only): lodf = b_m a_m^T z / (1 − b_l a_l^T z), −1 for
/// m = l.  `out` is |monitored| x |outaged| column major.  An outage
/// that islands (denominator rcond <= `singular_tol`, the rank-one
/// capacitance) gets a NaN column and islanded[l] = 1; `rcond` (optional,
/// |outaged|) receives |1 − φ_l| / (1 + |b_l| |a_l|^T |z|).
[[nodiscard]] Expected<> lodf(MultiSolver& b_solver,
                              std::span<const DcBranch> branches,
                              std::span<const Index> outaged,
                              std::span<const Index> monitored,
                              std::span<double> out,
                              std::span<std::uint8_t> islanded,
                              std::span<double> rcond = {},
                              double singular_tol = 1e-10);

/// PTDF rows of the monitored branches: ptdf(m, k) = b_m (θ_f − θ_t) for
/// θ = B^-1 e_k, every bus k of B (n columns), by selected entries of
/// B^-1 at the monitored ends.  `out` is |monitored| x n column major.
[[nodiscard]] Expected<> ptdf(MultiSolver& b_solver,
                              std::span<const DcBranch> branches,
                              std::span<const Index> monitored,
                              std::span<double> out);

}  // namespace gtlu
