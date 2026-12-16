// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      synthetic.hpp
 * @brief     Synthetic cases made on the fly from a base matrix: noise,
 *            drift, bad scaling, near-singularity, pivot-hostile diagonals
 *            and pattern perturbation (docs/benchmarks.md, "Synthetic")
 *
 * Nothing is stored: a case is a pure function of (base matrix,
 * transform, level, seed); the random stream is seeded from all four.
 * Shared by gtlu_bench (the suite index) and gtlu_tests
 * (test_synthetic.cpp).
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

#include "matrix.hpp"

namespace gtlu_bench
{

enum class Transform : std::uint8_t
{
  /// a_ij *= 1 + level·u, u ~ U(-1, 1): same pattern (refactor)
  values_noise,
  /// the base, then a sequence of 10 refactors whose values follow a
  /// random walk a_ij *= 1 + level·u per step (Newton / simplex updates)
  drift,
  /// rows and columns scaled by 10^U(-level, level)
  bad_scaling,
  /// column j := column k + level · column j (k != j): rank deficient
  /// up to level, κ ~ 1 / level
  near_singular_col,
  /// the same on a row
  near_singular_row,
  /// about 5 % of the diagonal entries (at least one) times `level`:
  /// the static order breaks, the threshold fallback / 2x2 blocks must
  /// engage
  pivot_hostile,
  /// k = max(1, level · nnz) new off-diagonal entries, values 1e-3 ·
  /// mean |a| · u: analyze, fill and ordering see a new pattern
  pattern_perturbation,
  /// the base matrix; its perturbation study runs the rhs noise
  /// (eps_A, eps_b) = (0, level) (support/perturb.hpp)
  rhs_noise,
  /// the base matrix; perturbation study (eps_A, eps_b) = (level,
  /// level_b): A and b noisy together
  values_rhs_noise,
  /// least squares on a tall A (base rows + ceil(level·n) scaled copies):
  /// the matrix is A^T A (support/lsq.hpp)
  lsq_normal_lu,
  /// the same A, the matrix [I A; A^T 0]
  lsq_augmented_lu,
};

[[nodiscard]] std::string_view transform_name(Transform t) noexcept;
[[nodiscard]] std::optional<Transform> parse_transform(
    std::string_view name) noexcept;

/// The synthetic case of `base`; deterministic in (base.name, t, level,
/// level_b, seed).  name = "<base>~<transform>:<level>:<seed>", family
/// "synthetic:<base family>".  `level_b`: values_rhs_noise only.
[[nodiscard]] Matrix make_synthetic(const Matrix& base,
                                    Transform t,
                                    double level,
                                    std::uint32_t seed,
                                    double level_b = 0.0);

}  // namespace gtlu_bench
