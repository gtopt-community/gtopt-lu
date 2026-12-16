// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      random_gen.hpp
 * @brief     Random sparse matrices generated on the fly from
 *            (generator, parameters, seed) (docs/benchmarks.md, "Random")
 *
 * Generators:
 * - "er": Erdős–Rényi pattern, n, average degree d, values uniform /
 *   normal / loguniform (1e-6..1e6, a scaling stress), with a dominant
 *   diagonal (diag = 1) or none (diag = 0: the singular family);
 * - "geometric", "smallworld" (Watts–Strogatz), "radial" (a tree plus a
 *   few loops, distribution-like): power-grid-like graphs, as a grounded
 *   Laplacian ("laplacian"), a DC B ("b", bus 0 the reference) or a 2x2-
 *   block Jacobian ("jacobian");
 * - "dd" strictly diagonally dominant, "spd", "indefinite" (symmetric,
 *   inertia p positive / n − p negative exactly, by Gershgorin), and
 *   "nonnormal" (U Σ V^T, U and V products of random Givens rotations, Σ
 *   log-spaced: κ2 exactly `kappa`);
 * - "lpbasis": a random sparse A with slack identity columns and a random
 *   basis selection (simplex B).
 * Nothing is stored: a case is a pure function of its parameters.
 */

#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>

#include "matrix.hpp"

namespace gtlu_bench
{

/// Parameters by name: n, d, values ("uniform" | "normal" | "loguniform"
/// as 0 / 1 / 2), diag, form (0 laplacian, 1 b, 2 jacobian), beta, loops,
/// p (inertia), kappa.  Missing ones take documented defaults.
using RandomParams = std::map<std::string, double>;

[[nodiscard]] std::optional<Matrix> make_random(const std::string& generator,
                                                const RandomParams& params,
                                                std::uint32_t seed);

}  // namespace gtlu_bench
