// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      singular.hpp
 * @brief     Exactly singular matrices with the diagnosis gtlu owes for
 *            them (docs/benchmarks.md, "Singular"; README "Singular
 *            input")
 *
 * Structural cases fail at `analyze` with the structural rank; numerical
 * ones at `factor` (or, with the static-pivot perturbation, with a
 * perturbation count and an inconsistent rhs refused at the solve).  A
 * case is a pure function of (generator, size, seed).
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <gtlu/sparse_lu.hpp>

#include "matrix.hpp"
#include "perturb.hpp"

namespace gtlu_bench
{

/// The singular generators: structural ("empty_row", "empty_col",
/// "structural_deficient"), numerical ("duplicate_row", "duplicate_col",
/// "combination_row", "cancellation", "low_rank"), and the real-world
/// ones gtopt meets ("island_b", "laplacian", "ac_nose", "lp_basis",
/// "dae_loop").  `expect` / `rank` of the result tell the contract.
[[nodiscard]] std::optional<Matrix> make_singular(const std::string& name,
                                                  int size,
                                                  std::uint32_t seed);

[[nodiscard]] const std::vector<std::string>& singular_generators();

struct SingularResult
{
  std::string stage {};  ///< "analyze" | "factor" | "perturbed" | "none"
  gtlu::Status status {gtlu::Status::ok};
  std::string message {};
  std::int32_t perturbations {0};
  bool consistent_ok {false};  ///< consistent b: solved, residual small
  bool inconsistent_refused {false};  ///< inconsistent b: an error
  Verdict v {};
};

/// Run the singular contract on `m` with `opts` (`backend`): a report at
/// analyze (structural) or factor (numerical, naming the column); with
/// the perturbation, a consistent b solves to a small residual and an
/// inconsistent b is refused.  An unreported ok is FAIL.
[[nodiscard]] SingularResult singular_check(const Matrix& m,
                                            gtlu::Backend backend,
                                            const gtlu::Options& opts,
                                            double floor_c = 1e3);

}  // namespace gtlu_bench
