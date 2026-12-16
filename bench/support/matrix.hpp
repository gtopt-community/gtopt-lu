// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      matrix.hpp
 * @brief     Benchmark / test matrices: Matrix Market files and generated
 *            cases, shared by gtlu_bench and gtlu_tests (no JSON)
 */

#pragma once

#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace gtlu_bench
{

struct Entry
{
  gtlu::Index row;
  gtlu::Index col;
  double value;
};

/// One benchmark matrix: its entries (assembly order), the pattern they
/// build and the index metadata (docs/benchmarks.md, "Index").
/// A rectangular m x n matrix (m >= n) by entries: the A of a least-
/// squares case (support/lsq.hpp).
struct Tall
{
  gtlu::Index rows {0};
  gtlu::Index cols {0};
  std::vector<Entry> entries {};
};

struct Matrix
{
  std::string name;
  std::string tier {"T0"};
  std::string family {};
  std::string kind {"literature"};
  std::string variant {"raw"};
  std::vector<std::string> tags {};
  gtlu::Index n {0};
  std::vector<Entry> entries {};
  gtlu::Pattern pattern {};
  gtlu::IndexVector<gtlu::Index> slot {};  ///< entry k -> CSC slot
  /// the structured right-hand side x of family (c), when the case has it
  std::optional<std::vector<double>> x_true {};
  /// a sequence (simplex bases, Newton steps): the later matrices,
  /// refactored in order when their pattern is this one's (else
  /// factored on their own analysis)
  std::vector<Matrix> sequence {};
  std::vector<gtlu::Index> block_pivot_starts {};
  /// a synthetic case (support/synthetic.hpp): its base and transform
  std::string base {};
  std::string transform {};
  double level {0.0};
  std::uint32_t seed {0};
  /// the (eps_A, eps_b) pairs of the perturbation study; empty: the grid
  /// of the tier (support/perturb.hpp)
  std::vector<std::pair<double, double>> noise {};
  /// the option sets of the stability study; empty: all
  std::vector<std::string> only_sets {};
  /// a least-squares case: this matrix is A^T A ("normal_lu") or
  /// [I A; A^T 0] ("augmented_lu") of `tall`
  std::optional<Tall> tall {};
  std::string lsq_route {};
  /// a singular case (support/singular.hpp): "structural" |
  /// "numerical", and its exact rank
  std::string expect {};
  gtlu::Index rank {-1};
  /// the reference κ1 (gallery, Kronecker: exact / quad), NaN if unknown
  double kappa_true {std::numeric_limits<double>::quiet_NaN()};
};

/// Builds `pattern` and `slot` from `entries`.
void finish(Matrix& m);

/// The CSC values of `entries` on `m`'s pattern, the off-diagonal values
/// scaled by `scale`.
void assemble(const Matrix& m,
              const std::vector<Entry>& entries,
              double scale,
              std::vector<double>& values);

/// A square coordinate Matrix Market matrix (real / integer / pattern;
/// general / symmetric / skew-symmetric), compressed ones (.gz, .zst,
/// .xz, .bz2) through the matching `-dc` tool; nullopt + a message on
/// stderr otherwise.  A `pattern` matrix gets values in [-1, 1] and a
/// dominant diagonal.
[[nodiscard]] std::optional<Matrix> read_mtx(const std::filesystem::path& p);

/// The whole text of a file, compressed ones (.gz, .zst, .xz, .bz2)
/// through the matching `-dc` tool; throws when it cannot be read.
[[nodiscard]] std::string read_text(const std::filesystem::path& p);

/// A Matrix Market `array` (dense) vector, nullopt when it is not one.
[[nodiscard]] std::optional<std::vector<double>> read_mtx_vector(
    const std::filesystem::path& p);

/// Every matrix of a file, or of every *.mtx[.gz|.zst|.xz|.bz2] under a
/// directory (sorted).
[[nodiscard]] std::vector<Matrix> load_path(const std::filesystem::path& p);

/// A generated case by name ("grid", "tridiag", "random", "arrow",
/// "ring_jacobian", "saddle", "block_pairs"), sized by `size`;
/// nullopt for an unknown name.
[[nodiscard]] std::optional<Matrix> generate(const std::string& name,
                                             int size,
                                             std::uint32_t seed);

}  // namespace gtlu_bench
