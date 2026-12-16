// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      block_cases.hpp
 * @brief     Block-structured test matrices: three-phase feeders, polar
 *            AC Jacobians, DAE Jacobians, block-angular LP bases, random
 *            block-sparse and block-tridiagonal families
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Shared by the doctest suite and `gtlu_block_bench`.  Every generator
 * is deterministic (splitmix64 seeds, no <random> distributions, whose
 * output differs between standard libraries).
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace gtlu::cases
{

/// A square test matrix: the scalar CSC pattern and values, the block
/// partition (block starts, n_blocks + 1) and, for block-tridiagonal
/// families, `tridiagonal` = the partition is a block-tridiagonal one.
struct Case
{
  std::string name {};
  std::string family {};
  Pattern pattern {};
  std::vector<double> values {};
  std::vector<Index> partition {};
  Index block_size {0};  ///< the common size, 0 when the sizes vary
  bool tridiagonal {false};
};

/// Entries in assembly order (duplicates summed by `make_case`).
struct Triplets
{
  Index n {0};
  std::vector<Index> row {};
  std::vector<Index> col {};
  std::vector<double> val {};
  void add(Index i, Index j, double v)
  {
    row.push_back(i);
    col.push_back(j);
    val.push_back(v);
  }
};

[[nodiscard]] Case make_case(std::string name,
                             std::string family,
                             const Triplets& t,
                             std::vector<Index> partition,
                             bool tridiagonal = false);

/// splitmix64 (Steele, Lea, Flood 2014): uniform doubles in [0, 1).
class Rng
{
public:
  explicit Rng(std::uint64_t seed)
      : m_state_(seed)
  {
  }
  std::uint64_t next() noexcept;
  double uniform() noexcept;  ///< [0, 1)
  double uniform(double lo, double hi) noexcept;
  Index below(Index n) noexcept;  ///< [0, n)

private:
  std::uint64_t m_state_;
};

// ---- general block-sparse families ----

/// The IEEE 13-node test feeder (W. H. Kersting, "Radial distribution
/// test feeders", IEEE PES Winter Meeting 2001; IEEE PES Distribution
/// System Analysis Subcommittee data, line configurations 601-607,
/// spot loads as constant admittances at nominal voltage, the regulator
/// left out, the 633-634 transformer referred to the primary): the
/// three-phase bus admittance matrix Y_abc in real form, one 6 x 6
/// block [[G, -B], [B, G]] per bus pair (rows Re I_abc, Im I_abc;
/// columns Re V_abc, Im V_abc).  A phase a bus does not have gets a unit
/// diagonal (decoupled).  Transcribed from the published tables.
[[nodiscard]] Case ieee13_yabc();

/// A synthetic radial three-phase feeder of `buses` buses with the IEEE
/// 601 / 602 / 606 line configurations, random lengths and loads; a
/// `chain` (each bus fed by the previous one) is block tridiagonal.
[[nodiscard]] Case radial_feeder_yabc(Index buses,
                                      std::uint64_t seed,
                                      bool chain = false);

/// The polar-form Newton Jacobian [[∂P/∂θ, ∂P/∂V], [∂Q/∂θ, ∂Q/∂V]] of a
/// meshed `rows` x `cols` lattice grid with random chords, every bus but
/// the slack (bus 0) a PQ bus, ordered per bus (θ_i, V_i): 2 x 2 blocks.
[[nodiscard]] Case polar_jacobian(Index rows, Index cols, std::uint64_t seed);

/// The implicit-Euler DAE Jacobian [[I − h J_xx, −h J_xy], [J_yx, J_yy]]
/// of machines on a lattice grid: per bus a 2 x 2 block (rectangular
/// current balance [[G, −B], [B, G]]), per machine a dense block of its
/// states (2 classical, 4 one-axis, 6 two-axis, 9 with exciter and
/// governor, after P. W. Sauer and M. A. Pai, Power System Dynamics and
/// Stability, 1998), each machine after its bus: variable block sizes.
[[nodiscard]] Case dae_jacobian(Index rows, Index cols, std::uint64_t seed);

/// A block-angular LP basis: `scenarios` sparse basis blocks of `per`
/// rows (a permuted, nearly triangular structure as simplex bases have)
/// linked by `coupling` rows and columns (first-stage variables and
/// linking constraints), as scenario / SDDP-phase LPs produce.
/// Partitioned in blocks of `b`: its diagonal blocks are mostly singular.
[[nodiscard]] Case block_angular_basis(
    Index scenarios, Index per, Index coupling, Index b, std::uint64_t seed);

/// Random block-sparse: `nb` blocks of `b`, about `degree` off-diagonal
/// blocks per block row (symmetric pattern), block diagonally dominant,
/// then two-sided log-uniform scaling to κ1 ≈ `kappa`.  `singular_pairs`
/// pairs of blocks (k, j) get zero diagonal blocks coupled only to each
/// other by identities: whichever is eliminated first has a singular
/// pivot block, so the block path must fall back.
[[nodiscard]] Case random_block(Index nb,
                                Index b,
                                Index degree,
                                double kappa,
                                Index singular_pairs,
                                std::uint64_t seed);

// ---- block-tridiagonal families ----

/// A DC network on a `grid` x `grid` lattice over `periods` periods
/// with storage at every `stride`-th bus: D_t = [[B, −a E], [a E^T,
/// (1 + r) I]] (angles, storage energy), L_t / U_t couple the energy of
/// consecutive periods.  `kkt`: the KKT system of the multi-period
/// dispatch with a ramp penalty instead (per period [[H, 0, E_g^T],
/// [0, δ I, −B], [E_g, −B, 0]], symmetric indefinite).
[[nodiscard]] Case time_coupled(
    Index periods, Index grid, Index stride, bool kkt, std::uint64_t seed);

/// The all-at-once implicit-Euler system of `dae_jacobian(2, 2, seed)`
/// over a window of `steps` steps: D = M − h J, L = −M (M = I on the
/// states, 0 on the network): block lower bidiagonal.
[[nodiscard]] Case dae_window(Index steps, std::uint64_t seed);

/// A discretised 1-D transport chain (gas pipeline segments: pressure
/// and flow, b = 2; a hydro cascade: volume, turbined and spilled flow,
/// b = 3; any b): implicit upwind advection plus diffusion, dense b x b
/// coupling per segment.
[[nodiscard]] Case transport_chain(Index segments, Index b, std::uint64_t seed);

/// Synthetic block tridiagonal: N blocks of b, D_k random with
/// ‖D_k^-1‖ (‖L_k‖ + ‖U_k‖) ≈ 1 / `dominance` (> 1: block diagonally
/// dominant, < 1: not).  `near_singular_at` >= 1: block row k of the
/// recurrence is built so that its Schur complement S_k = D_k − L_k
/// S_{k−1}^-1 U_{k−1} is ε I (ε = 1e-13 · ‖D_k‖) while A stays well
/// conditioned (the block Thomas recurrence must report it).
[[nodiscard]] Case synthetic_tridiagonal(Index nblocks,
                                         Index b,
                                         double dominance,
                                         Index near_singular_at,
                                         std::uint64_t seed);

// ---- helpers for the checks ----

/// x_true of the accuracy checks: pseudo-random, |x_i| in [0.1, 1]
[[nodiscard]] std::vector<double> x_true(Index n, std::uint64_t seed = 7);

/// y = A x with A in CSC
void multiply(const Case& c,
              const std::vector<double>& x,
              std::vector<double>& y);
/// ‖A‖1
[[nodiscard]] double norm1(const Case& c);

}  // namespace gtlu::cases
