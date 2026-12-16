// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      power_cases.hpp
 * @brief     Literature power-system pencils for the eigensolver tests
 *            and the eigen benchmark
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Each case is the linearised RMS model of a published test system in
 * descriptor (DAE) form, J Δz = λ E Δz with E = diag(1 on the
 * differential unknowns, 0 on the algebraic ones): the pencil a small-
 * signal analysis hands to the shift-invert eigensolver, with nothing
 * eliminated.  The nonlinear residual is written once, templated on the
 * scalar, and J is its exact Jacobian by complex-step differentiation
 * (Squire & Trapp, SIAM Rev. 40 (1998) 110-112,
 * doi:10.1137/S003614459631241X): no hand linearisation to get wrong.
 *
 * - `kundur_two_area`: P. Kundur, *Power System Stability and Control*,
 *   McGraw-Hill, 1994, Example 12.6 (pp. 813-816; the system of Klein,
 *   Rogers & Kundur, IEEE Trans. Power Syst. 6 (1991) 914-921,
 *   doi:10.1109/59.119229): four 900 MVA machines with the detailed
 *   model of Kundur §12.5 (field, one d-axis and two q-axis damper
 *   circuits, saturation, stator transients and the speed in the stator
 *   voltages neglected), constant field voltage (manual excitation), no
 *   governors, loads with constant-current active and constant-impedance
 *   reactive parts, 60 Hz.
 * - `wscc_nine_bus`: P. M. Anderson & A. A. Fouad, *Power System Control
 *   and Stability*, 2nd ed., IEEE Press / Wiley, 2003, Example 2.6
 *   (the WSCC 3-machine, 9-bus system): classical machines (E' behind
 *   X'd, D = 0), constant-impedance loads.  Its Kron-reduced ODE
 *   (`wscc_nine_bus_kron_modes`) is an independent check.
 */

#pragma once

#include <complex>
#include <string>
#include <vector>

#include <gtlu/eigs.hpp>

namespace gtlu::test
{

struct PencilCase
{
  std::string name {};
  SparseMatrix j {};
  SparseMatrix e {};
  /// Names of the unknowns ("G1.delta", "B7.vr", ...).
  std::vector<std::string> unknowns {};
  std::vector<bool> differential {};
  /// Rotor-angle and rotor-speed unknowns, per machine.
  std::vector<int> delta {};
  std::vector<int> omega {};
  /// Bus admittance matrix (system base), n_bus x n_bus column-major,
  /// and the bus voltages of the operating point.
  std::vector<std::complex<double>> ybus {};
  std::vector<std::complex<double>> v {};
  int n_bus {0};
  /// Branches (from, to, series x) for the graph / DC-B tests.
  struct Branch
  {
    int from;
    int to;
    double r;
    double x;
  };
  std::vector<Branch> branches {};
  /// Largest power-flow mismatch and initial-state residual reached.
  double init_residual {0.0};
};

enum class KundurSaturation : unsigned char
{
  none,
  /// Ksd = Ksq = ψat / (ψat + ψI) (one saturation factor, both axes)
  equal,
  /// Kundur §3.8.3, round rotor: the q-axis ψI scaled by Xq / Xd
  round_rotor,
};

struct KundurOptions
{
  KundurSaturation saturation {KundurSaturation::equal};
  /// true: Example 12.6 loads (P constant current, Q constant
  /// impedance); false: both constant impedance.
  bool ex12_6_loads {true};
  /// Standard -> fundamental parameters: false the classical expressions
  /// (Kundur §4.2.3, resistances neglected in the inductance relations),
  /// true the exact time-constant definitions (§4.2.2, IEEE Std 115).
  bool exact_parameters {false};
};

/// The Kundur two-area pencil (62 unknowns: 10 per machine + Vr, Vi of 11
/// buses, 24 differential).
[[nodiscard]] PencilCase kundur_two_area(const KundurOptions& opts = {});

/// `copies` identical copies of `base` in a chain, bus `tie_bus`
/// (0-based) of copy c tied to the same bus of copy c+1 by a reactance
/// `x_tie`.  The copies share one operating point, so the ties carry no
/// flow and the equilibrium is unchanged; the linearisation gains the
/// tie admittances, which split the repeated eigenvalues into
/// inter-system modes.  A scalable descriptor pencil for the benchmark.
[[nodiscard]] PencilCase tile_pencil(const PencilCase& base,
                                     int copies,
                                     int tie_bus,
                                     double x_tie);

/// The WSCC 9-bus classical pencil (24 unknowns, 6 differential).
[[nodiscard]] PencilCase wscc_nine_bus();

/// The oscillatory modes λ = ±j sqrt(μ) of the Kron-reduced classical
/// model M δ'' = −K δ (K = ∂Pe/∂δ at the operating point, M = 2H/ω0):
/// the two non-zero μ, sorted, as Im λ [rad/s].
[[nodiscard]] std::vector<double> wscc_nine_bus_kron_modes();

/// The state matrix A_s = J_xx − J_xy J_yy^{-1} J_yx (dense, the
/// reference only: the sparse solvers never form it), column-major, of
/// size n_diff.
[[nodiscard]] std::vector<double> dense_state_matrix(const PencilCase& c,
                                                     int& n_diff);

/// Graph Laplacian of the branch graph (unit weights, or 1/x).
[[nodiscard]] SparseMatrix graph_laplacian(const PencilCase& c,
                                           bool susceptance_weights);

/// The DC power-flow B matrix (1/x weights) with row / column `slack`
/// removed (symmetric positive definite for a connected network).
[[nodiscard]] SparseMatrix dc_b_matrix(const PencilCase& c, int slack);

}  // namespace gtlu::test
