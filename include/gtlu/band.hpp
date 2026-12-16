// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      band.hpp
 * @brief     Banded matrices: bandwidth / profile, bandwidth-reducing
 *            orderings (RCM, Sloan), band LU, band Cholesky and a
 *            router between the band solver and the sparse LU
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * A matrix is banded with lower / upper bandwidths (kl, ku) when
 * a_ij = 0 for i − j > kl and j − i > ku.  Dense band storage keeps the
 * n·(kl + ku + 1) cells of the band and nothing else; Gaussian
 * elimination never fills outside it (without pivoting) or outside
 * (kl, kl + ku) (with row interchanges), so the factor needs no
 * symbolic analysis, no indirect addressing and no allocation, and its
 * inner loop is a contiguous axpy.  Power-system matrices become banded
 * after a bandwidth-reducing ordering when the network is a chain: a
 * radial feeder, a long transmission corridor (the Chilean north–south
 * system), a hydro cascade, a gas pipeline, a 1-D thermal model, a DAE
 * Jacobian ordered bus by bus.
 *
 * Contents (all written from the literature, no library code copied):
 *
 * - `band_profile`: bandwidths, envelope (profile) and band density of
 *   a pattern, optionally under a symmetric permutation.
 * - `rcm_order`: reverse Cuthill–McKee (Cuthill & McKee 1969; George
 *   1971 reversal; pseudo-peripheral start node by George & Liu 1979)
 *   on the pattern of A + Aᵀ.  `sloan_order`: Sloan's profile /
 *   wavefront reduction (Sloan 1986, in the formulation of Kumfert &
 *   Pothen 1997).  `permute_symmetric`: P A Pᵀ with the CSC slot map.
 * - `BandLU<T>`: band Gaussian elimination, with partial pivoting
 *   (the upper bandwidth of U grows to kl + ku, Golub & Van Loan,
 *   *Matrix Computations*, 4th ed., §4.3.5) or without (§4.3.2, for
 *   diagonally dominant / SPD bands; an element-growth check guards
 *   it).  `BandCholesky<T>`: L Lᴴ of a Hermitian positive definite band
 *   (§4.3.3 / Algorithm 4.3.5, outer-product form).  Both for double and
 *   std::complex<double>, with solves by A and Aᵀ and a Hager–Higham
 *   1-norm condition estimate.
 * - `analyze_band` / `BandNumeric`: the router.  It measures the band of
 *   a pattern after the chosen ordering and, under `BandRouting`, sends
 *   narrow, dense bands to the band solver and the rest to gtlu's sparse
 *   LU.  The analysis (`BandSymbolic`) is immutable and shared between
 *   threads; each thread factors in its own `BandNumeric`.
 *
 * Cost model and allocation contract: `BandLU::create` /
 * `BandCholesky::create` and the `BandNumeric` constructor allocate
 * every buffer (factors, the copy of A, the pivots, the condest and
 * residual workspace); `factor`, `solve`, `solve_transpose`, `condest`
 * and `backward_error` allocate nothing.  The sparse engine of the
 * router keeps the allocation behaviour of `gtlu::Numeric`.
 *
 * References
 * - E. Cuthill, J. McKee, "Reducing the bandwidth of sparse symmetric
 *   matrices", Proc. 24th ACM National Conference, 1969, 157–172.
 * - A. George, "Computer implementation of the finite element method",
 *   PhD thesis, Stanford, 1971 (the reversal of Cuthill–McKee).
 * - A. George, J. W. H. Liu, "An implementation of a pseudoperipheral
 *   node finder", ACM TOMS 5(3), 1979, 284–295; and *Computer Solution
 *   of Large Sparse Positive Definite Systems*, Prentice-Hall, 1981,
 *   ch. 4.
 * - S. W. Sloan, "An algorithm for profile and wavefront reduction of
 *   sparse matrices", Int. J. Numer. Meth. Eng. 23, 1986, 239–251.
 * - G. Kumfert, A. Pothen, "Two improved algorithms for envelope and
 *   wavefront reduction", BIT 37(3), 1997, 559–590.
 * - G. H. Golub, C. F. Van Loan, *Matrix Computations*, 4th ed., Johns
 *   Hopkins, 2013, §4.3 (banded systems).
 * - N. J. Higham, "FORTRAN codes for estimating the one-norm of a real
 *   or complex matrix", ACM TOMS 14(4), 1988, 381–396.
 */

#pragma once

#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <gtlu/index_type.hpp>
#include <gtlu/index_vector.hpp>
#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

// --------------------------------------------------------------------
// Band structure of a pattern
// --------------------------------------------------------------------

/// Bandwidths and envelope of an n x n pattern.
struct BandProfile
{
  Index n {0};
  Index nnz {0};
  /// lower bandwidth: max(i − j) over the entries, 0 when none below
  Index kl {0};
  /// upper bandwidth: max(j − i) over the entries
  Index ku {0};
  /// sum over rows i of (i − first column of row i), the first column
  /// taken among j <= i (the lower envelope, George & Liu §4.2)
  std::int64_t lower_profile {0};
  /// sum over columns j of (j − first row of column j), i <= j
  std::int64_t upper_profile {0};

  /// The cells of the band, n·(kl + ku + 1) minus the corners.
  [[nodiscard]] std::int64_t band_cells() const noexcept;
  /// nnz / band_cells (1 for a full band, 0 for an empty matrix).
  [[nodiscard]] double band_density() const noexcept;
  /// lower + upper envelope.
  [[nodiscard]] std::int64_t profile() const noexcept
  {
    return lower_profile + upper_profile;
  }
  [[nodiscard]] bool operator==(const BandProfile&) const = default;
};

/// The band of `p` as given.  O(n + nnz).  A malformed pattern (see
/// `Pattern`) gives a zero profile with n = -1.
[[nodiscard]] BandProfile band_profile(const Pattern& p);
/// The band of P A Pᵀ, `perm[new] = old` (a permutation of [0, n)),
/// without forming it.  n = -1 when `perm` is not a permutation.
[[nodiscard]] BandProfile band_profile(const Pattern& p,
                                       ISpan<const Index> perm);

/// The bandwidth-reducing ordering of the router.
enum class BandOrdering : std::uint8_t
{
  natural,  ///< the caller's order
  rcm,  ///< reverse Cuthill–McKee (bandwidth); default
  sloan,  ///< Sloan (profile / wavefront)
};

[[nodiscard]] std::string_view band_ordering_name(BandOrdering o) noexcept;
[[nodiscard]] std::optional<BandOrdering> parse_band_ordering(
    std::string_view name) noexcept;

/// Reverse Cuthill–McKee order of the graph of A + Aᵀ (the diagonal and
/// the values ignored): `perm[new] = old`.  Every connected component is
/// numbered from a pseudo-peripheral node (George–Liu), breadth first,
/// the neighbours of a node in increasing degree (ties: increasing
/// index), and the whole sequence reversed.  Deterministic.
/// O(nnz log Δ) (Δ the largest degree).  Empty for a malformed pattern.
[[nodiscard]] IndexVector<Index> rcm_order(const Pattern& p);

/// Sloan's order of the graph of A + Aᵀ (`perm[new] = old`): per
/// component, from one end of a pseudo-diameter towards the other, the
/// next node the one of largest priority
/// P(i) = w_dist · dist(i, end) − w_degree · incr(i), incr(i) the growth
/// of the wavefront if i were numbered next.  Defaults w_degree = 2,
/// w_dist = 1 (Sloan 1986).  Reduces the profile and the wavefront more
/// than RCM, the bandwidth usually less.  Empty for a malformed pattern
/// or a non-positive weight.
[[nodiscard]] IndexVector<Index> sloan_order(const Pattern& p,
                                             double w_degree = 2.0,
                                             double w_dist = 1.0);

/// `natural` (the identity), `rcm` or `sloan`.
[[nodiscard]] IndexVector<Index> band_order(const Pattern& p,
                                            BandOrdering ordering);

/// P A Pᵀ of a pattern and where every value goes.
struct PermutedPattern
{
  /// the pattern of B = P A Pᵀ: b_ij = a_{perm[i], perm[j]}
  Pattern pattern {};
  /// `slot[q]` = the CSC slot in `pattern` of the q-th CSC slot of A
  IndexVector<Index> slot {};
};

/// P A Pᵀ, `perm[new] = old`.  An empty result (n = 0, empty col_ptr)
/// for a malformed pattern or a `perm` that is not a permutation.
[[nodiscard]] PermutedPattern permute_symmetric(const Pattern& p,
                                                ISpan<const Index> perm);

// --------------------------------------------------------------------
// Dense band factorisations
// --------------------------------------------------------------------

/// The scalars of the band kernels.
template<class T>
concept BandScalar =
    std::same_as<T, double> || std::same_as<T, std::complex<double>>;

/// Row interchanges of `BandLU`.
enum class BandPivoting : std::uint8_t
{
  /// partial pivoting: the largest |a_ik| of the kl rows below the
  /// diagonal; U gets upper bandwidth kl + ku.  Default.
  partial,
  /// none: the diagonal is the pivot (diagonally dominant, SPD or
  /// otherwise safe bands); U keeps bandwidth ku and the storage is
  /// n·(kl + ku + 1) instead of n·(2 kl + ku + 1).  Unstable on a
  /// pivot-hostile band: the growth check (`growth_limit`) reports it.
  none,
};

[[nodiscard]] std::string_view band_pivoting_name(BandPivoting p) noexcept;
[[nodiscard]] std::optional<BandPivoting> parse_band_pivoting(
    std::string_view name) noexcept;

struct BandLuOptions
{
  BandPivoting pivoting {BandPivoting::partial};
  /// A pivot fails with `tiny_pivot` when |d_k| <= pivot_tolerance ·
  /// max|A| (exactly 0: `singular`).  Finite, >= 0; 0 (default) fails
  /// only an exact zero (with partial pivoting: a zero column below the
  /// diagonal).
  double pivot_tolerance {0.0};
  /// Element growth: the factor fails with `growth` when max|U| >
  /// growth_limit · max|A|.  0 = off; otherwise >= 1.  Partial pivoting
  /// bounds the growth of a band by 2^(2 kl + ku − 1) (Bohte 1975), so
  /// the check matters for `none`.
  double growth_limit {1e8};
  [[nodiscard]] bool operator==(const BandLuOptions&) const = default;
};

/// Counters of one band factorisation object.
struct BandStats
{
  std::int32_t factors {0};
  std::int32_t solves {0};  ///< A and Aᵀ solves, condest included
  /// max|U| / max|A| of the last factor (-1 before one); for Cholesky
  /// max|L|² / max|A| (<= 1 in exact arithmetic).
  double last_growth {-1.0};
  /// min_k |d_k| / max_k |d_k| of the last successful factor, -1 none.
  double last_pivot_ratio {-1.0};
  /// rows interchanged by the last factor (partial pivoting).
  Index last_interchanges {0};
  /// the last `condest`, -1 none.
  double last_condest {-1.0};
};

/// Band LU of an n x n matrix with bandwidths (kl, ku), P A = L U in the
/// Gauss-transform form of Golub & Van Loan (L kept as the multipliers of
/// each step, the interchanges applied in order).  Storage: column-major
/// band, the original matrix in `a()` (ld = kl + ku + 1,
/// a_ij at a()[(ku + i − j) + j·ld]) and the factors in their own array
/// (ld = 2 kl + ku + 1 with pivoting), so `factor` may run again on new
/// values and the residual / condest read A.  One object per thread.
template<BandScalar T>
class BandLU
{
public:
  using value_type = T;

  /// Allocates every buffer.  `invalid` for n < 0, kl or ku < 0, kl or
  /// ku >= max(n, 1), or bad options.  The matrix starts at zero.
  [[nodiscard]] static Expected<BandLU> create(Index n,
                                               Index kl,
                                               Index ku,
                                               const BandLuOptions& opts = {});

  [[nodiscard]] Index n() const noexcept { return m_n_; }
  [[nodiscard]] Index kl() const noexcept { return m_kl_; }
  [[nodiscard]] Index ku() const noexcept { return m_ku_; }
  /// The upper bandwidth of U: ku, or kl + ku with partial pivoting.
  [[nodiscard]] Index ku_factor() const noexcept { return m_kuf_; }
  [[nodiscard]] const BandLuOptions& options() const noexcept
  {
    return m_opts_;
  }

  /// The original band, column-major, leading dimension kl + ku + 1.
  /// Write the values here (or with `set` / `add`); `factor` reads them.
  [[nodiscard]] std::span<T> a() noexcept { return m_a_; }
  [[nodiscard]] std::span<const T> a() const noexcept { return m_a_; }
  /// The offset of a_ij in `a()`, or nullopt outside the band.
  [[nodiscard]] std::optional<std::size_t> offset(Index i,
                                                  Index j) const noexcept;
  /// a_ij = v / a_ij += v; false (nothing written) outside the band.
  bool set(Index i, Index j, T v) noexcept;
  bool add(Index i, Index j, T v) noexcept;
  /// Every a_ij = 0.
  void clear() noexcept;

  /// Factor the matrix in `a()`.  `singular` (a zero pivot column /
  /// pivot), `tiny_pivot`, `growth`, `invalid_value` (a NaN / Inf in A);
  /// `Error::col` = the column.  No allocation.
  [[nodiscard]] Expected<> factor();
  /// Solve A x = b (Aᵀ x = b) in place on the last successful factor.
  /// `invalid` before one or for a wrong size.  No allocation.
  [[nodiscard]] Expected<> solve(std::span<T> b);
  [[nodiscard]] Expected<> solve_transpose(std::span<T> b);
  /// Hager–Higham estimate of κ1(A) = ‖A‖1 ‖A⁻¹‖1 on the last factor
  /// (Higham 1988; complex: the complex variant with sign z/|z| and
  /// A⁻ᴴ).  No allocation.
  [[nodiscard]] Expected<double> condest();

  /// y = A x (y = Aᵀ x) with the original values.  Sizes unchecked.
  void multiply(std::span<const T> x,
                std::span<T> y,
                bool transpose = false) const noexcept;
  /// Componentwise backward error of x for A x = b (Oettli–Prager), as
  /// `gtlu::backward_error`; nullopt on a size mismatch.  No allocation.
  [[nodiscard]] std::optional<double> backward_error(std::span<const T> x,
                                                     std::span<const T> b,
                                                     bool transpose = false);

  [[nodiscard]] bool factored() const noexcept { return m_factored_; }
  [[nodiscard]] const BandStats& stats() const noexcept { return m_stats_; }
  /// Row interchanged with row k at step k (k itself: none).
  [[nodiscard]] std::span<const Index> pivots() const noexcept
  {
    return m_piv_;
  }
  /// Bytes of every buffer.
  [[nodiscard]] std::size_t memory_bytes() const noexcept;

private:
  BandLU() = default;
  void forward(std::span<T> b) const noexcept;  ///< L, interchanges
  void backward(std::span<T> b) const noexcept;  ///< U
  void solve_t_raw(std::span<T> b) const noexcept;  ///< Uᵀ then Lᵀ

  Index m_n_ {0};
  Index m_kl_ {0};
  Index m_ku_ {0};
  Index m_kuf_ {0};
  std::size_t m_lda_ {1};  ///< kl + ku + 1
  std::size_t m_ldf_ {1};  ///< kl + kuf + 1
  BandLuOptions m_opts_ {};
  std::vector<T> m_a_ {};
  std::vector<T> m_f_ {};
  std::vector<Index> m_piv_ {};
  std::vector<T> m_w0_ {}, m_w1_ {}, m_w2_ {};  ///< condest / berr
  bool m_factored_ {false};
  BandStats m_stats_ {};
};

/// Options of `BandCholesky`.
struct BandCholeskyOptions
{
  /// A pivot fails with `tiny_pivot` when d_k <= pivot_tolerance ·
  /// max_k |a_kk| (d_k the reduced diagonal before its square root);
  /// d_k <= 0 always fails (not positive definite).  Finite, >= 0.
  double pivot_tolerance {0.0};
  [[nodiscard]] bool operator==(const BandCholeskyOptions&) const = default;
};

/// L Lᴴ of a Hermitian (real: symmetric) positive definite band of
/// half-bandwidth kd.  Only the lower band is stored and read: a_ij,
/// 0 <= i − j <= kd, at a()[(i − j) + j·(kd + 1)].  The diagonal of a
/// complex A must be real (its imaginary part is ignored).
template<BandScalar T>
class BandCholesky
{
public:
  using value_type = T;

  /// `invalid` for n < 0, kd < 0, kd >= max(n, 1) or bad options.
  [[nodiscard]] static Expected<BandCholesky> create(
      Index n, Index kd, const BandCholeskyOptions& opts = {});

  [[nodiscard]] Index n() const noexcept { return m_n_; }
  [[nodiscard]] Index kd() const noexcept { return m_kd_; }
  [[nodiscard]] std::span<T> a() noexcept { return m_a_; }
  [[nodiscard]] std::span<const T> a() const noexcept { return m_a_; }
  /// The offset of a_ij (i >= j) in `a()`; nullopt above the diagonal or
  /// outside the band.
  [[nodiscard]] std::optional<std::size_t> offset(Index i,
                                                  Index j) const noexcept;
  bool set(Index i, Index j, T v) noexcept;
  bool add(Index i, Index j, T v) noexcept;
  void clear() noexcept;

  /// `tiny_pivot` (not positive definite: Error::col = the column),
  /// `invalid_value` (NaN / Inf).  No allocation.
  [[nodiscard]] Expected<> factor();
  [[nodiscard]] Expected<> solve(std::span<T> b);
  [[nodiscard]] Expected<> solve_transpose(std::span<T> b);
  [[nodiscard]] Expected<double> condest();
  void multiply(std::span<const T> x,
                std::span<T> y,
                bool transpose = false) const noexcept;
  [[nodiscard]] std::optional<double> backward_error(std::span<const T> x,
                                                     std::span<const T> b,
                                                     bool transpose = false);

  [[nodiscard]] bool factored() const noexcept { return m_factored_; }
  [[nodiscard]] const BandStats& stats() const noexcept { return m_stats_; }
  [[nodiscard]] std::size_t memory_bytes() const noexcept;

private:
  BandCholesky() = default;
  void solve_raw(std::span<T> b) const noexcept;

  Index m_n_ {0};
  Index m_kd_ {0};
  std::size_t m_ld_ {1};
  BandCholeskyOptions m_opts_ {};
  std::vector<T> m_a_ {};
  std::vector<T> m_l_ {};
  std::vector<T> m_w0_ {}, m_w1_ {}, m_w2_ {};
  bool m_factored_ {false};
  BandStats m_stats_ {};
};

extern template class BandLU<double>;
extern template class BandLU<std::complex<double>>;
extern template class BandCholesky<double>;
extern template class BandCholesky<std::complex<double>>;

// --------------------------------------------------------------------
// Router: band solver or sparse LU
// --------------------------------------------------------------------

/// Which engine `analyze_band` takes.
enum class BandRouting : std::uint8_t
{
  off,  ///< always gtlu's sparse LU on A (`BandOptions::sparse`)
  /// by the band of the ordered pattern (without its border):
  /// - `band_lu` / `band_cholesky` for a wide, dense band: `min_band`
  ///   <= kl + ku + 1 <= `max_band` and band density >= `min_density`;
  /// - else `sparse_ordered` when the envelope of P A Pᵀ is small,
  ///   n + profile <= `max_envelope_ratio` · nnz(A) (the fill of a
  ///   static-order LU stays inside the envelope: George & Liu §4.2);
  /// - else `sparse`.
  /// Default.
  automatic,
  always,  ///< the band engine, whatever the band
};

[[nodiscard]] std::string_view band_routing_name(BandRouting r) noexcept;
[[nodiscard]] std::optional<BandRouting> parse_band_routing(
    std::string_view name) noexcept;

/// The engine `analyze_band` chose.
enum class BandEngine : std::uint8_t
{
  band_lu,  ///< dense band LU of P A Pᵀ (+ the border)
  band_cholesky,  ///< dense band Cholesky of P A Pᵀ (+ the border)
  sparse,  ///< gtlu's sparse LU on A (`BandOptions::sparse`)
  /// gtlu's sparse LU on P A Pᵀ in the static order (pivots on the
  /// diagonal of the band ordering, fill inside the envelope), with the
  /// threshold fallback for a pivot that fails (`ordering` and
  /// `threshold_u` of `BandOptions::sparse`)
  sparse_ordered,
};

[[nodiscard]] std::string_view band_engine_name(BandEngine e) noexcept;

struct BandOptions
{
  BandRouting routing {BandRouting::automatic};
  BandOrdering ordering {BandOrdering::rcm};
  /// The caller declares A symmetric positive definite: the band engine
  /// is `BandCholesky` on the lower band of P A Pᵀ (the pattern must be
  /// structurally symmetric, `invalid` otherwise; the values are not
  /// checked).  The upper triangle is not read.
  bool spd {false};
  BandLuOptions lu {};
  BandCholeskyOptions cholesky {};
  /// `automatic`: the band engine takes bands with `min_band` <= kl +
  /// ku + 1 <= `max_band` and band density >= `min_density`.  Set from
  /// the crossover bench (`gtlu_band_bench --crossover`, README): the
  /// sparse LU in the band order (`sparse_ordered`) is as fast as or
  /// faster than the dense band LU with partial pivoting on narrow bands
  /// and on bands that are not nearly full (it skips the zeros and the
  /// pivoting fill of U); the dense band LU wins on wide, full bands.
  /// The pattern does not tell whether pivoting will be needed, so the
  /// threshold is where the band LU is not slower on matrices that need
  /// pivoting either; below it the band LU wins only when the matrix
  /// happens to need none.  `max_band` bounds the band array,
  /// n·(2 kl + ku + 1) cells.
  Index min_band {193};
  Index max_band {1024};
  double min_density {0.90};
  /// `automatic` with `spd`: the band Cholesky's own thresholds (it
  /// needs no pivoting, so no matrix of the pattern pays for the
  /// pivoting fill of the band LU): kl + ku + 1 >= `cholesky_min_band`
  /// (and <= `max_band`) and band density >= `cholesky_min_density`.
  /// From the SPD crossover (`gtlu_band_bench --crossover-spd`): on
  /// full bands the band Cholesky is faster than the sparse LU in the
  /// band order from about w = 16 per side, clearly beyond the noise;
  /// on bands of density ~0.3 the outcome alternates up to w ~ 192.
  Index cholesky_min_band {33};
  double cholesky_min_density {0.90};
  /// `automatic`: the largest envelope (n + profile of P A Pᵀ) per
  /// nonzero of A for `sparse_ordered`; beyond it `sparse` (minimum
  /// degree) fills less.  0 = never `sparse_ordered`.
  double max_envelope_ratio {8.0};
  /// Bordered band: up to `max_border` unknowns whose degree in the
  /// graph of A + Aᵀ exceeds `border_min_degree` (0 = automatic,
  /// max(32, 4·sqrt(n))) are taken out of the ordering and numbered
  /// last, the rest ordered and banded.  The band engine then factors
  /// the band block B and the dense Schur complement S = E − D B⁻¹ C of
  /// the border (block elimination, Golub & Van Loan §3.2.11 / §4.5):
  /// one dense column, a slack / reference unknown coupled to every bus
  /// of an AC Jacobian, no longer spoils the band.  B must be
  /// nonsingular (a factor fails otherwise).  0 = no border.
  Index max_border {8};
  Index border_min_degree {0};
  /// The sparse engine's options (backend builtin).
  Options sparse {
      .pivoting = Pivoting::threshold,
  };
  [[nodiscard]] bool operator==(const BandOptions&) const = default;
};

/// The immutable, shareable analysis of `analyze_band`.
class BandSymbolic
{
  /// Only `analyze_band` builds one (passkey).
  struct Key
  {
    explicit Key() = default;
  };

public:
  explicit BandSymbolic(Key /*key*/) {}

  /// Where a CSC value of A goes in the band engines.
  enum class Slot : std::uint8_t
  {
    band,  ///< the band array of B
    border_col,  ///< C, column-major (nb x m)
    border_row,  ///< D, row-major (m x nb)
    border_corner,  ///< E, row-major (m x m)
    skip,  ///< the upper triangle under Cholesky
  };

  [[nodiscard]] BandEngine engine() const noexcept { return m_engine_; }
  [[nodiscard]] const Pattern& pattern() const noexcept { return m_pattern_; }
  [[nodiscard]] const BandOptions& options() const noexcept { return m_opts_; }
  /// `perm[new] = old` of the ordering (identity for `natural`), the
  /// border last.
  [[nodiscard]] const IndexVector<Index>& perm() const noexcept
  {
    return m_perm_;
  }
  /// The band of A as given, and of the leading (n − border) block of
  /// P A Pᵀ: the band the engine factors.
  [[nodiscard]] const BandProfile& before() const noexcept { return m_before_; }
  [[nodiscard]] const BandProfile& after() const noexcept { return m_after_; }
  /// The border size m (0: a plain band).
  [[nodiscard]] Index border() const noexcept { return m_border_; }
  /// Band engines: per CSC value of A, its destination and offset.
  [[nodiscard]] const std::vector<Slot>& value_slots() const noexcept
  {
    return m_slot_;
  }
  [[nodiscard]] const std::vector<std::size_t>& value_offsets() const noexcept
  {
    return m_offset_;
  }
  /// The sparse engines' analysis (null for the band engines);
  /// `sparse_ordered`: of P A Pᵀ, `value_offsets()` then maps every CSC
  /// slot of A to its slot in P A Pᵀ.
  [[nodiscard]] const SymbolicPtr& sparse() const noexcept { return m_sparse_; }

private:
  friend Expected<std::shared_ptr<const BandSymbolic>> analyze_band(
      const Pattern& pattern, const BandOptions& opts);

  BandEngine m_engine_ {BandEngine::sparse};
  Pattern m_pattern_ {};
  BandOptions m_opts_ {};
  IndexVector<Index> m_perm_ {};
  BandProfile m_before_ {};
  BandProfile m_after_ {};
  Index m_border_ {0};
  std::vector<Slot> m_slot_ {};
  std::vector<std::size_t> m_offset_ {};
  SymbolicPtr m_sparse_ {};
};

using BandSymbolicPtr = std::shared_ptr<const BandSymbolic>;

/// Order `pattern`, measure its band and choose the engine (see
/// `BandRouting`).  `invalid` for a malformed pattern or options
/// (max_band, min_band or cholesky_min_band < 1, min_density or
/// cholesky_min_density not in [0, 1], max_border or
/// border_min_degree < 0, bad band / sparse options, `spd` with a
/// structurally unsymmetric pattern).
[[nodiscard]] Expected<BandSymbolicPtr> analyze_band(
    const Pattern& pattern, const BandOptions& opts = {});

/// The per-thread factors of one `BandSymbolic`: values in A's CSC
/// order, right-hand sides in A's order (the permutation is applied
/// inside).
class BandNumeric
{
public:
  /// Allocates every buffer of the band engine (and the sparse
  /// `Numeric`).  A null `symbolic` gives an object whose calls return
  /// `invalid`.
  explicit BandNumeric(BandSymbolicPtr symbolic);

  [[nodiscard]] Expected<> factor(std::span<const double> values);
  [[nodiscard]] Expected<> solve(std::span<double> rhs);
  [[nodiscard]] Expected<> solve_transpose(std::span<double> rhs);
  /// κ1(A) estimate on the last factor (band engines: Hager–Higham on
  /// the bordered solves, no allocation; sparse: `Numeric::condest`).
  [[nodiscard]] Expected<double> condest(std::span<const double> values);

  [[nodiscard]] BandEngine engine() const noexcept;
  [[nodiscard]] bool factored() const noexcept { return m_factored_; }
  [[nodiscard]] const BandSymbolicPtr& symbolic() const noexcept
  {
    return m_symbolic_;
  }
  /// Growth / pivot ratio / interchanges of the band block; the sparse
  /// engine's growth and pivot ratio mapped onto the same fields.
  [[nodiscard]] BandStats stats() const noexcept;
  [[nodiscard]] std::size_t memory_bytes() const noexcept;
  /// Stored factor entries: the band array of B (cells of the band of U
  /// and L, zeros included) + the border (W, D, S); the sparse engines'
  /// nnz(L + U).
  [[nodiscard]] std::size_t fill_nnz() const noexcept;

private:
  /// B⁻¹ / B⁻ᵀ on the leading block, in place.
  void band_solve(std::span<double> v, bool transpose) noexcept;
  /// The bordered solve of P A Pᵀ (or its transpose) on `m_work_`.
  void bordered_solve(std::span<double> w, bool transpose) noexcept;

  BandSymbolicPtr m_symbolic_;
  std::optional<BandLU<double>> m_lu_ {};
  std::optional<BandCholesky<double>> m_chol_ {};
  std::optional<Numeric> m_sparse_ {};
  std::vector<double> m_pvals_ {};  ///< sparse_ordered: P A Pᵀ values
  Index m_nb_ {0};  ///< size of the band block
  Index m_m_ {0};  ///< border size
  std::vector<double> m_c_ {};  ///< C, then W = B⁻¹ C (nb x m, col-major)
  std::vector<double> m_d_ {};  ///< D (m x nb, row-major)
  std::vector<double> m_s_ {};  ///< E, then the LU of S (m x m, row-major)
  std::vector<Index> m_spiv_ {};  ///< row interchanges of S
  std::vector<double> m_work_ {};  ///< n: the permuted right-hand side
  std::vector<double> m_t_ {};  ///< m: border scratch
  std::vector<double> m_e0_ {}, m_e1_ {}, m_e2_ {};  ///< condest (n)
  bool m_factored_ {false};
};

}  // namespace gtlu
