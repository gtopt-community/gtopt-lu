// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_builtin.cpp
 * @brief     Invariant tests of the builtin static-pivot sparse LU
 * @date      Wed Dec  2 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * The builtin backend (source/sparse_lu.cpp) factors in the caller's
 * order (static pivoting, no row exchanges) with an up-looking LU whose
 * L / U row patterns come from `analyze`.  A pivot failing the
 * `Options::pivot_mode` test (relative to its row by default, absolute
 * as before on request), a NaN / Inf pivot, or element growth above
 * `Options::growth_limit` fails with `tiny_pivot` (0 exactly:
 * `singular`) and the caller falls back to a dense LU.  These tests pin
 * that design against a test-local dense LU with partial pivoting (the
 * ground truth), and against KLU (the closest backend in the bake-off)
 * when its plugin is present.
 *
 * Runtime budget: the default cases run in well under 3 s at -O0; the
 * bigger sizes are in the `doctest::skip()` bench case.  The SuiteSparse
 * case is opt-in (`GTLU_TEST_MATRICES_DIR`, tools/get_lu_test_matrices.sh).
 *
 * No global operator new counter: the test binary may be a unity build, so a
 * replacement in this TU would replace it for every test.  "No allocation
 * after the first factor" is checked through `memory_bytes()` (capacity
 * based) staying constant.
 */

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

using namespace gtlu;

// a nested namespace of the layer: these helpers never collide with the
// ones of test_sparse_lu.cpp in the same unity batch
namespace gtlu::builtin_lu_tests
{

namespace
{

using Vec = std::vector<double>;
using Rng = std::mt19937;

constexpr double k_eps = std::numeric_limits<double>::epsilon();
constexpr double k_inf = std::numeric_limits<double>::infinity();
constexpr double k_nan = std::numeric_limits<double>::quiet_NaN();

constexpr std::size_t ux(int i) noexcept
{
  return static_cast<std::size_t>(i);
}

constexpr double dbl(std::size_t i) noexcept
{
  return static_cast<double>(i);
}

// --------------------------------------------------------------------
// matrices: triplets -> CSC (through PatternBuilder), dense row-major
// --------------------------------------------------------------------

struct Trip
{
  int r {0};
  int c {0};
  double v {0.0};
};

struct Sys
{
  Pattern pattern {};
  Vec values {};
};

/// CSC system from (row, col, value) triplets; duplicates are summed
/// through the PatternBuilder scatter map.
[[nodiscard]] Sys from_triplets(int n, const std::vector<Trip>& ts)
{
  RawPatternBuilder pb(n);
  for (const auto& t : ts) {
    pb.add(t.r, t.c);
  }
  IndexVector<Index> slot;
  Sys s {
      .pattern = pb.finish(slot),
      .values = {},
  };
  s.values.assign(s.pattern.nnz(), 0.0);
  for (const Index k : indices(slot)) {
    s.values[ux(slot[k])] += ts[k].v;
  }
  return s;
}

/// Row-major dense copy.
[[nodiscard]] Vec to_dense(const Sys& s)
{
  const auto n = ux(s.pattern.n);
  Vec a(n * n, 0.0);
  for (Index c = 0; c < s.pattern.n; ++c) {
    for (int q = s.pattern.col_ptr[c]; q < s.pattern.col_ptr[c + 1]; ++q) {
      a[(ux(s.pattern.row_idx[q]) * n) + ux(c)] += s.values[ux(q)];
    }
  }
  return a;
}

/// CSC system of a dense row-major matrix: every nonzero (exact zeros
/// dropped), plus the diagonal when `keep_diag`.
[[nodiscard]] Sys from_dense(const Vec& a, int n, bool keep_diag)
{
  std::vector<Trip> ts;
  for (int c = 0; c < n; ++c) {
    for (int r = 0; r < n; ++r) {
      const double v = a[(ux(r) * ux(n)) + ux(c)];
      if (v != 0.0 || (keep_diag && r == c)) {
        ts.push_back({
            .r = r,
            .c = c,
            .v = v,
        });
      }
    }
  }
  return from_triplets(n, ts);
}

/// The transpose (CSC of Aᵀ).
[[nodiscard]] Sys transpose(const Sys& s)
{
  std::vector<Trip> ts;
  ts.reserve(s.pattern.nnz());
  for (int c = 0; c < s.pattern.n; ++c) {
    for (int q = s.pattern.col_ptr[c]; q < s.pattern.col_ptr[c + 1]; ++q) {
      ts.push_back({
          .r = c,
          .c = s.pattern.row_idx[q],
          .v = s.values[ux(q)],
      });
    }
  }
  return from_triplets(s.pattern.n, ts);
}

[[nodiscard]] Vec csc_mul(const Sys& s, const Vec& x)
{
  Vec y(x.size(), 0.0);
  const auto& p = s.pattern;
  for (Index c = 0; c < p.n; ++c) {
    for (int q = p.col_ptr[c]; q < p.col_ptr[c + 1]; ++q) {
      y[ux(p.row_idx[q])] += s.values[ux(q)] * x[ux(c)];
    }
  }
  return y;
}

[[nodiscard]] Vec dense_mul(const Vec& a, std::size_t n, const Vec& x)
{
  Vec y(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    double acc = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      acc += a[(i * n) + j] * x[j];
    }
    y[i] = acc;
  }
  return y;
}

[[nodiscard]] bool all_finite(const Vec& v)
{
  return std::ranges::all_of(v, [](double x) { return std::isfinite(x); });
}

[[nodiscard]] double norm_inf(const Vec& v)
{
  double m = 0.0;
  for (const double x : v) {
    m = std::max(m, std::abs(x));
  }
  return m;
}

/// max row sum of |A| (dense)
[[nodiscard]] double dense_norm_inf(const Vec& a, std::size_t n)
{
  double m = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    double s = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      s += std::abs(a[(i * n) + j]);
    }
    m = std::max(m, s);
  }
  return m;
}

/// max row sum of |A| (CSC)
[[nodiscard]] double csc_norm_inf(const Sys& s)
{
  Vec rows(ux(s.pattern.n), 0.0);
  for (const Index q : indices(s.pattern.row_idx)) {
    rows[ux(s.pattern.row_idx[q])] += std::abs(s.values[ux(q)]);
  }
  return norm_inf(rows);
}

/// max column sum of |A| (CSC)
[[nodiscard]] double csc_norm_1(const Sys& s)
{
  double m = 0.0;
  for (Index c = 0; c < s.pattern.n; ++c) {
    double sum = 0.0;
    for (int q = s.pattern.col_ptr[c]; q < s.pattern.col_ptr[c + 1]; ++q) {
      sum += std::abs(s.values[ux(q)]);
    }
    m = std::max(m, sum);
  }
  return m;
}

/// ‖x − ref‖∞ / ‖ref‖∞ (inf when x is not finite).
[[nodiscard]] double rel_diff(const Vec& x, const Vec& ref)
{
  if (x.size() != ref.size() || !all_finite(x)) {
    return k_inf;
  }
  double d = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    d = std::max(d, std::abs(x[i] - ref[i]));
  }
  return d / std::max(norm_inf(ref), std::numeric_limits<double>::min());
}

/// ‖Ax − b‖∞ / (‖A‖∞ ‖x‖∞ + ‖b‖∞): the normwise backward error.
[[nodiscard]] double residual_rel(const Sys& s, const Vec& x, const Vec& b)
{
  if (!all_finite(x)) {
    return k_inf;
  }
  const auto ax = csc_mul(s, x);
  double r = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    r = std::max(r, std::abs(ax[i] - b[i]));
  }
  const double scale = (csc_norm_inf(s) * norm_inf(x)) + norm_inf(b);
  return scale > 0.0 ? r / scale : r;
}

/// Entries in ±[0.5, 1.5].
[[nodiscard]] Vec random_vec(std::size_t n, std::uint32_t seed)
{
  Rng rng(seed);
  std::uniform_real_distribution<double> u(0.5, 1.5);
  std::bernoulli_distribution neg(0.5);
  Vec v(n);
  for (auto& x : v) {
    const double m = u(rng);
    x = neg(rng) ? -m : m;
  }
  return v;
}

[[nodiscard]] bool bits_equal(const Vec& a, const Vec& b)
{
  return std::ranges::equal(a,
                            b,
                            [](double x, double y)
                            {
                              return std::bit_cast<std::uint64_t>(x)
                                  == std::bit_cast<std::uint64_t>(y);
                            });
}

/// A seed through a call (bugprone-random-generator-seed: the tests are
/// deterministic on purpose).
[[nodiscard]] std::uint32_t seed_of(std::uint32_t s) noexcept
{
  return s;
}

/// The pre-relative builtin: absolute pivot test, no growth check.
[[nodiscard]] Options absolute_options(double tol = 1e-12)
{
  Options o;
  o.pivot_mode = PivotMode::absolute;
  o.pivot_tolerance = tol;
  o.growth_limit = 0.0;
  return o;
}

[[nodiscard]] Options relative_options(double tol = 1e-12)
{
  Options o;
  o.pivot_tolerance = tol;
  return o;
}

[[nodiscard]] bool flagged(Status s) noexcept
{
  return s == Status::tiny_pivot || s == Status::singular || s == Status::growth
      || s == Status::invalid_value;
}

// --------------------------------------------------------------------
// the dense reference: LU with (optional) partial pivoting, row-major
// --------------------------------------------------------------------

struct DenseLu
{
  std::size_t n {0};
  Vec lu {};  ///< unit L strictly below the diagonal, U on and above
  std::vector<std::size_t> perm {};  ///< row i of PA = row perm[i] of A
  bool ok {false};
};

[[nodiscard]] DenseLu dense_factor(Vec a, std::size_t n, bool pivot)
{
  DenseLu f {
      .n = n,
      .lu = std::move(a),
      .perm = std::vector<std::size_t>(n),
      .ok = true,
  };
  std::ranges::iota(f.perm, std::size_t {0});
  double* m = f.lu.data();
  for (std::size_t k = 0; k < n; ++k) {
    std::size_t p = k;
    if (pivot) {
      for (std::size_t i = k + 1; i < n; ++i) {
        if (std::abs(m[(i * n) + k]) > std::abs(m[(p * n) + k])) {
          p = i;
        }
      }
      if (p != k) {
        std::swap_ranges(m + (k * n), m + (k * n) + n, m + (p * n));
        std::swap(f.perm[k], f.perm[p]);
      }
    }
    const double piv = m[(k * n) + k];
    if (piv == 0.0 || !std::isfinite(piv)) {
      f.ok = false;
      return f;
    }
    const double* rk = m + (k * n);
    for (std::size_t i = k + 1; i < n; ++i) {
      double* ri = m + (i * n);
      const double l = ri[k] / piv;
      ri[k] = l;
      if (l != 0.0) {
        for (std::size_t j = k + 1; j < n; ++j) {
          ri[j] -= l * rk[j];
        }
      }
    }
  }
  return f;
}

[[nodiscard]] Vec dense_solve(const DenseLu& f, const Vec& b)
{
  const auto n = f.n;
  const double* m = f.lu.data();
  Vec x(n);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = b[f.perm[i]];
  }
  for (std::size_t i = 0; i < n; ++i) {
    double acc = x[i];
    for (std::size_t j = 0; j < i; ++j) {
      acc -= m[(i * n) + j] * x[j];
    }
    x[i] = acc;
  }
  for (std::size_t i = n; i-- > 0;) {
    double acc = x[i];
    for (std::size_t j = i + 1; j < n; ++j) {
      acc -= m[(i * n) + j] * x[j];
    }
    x[i] = acc / m[(i * n) + i];
  }
  return x;
}

/// x = A⁻¹ b with the pivoted dense reference (empty when singular).
[[nodiscard]] Vec dense_reference(const Sys& s, const Vec& b)
{
  const auto f = dense_factor(to_dense(s), ux(s.pattern.n), /*pivot=*/true);
  return f.ok ? dense_solve(f, b) : Vec {};
}

/// ‖ |L| |U| ‖∞ of a dense LU (inf when it failed): Higham's backward
/// error bound |ΔA| ≤ γ_n |L||U| (Thm 9.3).
[[nodiscard]] double llu_norm(const DenseLu& f)
{
  if (!f.ok) {
    return k_inf;
  }
  const auto n = f.n;
  const double* m = f.lu.data();
  Vec usum(n, 0.0);
  for (std::size_t k = 0; k < n; ++k) {
    for (std::size_t j = k; j < n; ++j) {
      usum[k] += std::abs(m[(k * n) + j]);
    }
  }
  double best = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    double acc = usum[i];
    for (std::size_t k = 0; k < i; ++k) {
      acc += std::abs(m[(i * n) + k]) * usum[k];
    }
    best = std::max(best, acc);
  }
  return best;
}

/// κ∞(A) from the explicit inverse (dense reference; small n only).
[[nodiscard]] double cond_inf(const Vec& a, std::size_t n)
{
  if (n == 0) {
    return 1.0;
  }
  const auto f = dense_factor(a, n, /*pivot=*/true);
  if (!f.ok) {
    return k_inf;
  }
  Vec rows(n, 0.0);
  Vec e(n, 0.0);
  for (std::size_t j = 0; j < n; ++j) {
    std::ranges::fill(e, 0.0);
    e[j] = 1.0;
    const auto x = dense_solve(f, e);
    if (!all_finite(x)) {
      return k_inf;
    }
    for (std::size_t i = 0; i < n; ++i) {
      rows[i] += std::abs(x[i]);
    }
  }
  return dense_norm_inf(a, n) * norm_inf(rows);
}

/// Forward-error tolerance of `x` vs the dense reference, both from the
/// same b: 16 n eps κ (1 + g_static + g_pivoted), g = ‖|L||U|‖ / ‖A‖.
[[nodiscard]] double forward_tol(const Vec& a, std::size_t n)
{
  const double an = dense_norm_inf(a, n);
  if (an == 0.0) {
    return k_inf;
  }
  const double kappa = cond_inf(a, n);
  const double g_static = llu_norm(dense_factor(a, n, /*pivot=*/false)) / an;
  const double g_ref = llu_norm(dense_factor(a, n, /*pivot=*/true)) / an;
  return 16.0 * dbl(n) * k_eps * kappa * (1.0 + g_static + g_ref);
}

/// nnz(L + U) of the elimination in the natural order, by a boolean
/// dense elimination (no cancellation): the exact symbolic fill.
[[nodiscard]] std::size_t boolean_fill(const Pattern& p)
{
  const auto n = ux(p.n);
  std::vector<unsigned char> f(n * n, 0);
  for (Index c = 0; c < p.n; ++c) {
    for (int q = p.col_ptr[c]; q < p.col_ptr[c + 1]; ++q) {
      f[(ux(p.row_idx[q]) * n) + ux(c)] = 1;
    }
  }
  for (std::size_t k = 0; k < n; ++k) {
    for (std::size_t i = k + 1; i < n; ++i) {
      if (f[(i * n) + k] == 0) {
        continue;
      }
      for (std::size_t j = k + 1; j < n; ++j) {
        if (f[(k * n) + j] != 0) {
          f[(i * n) + j] = 1;
        }
      }
    }
  }
  return static_cast<std::size_t>(std::ranges::count(f, 1));
}

// --------------------------------------------------------------------
// solving through the layer
// --------------------------------------------------------------------

[[nodiscard]] Expected<Vec> lu_solve(Backend backend,
                                     const Sys& s,
                                     const Vec& b,
                                     const Options& opts = {})
{
  auto sym = analyze(backend, s.pattern, opts);
  if (!sym) {
    return std::unexpected(sym.error());
  }
  Numeric num(*sym);
  if (auto r = num.factor(s.values); !r) {
    return std::unexpected(r.error());
  }
  Vec x = b;
  if (auto r = num.solve(x); !r) {
    return std::unexpected(r.error());
  }
  return x;
}

[[nodiscard]] Expected<Vec> builtin_solve(const Sys& s,
                                          const Vec& b,
                                          const Options& opts = {})
{
  return lu_solve(Backend::builtin, s, b, opts);
}

[[nodiscard]] bool have_klu()
{
  return is_available(Backend::klu);
}

// --------------------------------------------------------------------
// generators
// --------------------------------------------------------------------

/// Random sparse, strictly row-dominant (margin >= 0.5, so
/// ‖A⁻¹‖∞ <= 2): off-diagonal density `density`, restricted to
/// |r − c| <= band when band > 0; `m_matrix` makes every off-diagonal
/// negative and the diagonal positive (an M-matrix, A⁻¹ >= 0).
[[nodiscard]] Sys random_dominant(int n,
                                  double density,
                                  std::uint32_t seed,
                                  int band = 0,
                                  bool m_matrix = false)
{
  Rng rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::bernoulli_distribution keep(density);
  std::vector<Trip> ts;
  Vec row_sum(ux(n), 0.0);
  for (int c = 0; c < n; ++c) {
    const int r0 = band > 0 ? std::max(0, c - band) : 0;
    const int r1 = band > 0 ? std::min(n, c + band + 1) : n;
    for (int r = r0; r < r1; ++r) {
      if (r != c && keep(rng)) {
        double v = u(rng);
        if (m_matrix) {
          v = -std::abs(v);
        }
        ts.push_back({
            .r = r,
            .c = c,
            .v = v,
        });
        row_sum[ux(r)] += std::abs(v);
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    const double d = row_sum[ux(i)] + 0.5 + std::abs(u(rng));
    ts.push_back({
        .r = i,
        .c = i,
        .v = (!m_matrix && i % 3 == 0) ? -d : d,
    });
  }
  return from_triplets(n, ts);
}

/// A = L U, sparse unit-lower L (off-diagonal in ±[0.1, 0.5]) and sparse
/// upper U (|u_ii| in [1, 2], off-diagonal in [-1, 1]): the natural
/// order's pivots are U's diagonal, so the static order is valid while A
/// is in general not diagonally dominant.  Dense product: n <= ~60.
[[nodiscard]] Sys random_lu_product(int n, double density, std::uint32_t seed)
{
  Rng rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::uniform_real_distribution<double> mag(0.1, 0.5);
  std::uniform_real_distribution<double> diag(1.0, 2.0);
  std::bernoulli_distribution keep(density);
  std::bernoulli_distribution neg(0.5);
  const auto nn = ux(n);
  Vec l(nn * nn, 0.0);
  Vec up(nn * nn, 0.0);
  for (std::size_t i = 0; i < nn; ++i) {
    l[(i * nn) + i] = 1.0;
    const double d = diag(rng);
    up[(i * nn) + i] = neg(rng) ? -d : d;
    for (std::size_t j = 0; j < nn; ++j) {
      if (j < i && keep(rng)) {
        const double m = mag(rng);
        l[(i * nn) + j] = neg(rng) ? -m : m;
      } else if (j > i && keep(rng)) {
        up[(i * nn) + j] = u(rng);
      }
    }
  }
  Vec a(nn * nn, 0.0);
  for (std::size_t i = 0; i < nn; ++i) {
    for (std::size_t j = 0; j < nn; ++j) {
      double acc = 0.0;
      for (std::size_t k = 0; k <= std::min(i, j); ++k) {
        acc += l[(i * nn) + k] * up[(k * nn) + j];
      }
      a[(i * nn) + j] = acc;
    }
  }
  return from_dense(a, n, /*keep_diag=*/true);
}

/// Rows i with |a_ii| <= Σ_{j≠i} |a_ij| (not strictly dominant).
[[nodiscard]] int count_non_dominant(const Vec& a, std::size_t n)
{
  int count = 0;
  for (std::size_t i = 0; i < n; ++i) {
    double off = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      if (j != i) {
        off += std::abs(a[(i * n) + j]);
      }
    }
    if (std::abs(a[(i * n) + i]) <= off) {
      ++count;
    }
  }
  return count;
}

/// Undirected weighted graph Laplacian + shift·I (SPD): a path (so it is
/// connected) plus random extra edges.
[[nodiscard]] Sys laplacian_spd(int n,
                                double extra_density,
                                double shift,
                                std::uint32_t seed)
{
  Rng rng(seed);
  std::uniform_real_distribution<double> w(0.5, 2.0);
  std::bernoulli_distribution keep(extra_density);
  std::vector<Trip> ts;
  Vec deg(ux(n), 0.0);
  const auto edge = [&](int i, int j, double v)
  {
    ts.push_back({
        .r = i,
        .c = j,
        .v = -v,
    });
    ts.push_back({
        .r = j,
        .c = i,
        .v = -v,
    });
    deg[ux(i)] += v;
    deg[ux(j)] += v;
  };
  for (int i = 0; i + 1 < n; ++i) {
    edge(i, i + 1, w(rng));
  }
  for (int i = 0; i < n; ++i) {
    for (int j = i + 2; j < n; ++j) {
      if (keep(rng)) {
        edge(i, j, w(rng));
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    ts.push_back({
        .r = i,
        .c = i,
        .v = deg[ux(i)] + shift,
    });
  }
  return from_triplets(n, ts);
}

/// DC power-flow B matrix of a ring with chords (nb buses), the slack
/// (bus 0) row and column removed: SPD of order nb − 1.
[[nodiscard]] Sys dc_b_matrix(int nb, std::uint32_t seed)
{
  Rng rng(seed);
  std::uniform_real_distribution<double> b(2.0, 20.0);
  std::vector<std::pair<int, int>> lines;
  lines.reserve(ux(nb) * 2);
  for (int i = 0; i < nb; ++i) {
    lines.emplace_back(i, (i + 1) % nb);
  }
  for (int i = 0; i + (nb / 2) < nb && nb >= 6; i += 3) {
    lines.emplace_back(i, i + (nb / 2));
  }
  std::vector<Trip> ts;
  const auto add = [&](int r, int c, double v)
  {
    if (r > 0 && c > 0) {
      ts.push_back({
          .r = r - 1,
          .c = c - 1,
          .v = v,
      });
    }
  };
  for (int i = 1; i < nb; ++i) {
    add(i, i, 0.0);  // structural diagonal
  }
  for (const auto& [i, j] : lines) {
    const double v = b(rng);
    add(i, i, v);
    add(j, j, v);
    add(i, j, -v);
    add(j, i, -v);
  }
  return from_triplets(nb - 1, ts);
}

/// Power-flow-Jacobian-like 2×2-block system of a ring with chords:
/// block (i, j) = [[−b, g], [−g, −b]], diagonal block
/// [[Σb + 1, Σg], [−Σg, Σb + 1]]; its symmetric part is
/// (Laplacian + I) ⊗ I₂ (SPD), so every leading block is non-singular
/// and the natural order is valid.  Unknowns interleaved per bus.
[[nodiscard]] Sys pf_jacobian_like(int nb, std::uint32_t seed)
{
  Rng rng(seed);
  std::uniform_real_distribution<double> bd(5.0, 15.0);
  std::vector<std::pair<int, int>> lines;
  lines.reserve(ux(nb) * 2);
  for (int i = 0; i < nb; ++i) {
    lines.emplace_back(i, (i + 1) % nb);
  }
  for (int i = 0; i + 5 < nb; i += 3) {
    lines.emplace_back(i, i + 5);
  }
  Vec bsum(ux(nb), 0.0);
  Vec gsum(ux(nb), 0.0);
  std::vector<Trip> ts;
  const auto block = [&](int i, int j, double a00, double a01)
  {
    ts.push_back({
        .r = 2 * i,
        .c = 2 * j,
        .v = a00,
    });
    ts.push_back({
        .r = 2 * i,
        .c = (2 * j) + 1,
        .v = a01,
    });
    ts.push_back({
        .r = (2 * i) + 1,
        .c = 2 * j,
        .v = -a01,
    });
    ts.push_back({
        .r = (2 * i) + 1,
        .c = (2 * j) + 1,
        .v = a00,
    });
  };
  for (const auto& [i, j] : lines) {
    const double b = bd(rng);
    const double g = 0.1 * b;
    block(i, j, -b, g);
    block(j, i, -b, g);
    bsum[ux(i)] += b;
    bsum[ux(j)] += b;
    gsum[ux(i)] += g;
    gsum[ux(j)] += g;
  }
  for (int i = 0; i < nb; ++i) {
    block(i, i, bsum[ux(i)] + 1.0, gsum[ux(i)]);
  }
  return from_triplets(2 * nb, ts);
}

// --------------------------------------------------------------------
// the polar Newton power flow of a lossless network (B only)
// --------------------------------------------------------------------

struct Grid
{
  int nb {0};
  Vec bmat {};  ///< dense nb × nb susceptance matrix
  Vec p {};  ///< base active load per bus
  Vec q {};  ///< base reactive load per bus
};

[[nodiscard]] Grid make_grid(int nb,
                             const std::vector<std::pair<int, int>>& lines,
                             double b)
{
  Grid g {
      .nb = nb,
      .bmat = Vec(ux(nb) * ux(nb), 0.0),
      .p = Vec(ux(nb), 0.0),
      .q = Vec(ux(nb), 0.0),
  };
  const auto n = ux(nb);
  for (const auto& [i, j] : lines) {
    const auto ui = ux(i);
    const auto uj = ux(j);
    g.bmat[(ui * n) + uj] += b;
    g.bmat[(uj * n) + ui] += b;
    g.bmat[(ui * n) + ui] -= b;
    g.bmat[(uj * n) + uj] -= b;
  }
  for (std::size_t i = 1; i < n; ++i) {
    g.p[i] = 1.0 + (0.1 * dbl(i % 3));
    g.q[i] = 0.3 * g.p[i];
  }
  return g;
}

/// A meshed ring: ring + chords i — i + nb/2.
[[nodiscard]] Grid ring_grid(int nb)
{
  std::vector<std::pair<int, int>> lines;
  lines.reserve(ux(nb) * 2);
  for (int i = 0; i < nb; ++i) {
    lines.emplace_back(i, (i + 1) % nb);
  }
  for (int i = 0; i + (nb / 2) < nb; i += 3) {
    lines.emplace_back(i, i + (nb / 2));
  }
  return make_grid(nb, lines, 10.0);
}

struct PfState
{
  Vec th {};
  Vec v {};
};

[[nodiscard]] double bij(const Grid& g, std::size_t i, std::size_t j)
{
  return g.bmat[(i * ux(g.nb)) + j];
}

/// F = [P_i + λ p_i, Q_i + λ q_i] over the non-slack buses, with
/// P_i = V_i Σ_j V_j B_ij sin θ_ij, Q_i = −V_i Σ_j V_j B_ij cos θ_ij.
[[nodiscard]] Vec pf_mismatch(const Grid& g, const PfState& s, double lam)
{
  const auto n = ux(g.nb);
  Vec f(2 * (n - 1), 0.0);
  for (std::size_t i = 1; i < n; ++i) {
    double p = 0.0;
    double q = -s.v[i] * s.v[i] * bij(g, i, i);
    for (std::size_t j = 0; j < n; ++j) {
      if (j == i || bij(g, i, j) == 0.0) {
        continue;
      }
      const double t = s.th[i] - s.th[j];
      p += s.v[i] * s.v[j] * bij(g, i, j) * std::sin(t);
      q -= s.v[i] * s.v[j] * bij(g, i, j) * std::cos(t);
    }
    f[2 * (i - 1)] = p + (lam * g.p[i]);
    f[(2 * (i - 1)) + 1] = q + (lam * g.q[i]);
  }
  return f;
}

/// The analytic Newton Jacobian, interleaved (θ_i, V_i) / (P_i, Q_i);
/// the triplet order depends only on the topology.
[[nodiscard]] std::vector<Trip> pf_jacobian(const Grid& g, const PfState& s)
{
  const auto n = ux(g.nb);
  std::vector<Trip> ts;
  for (std::size_t i = 1; i < n; ++i) {
    const int ri = 2 * static_cast<int>(i - 1);
    double sc = 0.0;
    double ss = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      if (j == i || bij(g, i, j) == 0.0) {
        continue;
      }
      const double t = s.th[i] - s.th[j];
      sc += s.v[j] * bij(g, i, j) * std::cos(t);
      ss += s.v[j] * bij(g, i, j) * std::sin(t);
    }
    const double vi = s.v[i];
    ts.push_back({.r = ri, .c = ri, .v = vi * sc});
    ts.push_back({.r = ri, .c = ri + 1, .v = ss});
    ts.push_back({.r = ri + 1, .c = ri, .v = vi * ss});
    ts.push_back(
        {.r = ri + 1, .c = ri + 1, .v = -sc - (2.0 * vi * bij(g, i, i))});
    for (std::size_t k = 1; k < n; ++k) {
      if (k == i || bij(g, i, k) == 0.0) {
        continue;
      }
      const int rk = 2 * static_cast<int>(k - 1);
      const double b = bij(g, i, k);
      const double t = s.th[i] - s.th[k];
      const double c = std::cos(t);
      const double sn = std::sin(t);
      ts.push_back({.r = ri, .c = rk, .v = -vi * s.v[k] * b * c});
      ts.push_back({.r = ri, .c = rk + 1, .v = vi * b * sn});
      ts.push_back({.r = ri + 1, .c = rk, .v = -vi * s.v[k] * b * sn});
      ts.push_back({.r = ri + 1, .c = rk + 1, .v = -vi * b * c});
    }
  }
  return ts;
}

[[nodiscard]] PfState flat_start(const Grid& g)
{
  return PfState {
      .th = Vec(ux(g.nb), 0.0),
      .v = Vec(ux(g.nb), 1.0),
  };
}

// --------------------------------------------------------------------
// ill-conditioned systems: "ok and accurate to κ·eps, or flagged"
// --------------------------------------------------------------------

struct IllOutcome
{
  bool ok {false};
  Status status {Status::ok};
  double kappa {0.0};
  double growth {0.0};  ///< ‖|L||U|‖∞ / ‖A‖∞ of the static order
  double err {0.0};  ///< ‖x − x_ref‖∞ / ‖x_ref‖∞
  double tol {0.0};
};

/// Solve A x = A x_true with the builtin.  A failure must be
/// `tiny_pivot` / `singular`; a success must be finite, backward stable
/// (‖r‖ <= 16 n eps (‖|L||U|‖ + ‖A‖) ‖x‖ + ...) and, while κ eps is
/// meaningful, within 16 n eps κ (1 + g + g_ref) of the dense reference.
IllOutcome check_ill(const Sys& s, std::uint32_t seed, const Options& opts = {})
{
  const auto n = ux(s.pattern.n);
  const auto a = to_dense(s);
  IllOutcome out;
  out.kappa = cond_inf(a, n);
  const double a_norm = dense_norm_inf(a, n);
  out.growth = llu_norm(dense_factor(a, n, /*pivot=*/false)) / a_norm;
  const auto pivoted = dense_factor(a, n, /*pivot=*/true);
  const double g_ref = llu_norm(pivoted) / a_norm;
  const auto xt = random_vec(n, seed);
  const auto b = dense_mul(a, n, xt);
  CAPTURE(n);
  CAPTURE(out.kappa);
  CAPTURE(out.growth);
  const auto x = builtin_solve(s, b, opts);
  if (!x) {
    out.status = x.error().status;
    CAPTURE(x.error().message);
    CHECK(flagged(out.status));
    return out;
  }
  out.ok = true;
  REQUIRE(all_finite(*x));
  const double xn = norm_inf(*x);
  const auto ax = dense_mul(a, n, *x);
  double r = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    r = std::max(r, std::abs(ax[i] - b[i]));
  }
  const double r_bound = 16.0 * dbl(n) * k_eps
      * ((out.growth * a_norm * xn) + (a_norm * xn) + norm_inf(b));
  CAPTURE(r);
  CHECK(r <= r_bound);
  out.tol = 16.0 * dbl(n) * k_eps * out.kappa * (1.0 + out.growth + g_ref);
  if (pivoted.ok && out.tol < 0.5) {
    out.err = rel_diff(*x, dense_solve(pivoted, b));
    CAPTURE(out.err);
    CAPTURE(out.tol);
    CHECK(out.err <= out.tol);
  }
  return out;
}

// Higham's Test Matrix Toolbox / MATLAB gallery, row-major, n <= 12

[[nodiscard]] Vec hilbert(std::size_t n)
{
  Vec a(n * n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      a[(i * n) + j] = 1.0 / dbl(i + j + 1);
    }
  }
  return a;
}

[[nodiscard]] Vec lotkin(std::size_t n)
{
  auto a = hilbert(n);
  for (std::size_t j = 0; j < n; ++j) {
    a[j] = 1.0;
  }
  return a;
}

/// Kahan's upper triangular matrix: diag(1, s, …, s^{n−1}) (I − c·N).
[[nodiscard]] Vec kahan(std::size_t n, double theta)
{
  const double s = std::sin(theta);
  const double c = std::cos(theta);
  Vec a(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    const double si = std::pow(s, dbl(i));
    a[(i * n) + i] = si;
    for (std::size_t j = i + 1; j < n; ++j) {
      a[(i * n) + j] = -c * si;
    }
  }
  return a;
}

/// Frank's upper Hessenberg matrix F(i, j) = n − max(i, j), j >= i − 1.
[[nodiscard]] Vec frank(std::size_t n)
{
  Vec a(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = (i > 0 ? i - 1 : 0); j < n; ++j) {
      a[(i * n) + j] = dbl(n - std::max(i, j));
    }
  }
  return a;
}

/// Wilkinson's GEPP growth matrix: 1 on the diagonal and the last
/// column, −1 below the diagonal; the elimination (with or without
/// partial pivoting) grows the last column to 2^{n−1}.
[[nodiscard]] Vec wilkinson_growth(std::size_t n)
{
  Vec a(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      a[(i * n) + j] = -1.0;
    }
    a[(i * n) + i] = 1.0;
    a[(i * n) + n - 1] = 1.0;
  }
  return a;
}

/// randsvd-like: Σ = diag(κ^{−i/(n−1)}) mixed by `rotations` random
/// Givens rotations from the left and from the right (κ₂ = κ exactly).
[[nodiscard]] Vec givens_randsvd(std::size_t n,
                                 double kappa,
                                 std::size_t rotations,
                                 std::uint32_t seed)
{
  Rng rng(seed);
  std::uniform_int_distribution<std::size_t> pick(0, n - 1);
  std::uniform_real_distribution<double> ang(0.0, 2.0 * std::numbers::pi);
  Vec a(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    a[(i * n) + i] = std::pow(kappa, -dbl(i) / dbl(n - 1));
  }
  const auto pair = [&]
  {
    const std::size_t p = pick(rng);
    std::size_t q = pick(rng);
    if (q == p) {
      q = (p + 1) % n;
    }
    return std::pair {p, q};
  };
  for (std::size_t t = 0; t < rotations; ++t) {
    const auto [p, q] = pair();
    const double th = ang(rng);
    const double c = std::cos(th);
    const double s = std::sin(th);
    for (std::size_t j = 0; j < n; ++j) {
      const double x = a[(p * n) + j];
      const double y = a[(q * n) + j];
      a[(p * n) + j] = (c * x) - (s * y);
      a[(q * n) + j] = (s * x) + (c * y);
    }
    const auto [pc, qc] = pair();
    const double th2 = ang(rng);
    const double c2 = std::cos(th2);
    const double s2 = std::sin(th2);
    for (std::size_t i = 0; i < n; ++i) {
      const double x = a[(i * n) + pc];
      const double y = a[(i * n) + qc];
      a[(i * n) + pc] = (c2 * x) - (s2 * y);
      a[(i * n) + qc] = (s2 * x) + (c2 * y);
    }
  }
  return a;
}

// --------------------------------------------------------------------
// round trip (A⁻¹)⁻¹
// --------------------------------------------------------------------

struct RoundTrip
{
  Status status {Status::ok};  ///< of the second factorisation
  double kappa {0.0};
  double err_identity {0.0};  ///< max |A A⁻¹ − I|
  double err_back {0.0};  ///< max |(A⁻¹)⁻¹ − A| / max |A|
  double err_off_pattern {0.0};  ///< same, outside A's pattern only
  Vec back {};  ///< (A⁻¹)⁻¹, dense row-major
};

/// Inverse of a factored `num` column by column (one factorisation,
/// n solves), dense row-major.
[[nodiscard]] Vec inverse_of(Numeric& num, std::size_t n)
{
  Vec inv(n * n, 0.0);
  Vec e(n, 0.0);
  for (std::size_t j = 0; j < n; ++j) {
    std::ranges::fill(e, 0.0);
    e[j] = 1.0;
    REQUIRE(num.solve(e).has_value());
    for (std::size_t i = 0; i < n; ++i) {
      inv[(i * n) + j] = e[i];
    }
  }
  return inv;
}

[[nodiscard]] RoundTrip round_trip(Backend backend, const Sys& s)
{
  const auto n = ux(s.pattern.n);
  const auto a = to_dense(s);
  RoundTrip out;
  out.kappa = cond_inf(a, n);
  auto sym = analyze(backend, s.pattern);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(s.values).has_value());
  const auto inv = inverse_of(num, n);
  CHECK(num.stats().factors == 1);
  CHECK(num.stats().solves == static_cast<long>(n));
  // A A⁻¹ ≈ I
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      double acc = 0.0;
      for (std::size_t k = 0; k < n; ++k) {
        acc += a[(i * n) + k] * inv[(k * n) + j];
      }
      out.err_identity =
          std::max(out.err_identity, std::abs(acc - (i == j ? 1.0 : 0.0)));
    }
  }
  // A⁻¹ as a sparse matrix (full pattern, exact zeros dropped)
  const auto inv_sys =
      from_dense(inv, static_cast<int>(n), /*keep_diag=*/false);
  auto sym2 = analyze(backend, inv_sys.pattern);
  if (!sym2) {
    out.status = sym2.error().status;
    return out;
  }
  Numeric num2(*sym2);
  if (auto r = num2.factor(inv_sys.values); !r) {
    out.status = r.error().status;
    return out;
  }
  out.back = inverse_of(num2, n);
  std::vector<unsigned char> in_pattern(n * n, 0);
  for (Index c = 0; c < s.pattern.n; ++c) {
    for (int q = s.pattern.col_ptr[c]; q < s.pattern.col_ptr[c + 1]; ++q) {
      in_pattern[(ux(s.pattern.row_idx[q]) * n) + ux(c)] = 1;
    }
  }
  double a_max = 0.0;
  for (const double v : a) {
    a_max = std::max(a_max, std::abs(v));
  }
  for (std::size_t k = 0; k < n * n; ++k) {
    const double d = std::abs(out.back[k] - a[k]) / a_max;
    out.err_back = std::max(out.err_back, d);
    if (in_pattern[k] == 0) {
      out.err_off_pattern = std::max(out.err_off_pattern, d);
    }
  }
  if (!all_finite(out.back)) {
    out.err_back = k_inf;
  }
  return out;
}

// --------------------------------------------------------------------
// Matrix Market (test-only reader: coordinate real/integer/pattern,
// general/symmetric/skew-symmetric)
// --------------------------------------------------------------------

struct MmMatrix
{
  int n {0};
  bool pattern_only {false};
  std::vector<Trip> entries {};
  std::string error {};
};

[[nodiscard]] std::string lower(std::string s)
{
  std::ranges::transform(
      s, s.begin(), [](char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

[[nodiscard]] MmMatrix read_matrix_market(const std::filesystem::path& file)
{
  MmMatrix m;
  std::ifstream in(file);
  std::string line;
  if (!in || !std::getline(in, line)) {
    m.error = "cannot read";
    return m;
  }
  std::istringstream h(line);
  std::string banner;
  std::string object;
  std::string format;
  std::string field;
  std::string symmetry;
  h >> banner >> object >> format >> field >> symmetry;
  field = lower(field);
  symmetry = lower(symmetry);
  if (banner != "%%MatrixMarket" || lower(object) != "matrix"
      || lower(format) != "coordinate")
  {
    m.error = "not a coordinate MatrixMarket matrix";
    return m;
  }
  if (field != "real" && field != "integer" && field != "pattern") {
    m.error = "unsupported field " + field;
    return m;
  }
  if (symmetry != "general" && symmetry != "symmetric"
      && symmetry != "skew-symmetric")
  {
    m.error = "unsupported symmetry " + symmetry;
    return m;
  }
  m.pattern_only = field == "pattern";
  while (std::getline(in, line) && (line.empty() || line.front() == '%')) {}
  long rows = 0;
  long cols = 0;
  long nnz = 0;
  std::istringstream size_line(line);
  if (!(size_line >> rows >> cols >> nnz) || rows != cols || rows <= 0
      || nnz < 0 || rows > 10'000'000)
  {
    m.error = "bad size line";
    return m;
  }
  m.n = static_cast<int>(rows);
  m.entries.reserve(static_cast<std::size_t>(nnz) * 2);
  for (long k = 0; k < nnz; ++k) {
    long i = 0;
    long j = 0;
    double v = 1.0;
    if (!(in >> i >> j) || (!m.pattern_only && !(in >> v)) || i < 1 || i > rows
        || j < 1 || j > rows)
    {
      m.error = std::format("bad entry {}", k);
      return m;
    }
    const int r = static_cast<int>(i - 1);
    const int c = static_cast<int>(j - 1);
    m.entries.push_back({.r = r, .c = c, .v = v});
    if (r != c && symmetry != "general") {
      m.entries.push_back(
          {.r = c, .c = r, .v = symmetry == "symmetric" ? v : -v});
    }
  }
  return m;
}

/// Hager's (1984) estimate of ‖A⁻¹‖₁ from solves with A and Aᵀ.
[[nodiscard]] double inv_norm1_estimate(Numeric& a, Numeric& at, std::size_t n)
{
  Vec x(n, 1.0 / dbl(n));
  double est = 0.0;
  for (int it = 0; it < 5; ++it) {
    Vec y = x;
    if (!a.solve(y)) {
      return k_inf;
    }
    est = 0.0;
    for (const double v : y) {
      est += std::abs(v);
    }
    Vec z(n);
    for (std::size_t i = 0; i < n; ++i) {
      z[i] = y[i] >= 0.0 ? 1.0 : -1.0;
    }
    if (!at.solve(z)) {
      return k_inf;
    }
    std::size_t j = 0;
    double zmax = 0.0;
    double ztx = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      if (std::abs(z[i]) > zmax) {
        zmax = std::abs(z[i]);
        j = i;
      }
      ztx += z[i] * x[i];
    }
    if (zmax <= ztx) {
      break;
    }
    std::ranges::fill(x, 0.0);
    x[j] = 1.0;
  }
  return est;
}

}  // namespace

// ====================================================================
// 1. dense reference
// ====================================================================

TEST_CASE("sparse LU builtin: matches a dense partial-pivoting reference")
{
  SUBCASE("random diagonally dominant patterns, n 1..250, three densities")
  {
    std::uint32_t seed = 100;
    for (const int n : {1, 2, 3, 5, 8, 13, 21, 40, 75, 120, 250}) {
      for (const double density : {0.02, 0.08, 0.3}) {
        if (n >= 120 && density > 0.1) {
          continue;  // keep the O(n^3) reference cheap
        }
        const auto s = random_dominant(n, density, ++seed);
        const auto xt = random_vec(ux(n), seed);
        const auto b = csc_mul(s, xt);
        const auto x = builtin_solve(s, b);
        CAPTURE(n);
        CAPTURE(density);
        REQUIRE(x.has_value());
        const auto ref = dense_reference(s, b);
        REQUIRE(ref.size() == ux(n));
        CHECK(rel_diff(*x, ref) <= 1e-11);
        CHECK(rel_diff(*x, xt) <= 1e-11);
        CHECK(residual_rel(s, *x, b) <= 1e-13);
      }
    }
  }

  SUBCASE("n = 500, banded random pattern: x_true and residual")
  {
    // the dense O(n^3) reference is left to the bench case; a dominant
    // system has ‖A⁻¹‖∞ <= 2, so x_true itself is the reference here
    const auto s = random_dominant(500, 0.4, 7, 8);
    const auto xt = random_vec(500, 7);
    const auto b = csc_mul(s, xt);
    const auto x = builtin_solve(s, b);
    REQUIRE(x.has_value());
    CHECK(rel_diff(*x, xt) <= 1e-11);
    CHECK(residual_rel(s, *x, b) <= 1e-13);
  }

  SUBCASE("non-dominant systems valid in the natural order (A = L U)")
  {
    int non_dominant_rows = 0;
    std::uint32_t seed = 500;
    for (const int n : {1, 2, 4, 10, 25, 50}) {
      for (const double density : {0.1, 0.3}) {
        const auto s = random_lu_product(n, density, ++seed);
        const auto a = to_dense(s);
        non_dominant_rows += count_non_dominant(a, ux(n));
        const auto xt = random_vec(ux(n), seed);
        const auto b = csc_mul(s, xt);
        const auto x = builtin_solve(s, b);
        CAPTURE(n);
        CAPTURE(density);
        REQUIRE(x.has_value());
        const auto ref = dense_reference(s, b);
        REQUIRE(ref.size() == ux(n));
        CHECK(rel_diff(*x, ref) <= std::max(1e-12, forward_tol(a, ux(n))));
        CHECK(residual_rel(s, *x, b) <= 1e-12);
      }
    }
    // the family really leaves diagonal dominance
    CHECK(non_dominant_rows > 20);
  }
}

// ====================================================================
// 2. structure classes and exact fill
// ====================================================================

namespace
{
/// Solve with the builtin against the dense reference; returns fill_nnz.
std::size_t solve_and_fill(const Sys& s, std::uint32_t seed)
{
  const auto n = ux(s.pattern.n);
  auto sym = analyze(Backend::builtin, s.pattern);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(s.values).has_value());
  const auto xt = random_vec(n, seed);
  const auto b = csc_mul(s, xt);
  auto x = b;
  REQUIRE(num.solve(x).has_value());
  const auto ref = dense_reference(s, b);
  REQUIRE(ref.size() == n);
  CHECK(rel_diff(x, ref) <= 1e-11);
  CHECK(residual_rel(s, x, b) <= 1e-13);
  CHECK(num.fill_nnz() == boolean_fill(s.pattern));
  CHECK(num.fill_nnz() >= s.pattern.nnz());
  return num.fill_nnz();
}
}  // namespace

TEST_CASE("sparse LU builtin: structure classes and exact fill")
{
  constexpr int n = 24;
  const auto nn = ux(n);

  SUBCASE("diagonal: fill n")
  {
    std::vector<Trip> ts;
    ts.reserve(nn);
    for (int i = 0; i < n; ++i) {
      ts.push_back({.r = i, .c = i, .v = 2.0 + (i % 5)});
    }
    CHECK(solve_and_fill(from_triplets(n, ts), 1) == nn);
  }

  SUBCASE("lower and upper bidiagonal: fill 2n - 1")
  {
    for (const bool lower_side : {true, false}) {
      std::vector<Trip> ts;
      for (int i = 0; i < n; ++i) {
        ts.push_back({.r = i, .c = i, .v = 4.0});
        if (i > 0) {
          ts.push_back({
              .r = lower_side ? i : i - 1,
              .c = lower_side ? i - 1 : i,
              .v = 1.5,
          });
        }
      }
      CHECK(solve_and_fill(from_triplets(n, ts), 2) == (2 * nn) - 1);
    }
  }

  SUBCASE("tridiagonal: no fill (3n - 2)")
  {
    std::vector<Trip> ts;
    for (int i = 0; i < n; ++i) {
      ts.push_back({.r = i, .c = i, .v = 4.0});
      if (i > 0) {
        ts.push_back({.r = i, .c = i - 1, .v = -1.0});
        ts.push_back({.r = i - 1, .c = i, .v = 1.5});
      }
    }
    CHECK(solve_and_fill(from_triplets(n, ts), 3) == (3 * nn) - 2);
  }

  SUBCASE("arrow: dense last row/col no fill, dense first row/col fills")
  {
    for (const bool dense_last : {true, false}) {
      const int hub = dense_last ? n - 1 : 0;
      std::vector<Trip> ts;
      for (int i = 0; i < n; ++i) {
        ts.push_back({.r = i, .c = i, .v = n + 2.0});
        if (i != hub) {
          ts.push_back({.r = hub, .c = i, .v = 1.0});
          ts.push_back({.r = i, .c = hub, .v = -1.0});
        }
      }
      const auto fill = solve_and_fill(from_triplets(n, ts), 4);
      CHECK(fill == (dense_last ? (3 * nn) - 2 : nn * nn));
    }
  }

  SUBCASE("full band of half-width k: fill stays in the band")
  {
    for (const int k : {1, 2, 5}) {
      std::vector<Trip> ts;
      for (int i = 0; i < n; ++i) {
        for (int j = std::max(0, i - k); j <= std::min(n - 1, i + k); ++j) {
          ts.push_back({
              .r = i,
              .c = j,
              .v = i == j ? (2.0 * k) + 2.0 : 1.0 / (1 + i + j),
          });
        }
      }
      const auto s = from_triplets(n, ts);
      CHECK(solve_and_fill(s, 5) == s.pattern.nnz());
    }
  }

  SUBCASE("block diagonal of dense blocks: fill = sum of block squares")
  {
    const std::vector<int> sizes {1, 3, 5, 2, 7, 6};
    std::vector<Trip> ts;
    int at = 0;
    std::size_t expected = 0;
    for (const int bs : sizes) {
      for (int i = 0; i < bs; ++i) {
        for (int j = 0; j < bs; ++j) {
          ts.push_back({
              .r = at + i,
              .c = at + j,
              .v = i == j ? bs + 1.0 : 0.5 / (1 + i + (2 * j)),
          });
        }
      }
      at += bs;
      expected += ux(bs) * ux(bs);
    }
    CHECK(solve_and_fill(from_triplets(at, ts), 6) == expected);
  }

  SUBCASE("permutation plus diagonal (anti-diagonal): no fill, 2n")
  {
    std::vector<Trip> ts;
    for (int i = 0; i < n; ++i) {
      ts.push_back({.r = i, .c = i, .v = 3.0});
      ts.push_back({.r = i, .c = n - 1 - i, .v = 1.0});
    }
    CHECK(solve_and_fill(from_triplets(n, ts), 7) == 2 * nn);
  }

  SUBCASE("power-flow-Jacobian-like 2x2 blocks on a meshed ring")
  {
    for (const int nb : {4, 10, 31}) {
      const auto s = pf_jacobian_like(nb, 8 + static_cast<std::uint32_t>(nb));
      CAPTURE(nb);
      // the pattern is structurally symmetric (2x2 blocks both ways)
      const auto t = transpose(s);
      CHECK(t.pattern == s.pattern);
      CHECK(count_non_dominant(to_dense(s), ux(2 * nb)) > 0);
      const auto fill = solve_and_fill(s, 9);
      CHECK(fill <= ux(2 * nb) * ux(2 * nb));
    }
  }

  SUBCASE("the fill depends on the pattern only, never on the values")
  {
    const auto s = random_dominant(40, 0.06, 11);
    auto sym = analyze(Backend::builtin, s.pattern);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(s.values).has_value());
    const auto fill = num.fill_nnz();
    auto zeros = s.values;  // off-diagonals zeroed: same structural fill
    for (int c = 0; c < 40; ++c) {
      for (int q = s.pattern.col_ptr[c]; q < s.pattern.col_ptr[c + 1]; ++q) {
        if (s.pattern.row_idx[q] != c) {
          zeros[ux(q)] = 0.0;
        }
      }
    }
    REQUIRE(num.refactor(zeros).has_value());
    CHECK(num.fill_nnz() == fill);
  }
}

// ====================================================================
// 3. static pivoting semantics
// ====================================================================

TEST_CASE("sparse LU builtin: static pivot order and pivot_tolerance")
{
  const auto one_by_one = [](double v, const Options& opts = {})
  {
    const Sys s {
        .pattern = {.n = 1, .col_ptr = {0, 1}, .row_idx = {0}},
        .values = {v},
    };
    return builtin_solve(s, Vec {v}, opts);
  };

  SUBCASE("a zero leading pivot with nonzero off-diagonals is singular")
  {
    const auto s = from_triplets(2,
                                 {
                                     {.r = 0, .c = 0, .v = 0.0},
                                     {.r = 0, .c = 1, .v = 1.0},
                                     {.r = 1, .c = 0, .v = 1.0},
                                     {.r = 1, .c = 1, .v = 0.0},
                                 });
    auto sym = analyze(Backend::builtin, s.pattern);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    const auto r = num.factor(s.values);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::singular);
    CHECK(r.error().col == LuCol {0});
    CHECK(r.error().message.find("builtin") != std::string::npos);
    CHECK_FALSE(num.factored());
    CHECK(num.fill_nnz() == 0);
    Vec rhs {1.0, 2.0};
    const auto sr = num.solve(rhs);
    REQUIRE_FALSE(sr.has_value());
    CHECK(sr.error().status == Status::invalid);
    // never garbage: the rhs is untouched
    CHECK(rhs[0] == doctest::Approx(1.0));
    CHECK(rhs[1] == doctest::Approx(2.0));
    // the caller's dense fallback (partial pivoting) solves it
    const auto ref = dense_reference(s, Vec {1.0, 2.0});
    REQUIRE(ref.size() == 2);
    CHECK(ref[0] == doctest::Approx(2.0));
    CHECK(ref[1] == doctest::Approx(1.0));
  }

  SUBCASE("a zero diagonal value is fine when the Schur pivot is not")
  {
    // [[1, 2], [3, 0]]: d1 = 0 - 3 * 2 = -6
    const auto s = from_triplets(2,
                                 {
                                     {.r = 0, .c = 0, .v = 1.0},
                                     {.r = 0, .c = 1, .v = 2.0},
                                     {.r = 1, .c = 0, .v = 3.0},
                                     {.r = 1, .c = 1, .v = 0.0},
                                 });
    const auto x = builtin_solve(s, Vec {5.0, 3.0});  // x = (1, 2)
    REQUIRE(x.has_value());
    CHECK((*x)[0] == doctest::Approx(1.0));
    CHECK((*x)[1] == doctest::Approx(2.0));
  }

  SUBCASE("a structurally missing diagonal created by fill is accepted")
  {
    // (1, 1) absent from the pattern; row 1 gets it from U(0, :)
    const auto s = from_triplets(2,
                                 {
                                     {.r = 0, .c = 0, .v = 1.0},
                                     {.r = 0, .c = 1, .v = 1.0},
                                     {.r = 1, .c = 0, .v = 1.0},
                                 });
    CHECK(s.pattern.nnz() == 3);
    auto sym = analyze(Backend::builtin, s.pattern);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(s.values).has_value());
    CHECK(num.fill_nnz() == 4);
    Vec x {3.0, 1.0};  // x = (1, 2)
    REQUIRE(num.solve(x).has_value());
    CHECK(x[0] == doctest::Approx(1.0));
    CHECK(x[1] == doctest::Approx(2.0));
  }

  SUBCASE("an exactly cancelling Schur pivot is singular at its index")
  {
    const auto s = from_triplets(3,
                                 {
                                     {.r = 0, .c = 0, .v = 2.0},
                                     {.r = 1, .c = 1, .v = 1.0},
                                     {.r = 1, .c = 2, .v = 1.0},
                                     {.r = 2, .c = 1, .v = 1.0},
                                     {.r = 2, .c = 2, .v = 1.0},
                                 });
    const auto x = builtin_solve(s, Vec {1.0, 1.0, 1.0});
    REQUIRE_FALSE(x.has_value());
    CHECK(x.error().status == Status::singular);
    CHECK(x.error().col == LuCol {2});
  }

  SUBCASE("absolute mode: 1x1 pivots around the tolerance 1e-12")
  {
    struct Case
    {
      double v;
      Status expected;
    };
    for (const auto& c :
         {
             Case {.v = 2e-12, .expected = Status::ok},
             Case {.v = -2e-12, .expected = Status::ok},
             Case {.v = 1.0000001e-12, .expected = Status::ok},
             Case {.v = 1e-12, .expected = Status::tiny_pivot},  // at: fails
             Case {.v = -1e-12, .expected = Status::tiny_pivot},
             Case {.v = 5e-13, .expected = Status::tiny_pivot},
             Case {.v = 1e-300, .expected = Status::tiny_pivot},
             Case {.v = 0.0, .expected = Status::singular},
         })
    {
      CAPTURE(c.v);
      const auto x = one_by_one(c.v, absolute_options());
      if (c.expected == Status::ok) {
        REQUIRE(x.has_value());
        CHECK((*x)[0] == doctest::Approx(1.0));
      } else {
        REQUIRE_FALSE(x.has_value());
        CHECK(x.error().status == c.expected);
        CHECK(x.error().col == LuCol {0});
      }
    }
  }

  SUBCASE("relative mode: a 1x1 pivot is its own scale")
  {
    // s_0 = |a_00|: every nonzero 1x1 pivot passes (row scaling
    // invariance), 0 is singular, non-finite is tiny_pivot
    for (const double v : {1.0, 1e-12, -1e-12, 1e-300, 1e300}) {
      CAPTURE(v);
      const auto x = one_by_one(v);
      REQUIRE(x.has_value());
      CHECK((*x)[0] == doctest::Approx(1.0));
    }
    const auto zero = one_by_one(0.0);
    REQUIRE_FALSE(zero.has_value());
    CHECK(zero.error().status == Status::singular);
  }

  SUBCASE("relative mode: the pivot against the largest entry of its row")
  {
    // [[d, b], [1, 4]]: s_0 = max(|d|, |b|); the growth check is off
    // here (d_1 = 4 - b/d is huge by construction)
    Options rel = relative_options();
    rel.growth_limit = 0.0;
    const auto make = [](double d, double b)
    {
      return from_triplets(2,
                           {
                               {.r = 0, .c = 0, .v = d},
                               {.r = 0, .c = 1, .v = b},
                               {.r = 1, .c = 0, .v = 1.0},
                               {.r = 1, .c = 1, .v = 4.0},
                           });
    };
    const Vec rhs {1.0, 1.0};
    // |d| / |b| = 2e-12 > 1e-12: ok; 5e-13: tiny_pivot, at any scale
    for (const double scale : {1e-20, 1.0, 1e20}) {
      CAPTURE(scale);
      CHECK(builtin_solve(make(2e-12 * scale, scale), rhs, rel).has_value());
      const auto bad = builtin_solve(make(5e-13 * scale, scale), rhs, rel);
      REQUIRE_FALSE(bad.has_value());
      CHECK(bad.error().status == Status::tiny_pivot);
      CHECK(bad.error().col == LuCol {0});
    }
    // the absolute test judges the same rows by their scale
    CHECK_FALSE(
        builtin_solve(make(2e-12 * 1e-20, 1e-20), rhs, absolute_options())
            .has_value());
    CHECK(builtin_solve(make(5e-13 * 1e20, 1e20), rhs, absolute_options())
              .has_value());
  }

  SUBCASE("a Schur pivot just above / below the tolerance")
  {
    // [[1, 1], [1, 1 + delta]]: d1 = delta (up to one rounding)
    const auto make = [](double delta)
    {
      return from_triplets(2,
                           {
                               {.r = 0, .c = 0, .v = 1.0},
                               {.r = 0, .c = 1, .v = 1.0},
                               {.r = 1, .c = 0, .v = 1.0},
                               {.r = 1, .c = 1, .v = 1.0 + delta},
                           });
    };
    const auto above = builtin_solve(make(4e-12), Vec {2.0, 2.0 + 4e-12});
    REQUIRE(above.has_value());
    CHECK(all_finite(*above));
    const auto below = builtin_solve(make(4e-13), Vec {2.0, 2.0});
    REQUIRE_FALSE(below.has_value());
    CHECK(below.error().status == Status::tiny_pivot);
    CHECK(below.error().col == LuCol {1});
  }

  SUBCASE("a custom pivot_tolerance takes effect (absolute mode)")
  {
    Options loose = absolute_options(1e-3);
    CHECK(one_by_one(2e-3, loose).has_value());
    CHECK_FALSE(one_by_one(1e-3, loose).has_value());
    CHECK_FALSE(one_by_one(5e-4, loose).has_value());
    CHECK(one_by_one(5e-4, absolute_options()).has_value());

    Options exact = absolute_options(0.0);
    CHECK(one_by_one(1e-300, exact).has_value());
    const auto zero = one_by_one(0.0, exact);
    REQUIRE_FALSE(zero.has_value());
    CHECK(zero.error().status == Status::singular);

    // the tolerance travels with the Symbolic: same pattern, same
    // values, two verdicts
    const Pattern p {.n = 1, .col_ptr = {0, 1}, .row_idx = {0}};
    auto strict = analyze(Backend::builtin, p, loose);
    auto lax = analyze(Backend::builtin, p, absolute_options());
    REQUIRE(strict.has_value());
    REQUIRE(lax.has_value());
    Numeric a(*strict);
    Numeric b(*lax);
    const Vec v {1e-4};
    CHECK_FALSE(a.factor(v).has_value());
    CHECK(b.factor(v).has_value());
  }

  SUBCASE("the failing index is the first bad pivot of a larger system")
  {
    auto s = random_dominant(30, 0.1, 21);
    // find the diagonal slot of row 13 and zero the whole row 13 except
    // the diagonal, which gets a tiny value: no elimination touches it
    for (int c = 0; c < 30; ++c) {
      for (int q = s.pattern.col_ptr[c]; q < s.pattern.col_ptr[c + 1]; ++q) {
        if (s.pattern.row_idx[q] == 13) {
          s.values[ux(q)] = c == 13 ? 1e-14 : 0.0;
        }
      }
    }
    // absolute mode: the row is 1e-14 alone (relative: it is its own
    // scale and passes, see above)
    const auto x = builtin_solve(s, Vec(30, 1.0), absolute_options());
    REQUIRE_FALSE(x.has_value());
    CHECK(x.error().status == Status::tiny_pivot);
    CHECK(x.error().col == LuCol {13});
    CHECK(x.error().message.find("column 13") != std::string::npos);
    CHECK(builtin_solve(s, Vec(30, 1.0)).has_value());
  }

  SUBCASE("a tiny_pivot is the signal for the caller's dense fallback")
  {
    // what ac_power_flow.cpp newton_step does: refactor, on failure a
    // dense LU with partial pivoting; the Numeric stays reusable
    const auto bad = from_triplets(2,
                                   {
                                       {.r = 0, .c = 0, .v = 1e-14},
                                       {.r = 0, .c = 1, .v = 1.0},
                                       {.r = 1, .c = 0, .v = 1.0},
                                       {.r = 1, .c = 1, .v = 1.0},
                                   });
    auto sym = analyze(Backend::builtin, bad.pattern);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    const auto r = num.refactor(bad.values);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::tiny_pivot);
    const auto ref = dense_reference(bad, Vec {1.0, 2.0});
    REQUIRE(ref.size() == 2);
    CHECK(ref[0] == doctest::Approx(1.0).epsilon(1e-12));
    CHECK(ref[1] == doctest::Approx(1.0).epsilon(1e-12));
    // next Newton iteration with good values
    const Vec good {4.0, 1.0, 1.0, 3.0};
    REQUIRE(num.refactor(good).has_value());
    Vec x {5.0, 4.0};  // x = (1, 1)
    REQUIRE(num.solve(x).has_value());
    CHECK(x[0] == doctest::Approx(1.0));
    CHECK(x[1] == doctest::Approx(1.0));
  }
}

TEST_CASE("sparse LU builtin: NaN and Inf in the values")
{
  // relative (default): any NaN / Inf in row k of A fails row k with
  // invalid_value (one in U, made by the elimination: tiny_pivot).
  // absolute (no growth limit, no row scan): a NaN or Inf pivot is
  // tiny_pivot at its index.
  // absolute: a NaN / Inf off the pivots factors ok; the solve then
  // reports the non-finite solution (failed) instead of returning it.
  const auto two = [](double a00, double a01, double a10, double a11)
  {
    return from_triplets(2,
                         {
                             {.r = 0, .c = 0, .v = a00},
                             {.r = 0, .c = 1, .v = a01},
                             {.r = 1, .c = 0, .v = a10},
                             {.r = 1, .c = 1, .v = a11},
                         });
  };
  const auto fails_at =
      [](const Expected<Vec>& x, int index, Status st = Status::invalid_value)
  {
    REQUIRE_FALSE(x.has_value());
    CHECK(x.error().status == st);
    CHECK(x.error().col == LuCol {index});
  };
  constexpr auto tiny = Status::tiny_pivot;
  const Vec ones {1.0, 1.0};

  SUBCASE("NaN pivot: invalid_value (relative), tiny_pivot (absolute)")
  {
    fails_at(builtin_solve(two(k_nan, 1.0, 1.0, 2.0), ones), 0);
    fails_at(builtin_solve(two(k_nan, 1.0, 1.0, 2.0), ones, absolute_options()),
             0,
             tiny);
  }

  SUBCASE("Inf pivot: flagged in both modes (was a silent x_i = 0)")
  {
    const auto s = from_triplets(2,
                                 {
                                     {.r = 0, .c = 0, .v = k_inf},
                                     {.r = 1, .c = 1, .v = 1.0},
                                 });
    fails_at(builtin_solve(s, ones), 0);
    fails_at(builtin_solve(s, ones, absolute_options()), 0, tiny);
    fails_at(builtin_solve(s, ones, absolute_options(0.0)), 0, tiny);
    const auto t = from_triplets(2,
                                 {
                                     {.r = 0, .c = 0, .v = 1.0},
                                     {.r = 1, .c = 1, .v = -k_inf},
                                 });
    fails_at(builtin_solve(t, ones), 1);
  }

  SUBCASE("NaN feeding a later pivot: flagged at that pivot")
  {
    fails_at(builtin_solve(two(1.0, 1.0, k_nan, 2.0), ones), 1);
    fails_at(builtin_solve(two(1.0, 1.0, k_nan, 2.0), ones, absolute_options()),
             1,
             tiny);
  }

  SUBCASE("NaN in U off the pivots")
  {
    fails_at(builtin_solve(two(1.0, k_nan, 0.0, 2.0), ones), 0);
    const auto x =
        builtin_solve(two(1.0, k_nan, 0.0, 2.0), ones, absolute_options());
    REQUIRE_FALSE(x.has_value());  // x_0 is NaN: reported, not returned
    CHECK(x.error().status == Status::failed);
  }

  SUBCASE("NaN in L off the pivots")
  {
    // no (0, 1) entry: an explicit zero there would carry the NaN into
    // the pivot (NaN * 0) in both modes
    const auto s = from_triplets(2,
                                 {
                                     {.r = 0, .c = 0, .v = 1.0},
                                     {.r = 1, .c = 0, .v = k_nan},
                                     {.r = 1, .c = 1, .v = 2.0},
                                 });
    fails_at(builtin_solve(s, Vec {0.0, 1.0}), 1);
    const auto x = builtin_solve(s, Vec {0.0, 1.0}, absolute_options());
    REQUIRE_FALSE(x.has_value());  // NaN * 0 is NaN: reported
    CHECK(x.error().status == Status::failed);
  }

  SUBCASE("Inf off the pivots")
  {
    fails_at(builtin_solve(two(1.0, k_inf, 0.0, 2.0), ones), 0);
    fails_at(builtin_solve(two(1.0, 1.0, k_inf, 1.0), ones), 1);
    const auto x =
        builtin_solve(two(1.0, k_inf, 0.0, 2.0), ones, absolute_options());
    REQUIRE_FALSE(x.has_value());
    CHECK(x.error().status == Status::failed);
    const auto y =
        builtin_solve(two(1.0, 1.0, k_inf, 1.0), ones, absolute_options());
    REQUIRE_FALSE(y.has_value());  // never ok with a non-finite x
    CHECK((flagged(y.error().status) || y.error().status == Status::failed));
  }
}

TEST_CASE("sparse LU builtin: Options are validated at analyze")
{
  const Pattern p {.n = 1, .col_ptr = {0, 1}, .row_idx = {0}};
  const auto status_with = [&](double tol, double growth)
  {
    Options o;
    o.pivot_tolerance = tol;
    o.growth_limit = growth;
    const auto r = analyze(Backend::builtin, p, o);
    if (!r) {
      CHECK_FALSE(r.error().col.has_value());
      CHECK_FALSE(r.error().message.empty());
    }
    return r ? Status::ok : r.error().status;
  };
  // pivot_tolerance: finite and >= 0; 0 allowed (only 0 / non-finite
  // pivots fail)
  CHECK(status_with(1e-12, 1e8) == Status::ok);
  CHECK(status_with(0.0, 1e8) == Status::ok);
  CHECK(status_with(1e6, 1e8) == Status::ok);
  CHECK(status_with(-1.0, 1e8) == Status::invalid);
  CHECK(status_with(-1e-300, 1e8) == Status::invalid);
  CHECK(status_with(k_nan, 1e8) == Status::invalid);
  CHECK(status_with(k_inf, 1e8) == Status::invalid);
  // growth_limit: 0 (off) or finite >= 1
  CHECK(status_with(1e-12, 0.0) == Status::ok);
  CHECK(status_with(1e-12, 1.0) == Status::ok);
  CHECK(status_with(1e-12, 0.5) == Status::invalid);
  CHECK(status_with(1e-12, -1.0) == Status::invalid);
  CHECK(status_with(1e-12, k_nan) == Status::invalid);
  CHECK(status_with(1e-12, k_inf) == Status::invalid);

  // the message names the field
  Options neg;
  neg.pivot_tolerance = -1.0;
  const auto r = analyze(Backend::builtin, p, neg);
  REQUIRE_FALSE(r.has_value());
  CHECK(r.error().message.find("pivot_tolerance") != std::string::npos);
  // through the cache too
  SymbolicCache cache;
  const auto c = cache.get(Backend::builtin, p, neg);
  REQUIRE_FALSE(c.has_value());
  CHECK(c.error().status == Status::invalid);
  CHECK(cache.size() == 0);

  // a zero pivot is singular for every valid tolerance and mode
  const Sys zero {
      .pattern = p,
      .values = {0.0},
  };
  for (const double tol : {0.0, 1e-12, 1.0}) {
    for (const auto mode : {PivotMode::relative, PivotMode::absolute}) {
      Options o;
      o.pivot_tolerance = tol;
      o.pivot_mode = mode;
      const auto x = builtin_solve(zero, Vec {1.0}, o);
      REQUIRE_FALSE(x.has_value());
      CHECK(x.error().status == Status::singular);
    }
  }
}

TEST_CASE("sparse LU builtin: pivot mode names")
{
  CHECK(parse_pivot_mode("relative") == PivotMode::relative);
  CHECK(parse_pivot_mode("ABSOLUTE") == PivotMode::absolute);
  CHECK(parse_pivot_mode("Relative") == PivotMode::relative);
  CHECK_FALSE(parse_pivot_mode("rel").has_value());
  CHECK_FALSE(parse_pivot_mode("").has_value());
  CHECK_FALSE(parse_pivot_mode("relativeX").has_value());
  for (const auto mode : {PivotMode::relative, PivotMode::absolute}) {
    CHECK(parse_pivot_mode(pivot_mode_name(mode)) == mode);
  }
  // the defaults
  const Options o;
  CHECK(o.pivot_mode == PivotMode::relative);
  CHECK(o.pivot_tolerance == doctest::Approx(1e-12));
  CHECK(o.growth_limit == doctest::Approx(1e8));
  // the mode and the limit are part of the Symbolic cache key
  SymbolicCache cache;
  const Pattern p {.n = 1, .col_ptr = {0, 1}, .row_idx = {0}};
  REQUIRE(cache.get(Backend::builtin, p).has_value());
  REQUIRE(cache.get(Backend::builtin, p, absolute_options()).has_value());
  CHECK(cache.size() == 2);
  REQUIRE(cache.get(Backend::builtin, p, absolute_options()).has_value());
  CHECK(cache.hits() == 1);
}

TEST_CASE("sparse LU builtin: degenerate sizes and call order")
{
  SUBCASE("n = 0")
  {
    const Pattern p {.n = 0, .col_ptr = {0}, .row_idx = {}};
    auto sym = analyze(Backend::builtin, p);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    REQUIRE(num.factor(std::span<const double> {}).has_value());
    CHECK(num.factored());
    CHECK(num.fill_nnz() == 0);
    Vec x;
    CHECK(num.solve(x).has_value());
  }

  SUBCASE("n = 1")
  {
    const Sys s {
        .pattern = {.n = 1, .col_ptr = {0, 1}, .row_idx = {0}},
        .values = {-4.0},
    };
    const auto x = builtin_solve(s, Vec {2.0});
    REQUIRE(x.has_value());
    CHECK((*x)[0] == doctest::Approx(-0.5));
  }

  SUBCASE("wrong sizes and call order are invalid, never a crash")
  {
    const auto s = random_dominant(6, 0.3, 3);
    auto sym = analyze(Backend::builtin, s.pattern);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    Vec rhs(6, 1.0);
    const auto early = num.solve(rhs);
    REQUIRE_FALSE(early.has_value());
    CHECK(early.error().status == Status::invalid);
    Vec short_values(s.values.begin(), s.values.end() - 1);
    const auto fs = num.factor(short_values);
    REQUIRE_FALSE(fs.has_value());
    CHECK(fs.error().status == Status::invalid);
    REQUIRE(num.factor(s.values).has_value());
    const auto rs = num.refactor(short_values);
    REQUIRE_FALSE(rs.has_value());
    CHECK(rs.error().status == Status::invalid);
    CHECK(num.factored());  // a size error does not drop the factors
    Vec small(5, 1.0);
    const auto ss = num.solve(small);
    REQUIRE_FALSE(ss.has_value());
    CHECK(ss.error().status == Status::invalid);

    // a moved-from Numeric is empty and refuses work
    Numeric moved(std::move(num));
    CHECK(moved.factored());
    REQUIRE(moved.solve(rhs).has_value());
    CHECK_FALSE(num.factored());  // NOLINT(bugprone-use-after-move)
    const auto mf = num.factor(s.values);  // NOLINT(bugprone-use-after-move)
    REQUIRE_FALSE(mf.has_value());
    CHECK(mf.error().status == Status::invalid);

    Numeric none(SymbolicPtr {});
    const auto nf = none.factor(s.values);
    REQUIRE_FALSE(nf.has_value());
    CHECK(nf.error().status == Status::invalid);
  }
}

// ====================================================================
// 4. refactor invariants
// ====================================================================

TEST_CASE("sparse LU builtin: refactor invariants")
{
  const auto base = random_dominant(45, 0.08, 31);
  const auto nn = ux(base.pattern.n);
  // same pattern, new values: off-diagonals shrink, the diagonal grows,
  // so every value set stays dominant
  const auto values_for = [&](std::uint32_t seed)
  {
    Rng rng(seed);
    std::uniform_real_distribution<double> scale(0.5, 2.0);
    auto v = base.values;
    for (int c = 0; c < base.pattern.n; ++c) {
      for (int q = base.pattern.col_ptr[c]; q < base.pattern.col_ptr[c + 1];
           ++q)
      {
        const bool d = base.pattern.row_idx[q] == c;
        v[ux(q)] *= d ? 1.0 + scale(rng) : 0.5 * scale(rng);
      }
    }
    return v;
  };
  auto sym = analyze(Backend::builtin, base.pattern);
  REQUIRE(sym.has_value());

  SUBCASE("refactor with new values equals a fresh factor bit for bit")
  {
    Numeric reused(*sym);
    REQUIRE(reused.factor(base.values).has_value());
    for (std::uint32_t k = 0; k < 12; ++k) {
      const auto v = values_for(1000 + k);
      REQUIRE(v.size() == base.values.size());
      REQUIRE(reused.refactor(v).has_value());
      Numeric fresh(*sym);
      REQUIRE(fresh.factor(v).has_value());
      auto x1 = random_vec(nn, k);
      auto x2 = x1;
      REQUIRE(reused.solve(x1).has_value());
      REQUIRE(fresh.solve(x2).has_value());
      CHECK(bits_equal(x1, x2));
      CHECK(reused.fill_nnz() == fresh.fill_nnz());
    }
    CHECK(reused.stats().factors == 1);
    CHECK(reused.stats().refactors == 12);
    CHECK(reused.stats().solves == 12);
  }

  SUBCASE("a failed refactor leaves no stale factors")
  {
    Numeric num(*sym);
    REQUIRE(num.factor(base.values).has_value());
    auto bad = base.values;
    // NaN on the diagonal of row 20: rows 0..19 refactored, then stop
    for (int q = base.pattern.col_ptr[20]; q < base.pattern.col_ptr[21]; ++q) {
      if (base.pattern.row_idx[q] == 20) {
        bad[ux(q)] = k_nan;
      }
    }
    const auto r = num.refactor(bad);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::invalid_value);
    CHECK(r.error().col == LuCol {20});
    CHECK_FALSE(num.factored());
    CHECK(num.fill_nnz() == 0);
    Vec rhs(nn, 1.0);
    const auto sr = num.solve(rhs);
    REQUIRE_FALSE(sr.has_value());
    CHECK(sr.error().status == Status::invalid);
    // the next refactor is a factor (counted as one) and is clean: the
    // workspace left by the failure is all zeros
    const auto good = values_for(77);
    REQUIRE(num.refactor(good).has_value());
    CHECK(num.stats().factors == 2);
    CHECK(num.stats().refactors == 1);
    Numeric fresh(*sym);
    REQUIRE(fresh.factor(good).has_value());
    auto x1 = random_vec(nn, 5);
    auto x2 = x1;
    REQUIRE(num.solve(x1).has_value());
    REQUIRE(fresh.solve(x2).has_value());
    CHECK(bits_equal(x1, x2));
  }

  SUBCASE("many factor / refactor cycles stay accurate")
  {
    Numeric num(*sym);
    for (std::uint32_t k = 0; k < 60; ++k) {
      Sys s {.pattern = base.pattern, .values = values_for(2000 + (k % 7))};
      const auto r =
          (k % 5 == 0) ? num.factor(s.values) : num.refactor(s.values);
      REQUIRE(r.has_value());
      const auto xt = random_vec(nn, k);
      auto x = csc_mul(s, xt);
      const auto b = x;
      REQUIRE(num.solve(x).has_value());
      CHECK(rel_diff(x, xt) <= 1e-11);
      CHECK(residual_rel(s, x, b) <= 1e-13);
    }
    CHECK(num.stats().factors + num.stats().refactors == 60);
  }

  SUBCASE("many right-hand sides reuse one factorisation")
  {
    Numeric num(*sym);
    REQUIRE(num.factor(base.values).has_value());
    for (std::uint32_t k = 0; k < 16; ++k) {
      const auto xt = random_vec(nn, 300 + k);
      auto x = csc_mul(base, xt);
      auto again = x;
      REQUIRE(num.solve(x).has_value());
      REQUIRE(num.solve(again).has_value());
      CHECK(bits_equal(x, again));  // the factors are not modified
      CHECK(rel_diff(x, xt) <= 1e-12);
    }
    CHECK(num.stats().factors == 1);
    CHECK(num.stats().solves == 32);
  }

  SUBCASE("profile option accumulates timings")
  {
    Options prof;
    prof.profile = true;
    auto psym = analyze(Backend::builtin, base.pattern, prof);
    REQUIRE(psym.has_value());
    Numeric num(*psym);
    REQUIRE(num.factor(base.values).has_value());
    Vec x(nn, 1.0);
    REQUIRE(num.solve(x).has_value());
    CHECK(num.stats().factor_seconds >= 0.0);
    CHECK(num.stats().solve_seconds >= 0.0);
  }
}

// ====================================================================
// 5. no allocation after the first factor
// ====================================================================

TEST_CASE("sparse LU builtin: memory is fixed after the first factor")
{
  const auto s = random_dominant(60, 0.05, 41);
  auto sym = analyze(Backend::builtin, s.pattern);
  REQUIRE(sym.has_value());
  const auto sym_bytes = (*sym)->memory_bytes();
  CHECK(sym_bytes > sizeof(Symbolic));

  Numeric num(*sym);
  CHECK(num.memory_bytes() == sizeof(Numeric));  // nothing before factor
  REQUIRE(num.factor(s.values).has_value());
  const auto bytes = num.memory_bytes();
  const auto fill = num.fill_nnz();
  // l, u, d and the dense work row w: fill + n doubles at least
  CHECK(bytes >= sizeof(Numeric) + (sizeof(double) * (fill + 60)));

  auto bad = s.values;
  bad[0] = k_nan;  // column 0 holds the (0, 0) pivot first: row 0 fails
  for (std::uint32_t k = 0; k < 40; ++k) {
    if (k % 9 == 4) {
      CHECK_FALSE(num.refactor(bad).has_value());
      CHECK(num.memory_bytes() == bytes);  // a failure keeps the buffers
    }
    REQUIRE(num.refactor(s.values).has_value());
    auto x = random_vec(60, k);
    REQUIRE(num.solve(x).has_value());
    CHECK(num.memory_bytes() == bytes);
    CHECK(num.fill_nnz() == fill);
  }
  CHECK((*sym)->memory_bytes() == sym_bytes);

  // deterministic: a second Numeric of the same Symbolic is the same size
  Numeric other(*sym);
  REQUIRE(other.factor(s.values).has_value());
  CHECK(other.memory_bytes() == bytes);
}

// ====================================================================
// 6. one Symbolic, many Numerics
// ====================================================================

TEST_CASE("sparse LU builtin: one Symbolic shared by many Numerics")
{
  const auto s = random_dominant(50, 0.07, 51);
  auto sym = analyze(Backend::builtin, s.pattern);
  REQUIRE(sym.has_value());
  const auto bytes = (*sym)->memory_bytes();
  const Pattern before = (*sym)->pattern();

  constexpr int k_count = 8;
  std::vector<Numeric> nums;
  std::vector<Sys> systems;
  for (int k = 0; k < k_count; ++k) {
    nums.emplace_back(*sym);
    Sys v {.pattern = s.pattern, .values = s.values};
    Rng rng(static_cast<std::uint32_t>(k) + 9);
    std::uniform_real_distribution<double> f(0.3, 0.9);
    for (int c = 0; c < 50; ++c) {
      for (int q = s.pattern.col_ptr[c]; q < s.pattern.col_ptr[c + 1]; ++q) {
        if (s.pattern.row_idx[q] != c) {
          v.values[ux(q)] *= f(rng);
        }
      }
    }
    systems.push_back(std::move(v));
  }
  // interleaved: factor all, then solve all (each must keep its own
  // factors)
  for (int k = 0; k < k_count; ++k) {
    REQUIRE(nums[ux(k)].factor(systems[ux(k)].values).has_value());
  }
  for (int k = 0; k < k_count; ++k) {
    const auto& sk = systems[ux(k)];
    const auto xt = random_vec(50, 70 + static_cast<std::uint32_t>(k));
    auto x = csc_mul(sk, xt);
    const auto ref = dense_reference(sk, x);
    REQUIRE(nums[ux(k)].solve(x).has_value());
    CHECK(rel_diff(x, ref) <= 1e-12);
    CHECK(rel_diff(x, xt) <= 1e-12);
  }
  CHECK((*sym)->memory_bytes() == bytes);
  CHECK((*sym)->pattern() == before);
  CHECK(sym->use_count() == k_count + 1);

  // a fresh analysis is indistinguishable: same size, same answers
  auto again = analyze(Backend::builtin, s.pattern);
  REQUIRE(again.has_value());
  CHECK((*again)->memory_bytes() == bytes);
  Numeric n2(*again);
  REQUIRE(n2.factor(systems[3].values).has_value());
  auto x1 = random_vec(50, 1);
  auto x2 = x1;
  REQUIRE(n2.solve(x1).has_value());
  REQUIRE(nums[3].solve(x2).has_value());
  CHECK(bits_equal(x1, x2));

  // the Numerics keep the Symbolic alive
  const std::weak_ptr<const Symbolic> weak = *sym;
  sym = std::unexpected(Error {});
  CHECK_FALSE(weak.expired());
  nums.clear();
  CHECK(weak.expired());
}

// ====================================================================
// 7. pattern edge cases
// ====================================================================

TEST_CASE("sparse LU builtin: pattern edge cases")
{
  SUBCASE("duplicates merged and summed through the scatter map")
  {
    RawPatternBuilder pb(3);
    // assembly order with duplicates, unsorted
    const std::vector<Trip> ts {
        {.r = 2, .c = 2, .v = 1.0},
        {.r = 0, .c = 0, .v = 2.0},
        {.r = 1, .c = 0, .v = -1.0},
        {.r = 2, .c = 2, .v = 3.0},
        {.r = 0, .c = 0, .v = 1.0},
        {.r = 0, .c = 2, .v = 0.5},
        {.r = 1, .c = 1, .v = 4.0},
        {.r = 1, .c = 0, .v = -1.0},
    };
    for (const auto& t : ts) {
      pb.add(t.r, t.c);
    }
    CHECK(pb.size() == ts.size());
    IndexVector<Index> slot;
    const auto p = pb.finish(slot);
    CHECK(p.nnz() == 5);
    CHECK(p.col_ptr == std::vector<int> {0, 2, 3, 5});
    CHECK(p.row_idx == std::vector<int> {0, 1, 1, 0, 2});
    REQUIRE(slot.size() == ts.size());
    CHECK(slot[0] == slot[3]);
    CHECK(slot[1] == slot[4]);
    CHECK(slot[2] == slot[7]);
    // two assemblies with the same order write straight into CSC
    for (const double scale : {1.0, -2.5}) {
      Vec v(p.nnz(), 0.0);
      for (const Index k : indices(slot)) {
        v[ux(slot[k])] += scale * ts[k].v;
      }
      const Sys s {.pattern = p, .values = v};
      const auto a = to_dense(s);
      CHECK(a[0] == doctest::Approx(3.0 * scale));
      CHECK(a[3] == doctest::Approx(-2.0 * scale));
      CHECK(a[8] == doctest::Approx(4.0 * scale));
      CHECK(a[2] == doctest::Approx(0.5 * scale));
      const auto xt = random_vec(3, 2);
      const auto b = csc_mul(s, xt);
      const auto x = builtin_solve(s, b);
      REQUIRE(x.has_value());
      CHECK(rel_diff(*x, xt) <= 1e-14);
    }
  }

  SUBCASE("malformed raw CSC patterns are invalid at analyze")
  {
    const auto status_of = [](const Pattern& p)
    {
      const auto r = analyze(Backend::builtin, p);
      return r ? Status::ok : r.error().status;
    };
    // unsorted rows in a column
    CHECK(status_of({.n = 2, .col_ptr = {0, 2, 3}, .row_idx = {1, 0, 1}})
          == Status::invalid);
    // duplicate row in a column
    CHECK(status_of({.n = 2, .col_ptr = {0, 2, 3}, .row_idx = {0, 0, 1}})
          == Status::invalid);
    // row out of range
    CHECK(status_of({.n = 2, .col_ptr = {0, 1, 2}, .row_idx = {0, 2}})
          == Status::invalid);
    // col_ptr of the wrong size / not starting at 0 / decreasing
    CHECK(status_of({.n = 2, .col_ptr = {0, 2}, .row_idx = {0, 1}})
          == Status::invalid);
    CHECK(status_of({.n = 2, .col_ptr = {1, 1, 2}, .row_idx = {0, 1}})
          == Status::invalid);
    CHECK(status_of({.n = 2, .col_ptr = {0, 2, 1}, .row_idx = {0}})
          == Status::invalid);
    // negative n
    CHECK(status_of({.n = -1, .col_ptr = {}, .row_idx = {}})
          == Status::invalid);
    // well formed
    CHECK(status_of({.n = 2, .col_ptr = {0, 2, 3}, .row_idx = {0, 1, 1}})
          == Status::ok);
  }

  SUBCASE("an empty row is structurally singular at analyze")
  {
    std::vector<Trip> ts;
    for (int i = 0; i < 6; ++i) {
      if (i != 3) {
        ts.push_back({.r = i, .c = i, .v = 1.0});
      }
    }
    ts.push_back({.r = 4, .c = 3, .v = 1.0});  // column 3 not empty
    const auto s = from_triplets(6, ts);
    const auto r = analyze(Backend::builtin, s.pattern);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::singular);
    CHECK(r.error().col == LuCol {3});
  }

  SUBCASE("an empty column is structurally singular at analyze")
  {
    std::vector<Trip> ts;
    for (int i = 0; i < 6; ++i) {
      if (i != 2) {
        ts.push_back({.r = i, .c = i, .v = 1.0});
      }
    }
    ts.push_back({.r = 2, .c = 0, .v = 1.0});  // row 2 not empty
    const auto r = analyze(Backend::builtin, from_triplets(6, ts).pattern);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::singular);
    CHECK(r.error().col == LuCol {2});
  }

  SUBCASE("a pure permutation needs row exchanges: singular at analyze")
  {
    std::vector<Trip> ts;
    ts.reserve(5);
    for (int i = 0; i < 5; ++i) {
      ts.push_back({.r = i, .c = 4 - i, .v = 1.0});
    }
    // the centre (2, 2) is on the anti-diagonal; row 0 has no diagonal
    const auto r = analyze(Backend::builtin, from_triplets(5, ts).pattern);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::singular);
    CHECK(r.error().col == LuCol {0});
  }

  SUBCASE("no perfect matching: singular at analyze")
  {
    // rows 0 and 1 both only in column 0
    const auto r = analyze(Backend::builtin,
                           from_triplets(3,
                                         {
                                             {.r = 0, .c = 0, .v = 1.0},
                                             {.r = 1, .c = 0, .v = 1.0},
                                             {.r = 2, .c = 1, .v = 1.0},
                                             {.r = 2, .c = 2, .v = 1.0},
                                         })
                               .pattern);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::singular);
    CHECK(r.error().col == LuCol {1});
  }

  SUBCASE("structurally fine, numerically rank deficient: caught at factor")
  {
    // rows 1 and 2 equal
    const auto s = from_triplets(3,
                                 {
                                     {.r = 0, .c = 0, .v = 2.0},
                                     {.r = 1, .c = 1, .v = 1.0},
                                     {.r = 1, .c = 2, .v = 3.0},
                                     {.r = 2, .c = 1, .v = 1.0},
                                     {.r = 2, .c = 2, .v = 3.0},
                                 });
    REQUIRE(analyze(Backend::builtin, s.pattern).has_value());
    const auto x = builtin_solve(s, Vec {1.0, 1.0, 1.0});
    REQUIRE_FALSE(x.has_value());
    CHECK(flagged(x.error().status));
  }
}

// ====================================================================
// 7b. untrusted CSC input: every malformed kind is `invalid`, never an
//     abort (analyze validates in O(n + nnz) before any indexing)
// ====================================================================

namespace
{

[[nodiscard]] Status analyze_status(const Pattern& p)
{
  const auto r = analyze(Backend::builtin, p);
  return r ? Status::ok : r.error().status;
}

/// Independent reference of a well-formed CSC pattern (64-bit
/// arithmetic, every index range-checked before it is read).
[[nodiscard]] bool reference_well_formed(const Pattern& p)
{
  const auto n = static_cast<std::int64_t>(p.n);
  const auto nnz = static_cast<std::int64_t>(p.row_idx.size());
  if (n < 0 || static_cast<std::int64_t>(p.col_ptr.size()) != n + 1) {
    return false;
  }
  if (p.col_ptr.front() != 0 || p.col_ptr.back() != nnz) {
    return false;
  }
  for (Index j = 0; j < p.n; ++j) {
    const std::int64_t b = p.col_ptr[j];
    const std::int64_t e = p.col_ptr[j + 1];
    if (b < 0 || e < b || e > nnz) {
      return false;
    }
    for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
      const std::int64_t r = p.row_idx[q];
      if (r < 0 || r >= n) {
        return false;
      }
      if (q > p.col_ptr[j] && p.row_idx[q - 1] >= r) {
        return false;
      }
    }
  }
  return true;
}

/// A random well-formed pattern, n in [0, 7], with its diagonal most of
/// the time (so analyze also reaches the backend and the factor).
[[nodiscard]] Pattern random_pattern(Rng& rng)
{
  const int n = std::uniform_int_distribution<int> {0, 7}(rng);
  std::bernoulli_distribution diag {0.8};
  std::bernoulli_distribution off {0.3};
  RawPatternBuilder pb(n);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      if ((i == j && diag(rng)) || (i != j && off(rng))) {
        pb.add(i, j);
      }
    }
  }
  IndexVector<Index> slot;
  return pb.finish(slot);
}

/// One random structural mutation (or none) of a pattern.
void mutate(Pattern& p, Rng& rng)
{
  const auto pick = [&](Index size)
  { return std::uniform_int_distribution<Index> {0, size - 1}(rng); };
  const auto any = [&](int lo, int hi)
  { return std::uniform_int_distribution<int> {lo, hi}(rng); };
  const Index nnz = p.row_idx.size();
  if (p.col_ptr.empty()) {
    p.col_ptr.push_back(any(-1, 1));  // a cleared pattern regrows
    return;
  }
  switch (any(0, 11)) {
    case 0:  // no mutation
      break;
    case 1:  // a col_ptr entry anywhere in [-2, nnz + 3]
      p.col_ptr[pick(p.col_ptr.size())] = any(-2, nnz + 3);
      break;
    case 2:  // a row index anywhere in [-2, n + 2]
      if (!p.row_idx.empty()) {
        p.row_idx[pick(p.row_idx.size())] = any(-2, p.n + 2);
      }
      break;
    case 3:  // swap two row indices (unsorted or harmless)
      if (p.row_idx.size() >= 2) {
        std::swap(p.row_idx[pick(p.row_idx.size())],
                  p.row_idx[pick(p.row_idx.size())]);
      }
      break;
    case 4:  // duplicate a row inside its column
      if (p.row_idx.size() >= 2) {
        const auto q = pick(p.row_idx.size() - 1);
        p.row_idx[q + 1] = p.row_idx[q];
      }
      break;
    case 5:  // extra / missing row index (nnz mismatch)
      if (any(0, 1) == 0 || p.row_idx.empty()) {
        p.row_idx.push_back(any(0, std::max(p.n - 1, 0)));
      } else {
        p.row_idx.pop_back();
      }
      break;
    case 6:  // extra / missing col_ptr entry (size mismatch)
      if (any(0, 1) == 0) {
        p.col_ptr.push_back(nnz);
      } else {
        p.col_ptr.pop_back();
      }
      break;
    case 7:  // a different n
      p.n = any(-2, p.n + 2);
      break;
    case 8:  // col_ptr[0] != 0
      p.col_ptr.front() = any(1, nnz + 2);
      break;
    case 9:  // a decreasing step past nnz (the r63b abort)
      if (p.col_ptr.size() >= 3) {
        p.col_ptr[pick(p.col_ptr.size() - 2) + 1] = nnz + any(1, 3);
      }
      break;
    case 10:  // extreme values
      if (!p.row_idx.empty()) {
        p.row_idx[pick(p.row_idx.size())] = any(0, 1) == 0
            ? std::numeric_limits<int>::max()
            : std::numeric_limits<int>::min();
      } else {
        p.col_ptr.back() = std::numeric_limits<int>::max();
      }
      break;
    default:  // everything cleared but n
      p.col_ptr.clear();
      p.row_idx.clear();
      break;
  }
}

}  // namespace

TEST_CASE("sparse LU builtin: malformed CSC input is invalid, never an abort")
{
  const auto expect_invalid = [](const Pattern& p)
  {
    CHECK_FALSE(reference_well_formed(p));
    CHECK(analyze_status(p) == Status::invalid);
    // the cache goes through the same validation and stores nothing
    SymbolicCache cache;
    const auto c = cache.get(Backend::builtin, p);
    REQUIRE_FALSE(c.has_value());
    CHECK(c.error().status == Status::invalid);
    CHECK(cache.size() == 0);
  };
  constexpr int k_imax = std::numeric_limits<int>::max();
  constexpr int k_imin = std::numeric_limits<int>::min();

  SUBCASE("col_ptr[0] is not 0")
  {
    expect_invalid({.n = 2, .col_ptr = {1, 1, 2}, .row_idx = {0, 1}});
    expect_invalid({.n = 2, .col_ptr = {-1, 1, 2}, .row_idx = {0, 1}});
  }

  SUBCASE("col_ptr[n] is not nnz")
  {
    expect_invalid({.n = 2, .col_ptr = {0, 1, 1}, .row_idx = {0, 1}});
    expect_invalid({.n = 2, .col_ptr = {0, 1, 3}, .row_idx = {0, 1}});
    expect_invalid({.n = 2, .col_ptr = {0, 1, k_imax}, .row_idx = {0, 1}});
  }

  SUBCASE("col_ptr decreasing past nnz before the last column")
  {
    // the r63b abort: column 0 claimed rows [0, 2) of a 1-entry row_idx
    expect_invalid({.n = 2, .col_ptr = {0, 2, 1}, .row_idx = {0}});
    expect_invalid({.n = 3, .col_ptr = {0, 9, 2, 2}, .row_idx = {0, 1}});
    expect_invalid({.n = 3, .col_ptr = {0, k_imax, 0, 2}, .row_idx = {0, 1}});
  }

  SUBCASE("col_ptr decreasing inside [0, nnz]")
  {
    expect_invalid({.n = 3, .col_ptr = {0, 2, 1, 3}, .row_idx = {0, 1, 2}});
  }

  SUBCASE("negative col_ptr in the middle")
  {
    expect_invalid({.n = 3, .col_ptr = {0, -1, 1, 2}, .row_idx = {0, 1}});
    expect_invalid({.n = 3, .col_ptr = {0, k_imin, 1, 2}, .row_idx = {0, 1}});
  }

  SUBCASE("col_ptr of the wrong size")
  {
    expect_invalid({.n = 2, .col_ptr = {0, 2}, .row_idx = {0, 1}});
    expect_invalid({.n = 2, .col_ptr = {0, 1, 2, 2}, .row_idx = {0, 1}});
    expect_invalid({.n = 2, .col_ptr = {}, .row_idx = {0, 1}});
    expect_invalid({.n = 0, .col_ptr = {}, .row_idx = {}});
  }

  SUBCASE("row index out of range")
  {
    expect_invalid({.n = 2, .col_ptr = {0, 1, 2}, .row_idx = {0, 2}});
    expect_invalid({.n = 2, .col_ptr = {0, 1, 2}, .row_idx = {-1, 1}});
    expect_invalid({.n = 2, .col_ptr = {0, 1, 2}, .row_idx = {0, k_imax}});
    expect_invalid({.n = 2, .col_ptr = {0, 1, 2}, .row_idx = {k_imin, 1}});
  }

  SUBCASE("duplicate row in a column")
  {
    expect_invalid({.n = 2, .col_ptr = {0, 2, 3}, .row_idx = {0, 0, 1}});
    expect_invalid(
        {.n = 3, .col_ptr = {0, 1, 2, 5}, .row_idx = {0, 1, 2, 2, 2}});
  }

  SUBCASE("unsorted rows in a column")
  {
    expect_invalid({.n = 2, .col_ptr = {0, 2, 3}, .row_idx = {1, 0, 1}});
    expect_invalid(
        {.n = 3, .col_ptr = {0, 3, 4, 5}, .row_idx = {0, 2, 1, 1, 2}});
  }

  SUBCASE("negative n")
  {
    expect_invalid({.n = -1, .col_ptr = {}, .row_idx = {}});
    expect_invalid({.n = -1, .col_ptr = {0}, .row_idx = {}});
    expect_invalid({.n = k_imin, .col_ptr = {0}, .row_idx = {}});
  }

  SUBCASE("entries with n = 0")
  {
    expect_invalid({.n = 0, .col_ptr = {0}, .row_idx = {0}});
    expect_invalid({.n = 0, .col_ptr = {1}, .row_idx = {0}});
  }

  SUBCASE("rows reach past nnz with col_ptr[n] == nnz")
  {
    // no read beyond row_idx even though col_ptr[1] > nnz
    expect_invalid({.n = 3, .col_ptr = {0, 4, 4, 1}, .row_idx = {0}});
  }

  SUBCASE("PatternBuilder entries out of range build an invalid pattern")
  {
    for (const auto& [n, r, c] :
         std::vector<std::array<int, 3>> {
             {2, 2, 0},
             {2, 0, 2},
             {2, -1, 0},
             {2, 0, -1},
             {2, k_imax, 0},
             {-1, 0, 0},
         })
    {
      CAPTURE(n);
      CAPTURE(r);
      CAPTURE(c);
      RawPatternBuilder pb(n);
      if (n > 0) {
        pb.add(0, 0);
      }
      pb.add(r, c);
      IndexVector<Index> slot;
      const auto p = pb.finish(slot);
      CHECK(slot == std::vector<int>(pb.size(), -1));
      expect_invalid(p);
    }
  }

  SUBCASE("a Numeric without a Symbolic is invalid at every call")
  {
    Numeric num {nullptr};
    const Vec values {1.0};
    const auto f = num.factor(values);
    REQUIRE_FALSE(f.has_value());
    CHECK(f.error().status == Status::invalid);
    const auto rf = num.refactor(values);
    REQUIRE_FALSE(rf.has_value());
    CHECK(rf.error().status == Status::invalid);
    Vec rhs {1.0};
    const auto s = num.solve(rhs);
    REQUIRE_FALSE(s.has_value());
    CHECK(s.error().status == Status::invalid);
    CHECK_FALSE(num.factored());
    CHECK(num.fill_nnz() == 0);
  }

  SUBCASE("the well-formed neighbours stay valid")
  {
    CHECK(analyze_status({.n = 2, .col_ptr = {0, 2, 3}, .row_idx = {0, 1, 1}})
          == Status::ok);
    CHECK(analyze_status({.n = 0, .col_ptr = {0}, .row_idx = {}})
          == Status::ok);
    // well formed but structurally singular: not `invalid`
    CHECK(analyze_status({.n = 2, .col_ptr = {0, 0, 1}, .row_idx = {1}})
          == Status::singular);
  }
}

TEST_CASE("sparse LU builtin: random CSC mutations never abort")
{
  // ~1500 deterministic mutations of small patterns: analyze agrees with
  // an independent reference (valid -> not `invalid`, malformed ->
  // `invalid`); every valid one is factored and solved, and wrong value
  // / rhs sizes stay `invalid`.
  // Fixed seed on purpose: a reproducible mutation sequence.
  Rng rng {20261202U};  // NOLINT(bugprone-random-generator-seed)
  std::uniform_real_distribution<double> val {-1.0, 1.0};
  int n_valid = 0;
  int n_invalid = 0;
  for (int it = 0; it < 1500; ++it) {
    auto p = random_pattern(rng);
    mutate(p, rng);
    if (it % 3 == 0) {
      mutate(p, rng);  // some double mutations
    }
    CAPTURE(it);
    const bool ok_ref = reference_well_formed(p);
    const auto sym = analyze(Backend::builtin, p);
    if (!ok_ref) {
      ++n_invalid;
      REQUIRE_FALSE(sym.has_value());
      CHECK(sym.error().status == Status::invalid);
      continue;
    }
    ++n_valid;
    if (!sym) {
      CHECK(sym.error().status == Status::singular);
      continue;
    }
    Numeric num(*sym);
    const auto nnz = ux(p.nnz());
    Vec values(nnz);
    for (std::size_t q = 0; q < nnz; ++q) {
      values[q] = val(rng);
    }
    // a dominant diagonal half the time, arbitrary values otherwise
    if (it % 2 == 0) {
      for (Index j = 0; j < p.n; ++j) {
        for (Index q = p.col_ptr[j]; q < p.col_ptr[j + 1]; ++q) {
          if (p.row_idx[q] == j) {
            values[ux(q)] = 10.0 + dbl(ux(j));
          }
        }
      }
    }
    Vec too_many(values);
    too_many.push_back(1.0);
    const auto bad = num.factor(too_many);
    REQUIRE_FALSE(bad.has_value());
    CHECK(bad.error().status == Status::invalid);
    const auto f = num.factor(values);
    if (!f) {
      const auto st = f.error().status;
      CHECK((st == Status::singular || st == Status::tiny_pivot
             || st == Status::growth));
      continue;
    }
    Vec rhs(ux(p.n), 1.0);
    const auto s = num.solve(rhs);
    CHECK(s.has_value());
    Vec wrong(ux(p.n) + 1, 1.0);
    const auto sw = num.solve(wrong);
    REQUIRE_FALSE(sw.has_value());
    CHECK(sw.error().status == Status::invalid);
  }
  // both sides of the boundary are exercised
  CHECK(n_valid > 100);
  CHECK(n_invalid > 500);
}

// ====================================================================
// 8. randomized property test
// ====================================================================

namespace
{
/// One property case: builtin vs dense reference vs KLU (when present).
void property_case(int n, std::uint32_t seed, bool lu_product, bool klu)
{
  const double density = std::array {0.02, 0.06, 0.15, 0.4}[seed % 4];
  const auto s = lu_product ? random_lu_product(n, density, seed)
                            : random_dominant(n, density, seed);
  CAPTURE(n);
  CAPTURE(seed);
  CAPTURE(density);
  CAPTURE(lu_product);
  const auto nn = ux(n);
  const auto xt = random_vec(nn, seed);
  const auto b = csc_mul(s, xt);
  auto sym = analyze(Backend::builtin, s.pattern);
  REQUIRE(sym.has_value());
  Numeric num(*sym);
  REQUIRE(num.factor(s.values).has_value());
  CHECK(num.fill_nnz() == boolean_fill(s.pattern));
  auto x = b;
  REQUIRE(num.solve(x).has_value());
  const auto a = to_dense(s);
  const auto ref = dense_reference(s, b);
  REQUIRE(ref.size() == nn);
  const double tol = lu_product ? std::max(1e-12, forward_tol(a, nn)) : 1e-11;
  CHECK(rel_diff(x, ref) <= tol);
  CHECK(residual_rel(s, x, b) <= 1e-12);
  if (klu) {
    const auto xk = lu_solve(Backend::klu, s, b);
    REQUIRE(xk.has_value());
    CHECK(rel_diff(x, *xk) <= std::max(1e-11, 2.0 * tol));
  }
}
}  // namespace

TEST_CASE("sparse LU builtin: randomized property test")
{
  const bool klu = have_klu();
  if (!klu) {
    MESSAGE("KLU plugin not found: builtin vs dense reference only");
  }
  // 120 seeded cases, n 1..60; every 4th a non-dominant A = L U
  for (std::uint32_t k = 0; k < 120; ++k) {
    const int n = 1 + static_cast<int>((k * 37) % 60);
    property_case(n, 9000 + k, k % 4 == 3, klu);
  }
}

TEST_CASE("sparse LU builtin: bench property test and large sizes"
          * doctest::skip())
{
  // the bigger sizes the default run leaves out (seconds at -O0):
  // ./gtlu_tests -tc='sparse LU builtin: bench*' --no-skip
  const bool klu = have_klu();
  for (std::uint32_t k = 0; k < 300; ++k) {
    const int n = 1 + static_cast<int>((k * 53) % 120);
    property_case(n, 19000 + k, k % 5 == 4 && n <= 60, klu);
  }
  for (const double density : {0.006, 0.02}) {
    const auto s = random_dominant(500, density, 77);
    const auto xt = random_vec(500, 77);
    const auto b = csc_mul(s, xt);
    const auto x = builtin_solve(s, b);
    REQUIRE(x.has_value());
    const auto ref = dense_reference(s, b);
    REQUIRE(ref.size() == 500);
    CHECK(rel_diff(*x, ref) <= 1e-12);
  }
}

// ====================================================================
// 9. concurrency
// ====================================================================

TEST_CASE("sparse LU builtin: 16 threads on one shared Symbolic")
{
  const auto s = random_dominant(40, 0.08, 61);
  auto sym = analyze(Backend::builtin, s.pattern);
  REQUIRE(sym.has_value());
  const SymbolicPtr& shared = *sym;
  constexpr int k_threads = 16;
  constexpr int k_iters = 8;
  // one slot per thread, written only by that thread, read after join
  std::vector<double> max_err(k_threads, 0.0);
  std::vector<int> failures(k_threads, 0);
  {
    std::vector<std::jthread> pool;
    pool.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      pool.emplace_back(
          [&, t]
          {
            Rng rng(static_cast<std::uint32_t>(t) + 4242);
            std::uniform_real_distribution<double> f(0.2, 1.0);
            Numeric num(shared);
            Sys mine {.pattern = s.pattern, .values = s.values};
            for (int it = 0; it < k_iters; ++it) {
              for (int c = 0; c < 40; ++c) {
                for (int q = s.pattern.col_ptr[c]; q < s.pattern.col_ptr[c + 1];
                     ++q)
                {
                  const bool d = s.pattern.row_idx[q] == c;
                  mine.values[ux(q)] = s.values[ux(q)] * (d ? 1.0 : f(rng));
                }
              }
              if (!num.refactor(mine.values)) {
                ++failures[ux(t)];
                continue;
              }
              const auto xt = random_vec(40, static_cast<std::uint32_t>(rng()));
              auto x = csc_mul(mine, xt);
              if (!num.solve(x)) {
                ++failures[ux(t)];
                continue;
              }
              max_err[ux(t)] = std::max(max_err[ux(t)], rel_diff(x, xt));
            }
          });
    }
  }  // jthreads join here
  for (int t = 0; t < k_threads; ++t) {
    CAPTURE(t);
    CHECK(failures[ux(t)] == 0);
    CHECK(max_err[ux(t)] <= 1e-12);
  }
  CHECK(shared.use_count() == 1);  // the Numerics are gone
}

// ====================================================================
// 10. ill-conditioned matrices
// ====================================================================

TEST_CASE("sparse LU builtin: ill-conditioned gallery matrices")
{
  SUBCASE("Hilbert n 2..12 (kappa ~ e^{3.5 n})")
  {
    double last_kappa = 0.0;
    for (std::size_t n = 2; n <= 12; n += 2) {
      const auto out = check_ill(
          from_dense(hilbert(n), static_cast<int>(n), /*keep_diag=*/true),
          static_cast<std::uint32_t>(n));
      CHECK(out.kappa > last_kappa);
      last_kappa = out.kappa;
    }
    CHECK(last_kappa > 1e14);
  }

  SUBCASE("Lotkin n 2..12")
  {
    for (std::size_t n = 2; n <= 12; n += 2) {
      check_ill(from_dense(lotkin(n), static_cast<int>(n), /*keep_diag=*/true),
                static_cast<std::uint32_t>(n) + 1);
    }
  }

  SUBCASE("Kahan n 4..12 (upper triangular: back substitution only)")
  {
    for (std::size_t n = 4; n <= 12; n += 4) {
      const auto s =
          from_dense(kahan(n, 1.2), static_cast<int>(n), /*keep_diag=*/true);
      const auto out = check_ill(s, static_cast<std::uint32_t>(n) + 2);
      CHECK(out.ok);
      // no fill below the diagonal
      auto sym = analyze(Backend::builtin, s.pattern);
      REQUIRE(sym.has_value());
      Numeric num(*sym);
      REQUIRE(num.factor(s.values).has_value());
      CHECK(num.fill_nnz() == (n * (n + 1)) / 2);
    }
  }

  SUBCASE("Frank n 4..12 (upper Hessenberg)")
  {
    for (std::size_t n = 4; n <= 12; n += 4) {
      check_ill(from_dense(frank(n), static_cast<int>(n), /*keep_diag=*/true),
                static_cast<std::uint32_t>(n) + 3);
    }
  }

  SUBCASE("Wilkinson growth matrix: the static order hits 2^{n-1}")
  {
    for (std::size_t n = 4; n <= 12; n += 4) {
      const auto a = wilkinson_growth(n);
      // partial pivoting picks the same rows (ties): growth 2^{n-1} in
      // the last column, which the static order reproduces exactly
      const auto f = dense_factor(a, n, /*pivot=*/false);
      REQUIRE(f.ok);
      CHECK(f.lu[(n * n) - 1]
            == doctest::Approx(std::ldexp(1.0, static_cast<int>(n) - 1)));
      const auto out =
          check_ill(from_dense(a, static_cast<int>(n), /*keep_diag=*/true),
                    static_cast<std::uint32_t>(n) + 4);
      CHECK(out.ok);  // κ is small (~n): within the growth-aware bound
      CHECK(out.growth >= std::ldexp(1.0, static_cast<int>(n) - 1) / dbl(n));
    }
  }
}

TEST_CASE("sparse LU builtin: the growth check on Wilkinson n = 60")
{
  // the static order (and GEPP) grows the last column to 2^59: no single
  // pivot of 1 looks small to the absolute test
  constexpr std::size_t n = 60;
  const auto s =
      from_dense(wilkinson_growth(n), static_cast<int>(n), /*keep_diag=*/true);
  const auto xt = random_vec(n, 60);
  const auto b = csc_mul(s, xt);

  SUBCASE("absolute, no growth check: status ok (the old behaviour)")
  {
    const auto x = builtin_solve(s, b, absolute_options());
    CHECK(x.has_value());
  }

  SUBCASE("absolute + growth_limit 1e8: growth at the row of max |U|")
  {
    Options o = absolute_options();
    o.growth_limit = 1e8;
    const auto x = builtin_solve(s, b, o);
    REQUIRE_FALSE(x.has_value());
    CHECK(x.error().status == Status::growth);
    CHECK(x.error().col == LuCol {59});  // d_59 = 2^59
  }

  SUBCASE("relative (default): row 40 fails first, |u| = 2^40 > 1e12")
  {
    // U(i, n-1) = 2^i and the pivots are 1: the relative test flags the
    // first row with 2^i >= 1e12 before the growth check at the end
    const auto x = builtin_solve(s, b);
    REQUIRE_FALSE(x.has_value());
    CHECK(x.error().status == Status::tiny_pivot);
    CHECK(x.error().col == LuCol {40});
    // the caller's fallback solves it (κ is small)
    const auto ref = dense_reference(s, b);
    REQUIRE(ref.size() == n);
    CHECK(all_finite(ref));
  }

  SUBCASE("relative without growth, n = 30: ok (2^29 < 1e12)")
  {
    const auto s30 = from_dense(wilkinson_growth(30), 30, /*keep_diag=*/true);
    Options o;
    o.growth_limit = 0.0;
    const auto xt30 = random_vec(30, 30);
    CHECK(builtin_solve(s30, csc_mul(s30, xt30), o).has_value());
    // with the default growth limit 1e8 < 2^29: flagged at row 29
    const auto g = builtin_solve(s30, csc_mul(s30, xt30));
    REQUIRE_FALSE(g.has_value());
    CHECK(g.error().status == Status::growth);
    CHECK(g.error().col == LuCol {29});
  }
}

TEST_CASE("sparse LU builtin: badly scaled D1 S D2")
{
  constexpr int n = 40;
  const auto s = random_dominant(n, 0.1, 2024);
  Rng rng(seed_of(7));
  std::uniform_int_distribution<int> ex(-27, 27);  // 2^±27 ~ 1e±8
  std::vector<int> e1(ux(n));
  std::vector<int> e2(ux(n));
  for (int i = 0; i < n; ++i) {
    e1[ux(i)] = ex(rng);
    e2[ux(i)] = ex(rng);
  }
  const auto scaled =
      [&](const std::vector<int>& r1, const std::vector<int>& c2)
  {
    Sys sc = s;
    for (int c = 0; c < n; ++c) {
      for (int q = s.pattern.col_ptr[c]; q < s.pattern.col_ptr[c + 1]; ++q) {
        const int r = s.pattern.row_idx[q];
        sc.values[ux(q)] = std::ldexp(s.values[ux(q)], r1[ux(r)] + c2[ux(c)]);
      }
    }
    return sc;
  };
  const auto yt = random_vec(ux(n), 3);
  const auto b = csc_mul(s, yt);

  SUBCASE("power-of-two scaling: the static LU is scaling-exact")
  {
    // LU(D1 S D2) = (D1 L D1⁻¹)(D1 U D2): with powers of two every
    // rounding commutes with the scaling, so x = D2⁻¹ y bit for bit
    // tolerance 0 (only exact-zero pivots fail) and no growth check: the
    // decisions themselves are not two-sided-scale invariant (next
    // subcases)
    const Options exact = absolute_options(0.0);
    const auto y = builtin_solve(s, b, exact);
    REQUIRE(y.has_value());
    Vec bs(ux(n));
    for (int i = 0; i < n; ++i) {
      bs[ux(i)] = std::ldexp(b[ux(i)], e1[ux(i)]);
    }
    const auto x = builtin_solve(scaled(e1, e2), bs, exact);
    REQUIRE(x.has_value());
    Vec expected(ux(n));
    for (int j = 0; j < n; ++j) {
      expected[ux(j)] = std::ldexp((*y)[ux(j)], -e2[ux(j)]);
    }
    CHECK(bits_equal(*x, expected));
  }

  SUBCASE("absolute mode flags a well-conditioned scaling (old behaviour)")
  {
    // |pivot| <= 1e-12 is absolute, so row / column scales whose product
    // is 2^-50 make a fine pivot "tiny"; the caller then takes the dense
    // fallback
    auto f1 = e1;
    auto f2 = e2;
    f1[ux(n / 2)] = -25;
    f2[ux(n / 2)] = -25;
    Vec bs(ux(n));
    for (int i = 0; i < n; ++i) {
      bs[ux(i)] = std::ldexp(b[ux(i)], f1[ux(i)]);
    }
    const auto x = builtin_solve(scaled(f1, f2), bs, absolute_options());
    REQUIRE_FALSE(x.has_value());
    CHECK(x.error().status == Status::tiny_pivot);
  }

  SUBCASE("relative mode is row-scaling invariant: no false tiny pivot")
  {
    // rows scaled by 2^-27..2^27 and one row by 2^-50 (equations in MW vs
    // p.u.): relative mode accepts every pivot and the answer is the
    // unscaled one bit for bit; absolute mode flags the 2^-50 row
    auto f1 = e1;
    f1[ux(n / 2)] = -50;
    const std::vector<int> none(ux(n), 0);
    const auto sc = scaled(f1, none);
    Vec bs(ux(n));
    for (int i = 0; i < n; ++i) {
      bs[ux(i)] = std::ldexp(b[ux(i)], f1[ux(i)]);
    }
    const auto y = builtin_solve(s, b);
    REQUIRE(y.has_value());
    const auto x = builtin_solve(sc, bs);
    REQUIRE(x.has_value());
    CHECK(bits_equal(*x, *y));
    CHECK(rel_diff(*x, yt) <= 1e-11);
    const auto old = builtin_solve(sc, bs, absolute_options());
    REQUIRE_FALSE(old.has_value());
    CHECK(old.error().status == Status::tiny_pivot);
  }

  SUBCASE("decimal scalings 1e-8..1e8: componentwise accurate or flagged")
  {
    std::uniform_real_distribution<double> ed(-8.0, 8.0);
    Vec d1(ux(n));
    Vec d2(ux(n));
    for (int i = 0; i < n; ++i) {
      d1[ux(i)] = std::pow(10.0, ed(rng));
      d2[ux(i)] = std::pow(10.0, ed(rng));
    }
    Sys sc = s;
    for (int c = 0; c < n; ++c) {
      for (int q = s.pattern.col_ptr[c]; q < s.pattern.col_ptr[c + 1]; ++q) {
        sc.values[ux(q)] =
            d1[ux(s.pattern.row_idx[q])] * s.values[ux(q)] * d2[ux(c)];
      }
    }
    Vec bs(ux(n));
    for (int i = 0; i < n; ++i) {
      bs[ux(i)] = d1[ux(i)] * b[ux(i)];
    }
    // κ(D1 S D2) is astronomically large but meaningless here: the
    // static LU is (nearly) scaling-invariant, so the right measure is
    // componentwise, D2 x against y_true
    const auto check_scaled = [&](const Expected<Vec>& x)
    {
      REQUIRE(x.has_value());
      Vec unscaled(ux(n));
      for (int j = 0; j < n; ++j) {
        unscaled[ux(j)] = d2[ux(j)] * (*x)[ux(j)];
      }
      CHECK(rel_diff(unscaled, yt) <= 1e-11);
    };
    const Options exact = absolute_options(0.0);
    check_scaled(builtin_solve(sc, bs, exact));
    const auto dflt = builtin_solve(sc, bs);
    if (dflt) {
      check_scaled(dflt);
    } else {
      CHECK((dflt.error().status == Status::tiny_pivot
             || dflt.error().status == Status::growth));
    }
  }
}

TEST_CASE("sparse LU builtin: randsvd Givens products")
{
  constexpr std::size_t n = 24;
  for (const double kappa : {1e4, 1e8, 1e12}) {
    int ok = 0;
    for (std::uint32_t seed = 1; seed <= 3; ++seed) {
      const auto a = givens_randsvd(n, kappa, 2 * n, seed);
      if (kappa <= 1e8) {
        // the generator: κ₂ = κ, κ∞ within a factor n of it
        const double ki = cond_inf(a, n);
        CAPTURE(ki);
        CHECK(ki >= kappa / (2.0 * dbl(n)));
        CHECK(ki <= kappa * 2.0 * dbl(n));
      }
      const auto out = check_ill(
          from_dense(a, static_cast<int>(n), /*keep_diag=*/true), seed + 10);
      ok += out.ok ? 1 : 0;
    }
    CAPTURE(kappa);
    if (kappa <= 1e8) {
      CHECK(ok >= 1);
    }
  }
}

TEST_CASE("sparse LU builtin: power-flow Jacobian toward the nose")
{
  SUBCASE("analytic Jacobian matches finite differences")
  {
    const auto g = ring_grid(6);
    PfState st = flat_start(g);
    Rng rng(seed_of(5));
    std::uniform_real_distribution<double> u(-0.2, 0.2);
    for (std::size_t i = 1; i < ux(g.nb); ++i) {
      st.th[i] = u(rng);
      st.v[i] = 1.0 + (0.5 * u(rng));
    }
    const auto j = to_dense(from_triplets(2 * (g.nb - 1), pf_jacobian(g, st)));
    const auto m = ux(2 * (g.nb - 1));
    constexpr double h = 1e-6;
    for (std::size_t c = 0; c < m; ++c) {
      auto sp = st;
      auto sm = st;
      const auto bus = 1 + (c / 2);
      auto& xp = (c % 2 == 0) ? sp.th[bus] : sp.v[bus];
      auto& xm = (c % 2 == 0) ? sm.th[bus] : sm.v[bus];
      xp += h;
      xm -= h;
      const auto fp = pf_mismatch(g, sp, 0.0);
      const auto fm = pf_mismatch(g, sm, 0.0);
      for (std::size_t r = 0; r < m; ++r) {
        const double fd = (fp[r] - fm[r]) / (2.0 * h);
        CAPTURE(r);
        CAPTURE(c);
        CHECK(j[(r * m) + c] == doctest::Approx(fd).epsilon(1e-6).scale(10.0));
      }
    }
  }

  SUBCASE("continuation on a meshed ring: accurate while kappa grows")
  {
    const auto g = ring_grid(8);
    const int m = 2 * (g.nb - 1);
    PfState st = flat_start(g);
    // the pattern (and the scatter map) depend on the topology only
    const auto ts0 = pf_jacobian(g, st);
    RawPatternBuilder pb(m);
    for (const auto& t : ts0) {
      pb.add(t.r, t.c);
    }
    IndexVector<Index> slot;
    Sys jac {.pattern = pb.finish(slot), .values = {}};
    jac.values.assign(jac.pattern.nnz(), 0.0);
    auto sym = analyze(Backend::builtin, jac.pattern);
    REQUIRE(sym.has_value());
    Numeric num(*sym);
    int dense_fallbacks = 0;
    const auto assemble = [&](const PfState& s)
    {
      std::ranges::fill(jac.values, 0.0);
      const auto ts = pf_jacobian(g, s);
      for (const Index k : indices(slot)) {
        jac.values[ux(slot[k])] += ts[k].v;
      }
    };
    const auto newton = [&](PfState& s, double lam)
    {
      for (int it = 0; it < 25; ++it) {
        const auto f = pf_mismatch(g, s, lam);
        if (!all_finite(f)) {
          return false;
        }
        if (norm_inf(f) < 1e-10) {
          return true;
        }
        assemble(s);
        Vec dx = f;
        bool done = false;
        if (num.refactor(jac.values)) {
          done = num.solve(dx).has_value();
        }
        if (!done) {
          ++dense_fallbacks;
          dx = dense_reference(jac, f);
          if (dx.empty()) {
            return false;
          }
        }
        for (std::size_t i = 1; i < ux(g.nb); ++i) {
          s.th[i] -= dx[2 * (i - 1)];
          s.v[i] -= dx[(2 * (i - 1)) + 1];
          if (!std::isfinite(s.v[i]) || s.v[i] <= 0.05 || s.v[i] >= 3.0) {
            return false;
          }
        }
      }
      return false;
    };
    std::vector<double> kappas;
    double lam = 0.0;
    double step = 0.5;
    REQUIRE(newton(st, lam));
    for (int guard = 0; guard < 400 && step > 1e-7; ++guard) {
      PfState trial = st;
      if (newton(trial, lam + step)) {
        st = trial;
        lam += step;
        step = std::min(2.0 * step, 0.5);
        assemble(st);
        const auto out =
            check_ill(jac, static_cast<std::uint32_t>(kappas.size()));
        kappas.push_back(out.kappa);
        if (kappas.size() == 1) {
          CHECK(out.ok);  // far from the nose
        }
      } else {
        step *= 0.5;
      }
    }
    CAPTURE(lam);
    CAPTURE(dense_fallbacks);
    REQUIRE(kappas.size() >= 5);
    CHECK(lam > 0.5);
    CHECK(kappas.back() >= 10.0 * kappas.front());
    MESSAGE(
        std::format("ring nose: lambda* ~ {:.6f}, kappa {:.3g} -> {:.3g}, "
                    "{} dense fallbacks",
                    lam,
                    kappas.front(),
                    kappas.back(),
                    dense_fallbacks));
  }

  SUBCASE("two-bus nose: kappa ~ 1/delta, exactly singular at the nose")
  {
    // slack — PQ bus, x = 0.1, unity power factor; on the Q = 0 branch
    // V = cos θ and P = sin 2θ / (2x) peaks at θ = −π/4 (load), where
    // J = b [[c², −c], [−c², c]] has rank one
    const auto g = make_grid(2, {{0, 1}}, 10.0);
    double last = 0.0;
    for (const double delta : {1e-1, 1e-3, 1e-5, 1e-7, 1e-9}) {
      PfState st = flat_start(g);
      st.th[1] = (-std::numbers::pi / 4.0) + delta;
      st.v[1] = std::cos(st.th[1]);
      const auto s = from_triplets(2, pf_jacobian(g, st));
      CAPTURE(delta);
      const auto out = check_ill(s, 3);
      CHECK(out.ok);  // pivot ~ 28 delta > 1e-12
      CHECK(out.kappa > last);
      last = out.kappa;
    }
    for (const double delta : {0.0, 1e-15}) {
      PfState st = flat_start(g);
      st.th[1] = (-std::numbers::pi / 4.0) + delta;
      st.v[1] = std::cos(st.th[1]);
      const auto s = from_triplets(2, pf_jacobian(g, st));
      CAPTURE(delta);
      const auto x = builtin_solve(s, Vec {1.0, 1.0});
      REQUIRE_FALSE(x.has_value());
      CHECK(flagged(x.error().status));
      CHECK(x.error().col == LuCol {1});
    }
  }
}

TEST_CASE("sparse LU builtin: near-zero pivots around the tolerance")
{
  // [[eps, beta, 0], [beta, 1, 1], [0, 1, 2]]
  const auto make = [](double eps, double beta)
  {
    return from_triplets(3,
                         {
                             {.r = 0, .c = 0, .v = eps},
                             {.r = 0, .c = 1, .v = beta},
                             {.r = 1, .c = 0, .v = beta},
                             {.r = 1, .c = 1, .v = 1.0},
                             {.r = 1, .c = 2, .v = 1.0},
                             {.r = 2, .c = 1, .v = 1.0},
                             {.r = 2, .c = 2, .v = 2.0},
                         });
  };
  for (const double beta : {1.0, 1e3, 1e6}) {
    CAPTURE(beta);
    for (const double eps : {1e-13, 5e-13, 1e-14}) {
      CAPTURE(eps);
      const auto x = builtin_solve(make(eps, beta), Vec {1.0, 1.0, 1.0});
      REQUIRE_FALSE(x.has_value());
      CHECK(x.error().status == Status::tiny_pivot);
      CHECK(x.error().col == LuCol {0});
    }
    // just above 1e-12: relative mode flags it against beta >= 1e3
    // (row 0), and for beta = 1 the growth check catches d_1 = 1 - 1e11
    // (row 1); absolute mode (old) accepts it, within the growth-aware
    // backward bound
    const auto x = builtin_solve(make(1e-11, beta), Vec {1.0, 1.0, 1.0});
    REQUIRE_FALSE(x.has_value());
    CHECK(x.error().status
          == (beta > 1.0 ? Status::tiny_pivot : Status::growth));
    CHECK(x.error().col == LuCol {(beta > 1.0 ? 0 : 1)});
    const auto out = check_ill(make(1e-11, beta), 17, absolute_options());
    CHECK(out.ok);
  }
  // a later pivot: the tiny value sits on row 1 untouched by row 0
  const auto later = from_triplets(3,
                                   {
                                       {.r = 0, .c = 0, .v = 2.0},
                                       {.r = 0, .c = 2, .v = 1.0},
                                       {.r = 1, .c = 1, .v = 1e-13},
                                       {.r = 1, .c = 2, .v = 1e3},
                                       {.r = 2, .c = 0, .v = 1.0},
                                       {.r = 2, .c = 1, .v = 1e3},
                                       {.r = 2, .c = 2, .v = 3.0},
                                   });
  const auto x = builtin_solve(later, Vec {1.0, 1.0, 1.0});
  REQUIRE_FALSE(x.has_value());
  CHECK(x.error().status == Status::tiny_pivot);
  CHECK(x.error().col == LuCol {1});
}

TEST_CASE(
    "sparse LU builtin: a small pivot under large off-diagonals is not "
    "silent garbage")
{
  // A = [[1e-11, β], [β, 1]] has κ∞ ≈ 1.  Absolute mode (the old
  // builtin) accepts the pivot 1e-11 > 1e-12: the multiplier β / 1e-11
  // swamps row 1 and x_0 is recovered from a cancellation of O(β) terms
  // divided by 1e-11.  For β = 1e6, b_0 − β x_1 is a difference of two
  // doubles near 1.3e6, a multiple of their ulp 2.3e-10, so x_0 is a
  // multiple of 23.3: never 0.7.  Relative mode flags the pivot against
  // its row (1e-11 <= 1e-12 β) and the caller's dense LU is exact.
  for (const double beta : {1e3, 1e6}) {
    CAPTURE(beta);
    const auto s = from_triplets(2,
                                 {
                                     {.r = 0, .c = 0, .v = 1e-11},
                                     {.r = 0, .c = 1, .v = beta},
                                     {.r = 1, .c = 0, .v = beta},
                                     {.r = 1, .c = 1, .v = 1.0},
                                 });
    const auto a = to_dense(s);
    const auto xt = Vec {0.7, -1.3};
    const auto b = dense_mul(a, 2, xt);
    const auto ref = dense_reference(s, b);
    REQUIRE(ref.size() == 2);
    CHECK(cond_inf(a, 2) < 10.0);
    CHECK(rel_diff(ref, xt) <= 1e-12);

    const auto x = builtin_solve(s, b);
    REQUIRE_FALSE(x.has_value());
    CHECK(x.error().status == Status::tiny_pivot);
    CHECK(x.error().col == LuCol {0});

    const auto old = builtin_solve(s, b, absolute_options());
    REQUIRE(old.has_value());  // status ok ...
    CAPTURE((*old)[0]);
    CAPTURE((*old)[1]);
    if (beta > 1e5) {
      CHECK(rel_diff(*old, ref) >= 0.1);  // ... and garbage
    }
  }
}

// ====================================================================
// 11. round trip: (A⁻¹)⁻¹ = A
// ====================================================================

TEST_CASE("sparse LU builtin: inverse of the inverse recovers A")
{
  struct Case
  {
    const char* label;
    Sys s;
  };
  std::vector<Case> cases;
  for (const int n : {5, 20, 60}) {
    const auto un = static_cast<std::uint32_t>(n);
    cases.push_back(
        {.label = "SPD Laplacian + I", .s = laplacian_spd(n, 0.1, 1.0, un)});
    cases.push_back({.label = "M-matrix (A^-1 >= 0)",
                     .s = random_dominant(
                         n, 0.1, 100 + un, /*band=*/0, /*m_matrix=*/true)});
    cases.push_back(
        {.label = "DC B-matrix, slack removed", .s = dc_b_matrix(n + 1, un)});
  }
  // path Laplacian + 4e-6 I: κ∞ ≈ 1e6, the κ² eps degradation shows
  cases.push_back(
      {.label = "SPD kappa ~ 1e6", .s = laplacian_spd(30, 0.0, 4e-6, 1)});
  const bool klu = have_klu();
  if (!klu) {
    MESSAGE("KLU plugin not found: round trip with the builtin only");
  }
  for (const auto& c : cases) {
    const auto n = ux(c.s.pattern.n);
    CAPTURE(c.label);
    CAPTURE(n);
    const auto rt = round_trip(Backend::builtin, c.s);
    CAPTURE(rt.kappa);
    CAPTURE(rt.err_identity);
    CAPTURE(rt.err_back);
    CAPTURE(rt.err_off_pattern);
    REQUIRE(rt.status == Status::ok);
    const double tol_identity = 32.0 * dbl(n) * k_eps * rt.kappa;
    const double tol_back = 16.0 * dbl(n) * k_eps * rt.kappa * rt.kappa;
    CHECK(rt.err_identity <= tol_identity);
    CHECK(rt.err_back <= tol_back);
    CHECK(rt.err_off_pattern <= tol_back);  // the sparsity comes back
    if (klu) {
      const auto rk = round_trip(Backend::klu, c.s);
      REQUIRE(rk.status == Status::ok);
      CHECK(rk.err_back <= tol_back);
      double d = 0.0;
      for (std::size_t k = 0; k < n * n; ++k) {
        d = std::max(d, std::abs(rk.back[k] - rt.back[k]));
      }
      CHECK(d / std::max(norm_inf(to_dense(c.s)), 1.0) <= 2.0 * tol_back);
    }
  }

  SUBCASE("A fine, A^-1 with a tiny natural-order pivot: flagged")
  {
    // KNOWN LIMIT of static pivoting: A = [[1, 1, 0], [1, δ, 0],
    // [0, 0, 2]] factors (pivots 1, δ − 1, 2) but A⁻¹(0, 0) = δ/(δ − 1)
    // ≈ −1e-13, so A⁻¹ needs a row exchange the builtin cannot make; the
    // caller's dense fallback handles it
    const auto s = from_triplets(3,
                                 {
                                     {.r = 0, .c = 0, .v = 1.0},
                                     {.r = 0, .c = 1, .v = 1.0},
                                     {.r = 1, .c = 0, .v = 1.0},
                                     {.r = 1, .c = 1, .v = 1e-13},
                                     {.r = 2, .c = 2, .v = 2.0},
                                 });
    const auto rt = round_trip(Backend::builtin, s);
    CHECK(flagged(rt.status));
    CHECK(rt.back.empty());
  }
}

// ====================================================================
// 12. SuiteSparse Matrix Collection power networks (opt-in)
// ====================================================================

namespace
{
[[nodiscard]] std::filesystem::path find_mtx(const std::filesystem::path& dir,
                                             const std::string& name)
{
  for (const auto& p :
       {dir / name / name / (name + ".mtx"), dir / name / (name + ".mtx")})
  {
    std::error_code ec;
    if (std::filesystem::is_regular_file(p, ec)) {
      return p;
    }
  }
  return {};
}

/// Symbolic sizes above this skip the numeric part (natural-order fill
/// too large for a seconds-scale test).
constexpr std::size_t k_max_symbolic_bytes = 32U << 20U;

/// Factor A and Aᵀ with the builtin, estimate κ₁, solve 3 rhs, compare
/// with x_true and KLU.  Returns a one-line report.
std::string check_external(const std::string& name, const Sys& s, bool klu)
{
  const auto n = ux(s.pattern.n);
  CAPTURE(name);
  auto sym = analyze(Backend::builtin, s.pattern);
  if (!sym) {
    CHECK(flagged(sym.error().status));
    return std::format("{}: n={} analyze {}", name, n, sym.error().message);
  }
  if ((*sym)->memory_bytes() > k_max_symbolic_bytes) {
    return std::format(
        "{}: n={} natural-order fill too large ({} MB "
        "symbolic), numeric part skipped",
        name,
        n,
        (*sym)->memory_bytes() >> 20U);
  }
  Numeric num(*sym);
  if (auto r = num.factor(s.values); !r) {
    CHECK(flagged(r.error().status));
    return std::format(
        "{}: n={} needs pivoting: {}", name, n, r.error().message);
  }
  const auto st = transpose(s);
  auto symt = analyze(Backend::builtin, st.pattern);
  REQUIRE(symt.has_value());
  Numeric numt(*symt);
  double kappa = k_inf;
  if (numt.factor(st.values)) {
    kappa = csc_norm_1(s) * inv_norm1_estimate(num, numt, n);
  }
  const double tol = 1e3 * k_eps * kappa;
  CAPTURE(kappa);
  double worst = 0.0;
  for (std::uint32_t k = 0; k < 3; ++k) {
    const auto xt = random_vec(n, k);
    const auto b = csc_mul(s, xt);
    auto x = b;
    REQUIRE(num.solve(x).has_value());
    const double res = residual_rel(s, x, b);
    CHECK(res <= 1e-10);
    if (tol < 0.5) {
      CHECK(rel_diff(x, xt) <= tol);
    }
    worst = std::max(worst, rel_diff(x, xt));
    if (klu) {
      const auto xk = lu_solve(Backend::klu, s, b);
      if (xk && tol < 0.5) {
        CHECK(rel_diff(x, *xk) <= 2.0 * tol);
      }
    }
  }
  return std::format("{}: n={} nnz={} fill={} kappa1~{:.2g} max err {:.2g}",
                     name,
                     n,
                     s.pattern.nnz(),
                     num.fill_nnz(),
                     kappa,
                     worst);
}
}  // namespace

TEST_CASE("sparse LU builtin: SuiteSparse power matrices")
{
  // opt-in: tools/get_lu_test_matrices.sh downloads them (link, not
  // embed; CC-BY 4.0, Davis & Hu 2011, ACM TOMS 38(1))
  const char* env = std::getenv("GTLU_TEST_MATRICES_DIR");
  if (env == nullptr || *env == '\0' || !std::filesystem::is_directory(env)) {
    MESSAGE(
        "GTLU_TEST_MATRICES_DIR not set or absent: SuiteSparse matrices "
        "skipped (tools/get_lu_test_matrices.sh)");
    return;
  }
  const std::filesystem::path dir(env);
  const bool klu = have_klu();
  if (!klu) {
    MESSAGE("KLU plugin not found: SuiteSparse matrices vs x_true only");
  }

  // TSOPF: real values (transient-stability-constrained OPF)
  for (const std::string name :
       {"TSOPF_FS_b9_c1", "TSOPF_RS_b9_c6", "TSOPF_FS_b9_c6"})
  {
    const auto file = find_mtx(dir, name);
    if (file.empty()) {
      MESSAGE((name + ": not downloaded, skipped"));
      continue;
    }
    const auto mm = read_matrix_market(file);
    REQUIRE(mm.error.empty());
    REQUIRE_FALSE(mm.pattern_only);
    MESSAGE(check_external(name, from_triplets(mm.n, mm.entries), klu));
  }

  // HB/bcspwr: patterns only -> seeded dominant values and a
  // power-flow-like scaled B matrix on the same pattern
  for (int k = 1; k <= 10; ++k) {
    const auto name = std::format("bcspwr{:02}", k);
    const auto file = find_mtx(dir, name);
    if (file.empty()) {
      MESSAGE((name + ": not downloaded, skipped"));
      continue;
    }
    const auto mm = read_matrix_market(file);
    REQUIRE(mm.error.empty());
    Rng rng(static_cast<std::uint32_t>(k));
    std::uniform_real_distribution<double> u(0.5, 1.5);
    std::uniform_real_distribution<double> bu(1.0, 20.0);
    std::vector<Trip> dom;
    std::vector<Trip> bmat;
    Vec rs(ux(mm.n), 0.0);
    Vec bs(ux(mm.n), 0.0);
    for (const auto& e : mm.entries) {
      if (e.r < e.c) {
        // one value per symmetric pair (the reader mirrored them)
        const double v = u(rng);
        const double b = bu(rng);
        dom.push_back({.r = e.r, .c = e.c, .v = v});
        dom.push_back({.r = e.c, .c = e.r, .v = -0.5 * v});
        bmat.push_back({.r = e.r, .c = e.c, .v = -b});
        bmat.push_back({.r = e.c, .c = e.r, .v = -b});
        rs[ux(e.r)] += v;
        rs[ux(e.c)] += 0.5 * v;
        bs[ux(e.r)] += b;
        bs[ux(e.c)] += b;
      }
    }
    for (int i = 0; i < mm.n; ++i) {
      dom.push_back({.r = i, .c = i, .v = rs[ux(i)] + 1.0});
      bmat.push_back({.r = i, .c = i, .v = bs[ux(i)] + 0.01});
    }
    // per-unit vs MW mix: every odd row scaled by a 100 MVA base
    for (auto& t : bmat) {
      if (t.r % 2 == 1) {
        t.v *= 100.0;
      }
    }
    const auto sd = from_triplets(mm.n, dom);
    const auto sb = from_triplets(mm.n, bmat);
    CHECK(sd.pattern == sb.pattern);
    MESSAGE(check_external(name + " dominant", sd, klu));
    MESSAGE(check_external(name + " B scaled", sb, klu));
    if (mm.n <= 500) {
      auto sym = analyze(Backend::builtin, sd.pattern);
      REQUIRE(sym.has_value());
      Numeric num(*sym);
      REQUIRE(num.factor(sd.values).has_value());
      CHECK(num.fill_nnz() == boolean_fill(sd.pattern));
    }
  }
}

}  // namespace gtlu::builtin_lu_tests
