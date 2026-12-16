// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      complex_test_support.hpp
 * @brief     Shared helpers of the complex LU tests: a dense complex
 *            reference (Gaussian elimination with partial pivoting), the
 *            bus admittance matrix of a network, descriptor pencils, the
 *            real 2n x 2n form, random complex matrices
 *
 * Written for these tests; the network data is the IEEE 14-bus test
 * case (IEEE Common Data Format, University of Washington Power Systems
 * Test Case Archive, as converted to MATPOWER case14.m), public data.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_complex.hpp>

namespace gtlu_complex_test
{

using gtlu::Complex;
using gtlu::Index;
using gtlu::Pattern;
using gtlu::SolveOp;

inline constexpr double k_eps = std::numeric_limits<double>::epsilon();

[[nodiscard]] constexpr std::size_t ux(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

/// A square matrix kept dense (row-major) and in CSC (only the nonzeros,
/// plus the diagonal when `keep_diag`).
template<class T>
struct Mat
{
  Index n {0};
  std::vector<T> dense {};
  Pattern pattern {};
  std::vector<T> values {};

  [[nodiscard]] T at(Index r, Index c) const
  {
    return dense[(ux(r) * ux(n)) + ux(c)];
  }
};

template<class T>
[[nodiscard]] Mat<T> from_dense(Index n,
                                std::vector<T> dense,
                                bool keep_diag = true)
{
  Mat<T> m {.n = n, .dense = std::move(dense)};
  m.pattern.n = n;
  m.pattern.col_ptr.push_back(0);
  for (Index c = 0; c < n; ++c) {
    for (Index r = 0; r < n; ++r) {
      const T v = m.dense[(ux(r) * ux(n)) + ux(c)];
      if (v != T {} || (keep_diag && r == c)) {
        m.pattern.row_idx.push_back(r);
        m.values.push_back(v);
      }
    }
    m.pattern.col_ptr.push_back(m.pattern.row_idx.size());
  }
  return m;
}

/// Refresh the CSC values of `m` from its dense copy (same pattern).
template<class T>
void refresh_values(Mat<T>& m)
{
  std::size_t k = 0;
  for (Index c = 0; c < m.n; ++c) {
    for (Index q = m.pattern.col_ptr[c]; q < m.pattern.col_ptr[c + 1]; ++q) {
      m.values[k++] = m.at(m.pattern.row_idx[q], c);
    }
  }
}

[[nodiscard]] inline double mag(double v) noexcept
{
  return std::abs(v);
}
[[nodiscard]] inline double mag(const Complex& v) noexcept
{
  return std::abs(v);
}
[[nodiscard]] inline double conj_of(double v) noexcept
{
  return v;
}
[[nodiscard]] inline Complex conj_of(const Complex& v) noexcept
{
  return std::conj(v);
}

/// op(A) as a dense row-major matrix.
template<class T>
[[nodiscard]] std::vector<T> dense_op(const Mat<T>& a, SolveOp op)
{
  const auto n = ux(a.n);
  std::vector<T> out(n * n);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t c = 0; c < n; ++c) {
      const T v = a.dense[(r * n) + c];
      switch (op) {
        case SolveOp::none:
          out[(r * n) + c] = v;
          break;
        case SolveOp::transpose:
          out[(c * n) + r] = v;
          break;
        case SolveOp::conjugate_transpose:
          out[(c * n) + r] = conj_of(v);
          break;
      }
    }
  }
  return out;
}

/// The dense reference: Gaussian elimination with partial pivoting (the
/// largest |·| of the column), the textbook algorithm (Golub and Van
/// Loan, "Matrix Computations", 4th ed., Alg. 3.4.1).  Solves op(A) x =
/// b for every column of `rhs` (n x k, column-major); false when a pivot
/// is exactly 0.
template<class T>
[[nodiscard]] bool dense_solve(const Mat<T>& a,
                               SolveOp op,
                               std::vector<T>& rhs,
                               std::size_t k = 1)
{
  const auto n = ux(a.n);
  auto m = dense_op(a, op);
  std::vector<std::size_t> perm(n);
  for (std::size_t i = 0; i < n; ++i) {
    perm[i] = i;
  }
  for (std::size_t j = 0; j < n; ++j) {
    std::size_t p = j;
    for (std::size_t i = j + 1; i < n; ++i) {
      if (mag(m[(i * n) + j]) > mag(m[(p * n) + j])) {
        p = i;
      }
    }
    if (m[(p * n) + j] == T {}) {
      return false;
    }
    if (p != j) {
      for (std::size_t c = 0; c < n; ++c) {
        std::swap(m[(p * n) + c], m[(j * n) + c]);
      }
      std::swap(perm[p], perm[j]);
    }
    for (std::size_t i = j + 1; i < n; ++i) {
      const T l = m[(i * n) + j] / m[(j * n) + j];
      m[(i * n) + j] = l;
      for (std::size_t c = j + 1; c < n; ++c) {
        m[(i * n) + c] -= l * m[(j * n) + c];
      }
    }
  }
  std::vector<T> y(n);
  for (std::size_t col = 0; col < k; ++col) {
    T* b = rhs.data() + (col * n);
    for (std::size_t i = 0; i < n; ++i) {
      y[i] = b[perm[i]];
    }
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t c = 0; c < i; ++c) {
        y[i] -= m[(i * n) + c] * y[c];
      }
    }
    for (std::size_t i = n; i-- > 0;) {
      for (std::size_t c = i + 1; c < n; ++c) {
        y[i] -= m[(i * n) + c] * y[c];
      }
      y[i] /= m[(i * n) + i];
    }
    std::copy(y.begin(), y.end(), b);
  }
  return true;
}

/// A⁻¹ (dense, row-major) by the reference elimination.
template<class T>
[[nodiscard]] std::optional<std::vector<T>> dense_inverse(const Mat<T>& a)
{
  const auto n = ux(a.n);
  std::vector<T> e(n * n);
  for (std::size_t i = 0; i < n; ++i) {
    e[(i * n) + i] = T {1.0};
  }
  if (!dense_solve(a, SolveOp::none, e, n)) {
    return std::nullopt;
  }
  // e holds the columns of A⁻¹ (column-major): transpose to row-major
  std::vector<T> inv(n * n);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t c = 0; c < n; ++c) {
      inv[(r * n) + c] = e[(c * n) + r];
    }
  }
  return inv;
}

/// ‖M‖₁ of a dense row-major n x n matrix.
template<class T>
[[nodiscard]] double dense_norm1(const std::vector<T>& m, std::size_t n)
{
  double best = 0.0;
  for (std::size_t c = 0; c < n; ++c) {
    double s = 0.0;
    for (std::size_t r = 0; r < n; ++r) {
      s += mag(m[(r * n) + c]);
    }
    best = std::max(best, s);
  }
  return best;
}

/// κ₁(A) by the dense inverse (nullopt: singular).
template<class T>
[[nodiscard]] std::optional<double> dense_kappa1(const Mat<T>& a)
{
  const auto inv = dense_inverse(a);
  if (!inv) {
    return std::nullopt;
  }
  return dense_norm1(a.dense, ux(a.n)) * dense_norm1(*inv, ux(a.n));
}

/// ‖x − y‖∞ / ‖y‖∞
template<class T>
[[nodiscard]] double rel_diff(std::span<const T> x, std::span<const T> y)
{
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    num = std::max(num, mag(x[i] - y[i]));
    den = std::max(den, mag(y[i]));
  }
  return den > 0.0 ? num / den : num;
}

/// A random complex value with re, im uniform in [-1, 1].
[[nodiscard]] inline Complex random_complex(std::mt19937_64& rng)
{
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  const double re = u(rng);
  return {re, u(rng)};
}

/// A random sparse complex n x n matrix with about `per_row` off-diagonal
/// entries per row; the diagonal is `diag_weight` times the row's
/// off-diagonal modulus sum (diagonally dominant for weight > 1) with a
/// random phase.
[[nodiscard]] inline Mat<Complex> random_sparse(Index n,
                                                int per_row,
                                                double diag_weight,
                                                std::uint64_t seed)
{
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<Index> col(0, n - 1);
  std::vector<Complex> dense(ux(n) * ux(n));
  for (Index r = 0; r < n; ++r) {
    double sum = 0.0;
    for (int k = 0; k < per_row; ++k) {
      const Index c = col(rng);
      if (c == r) {
        continue;
      }
      const Complex v = random_complex(rng);
      dense[(ux(r) * ux(n)) + ux(c)] = v;
    }
    for (Index c = 0; c < n; ++c) {
      if (c != r) {
        sum += std::abs(dense[(ux(r) * ux(n)) + ux(c)]);
      }
    }
    const double phase = std::uniform_real_distribution<double>(
        -std::numbers::pi, std::numbers::pi)(rng);
    dense[(ux(r) * ux(n)) + ux(r)] =
        std::polar(std::max(diag_weight * sum, 1e-3), phase);
  }
  return from_dense(n, std::move(dense));
}

// --------------------------------------------------------------------
// bus admittance matrix
// --------------------------------------------------------------------

struct Branch
{
  int from {0};  ///< 1-based bus number
  int to {0};
  double r {0.0};
  double x {0.0};
  double b {0.0};  ///< total line charging (p.u.)
  double tap {0.0};  ///< off-nominal ratio, 0 = 1
  double shift_deg {0.0};  ///< phase shift (degrees)
};

/// A MATPOWER branch row (r, x, b, tap; no shift).
inline Branch line(int from, int to, double r, double x, double b, double tap)
{
  return {.from = from, .to = to, .r = r, .x = x, .b = b, .tap = tap};
}

struct Network
{
  int buses {0};
  std::vector<Branch> branches {};
  /// bus shunts (Gs + jBs) / baseMVA, by bus (0-based)
  std::vector<Complex> shunt {};
  /// the solved voltages Vm∠Va of the case (bus table), when known
  std::vector<Complex> voltage {};
  /// the net injections (Pg − Pd) + j(Qg − Qd) / baseMVA at the buses
  /// whose generation is known (load buses), NaN elsewhere
  std::vector<Complex> injection {};
};

/// IEEE 14-bus (MATPOWER case14.m, from the IEEE CDF): branch table,
/// the 19 MVAr shunt at bus 9, the published power-flow solution.
[[nodiscard]] inline Network ieee14()
{
  Network net;
  net.buses = 14;
  net.branches = {
      line(1, 2, 0.01938, 0.05917, 0.0528, 0),
      line(1, 5, 0.05403, 0.22304, 0.0492, 0),
      line(2, 3, 0.04699, 0.19797, 0.0438, 0),
      line(2, 4, 0.05811, 0.17632, 0.034, 0),
      line(2, 5, 0.05695, 0.17388, 0.0346, 0),
      line(3, 4, 0.06701, 0.17103, 0.0128, 0),
      line(4, 5, 0.01335, 0.04211, 0, 0),
      line(4, 7, 0, 0.20912, 0, 0.978),
      line(4, 9, 0, 0.55618, 0, 0.969),
      line(5, 6, 0, 0.25202, 0, 0.932),
      line(6, 11, 0.09498, 0.1989, 0, 0),
      line(6, 12, 0.12291, 0.25581, 0, 0),
      line(6, 13, 0.06615, 0.13027, 0, 0),
      line(7, 8, 0, 0.17615, 0, 0),
      line(7, 9, 0, 0.11001, 0, 0),
      line(9, 10, 0.03181, 0.0845, 0, 0),
      line(9, 14, 0.12711, 0.27038, 0, 0),
      line(10, 11, 0.08205, 0.19207, 0, 0),
      line(12, 13, 0.22092, 0.19988, 0, 0),
      line(13, 14, 0.17093, 0.34802, 0, 0),
  };
  net.shunt.assign(14, Complex {});
  net.shunt[8] = {0.0, 0.19};
  const std::vector<std::pair<double, double>> vm_va {
      {1.06, 0},
      {1.045, -4.98},
      {1.01, -12.72},
      {1.019, -10.33},
      {1.02, -8.78},
      {1.07, -14.22},
      {1.062, -13.37},
      {1.09, -13.36},
      {1.056, -14.94},
      {1.051, -15.1},
      {1.057, -14.79},
      {1.055, -15.07},
      {1.05, -15.16},
      {1.036, -16.04},
  };
  for (const auto& [vm, va] : vm_va) {
    net.voltage.push_back(std::polar(vm, va * std::numbers::pi / 180.0));
  }
  // PQ (load) buses: injection = −(Pd + jQd) / 100
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  net.injection.assign(14, Complex {nan, nan});
  const std::vector<std::tuple<int, double, double>> loads {
      {4, 47.8, -3.9},
      {5, 7.6, 1.6},
      {7, 0, 0},
      {9, 29.5, 16.6},
      {10, 9, 5.8},
      {11, 3.5, 1.8},
      {12, 6.1, 1.6},
      {13, 13.5, 5.8},
      {14, 14.9, 5},
  };
  for (const auto& [bus, pd, qd] : loads) {
    net.injection[static_cast<std::size_t>(bus - 1)] = {-pd / 100.0,
                                                        -qd / 100.0};
  }
  return net;
}

/// Y = G + jB of `net` (π model, off-nominal tap τ and phase shift θ on
/// the from side: Yff = (ys + jb/2)/τ², Ytt = ys + jb/2, Yft = −ys/(τ
/// e^{−jθ}), Ytf = −ys/(τ e^{jθ}), ys = 1/(r + jx)), plus the bus shunts.
[[nodiscard]] inline Mat<Complex> ybus(const Network& net)
{
  const auto n = static_cast<Index>(net.buses);
  std::vector<Complex> y(ux(n) * ux(n));
  const auto at = [&](int r, int c) -> Complex&
  {
    return y[(static_cast<std::size_t>(r) * ux(n))
             + static_cast<std::size_t>(c)];
  };
  for (const auto& br : net.branches) {
    const Complex ys = 1.0 / Complex {br.r, br.x};
    const Complex half_b {0.0, br.b / 2.0};
    const double tau = br.tap == 0.0 ? 1.0 : br.tap;
    const Complex t = std::polar(tau, br.shift_deg * std::numbers::pi / 180.0);
    const int f = br.from - 1;
    const int to = br.to - 1;
    at(f, f) += (ys + half_b) / (tau * tau);
    at(to, to) += ys + half_b;
    at(f, to) += -ys / std::conj(t);
    at(to, f) += -ys / t;
  }
  for (int i = 0; i < net.buses; ++i) {
    if (ux(static_cast<Index>(i)) < net.shunt.size()) {
      at(i, i) += net.shunt[static_cast<std::size_t>(i)];
    }
  }
  return from_dense(n, std::move(y));
}

// --------------------------------------------------------------------
// the real 2n x 2n form
// --------------------------------------------------------------------

/// true when (r, c) is in the CSC pattern `p`.
[[nodiscard]] inline bool has_entry(const Pattern& p, Index r, Index c)
{
  for (Index q = p.col_ptr[c]; q < p.col_ptr[c + 1]; ++q) {
    if (p.row_idx[q] == r) {
      return true;
    }
  }
  return false;
}

/// The real form of a complex system, interleaved: unknown 2k = Re x_k,
/// 2k + 1 = Im x_k, each entry a_ij = α + jβ a 2x2 block [[α, −β], [β,
/// α]] (so the pairs (2k, 2k+1) are natural 2x2 block pivots).
[[nodiscard]] inline Mat<double> real2n(const Mat<Complex>& a)
{
  const Index n2 = 2 * a.n;
  std::vector<double> d(ux(n2) * ux(n2));
  for (Index r = 0; r < a.n; ++r) {
    for (Index c = 0; c < a.n; ++c) {
      const Complex v = a.at(r, c);
      const auto put = [&](Index rr, Index cc, double x)
      { d[(ux(rr) * ux(n2)) + ux(cc)] = x; };
      put(2 * r, 2 * c, v.real());
      put(2 * r, (2 * c) + 1, -v.imag());
      put((2 * r) + 1, 2 * c, v.imag());
      put((2 * r) + 1, (2 * c) + 1, v.real());
    }
  }
  // keep all four slots of a nonzero block (the pattern of a complex
  // entry), and the diagonal blocks
  Mat<double> m {.n = n2, .dense = d};
  m.pattern.n = n2;
  m.pattern.col_ptr.push_back(0);
  for (Index c = 0; c < n2; ++c) {
    for (Index r = 0; r < n2; ++r) {
      const bool block = has_entry(a.pattern, r / 2, c / 2);
      if (block) {
        m.pattern.row_idx.push_back(r);
        m.values.push_back(d[(ux(r) * ux(n2)) + ux(c)]);
      }
    }
    m.pattern.col_ptr.push_back(m.pattern.row_idx.size());
  }
  return m;
}

[[nodiscard]] inline std::vector<double> to_real2n(std::span<const Complex> v)
{
  std::vector<double> out(2 * v.size());
  for (std::size_t k = 0; k < v.size(); ++k) {
    out[2 * k] = v[k].real();
    out[(2 * k) + 1] = v[k].imag();
  }
  return out;
}

[[nodiscard]] inline std::vector<Complex> from_real2n(std::span<const double> v)
{
  std::vector<Complex> out(v.size() / 2);
  for (std::size_t k = 0; k < out.size(); ++k) {
    out[k] = {v[2 * k], v[(2 * k) + 1]};
  }
  return out;
}

// --------------------------------------------------------------------
// descriptor pencils
// --------------------------------------------------------------------

/// A damped spring–mass chain in descriptor form with known eigenvalues:
/// m q'' + D q' + K q = 0, K = k·tridiag(−1, 2, −1) (fixed ends), D =
/// α I + β K (Rayleigh damping), plus one algebraic unknown z_i = q_i per
/// mass (E singular).  Unknowns [q; v; z] (3m): E = diag(I, I, 0), J =
/// [[0, I, 0], [−K, −D, 0], [I, 0, −I]].  The finite eigenvalues solve
/// λ² + (α + βμ)λ + μ = 0 for μ = k(2 − 2cos(iπ/(m + 1))), i = 1..m.
struct Pencil
{
  Index m {0};
  Mat<double> j {};
  Mat<double> e {};
  std::vector<Complex> eigenvalues {};
};

[[nodiscard]] inline Pencil spring_chain(Index m,
                                         double k = 1.0,
                                         double alpha = 0.02,
                                         double beta = 0.01)
{
  const Index n = 3 * m;
  std::vector<double> jd(ux(n) * ux(n));
  std::vector<double> ed(ux(n) * ux(n));
  const auto J = [&](Index r, Index c) -> double&
  { return jd[(ux(r) * ux(n)) + ux(c)]; };
  for (Index i = 0; i < m; ++i) {
    ed[(ux(i) * ux(n)) + ux(i)] = 1.0;
    ed[(ux(m + i) * ux(n)) + ux(m + i)] = 1.0;
    J(i, m + i) = 1.0;  // q' = v
    // v' = −K q − (αI + βK) v
    J(m + i, i) = -2.0 * k;
    J(m + i, m + i) = -alpha - (beta * 2.0 * k);
    if (i > 0) {
      J(m + i, i - 1) = k;
      J(m + i, m + i - 1) = beta * k;
    }
    if (i + 1 < m) {
      J(m + i, i + 1) = k;
      J(m + i, m + i + 1) = beta * k;
    }
    J((2 * m) + i, i) = 1.0;  // 0 = q − z
    J((2 * m) + i, (2 * m) + i) = -1.0;
  }
  Pencil p {.m = m, .j = from_dense(n, jd), .e = from_dense(n, ed)};
  for (Index i = 1; i <= m; ++i) {
    const double mu =
        k * (2.0 - (2.0 * std::cos(i * std::numbers::pi / (m + 1))));
    const double c = alpha + (beta * mu);
    const Complex disc = std::sqrt(Complex {(c * c) - (4.0 * mu), 0.0});
    p.eigenvalues.push_back((-c + disc) / 2.0);
    p.eigenvalues.push_back((-c - disc) / 2.0);
  }
  return p;
}

/// `dense` on the pattern of `shape` (its values read from `dense`, an
/// exact zero kept as an explicit entry).
template<class T, class S>
[[nodiscard]] Mat<T> on_pattern(const Mat<S>& shape, std::vector<T> dense)
{
  Mat<T> m {.n = shape.n, .dense = std::move(dense), .pattern = shape.pattern};
  m.values.resize(ux(shape.pattern.nnz()));
  refresh_values(m);
  return m;
}

/// J − σE as a complex matrix on the union pattern of J and E (fixed for
/// every σ: a sweep refactors it).
[[nodiscard]] inline Mat<Complex> shifted(const Pencil& p, Complex sigma)
{
  const Index n = p.j.n;
  std::vector<Complex> d(ux(n) * ux(n));
  std::vector<double> shape(ux(n) * ux(n));
  for (std::size_t q = 0; q < d.size(); ++q) {
    d[q] = Complex {p.j.dense[q], 0.0} - (sigma * p.e.dense[q]);
    shape[q] = std::abs(p.j.dense[q]) + std::abs(p.e.dense[q]);
  }
  return on_pattern(from_dense(n, std::move(shape)), std::move(d));
}

/// The real form of J − σE: [[J − αE, βE], [−βE, J − αE]] interleaved
/// (see `real2n`) on the union pattern.
[[nodiscard]] inline Mat<double> shifted_real2n(const Pencil& p, Complex sigma)
{
  return real2n(shifted(p, sigma));
}

}  // namespace gtlu_complex_test
