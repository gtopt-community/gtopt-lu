// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      chol_test_support.hpp
 * @brief     Shared helpers of the symmetric factorisation tests: matrix
 *            builders, small dense references (solve, Jacobi eigenvalues),
 *            Matrix Market reader, products A^T A / A D A^T, KKT systems
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gtlu/sparse_chol.hpp>
#include <gtlu/sparse_lu.hpp>

namespace gtlu::chol_test
{

constexpr double k_eps = std::numeric_limits<double>::epsilon();

constexpr std::size_t ux(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

struct Triplet
{
  Index row;
  Index col;
  double value;
};

/// A symmetric matrix by its lower triangle (CSC) and values.
struct SymMat
{
  Pattern p {};
  std::vector<double> v {};
  [[nodiscard]] Index n() const { return p.n; }
};

/// Lower triangle of the symmetric matrix of `t` (either triangle or
/// both may be given; (i, j) and (j, i) are the same entry and summed
/// only once when `mirror_given` is false).
inline SymMat sym_from_triplets(Index n,
                                const std::vector<Triplet>& t,
                                bool both_triangles_given = false)
{
  RawPatternBuilder pb(n);
  std::vector<double> vals;
  for (const auto& e : t) {
    if (both_triangles_given && e.row < e.col) {
      continue;
    }
    pb.add(std::max(e.row, e.col), std::min(e.row, e.col));
    vals.push_back(e.value);
  }
  IndexVector<Index> slot;
  SymMat m;
  m.p = pb.finish(slot);
  m.v.assign(ux(m.p.nnz()), 0.0);
  for (std::size_t k = 0; k < vals.size(); ++k) {
    m.v[ux(slot[static_cast<Index>(k)])] += vals[k];
  }
  return m;
}

/// Row-major dense n x n -> lower triangle (entries != 0, diagonal kept).
inline SymMat sym_from_dense(Index n, const std::vector<double>& a)
{
  std::vector<Triplet> t;
  for (Index j = 0; j < n; ++j) {
    for (Index i = j; i < n; ++i) {
      const double v = a[(ux(i) * ux(n)) + ux(j)];
      if (v != 0.0 || i == j) {
        t.push_back({.row = i, .col = j, .value = v});
      }
    }
  }
  return sym_from_triplets(n, t);
}

inline std::vector<double> to_dense(const SymMat& m)
{
  const auto n = ux(m.n());
  std::vector<double> a(n * n, 0.0);
  for (Index j = 0; j < m.n(); ++j) {
    for (Index q = m.p.col_ptr[j]; q < m.p.col_ptr[j + 1]; ++q) {
      const Index i = m.p.row_idx[q];
      a[(ux(i) * n) + ux(j)] = m.v[ux(q)];
      a[(ux(j) * n) + ux(i)] = m.v[ux(q)];
    }
  }
  return a;
}

/// The full symmetric pattern (both triangles) and values, for the LU.
inline std::pair<Pattern, std::vector<double>> to_full(const SymMat& m)
{
  std::vector<Triplet> t;
  for (Index j = 0; j < m.n(); ++j) {
    for (Index q = m.p.col_ptr[j]; q < m.p.col_ptr[j + 1]; ++q) {
      const Index i = m.p.row_idx[q];
      t.push_back({.row = i, .col = j, .value = m.v[ux(q)]});
      if (i != j) {
        t.push_back({.row = j, .col = i, .value = m.v[ux(q)]});
      }
    }
  }
  RawPatternBuilder pb(m.n());
  for (const auto& e : t) {
    pb.add(e.row, e.col);
  }
  IndexVector<Index> slot;
  auto p = pb.finish(slot);
  std::vector<double> v(ux(p.nnz()), 0.0);
  for (std::size_t k = 0; k < t.size(); ++k) {
    v[ux(slot[static_cast<Index>(k)])] += t[k].value;
  }
  return {std::move(p), std::move(v)};
}

inline std::vector<double> sym_mul(const SymMat& m,
                                   const std::vector<double>& x)
{
  std::vector<double> y(ux(m.n()), 0.0);
  chol::multiply(m.p, chol::Triangle::lower, m.v, x, y);
  return y;
}

/// Dense LU with partial pivoting (the reference solve of small cases).
inline std::vector<double> dense_solve(Index n,
                                       std::vector<double> a,
                                       std::vector<double> b)
{
  const auto un = ux(n);
  for (std::size_t k = 0; k < un; ++k) {
    std::size_t p = k;
    for (std::size_t i = k + 1; i < un; ++i) {
      if (std::abs(a[(i * un) + k]) > std::abs(a[(p * un) + k])) {
        p = i;
      }
    }
    for (std::size_t j = 0; j < un; ++j) {
      std::swap(a[(k * un) + j], a[(p * un) + j]);
    }
    std::swap(b[k], b[p]);
    for (std::size_t i = k + 1; i < un; ++i) {
      const double f = a[(i * un) + k] / a[(k * un) + k];
      for (std::size_t j = k; j < un; ++j) {
        a[(i * un) + j] -= f * a[(k * un) + j];
      }
      b[i] -= f * b[k];
    }
  }
  for (std::size_t k = un; k-- > 0;) {
    double s = b[k];
    for (std::size_t j = k + 1; j < un; ++j) {
      s -= a[(k * un) + j] * b[j];
    }
    b[k] = s / a[(k * un) + k];
  }
  return b;
}

/// Eigenvalues of a small dense symmetric matrix, cyclic Jacobi
/// (Golub and Van Loan, sec. 8.5), ascending.  The reference of the
/// inertia tests until a library eigensolver lands.
inline std::vector<double> jacobi_eigenvalues(Index n, std::vector<double> a)
{
  const auto un = ux(n);
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0.0;
    double tot = 0.0;
    for (std::size_t i = 0; i < un; ++i) {
      for (std::size_t j = 0; j < un; ++j) {
        tot += a[(i * un) + j] * a[(i * un) + j];
        if (i != j) {
          off += a[(i * un) + j] * a[(i * un) + j];
        }
      }
    }
    if (off <= 1e-30 * tot) {
      break;
    }
    for (std::size_t p = 0; p + 1 < un; ++p) {
      for (std::size_t q = p + 1; q < un; ++q) {
        const double apq = a[(p * un) + q];
        if (apq == 0.0) {
          continue;
        }
        const double theta = (a[(q * un) + q] - a[(p * un) + p]) / (2.0 * apq);
        const double t = (theta >= 0.0 ? 1.0 : -1.0)
            / (std::abs(theta) + std::sqrt((theta * theta) + 1.0));
        const double c = 1.0 / std::sqrt((t * t) + 1.0);
        const double s = t * c;
        for (std::size_t k = 0; k < un; ++k) {  // A <- A J
          const double akp = a[(k * un) + p];
          const double akq = a[(k * un) + q];
          a[(k * un) + p] = (c * akp) - (s * akq);
          a[(k * un) + q] = (s * akp) + (c * akq);
        }
        for (std::size_t k = 0; k < un; ++k) {  // A <- J^T A
          const double apk = a[(p * un) + k];
          const double aqk = a[(q * un) + k];
          a[(p * un) + k] = (c * apk) - (s * aqk);
          a[(q * un) + k] = (s * apk) + (c * aqk);
        }
      }
    }
  }
  std::vector<double> ev(un);
  for (std::size_t i = 0; i < un; ++i) {
    ev[i] = a[(i * un) + i];
  }
  std::ranges::sort(ev);
  return ev;
}

struct Inertia
{
  Index pos {0};
  Index neg {0};
  Index zero {0};
  bool operator==(const Inertia&) const = default;
};

/// The inertia of eigenvalues, |lambda| <= tol·max|lambda| counted 0.
inline Inertia inertia_of(const std::vector<double>& ev, double tol = 1e-10)
{
  double big = 0.0;
  for (const double e : ev) {
    big = std::max(big, std::abs(e));
  }
  Inertia in;
  for (const double e : ev) {
    if (std::abs(e) <= tol * big) {
      ++in.zero;
    } else if (e > 0.0) {
      ++in.pos;
    } else {
      ++in.neg;
    }
  }
  return in;
}

/// The k x k 5-point grid Laplacian (Neumann: a singular graph
/// Laplacian) plus `ground` on the diagonal of node 0 and `shift` on
/// every diagonal entry (shift < 0: an indefinite Helmholtz-type matrix).
inline SymMat grid_laplacian(Index k, double ground, double shift = 0.0)
{
  std::vector<Triplet> t;
  const auto id = [k](Index i, Index j) { return (i * k) + j; };
  for (Index i = 0; i < k; ++i) {
    for (Index j = 0; j < k; ++j) {
      const Index r = id(i, j);
      double deg = 0.0;
      const auto edge = [&](Index s)
      {
        deg += 1.0;
        if (s < r) {
          t.push_back({.row = r, .col = s, .value = -1.0});
        }
      };
      if (i > 0) {
        edge(id(i - 1, j));
      }
      if (i + 1 < k) {
        edge(id(i + 1, j));
      }
      if (j > 0) {
        edge(id(i, j - 1));
      }
      if (j + 1 < k) {
        edge(id(i, j + 1));
      }
      t.push_back(
          {.row = r, .col = r, .value = deg + shift + (r == 0 ? ground : 0.0)});
    }
  }
  return sym_from_triplets(k * k, t);
}

/// IEEE 14-bus DC susceptance matrix B (1/x of the 20 branches of the
/// published case, Univ. of Washington Power Systems Test Case
/// Archive), slack bus 1 removed: the reduced B, 13 x 13, SPD.
inline SymMat ieee14_bred()
{
  struct Br
  {
    Index f;
    Index t;
    double x;
  };
  const std::vector<Br> br {
      {.f = 1, .t = 2, .x = 0.05917},   {.f = 1, .t = 5, .x = 0.22304},
      {.f = 2, .t = 3, .x = 0.19797},   {.f = 2, .t = 4, .x = 0.17632},
      {.f = 2, .t = 5, .x = 0.17388},   {.f = 3, .t = 4, .x = 0.17103},
      {.f = 4, .t = 5, .x = 0.04211},   {.f = 4, .t = 7, .x = 0.20912},
      {.f = 4, .t = 9, .x = 0.55618},   {.f = 5, .t = 6, .x = 0.25202},
      {.f = 6, .t = 11, .x = 0.19890},  {.f = 6, .t = 12, .x = 0.25581},
      {.f = 6, .t = 13, .x = 0.13027},  {.f = 7, .t = 8, .x = 0.17615},
      {.f = 7, .t = 9, .x = 0.11001},   {.f = 9, .t = 10, .x = 0.08450},
      {.f = 9, .t = 14, .x = 0.27038},  {.f = 10, .t = 11, .x = 0.19207},
      {.f = 12, .t = 13, .x = 0.19988}, {.f = 13, .t = 14, .x = 0.34802},
  };
  std::vector<Triplet> t;
  for (const auto& b : br) {
    const double y = 1.0 / b.x;
    const Index f = b.f - 2;  // bus 1 (slack) removed
    const Index g = b.t - 2;
    if (f >= 0) {
      t.push_back({.row = f, .col = f, .value = y});
    }
    t.push_back({.row = g, .col = g, .value = y});
    if (f >= 0) {
      t.push_back({.row = g, .col = f, .value = -y});
    }
  }
  return sym_from_triplets(13, t);
}

/// A general (rectangular) sparse matrix by triplets.
struct Rect
{
  Index rows {0};
  Index cols {0};
  std::vector<Triplet> t {};
};

/// A Matrix Market coordinate file (real / integer / pattern; general or
/// symmetric, the symmetric ones returned with their stored triangle).
inline std::optional<Rect> read_mtx(const std::filesystem::path& path,
                                    bool* symmetric = nullptr)
{
  std::ifstream in(path);
  if (!in) {
    return std::nullopt;
  }
  std::string line;
  std::getline(in, line);
  const bool pattern = line.contains("pattern");
  if (symmetric != nullptr) {
    *symmetric = line.contains("symmetric");
  }
  while (std::getline(in, line) && (line.empty() || line[0] == '%')) {}
  Rect r;
  long long nnz = 0;
  {
    std::istringstream hs(line);
    hs >> r.rows >> r.cols >> nnz;
  }
  r.t.reserve(static_cast<std::size_t>(nnz));
  for (long long k = 0; k < nnz; ++k) {
    long long i = 0;
    long long j = 0;
    double v = 1.0;
    in >> i >> j;
    if (!pattern) {
      in >> v;
    }
    r.t.push_back({.row = static_cast<Index>(i - 1),
                   .col = static_cast<Index>(j - 1),
                   .value = v});
  }
  if (!in) {
    return std::nullopt;
  }
  return r;
}

/// Lower triangle of A^T D A (D diagonal of size A.rows; empty = I):
/// the normal matrix of a column space (A^T A) or, with A = M^T,
/// M D M^T, the normal equations of an interior point method.
inline SymMat normal_matrix(const Rect& a, const std::vector<double>& d = {})
{
  // rows of A: for each row r, its (col, value)
  std::vector<std::vector<std::pair<Index, double>>> rows(ux(a.rows));
  for (const auto& e : a.t) {
    rows[ux(e.row)].emplace_back(e.col, e.value);
  }
  std::map<std::pair<Index, Index>, double> acc;
  for (Index r = 0; r < a.rows; ++r) {
    const double w = d.empty() ? 1.0 : d[ux(r)];
    for (const auto& [i, vi] : rows[ux(r)]) {
      for (const auto& [j, vj] : rows[ux(r)]) {
        if (i >= j) {
          acc[{i, j}] += w * vi * vj;
        }
      }
    }
  }
  std::vector<Triplet> t;
  t.reserve(acc.size());
  for (const auto& [ij, v] : acc) {
    t.push_back({.row = ij.first, .col = ij.second, .value = v});
  }
  for (Index i = 0; i < a.cols; ++i) {
    t.push_back({.row = i, .col = i, .value = 0.0});  // keep the diagonal
  }
  return sym_from_triplets(a.cols, t);
}

/// The transpose of a rectangular matrix.
inline Rect transpose(const Rect& a)
{
  Rect r {.rows = a.cols, .cols = a.rows};
  r.t.reserve(a.t.size());
  for (const auto& e : a.t) {
    r.t.push_back({.row = e.col, .col = e.row, .value = e.value});
  }
  return r;
}

/// The saddle-point / KKT matrix [D1 A^T; A -D2] of A (m x n): unknowns
/// first (n, the diagonal D1 or H), then the multipliers (m, -D2).  `h`
/// adds an extra symmetric block (lower triangle, n x n) to the (1,1)
/// block; empty d1 / d2 put explicit zeros on those diagonals.
inline SymMat kkt(const Rect& a,
                  const std::vector<double>& d1,
                  const std::vector<double>& d2,
                  const std::vector<Triplet>& h = {})
{
  const Index n = a.cols;
  const Index m = a.rows;
  std::vector<Triplet> t;
  t.reserve(n);
  for (Index j = 0; j < n; ++j) {
    t.push_back({.row = j, .col = j, .value = d1.empty() ? 0.0 : d1[ux(j)]});
  }
  for (Index i = 0; i < m; ++i) {
    t.push_back(
        {.row = n + i, .col = n + i, .value = d2.empty() ? 0.0 : -d2[ux(i)]});
  }
  for (const auto& e : a.t) {
    t.push_back({.row = n + e.row, .col = e.col, .value = e.value});
  }
  for (const auto& e : h) {
    t.push_back(e);
  }
  return sym_from_triplets(n + m, t);
}

/// A seeded generator (a named seed: the tests are reproducible on
/// purpose).
inline std::mt19937_64 make_rng(std::uint64_t seed)
{
  return std::mt19937_64(seed);
}

/// Log-uniform values in [lo, hi].
inline std::vector<double> log_uniform(std::size_t n,
                                       double lo,
                                       double hi,
                                       std::mt19937_64& g)
{
  std::uniform_real_distribution<double> u(std::log10(lo), std::log10(hi));
  std::vector<double> v(n);
  for (auto& x : v) {
    x = std::pow(10.0, u(g));
  }
  return v;
}

/// The result of one factor + solve against x_true.
struct SolveCheck
{
  bool factored {false};
  Status status {Status::ok};
  double berr0 {-1.0};  ///< backward error without refinement
  double berr {-1.0};  ///< after the refined solve
  double fwd {-1.0};  ///< ||x - x_true||_inf / ||x_true||_inf
  double condest {-1.0};
  chol::NumericStats stats {};
  std::size_t nnz_l {0};
  std::size_t numeric_bytes {0};
};

inline SolveCheck check_solve(const SymMat& m,
                              const chol::Options& opts,
                              const std::vector<double>& x_true)
{
  SolveCheck out;
  auto sym = chol::analyze(m.p, opts);
  if (!sym) {
    out.status = sym.error().status;
    return out;
  }
  chol::Numeric num(*sym);
  if (auto r = num.factor(m.v); !r) {
    out.status = r.error().status;
    out.stats = num.stats();
    return out;
  }
  out.factored = true;
  const auto b = sym_mul(m, x_true);
  auto x = b;
  if (!num.solve(x)) {
    return out;
  }
  out.berr0 =
      chol::backward_error(m.p, chol::Triangle::lower, m.v, x, b).value_or(-1);
  x = b;
  if (!num.solve(m.v, x)) {
    return out;
  }
  out.berr =
      chol::backward_error(m.p, chol::Triangle::lower, m.v, x, b).value_or(-1);
  double num_err = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    num_err = std::max(num_err, std::abs(x[i] - x_true[i]));
    den = std::max(den, std::abs(x_true[i]));
  }
  out.fwd = den > 0.0 ? num_err / den : num_err;
  out.condest = num.condest(m.v).value_or(-1.0);
  out.stats = num.stats();
  out.nnz_l = num.fill_nnz();
  out.numeric_bytes = num.memory_bytes();
  return out;
}

inline std::vector<double> random_vector(std::size_t n, std::uint64_t seed)
{
  std::mt19937_64 g(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> v(n);
  for (auto& x : v) {
    x = u(g);
  }
  return v;
}

/// The forward-error bound of the stability spec: c·eps·kappa (c = 1e3),
/// capped at 1.
inline double fwd_bound(double kappa)
{
  return std::min(1.0, 1e3 * k_eps * std::max(kappa, 1.0));
}

}  // namespace gtlu::chol_test
