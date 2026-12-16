// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      gallery.cpp
 * @brief     Classic test matrices from closed formulas, references
 *
 * Sources per formula in gallery.hpp; written from the formulas.
 */

#include <algorithm>
#include <bit>
#include <cmath>
#include <format>
#include <limits>
#include <numbers>
#include <random>
#include <utility>

#include "gallery.hpp"

#include "structured.hpp"

namespace gtlu_bench
{

namespace
{

// GNU extensions (gcc, clang): __extension__ keeps -Wpedantic quiet
#ifdef __SIZEOF_FLOAT128__
__extension__ typedef __float128 Quad;  // NOLINT(modernize-use-using)
#else
using Quad = long double;
#endif
__extension__ typedef __int128 I128;  // NOLINT(modernize-use-using)

/// x^p for an integer p >= 0, by repeated multiplication (exact for the
/// small integer nodes, the same rounding as Horner otherwise).
template<typename T>
[[nodiscard]] T ipow(T x, int p)
{
  T r = 1;
  for (int k = 0; k < p; ++k) {
    r *= x;
  }
  return r;
}

[[nodiscard]] Quad qabs(Quad v)
{
  return v < 0 ? -v : v;
}

/// Matrix from a dense row-major n x n array (zeros dropped unless
/// `keep_zeros`; the diagonal always kept for a structural diagonal).
[[nodiscard]] Matrix from_dense(int n,
                                const std::vector<double>& a,
                                bool keep_zeros = false)
{
  Matrix m;
  m.n = n;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const double v = a[(static_cast<std::size_t>(i) * n) + j];
      if (v != 0.0 || keep_zeros || i == j) {
        m.entries.push_back({.row = i, .col = j, .value = v});
      }
    }
  }
  return m;
}

/// Binomial C(n, k) in 128-bit integers.
[[nodiscard]] I128 binom(int n, int k)
{
  if (k < 0 || k > n) {
    return 0;
  }
  I128 r = 1;
  for (int i = 1; i <= k; ++i) {
    r = r * (n - k + i) / i;  // exact at every step
  }
  return r;
}

/// (H_n^-1)_{ij}, 1-based (Higham §28.1): (-1)^{i+j} (i+j-1)
/// C(n+i-1, n-j) C(n+j-1, n-i) C(i+j-2, i-1)^2.
/// C(j, d) as a double (exact for the small orders used).
[[nodiscard]] double binom_d(int j, int d)
{
  double r = 1.0;
  for (int k = 1; k <= d; ++k) {
    r = r * (j - d + k) / k;
  }
  return r;
}

[[nodiscard]] I128 inv_hilbert(int n, int i, int j)
{
  const I128 c = binom(i + j - 2, i - 1);
  const I128 v = static_cast<I128>(i + j - 1) * binom(n + i - 1, n - j)
      * binom(n + j - 1, n - i) * c * c;
  return ((i + j) % 2 == 0) ? v : -v;
}

[[nodiscard]] std::vector<double> dense(const std::string& name, int n)
{
  std::vector<double> a(static_cast<std::size_t>(n) * n, 0.0);
  const auto at = [&](int i, int j) -> double&
  { return a[((static_cast<std::size_t>(i) - 1) * n) + (j - 1)]; };
  for (int i = 1; i <= n; ++i) {
    for (int j = 1; j <= n; ++j) {
      double& v = at(i, j);
      if (name == "hilbert") {
        v = 1.0 / (i + j - 1.0);
      } else if (name == "lotkin") {
        v = i == 1 ? 1.0 : 1.0 / (i + j - 1.0);
      } else if (name == "invhilbert") {
        v = static_cast<double>(inv_hilbert(n, i, j));
      } else if (name == "cauchy") {
        // x_i = i, y_j = j - 1/2: 1 / (x_i + y_j)
        v = 1.0 / (i + j - 0.5);
      } else if (name == "pascal") {
        v = static_cast<double>(binom(i + j - 2, j - 1));
      } else if (name == "kahan") {
        // upper triangular, θ = 1.2 (Higham §8.3): diag s^{i-1},
        // above -c s^{i-1}
        const double th = 1.2;
        const double s = std::sin(th);
        const double c = std::cos(th);
        v = j < i ? 0.0 : (j == i ? 1.0 : -c) * std::pow(s, i - 1);
      } else if (name == "wilkinson") {
        // GEPP growth 2^{n-1} (Higham §9.4): 1 on the diagonal and the
        // last column, -1 below the diagonal
        if (j == n || i == j) {
          v = 1.0;
        } else {
          v = i > j ? -1.0 : 0.0;
        }
      } else if (name == "frank") {
        v = j >= i - 1 ? n + 1.0 - std::max(i, j) : 0.0;
      } else if (name == "lehmer") {
        v = static_cast<double>(std::min(i, j)) / std::max(i, j);
      } else if (name == "minij") {
        v = std::min(i, j);
      } else if (name == "kms") {
        // Kac–Murdock–Szegő, ρ = 0.5: ρ^{|i-j|}, SPD Toeplitz, inverse
        // tridiagonal
        v = std::pow(0.5, std::abs(i - j));
      } else if (name == "prolate") {
        // prolate Toeplitz, w = 0.25 (Higham §28.6): a_0 = 2w,
        // a_k = sin(2πwk) / (πk)
        const int k = std::abs(i - j);
        const double w = 0.25;
        v = k == 0
            ? 2.0 * w
            : std::sin(2.0 * std::numbers::pi * w * k) / (std::numbers::pi * k);
      } else if (name == "pascal_involutory") {
        // signed lower Pascal (-1)^{j-1} C(i-1, j-1): L² = I
        v = j > i ? 0.0
                  : static_cast<double>(binom(i - 1, j - 1))
                * ((j % 2 == 1) ? 1.0 : -1.0);
      } else if (name == "hadamard") {
        // Sylvester: (-1)^{popcount((i-1) & (j-1))}, n = 2^k; H H^T = n I
        v = (std::popcount(static_cast<unsigned>(i - 1)
                           & static_cast<unsigned>(j - 1))
                 % 2
             == 0)
            ? 1.0
            : -1.0;
      } else if (name == "toeplitz_bidiag") {
        // nonsymmetric Toeplitz I - α Z (α = 0.9): inverse the lower
        // triangular Toeplitz α^{i-j}
        if (i == j) {
          v = 1.0;
        } else {
          v = i == j + 1 ? -0.9 : 0.0;
        }
      } else {
        return {};
      }
    }
  }
  return a;
}

}  // namespace

std::vector<double> vandermonde_nodes(const std::string& set,
                                      int n,
                                      std::uint32_t seed)
{
  std::vector<double> x(static_cast<std::size_t>(n));
  const double pi = std::numbers::pi;
  for (int i = 0; i < n; ++i) {
    const double t = n > 1 ? static_cast<double>(i) / (n - 1) : 0.0;
    double& v = x[static_cast<std::size_t>(i)];
    if (set == "equi01") {
      v = t;
    } else if (set == "equi11") {
      v = (2.0 * t) - 1.0;
    } else if (set == "cheb") {
      v = std::cos(((2.0 * i) + 1.0) * pi / (2.0 * n));
    } else if (set == "lobatto") {
      v = n > 1 ? std::cos(pi * i / (n - 1.0)) : 0.0;
    } else if (set == "clustered") {
      v = t * t * t * t;  // clustered at 0
    } else if (set == "positive") {
      v = 1.0 + t;  // positive increasing (Björck–Pereyra's best case)
    } else if (set == "integer") {
      v = i + 1.0;
    }
  }
  if (set.starts_with("nearconf")) {
    // Chebyshev nodes with x_1 moved to x_0 − δ: an ordinary Vandermonde
    // that tends to the confluent one as δ -> 0
    double delta = 1e-4;
    try {
      delta = std::stod(set.substr(8));
    } catch (const std::exception&) {
      delta = 1e-4;
    }
    for (int i = 0; i < n; ++i) {
      x[static_cast<std::size_t>(i)] =
          std::cos(((2.0 * i) + 1.0) * pi / (2.0 * n));
    }
    if (n > 1) {
      x[1] = x[0] - delta;
    }
  }
  if (set == "random") {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (auto& v : x) {
      v = u(rng);
    }
  }
  return x;
}

std::pair<std::vector<double>, std::vector<double>> cauchy_nodes(
    const std::string& set, int n, std::uint32_t seed)
{
  std::vector<double> x(static_cast<std::size_t>(n));
  std::vector<double> y(static_cast<std::size_t>(n));
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  for (int i = 0; i < n; ++i) {
    const auto k = static_cast<std::size_t>(i);
    const double t = i + 1.0;
    if (set == "hilbert") {
      x[k] = t;  // 1 / (x_i - y_j) = 1 / (i + j - 1)
      y[k] = 1.0 - t;
    } else if (set == "interlaced") {
      // y_1 < .. < y_n < 0 < x_1 < .. < x_n: totally positive
      x[k] = (2.0 * t) - 1.0;
      y[k] = -2.0 * t;
    } else if (set == "clustered") {
      x[k] = 1.0 + (1e-3 * t);
      y[k] = -(1.0 + (1e-3 * t));
    } else {  // random
      x[k] = u(rng);
      y[k] = -u(rng);
    }
  }
  if (set == "random") {
    std::ranges::sort(x);
    std::ranges::sort(y, std::greater {});
  }
  return {x, y};
}

namespace
{

constexpr double k_eps = std::numeric_limits<double>::epsilon();
#ifdef __SIZEOF_FLOAT128__
constexpr double k_eps_quad = 1.925929944387236e-34;  // 2^-112
#else
constexpr double k_eps_quad = 1.0842021724855044e-19;  // 2^-63
#endif

struct CauchyQuad
{
  std::vector<double> x;
  double cond_b {0.0};  ///< max_i (|C^-1| |b|)_i / max_i |x_i|
  double kappa1 {0.0};
};

/// x = C^-1 b of C_ij = 1 / (x_i − y_j) on the given nodes by the
/// explicit inverse (Schechter 1959; Knuth TAOCP vol. 1, ex. 1.2.3-41):
///   (C^-1)_ij = Π_k (x_j − y_k)(x_k − y_i)
///               / ((x_j − y_i) Π_{k≠j} (x_j − x_k) Π_{k≠i} (y_k − y_i)),
/// products and quotients of node differences, each entry to a few quad
/// ulps at any κ (a quad GEPP is limited to κ·eps_quad: it was wrong by
/// 4e16 on the clustered nodes, κ1 1.4e32 at n = 6, 4e74 at n = 14).
/// The sum x = C^-1 b loses the normwise-componentwise condition
/// cond_b, returned with κ1.  nullopt for repeated nodes.
[[nodiscard]] std::optional<CauchyQuad> cauchy_quad_solve(
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<double>& b)
{
  const auto n = x.size();
  std::vector<Quad> qx(n);
  std::vector<Quad> qy(n);
  for (std::size_t k = 0; k < n; ++k) {
    qx[k] = static_cast<Quad>(x[k]);
    qy[k] = static_cast<Quad>(y[k]);
  }
  std::vector<Quad> inv(n * n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      Quad num = 1;
      Quad den = qx[j] - qy[i];
      for (std::size_t k = 0; k < n; ++k) {
        num *= (qx[j] - qy[k]) * (qx[k] - qy[i]);
        if (k != j) {
          den *= qx[j] - qx[k];
        }
        if (k != i) {
          den *= qy[k] - qy[i];
        }
      }
      if (den == 0) {
        return std::nullopt;  // repeated nodes: singular
      }
      inv[(i * n) + j] = num / den;
    }
  }
  CauchyQuad out;
  out.x.resize(n);
  Quad xmax = 0;
  Quad amax = 0;
  for (std::size_t i = 0; i < n; ++i) {
    Quad sum = 0;
    Quad abs_sum = 0;
    for (std::size_t j = 0; j < n; ++j) {
      const Quad t = inv[(i * n) + j] * static_cast<Quad>(b[j]);
      sum += t;
      abs_sum += qabs(t);
    }
    out.x[i] = static_cast<double>(sum);
    xmax = std::max(xmax, qabs(sum));
    amax = std::max(amax, abs_sum);
  }
  out.cond_b = xmax > 0 ? static_cast<double>(amax / xmax)
                        : std::numeric_limits<double>::infinity();
  Quad na = 0;
  Quad ni = 0;
  for (std::size_t j = 0; j < n; ++j) {
    Quad ca = 0;
    Quad ci = 0;
    for (std::size_t i = 0; i < n; ++i) {
      ca += qabs(Quad {1} / (qx[i] - qy[j]));
      ci += qabs(inv[(i * n) + j]);
    }
    na = std::max(na, ca);
    ni = std::max(ni, ci);
  }
  out.kappa1 = static_cast<double>(na * ni);
  return out;
}

}  // namespace

std::optional<std::vector<double>> cauchy_ldu_solve(
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<double>& b)
{
  // Gaussian elimination on the generators (Boros, Kailath & Olshevsky,
  // "A fast parallel Björck–Pereyra-type algorithm for solving Cauchy
  // linear equations", Linear Algebra Appl. 302 (1999) 265–293;
  // Gohberg–Kailath–Olshevsky, Math. Comp. 64 (1995)): the Schur
  // complements of C(i, j) = 1 / (x_i − y_j) stay Cauchy-like,
  // g_i h_j / (x_i − y_j), with
  //   g_i ← g_i (x_i − x_k) / (x_i − y_k),
  //   h_j ← h_j (y_j − y_k) / (y_j − x_k),
  // products and quotients of data differences only: high relative
  // accuracy for a totally positive C (J. Demmel, SIAM J. Matrix Anal.
  // Appl. 21 (1999) 562–580).  O(n²), no pivoting.
  const auto n = x.size();
  std::vector<double> g(n, 1.0);
  std::vector<double> h(n, 1.0);
  std::vector<double> l(n * n, 0.0);  // unit lower, column k
  std::vector<double> uu(n * n, 0.0);  // upper, row k
  for (std::size_t k = 0; k < n; ++k) {
    for (std::size_t j = k; j < n; ++j) {
      uu[(k * n) + j] = g[k] * h[j] / (x[k] - y[j]);
    }
    const double d = uu[(k * n) + k];
    for (std::size_t i = k + 1; i < n; ++i) {
      l[(i * n) + k] = (g[i] * h[k] / (x[i] - y[k])) / d;
    }
    for (std::size_t i = k + 1; i < n; ++i) {
      g[i] *= (x[i] - x[k]) / (x[i] - y[k]);
      h[i] *= (y[i] - y[k]) / (y[i] - x[k]);
    }
  }
  std::vector<double> z = b;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t k = 0; k < i; ++k) {
      z[i] -= l[(i * n) + k] * z[k];
    }
  }
  for (std::size_t i = n; i-- > 0;) {
    for (std::size_t k = i + 1; k < n; ++k) {
      z[i] -= uu[(i * n) + k] * z[k];
    }
    z[i] /= uu[(i * n) + i];
  }
  // The factors keep high relative accuracy (totally positive C), the
  // two substitutions do not: they lose about n·eps·cond_b (measured
  // against 150-digit solves: error / estimate <= 1.5e3 over the node
  // sets, n <= 20, b = ones and a ramp).  Refused beyond 1e-6, so a kept
  // answer has at least 3 correct digits (observed: 7e-8 at worst).
  const auto c = cauchy_quad_solve(x, y, b);
  if (!c || static_cast<double>(n) * k_eps * c->cond_b > 1e-6) {
    return std::nullopt;
  }
  return z;
}

std::optional<Matrix> make_gallery(const std::string& name, int n)
{
  Matrix m;
  const auto colon = name.find(':');
  const auto head = name.substr(0, colon);
  const auto rest =
      colon == std::string::npos ? std::string {} : name.substr(colon + 1);
  if (head == "vandermonde") {
    const auto c2 = rest.find(':');
    const auto nodes = vandermonde_nodes(rest.substr(0, c2), n);
    const bool dual = c2 != std::string::npos && rest.substr(c2 + 1) == "dual";
    std::vector<double> a(static_cast<std::size_t>(n) * n);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        const double v = ipow(nodes[static_cast<std::size_t>(i)], j);
        a[dual ? (static_cast<std::size_t>(j) * n) + i
               : (static_cast<std::size_t>(i) * n) + j] = v;
      }
    }
    m = from_dense(n, a, /*keep_zeros=*/true);
  } else if (head == "confluent_vandermonde" || head == "naive_confluent") {
    // k nodes of multiplicity p, n = k p rows: row (q, d) holds the
    // scaled derivative (1/d!) d^d/dx^d x^j = C(j, d) x^(j−d) at x_q
    // (confluent; Hermite interpolation), or the value row p times
    // (naive: equal rows, exactly singular); [:dual] = the transpose
    const auto c2 = rest.find(':');
    const auto set = rest.substr(0, c2);
    auto opt = c2 == std::string::npos ? std::string {} : rest.substr(c2 + 1);
    bool dual = false;
    if (opt.ends_with("dual")) {
      dual = true;
      opt = opt.size() > 4 ? opt.substr(0, opt.size() - 5) : std::string {};
    }
    const int p = opt.empty() ? 2 : std::clamp(std::stoi(opt), 1, 8);
    const int k = std::max(1, n / p);
    n = k * p;
    const auto nodes = vandermonde_nodes(set, k);
    std::vector<double> a(static_cast<std::size_t>(n) * n);
    for (int q = 0; q < k; ++q) {
      const double x = nodes[static_cast<std::size_t>(q)];
      for (int d = 0; d < p; ++d) {
        const int r = (q * p) + d;
        for (int j = 0; j < n; ++j) {
          double v = 0.0;
          if (head == "naive_confluent") {
            v = ipow(x, j);
          } else if (j >= d) {
            v = binom_d(j, d) * ipow(x, j - d);
          }
          a[dual ? (static_cast<std::size_t>(j) * n) + r
                 : (static_cast<std::size_t>(r) * n) + j] = v;
        }
      }
    }
    m = from_dense(n, a, /*keep_zeros=*/true);
  } else if (head == "cauchy" && !rest.empty()) {
    const auto [x, y] = cauchy_nodes(rest, n);
    std::vector<double> a(static_cast<std::size_t>(n) * n);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        a[(static_cast<std::size_t>(i) * n) + j] = 1.0
            / (x[static_cast<std::size_t>(i)] - y[static_cast<std::size_t>(j)]);
      }
    }
    m = from_dense(n, a);
  } else if (head == "cauchy_like") {
    // the Cauchy-like variants live with GKO (structured.hpp);
    // "cauchy_like" alone: displacement rank 2 on interlaced nodes
    auto c =
        make_structured(rest.empty() ? std::string("cauchy_like:2:interlaced")
                                     : "cauchy_like:" + rest,
                        n);
    if (!c) {
      return std::nullopt;
    }
    m = std::move(*c);
  } else if (head == "dft") {
    // F_{jk} = ω^{jk} / sqrt(k0), ω = e^{-2πi/k0}; real form
    // [[Re, -Im], [Im, Re]] of order 2 k0: orthogonal, κ = 1
    const int k0 = std::max(1, n / 2);
    n = 2 * k0;
    std::vector<double> a(static_cast<std::size_t>(n) * n);
    const double s = 1.0 / std::sqrt(static_cast<double>(k0));
    for (int j = 0; j < k0; ++j) {
      for (int k = 0; k < k0; ++k) {
        const double ang = -2.0 * std::numbers::pi * ((j * k) % k0) / k0;
        const double re = s * std::cos(ang);
        const double im = s * std::sin(ang);
        const auto put = [&](int r, int c, double v)
        { a[(static_cast<std::size_t>(r) * n) + c] = v; };
        put(j, k, re);
        put(j, k0 + k, -im);
        put(k0 + j, k, im);
        put(k0 + j, k0 + k, re);
      }
    }
    m = from_dense(n, a, /*keep_zeros=*/true);
  } else if (head == "sparse_wilkinson") {
    // the growth pattern inside a sparse matrix: the Wilkinson block on
    // the first 20 unknowns, a diagonally dominant tridiagonal rest
    const int w = std::min(n, 20);
    const auto a = dense("wilkinson", w);
    m = from_dense(w, a);
    m.n = n;
    for (int i = w; i < n; ++i) {
      m.entries.push_back({.row = i, .col = i, .value = 4.0});
      m.entries.push_back({.row = i, .col = i - 1, .value = -1.0});
      if (i + 1 < n) {
        m.entries.push_back({.row = i, .col = i + 1, .value = -1.0});
      }
    }
  } else if (head == "hilbert_blocks") {
    // Hilbert 8 blocks on the diagonal of a sparse tridiagonal system:
    // local ill-conditioning inside a large well-conditioned one
    const int b = 8;
    const auto h = dense("hilbert", b);
    m.n = n;
    for (int i = 0; i < n; ++i) {
      const int blk = i / b;
      if (blk % 4 == 1 && (blk + 1) * b <= n) {
        const int i0 = blk * b;
        for (int j = 0; j < b; ++j) {
          m.entries.push_back(
              {.row = i,
               .col = i0 + j,
               .value = h[(static_cast<std::size_t>(i - i0) * b) + j]});
        }
      } else {
        m.entries.push_back({.row = i, .col = i, .value = 4.0});
        if (i > 0) {
          m.entries.push_back({.row = i, .col = i - 1, .value = -1.0});
        }
      }
    }
  } else if (head == "sparse_kahan") {
    // Kahan-like sparse upper triangle: diag s^{i}, -c s^{i} on the next
    // three superdiagonals
    const double s = std::sin(1.2);
    const double c = std::cos(1.2);
    m.n = n;
    for (int i = 0; i < n; ++i) {
      const double d = std::pow(s, i);
      m.entries.push_back({.row = i, .col = i, .value = d});
      for (int k = 1; k <= 3 && i + k < n; ++k) {
        m.entries.push_back({.row = i, .col = i + k, .value = -c * d});
      }
    }
  } else {
    if (head == "hadamard" && !std::has_single_bit(static_cast<unsigned>(n))) {
      return std::nullopt;
    }
    const auto a = dense(head, n);
    if (a.empty()) {
      return std::nullopt;
    }
    m = from_dense(n, a);
  }
  m.name = std::format("gallery:{}:{}", name, n);
  m.family = "gallery";
  m.kind = "gallery";
  finish(m);
  return m;
}

namespace
{
/// Dense GEPP in quad precision on a row-major n x n `a`.
[[nodiscard]] std::optional<std::vector<double>> quad_solve(
    std::vector<Quad> a,
    std::size_t n,
    const std::vector<double>& b,
    double* kappa1)
{
  Quad anorm = 0;
  for (std::size_t j = 0; j < n; ++j) {
    Quad s = 0;
    for (std::size_t i = 0; i < n; ++i) {
      s += qabs(a[(i * n) + j]);
    }
    anorm = std::max(anorm, s);
  }
  std::vector<std::size_t> piv(n);
  for (std::size_t k = 0; k < n; ++k) {
    std::size_t p = k;
    for (std::size_t i = k + 1; i < n; ++i) {
      if (qabs(a[(i * n) + k]) > qabs(a[(p * n) + k])) {
        p = i;
      }
    }
    piv[k] = p;
    if (a[(p * n) + k] == 0) {
      return std::nullopt;
    }
    for (std::size_t j = 0; j < n; ++j) {
      std::swap(a[(k * n) + j], a[(p * n) + j]);
    }
    for (std::size_t i = k + 1; i < n; ++i) {
      const Quad l = a[(i * n) + k] / a[(k * n) + k];
      a[(i * n) + k] = l;
      for (std::size_t j = k + 1; j < n; ++j) {
        a[(i * n) + j] -= l * a[(k * n) + j];
      }
    }
  }
  const auto solve = [&](std::vector<Quad>& x)
  {
    for (std::size_t k = 0; k < n; ++k) {
      std::swap(x[k], x[piv[k]]);
    }
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t k = 0; k < i; ++k) {
        x[i] -= a[(i * n) + k] * x[k];
      }
    }
    for (std::size_t i = n; i-- > 0;) {
      for (std::size_t k = i + 1; k < n; ++k) {
        x[i] -= a[(i * n) + k] * x[k];
      }
      x[i] /= a[(i * n) + i];
    }
  };
  if (kappa1 != nullptr) {
    Quad inorm = 0;
    for (std::size_t j = 0; j < n; ++j) {
      std::vector<Quad> e(n, 0);
      e[j] = 1;
      solve(e);
      Quad s = 0;
      for (const auto v : e) {
        s += qabs(v);
      }
      inorm = std::max(inorm, s);
    }
    *kappa1 = static_cast<double>(anorm * inorm);
  }
  std::vector<Quad> x(n);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = static_cast<Quad>(b[i]);
  }
  solve(x);
  std::vector<double> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = static_cast<double>(x[i]);
  }
  return out;
}
}  // namespace

bool reference_trusted(double kappa1) noexcept
{
  return std::isfinite(kappa1) && kappa1 * k_eps_quad <= 1e-3;
}

std::optional<std::vector<double>> reference_solve(const Matrix& m,
                                                   const std::vector<double>& b,
                                                   bool transpose,
                                                   double* kappa1)
{
  const auto n = static_cast<std::size_t>(m.n);
  std::vector<Quad> a(n * n, 0);
  for (const auto& e : m.entries) {
    const auto r = static_cast<std::size_t>(transpose ? e.col : e.row);
    const auto c = static_cast<std::size_t>(transpose ? e.row : e.col);
    a[(r * n) + c] += static_cast<Quad>(e.value);
  }
  return quad_solve(std::move(a), n, b, kappa1);
}

std::optional<std::vector<double>> cauchy_reference(
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<double>& b,
    double* kappa1)
{
  const auto c = cauchy_quad_solve(x, y, b);
  if (!c) {
    return std::nullopt;
  }
  if (kappa1 != nullptr) {
    *kappa1 = c->kappa1;
  }
  // the quad sum x = C^-1 b loses n·eps_quad·cond_b; a reference must
  // hold 12 digits, else it refuses (no wrong reference, ever)
  if (static_cast<double>(x.size()) * k_eps_quad * c->cond_b > 1e-12) {
    return std::nullopt;
  }
  return c->x;
}

std::vector<double> hilbert_exact(int n, bool e1)
{
  std::vector<double> x(static_cast<std::size_t>(n));
  for (int i = 1; i <= n; ++i) {
    I128 s = 0;
    for (int j = 1; j <= (e1 ? 1 : n); ++j) {
      s += inv_hilbert(n, i, j);
    }
    x[static_cast<std::size_t>(i) - 1] = static_cast<double>(s);
  }
  return x;
}

namespace
{

/// Björck–Pereyra, primal (Higham Alg. 22.2 in the row-node convention):
/// Newton divided differences, then Newton → monomial basis.
template<typename T>
[[nodiscard]] std::vector<T> bp_primal(const std::vector<T>& x,
                                       std::vector<T> c)
{
  const auto n = x.size();
  for (std::size_t k = 0; k + 1 < n; ++k) {
    for (std::size_t i = n - 1; i > k; --i) {
      c[i] = (c[i] - c[i - 1]) / (x[i] - x[i - k - 1]);
    }
  }
  for (std::size_t k = n - 1; k-- > 0;) {
    for (std::size_t i = k; i + 1 < n; ++i) {
      c[i] -= x[k] * c[i + 1];
    }
  }
  return c;
}

/// Björck–Pereyra, dual: V^T w = m, the transposed stages in reverse.
template<typename T>
[[nodiscard]] std::vector<T> bp_dual(const std::vector<T>& x, std::vector<T> c)
{
  const auto n = x.size();
  for (std::size_t k = 0; k + 1 < n; ++k) {
    for (std::size_t i = n - 1; i > k; --i) {
      c[i] -= x[k] * c[i - 1];
    }
  }
  for (std::size_t k = n - 1; k-- > 0;) {
    for (std::size_t i = k + 1; i < n; ++i) {
      c[i] /= x[i] - x[i - k - 1];
    }
    for (std::size_t i = k; i + 1 < n; ++i) {
      c[i] -= c[i + 1];
    }
  }
  return c;
}

/// The confluent Björck–Pereyra solve (Björck & Elfving, Numer. Math. 21 (1973)
/// 130–137; Higham, IMA J. Numer. Anal. 8 (1988) 473–486): z is the
/// node sequence with repeats (block q holds x_q p times), d the offset
/// in the block, st the block start.  Primal: Hermite divided
/// differences (a repeated block takes the scaled derivative data
/// f_(q,L) at level L) then Newton -> monomial.  Dual: the transposed
/// stages in reverse.
template<typename T>
[[nodiscard]] std::vector<T> cbp(const std::vector<T>& z,
                                 const std::vector<int>& d,
                                 const std::vector<int>& st,
                                 std::vector<T> f,
                                 bool dual)
{
  const auto n = z.size();
  const auto sz = [](int v) { return static_cast<std::size_t>(v); };
  if (!dual) {
    std::vector<T> c(n);
    for (std::size_t i = 0; i < n; ++i) {
      c[i] = f[sz(st[i])];
    }
    for (std::size_t lv = 1; lv < n; ++lv) {
      auto cn = c;
      for (std::size_t i = lv; i < n; ++i) {
        cn[i] = sz(d[i]) >= lv ? f[sz(st[i]) + lv]
                               : (c[i] - c[i - 1]) / (z[i] - z[i - lv]);
      }
      c = std::move(cn);
    }
    for (std::size_t k = n - 1; k-- > 0;) {
      for (std::size_t i = k; i + 1 < n; ++i) {
        c[i] -= z[k] * c[i + 1];
      }
    }
    return c;
  }
  auto c = std::move(f);
  for (std::size_t k = 0; k + 1 < n; ++k) {
    for (std::size_t i = n - 1; i > k; --i) {
      c[i] -= z[k] * c[i - 1];
    }
  }
  std::vector<T> w(n, T(0));
  for (std::size_t lv = n - 1; lv >= 1; --lv) {
    std::vector<T> cp(n, T(0));
    for (std::size_t i = 0; i < n; ++i) {
      if (i < lv) {
        cp[i] += c[i];
      } else if (sz(d[i]) >= lv) {
        w[sz(st[i]) + lv] += c[i];
      } else {
        const T t = c[i] / (z[i] - z[i - lv]);
        cp[i] += t;
        cp[i - 1] -= t;
      }
    }
    c = std::move(cp);
  }
  for (std::size_t i = 0; i < n; ++i) {
    w[sz(st[i])] += c[i];
  }
  return w;
}

template<typename F>
[[nodiscard]] std::vector<double> in_quad(const std::vector<double>& x,
                                          const std::vector<double>& f,
                                          F alg)
{
  const std::vector<Quad> qx(x.begin(), x.end());
  const std::vector<Quad> qf(f.begin(), f.end());
  const auto r = alg(qx, qf);
  return {r.begin(), r.end()};
}

}  // namespace

std::vector<double> bjorck_pereyra_primal(const std::vector<double>& x,
                                          std::vector<double> f)
{
  return bp_primal<double>(x, std::move(f));
}

std::vector<double> bjorck_pereyra_dual(const std::vector<double>& x,
                                        std::vector<double> m)
{
  return bp_dual<double>(x, std::move(m));
}

std::vector<double> bjorck_pereyra_primal_quad(const std::vector<double>& x,
                                               const std::vector<double>& f)
{
  return in_quad(x,
                 f,
                 [](const auto& a, auto b)
                 { return bp_primal<Quad>(a, std::move(b)); });
}

std::vector<double> bjorck_pereyra_dual_quad(const std::vector<double>& x,
                                             const std::vector<double>& m)
{
  return in_quad(x,
                 m,
                 [](const auto& a, auto b)
                 { return bp_dual<Quad>(a, std::move(b)); });
}

std::vector<double> confluent_bp(const std::vector<double>& nodes,
                                 int mult,
                                 const std::vector<double>& f,
                                 bool dual,
                                 bool quad)
{
  std::vector<double> z;
  std::vector<int> d;
  std::vector<int> st;
  for (std::size_t q = 0; q < nodes.size(); ++q) {
    for (int k = 0; k < mult; ++k) {
      z.push_back(nodes[q]);
      d.push_back(k);
      st.push_back(static_cast<int>(q) * mult);
    }
  }
  if (f.size() != z.size()) {
    return {};
  }
  if (!quad) {
    return cbp<double>(z, d, st, f, dual);
  }
  const std::vector<Quad> qz(z.begin(), z.end());
  const std::vector<Quad> qf(f.begin(), f.end());
  const auto r = cbp<Quad>(qz, d, st, qf, dual);
  return {r.begin(), r.end()};
}

namespace
{

template<typename T>
[[nodiscard]] std::optional<std::vector<T>> levinson_t(
    const std::vector<double>& rd, const std::vector<double>& bd)
{
  // symmetric Toeplitz T(i, j) = r_{|i-j|}, r_0 != 0 (Golub–Van Loan
  // Alg. 4.7.2 in unnormalized form): y solves the Yule–Walker system
  // T_k y = -(r_1..r_k), x the general rhs, both grown one order a step
  const auto n = bd.size();
  if (n == 0 || rd[0] == 0.0) {
    return std::nullopt;  // breakdown: a singular leading minor (1 x 1)
  }
  const std::vector<T> r(rd.begin(), rd.end());
  const std::vector<T> b(bd.begin(), bd.end());
  std::vector<T> x(n, T {0});
  std::vector<T> y(n, T {0});
  std::vector<T> tmp(n);
  T beta = r[0];
  T alpha = n > 1 ? -r[1] / r[0] : T {0};
  x[0] = b[0] / r[0];
  if (n > 1) {
    y[0] = alpha;
  }
  for (std::size_t k = 1; k < n; ++k) {
    beta *= (T {1} - (alpha * alpha));
    if (beta == T {0}) {
      return std::nullopt;  // breakdown: a singular leading minor
    }
    T s = b[k];
    for (std::size_t i = 0; i < k; ++i) {
      s -= r[k - i] * x[i];
    }
    const T mu = s / beta;
    for (std::size_t i = 0; i < k; ++i) {
      x[i] += mu * y[k - 1 - i];
    }
    x[k] = mu;
    if (k + 1 < n) {
      T t = -r[k + 1];
      for (std::size_t i = 0; i < k; ++i) {
        t -= r[k - i] * y[i];
      }
      alpha = t / beta;
      for (std::size_t i = 0; i < k; ++i) {
        tmp[i] = y[i] + (alpha * y[k - 1 - i]);
      }
      std::copy_n(tmp.begin(), k, y.begin());
      y[k] = alpha;
    }
  }
  return x;
}

}  // namespace

std::optional<std::vector<double>> levinson(const std::vector<double>& r,
                                            const std::vector<double>& b)
{
  // weakly stable (Cybenko 1980), and it breaks down on a singular
  // leading minor: refuse both, never a wrong x.  The error is estimated
  // against the same recursion in long double (2^11 times more precise)
  // and refused beyond 1e-6.
  auto xd = levinson_t<double>(r, b);
  const auto xl = levinson_t<long double>(r, b);
  if (!xd || !xl) {
    return std::nullopt;
  }
  long double diff = 0;
  long double norm = 0;
  for (std::size_t k = 0; k < xd->size(); ++k) {
    diff =
        std::max(diff, std::abs(static_cast<long double>((*xd)[k]) - (*xl)[k]));
    norm = std::max(norm, std::abs((*xl)[k]));
  }
  if (!(diff <= 1e-6L * norm)) {
    return std::nullopt;
  }
  return xd;
}

CholeskyResult dense_cholesky(const Matrix& m)
{
  const auto n = static_cast<std::size_t>(m.n);
  std::vector<double> a(n * n, 0.0);
  for (const auto& e : m.entries) {
    a[(static_cast<std::size_t>(e.row) * n)
      + static_cast<std::size_t>(e.col)] += e.value;
  }
  for (std::size_t k = 0; k < n; ++k) {
    double d = a[(k * n) + k];
    for (std::size_t p = 0; p < k; ++p) {
      d -= a[(k * n) + p] * a[(k * n) + p];
    }
    if (!(d > 0.0)) {
      return {.ok = false, .failed_at = static_cast<int>(k)};
    }
    const double l = std::sqrt(d);
    a[(k * n) + k] = l;
    for (std::size_t i = k + 1; i < n; ++i) {
      double s = a[(i * n) + k];
      for (std::size_t p = 0; p < k; ++p) {
        s -= a[(i * n) + p] * a[(k * n) + p];
      }
      a[(i * n) + k] = s / l;
    }
  }
  CholeskyResult r {.ok = true};
  r.l.assign(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      r.l[(i * n) + j] = a[(i * n) + j];
    }
  }
  return r;
}

Tall vandermonde_tall(const std::string& nodes, int m, int n)
{
  const auto x = vandermonde_nodes(nodes, m);
  Tall a {.rows = m, .cols = n, .entries = {}};
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      a.entries.push_back({.row = i,
                           .col = j,
                           .value = ipow(x[static_cast<std::size_t>(i)], j)});
    }
  }
  return a;
}

}  // namespace gtlu_bench
