// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      structured.cpp
 * @brief     Structured families and their exact references
 *
 * Formulas and algorithms after the sources cited in structured.hpp.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <format>
#include <limits>
#include <numbers>
#include <random>
#include <sstream>
#include <string>
#include <utility>

#include "structured.hpp"

#include <gtlu/sparse_lu.hpp>

#include "gallery.hpp"

namespace gtlu_bench
{

namespace
{

using LD = long double;
/// ω of an accepted GKO solve: at most this times eps (measured: the
/// trusted cases stay below 1e2, see test_structured.cpp).
constexpr double k_gko_berr_c = 1e3;
using Cd = std::complex<double>;

constexpr LD k_pi = std::numbers::pi_v<LD>;

/// ω^m = e^(−2πi m / n), the angle reduced mod n first (exact at the
/// quarter turns).
[[nodiscard]] Cld unit_root(long long m, int n)
{
  const long long r = ((m % n) + n) % n;
  return std::polar<LD>(1.0L, -2.0L * k_pi * static_cast<LD>(r) / n);
}

[[nodiscard]] std::size_t at(int i, int j, int n)
{
  return (static_cast<std::size_t>(i) * static_cast<std::size_t>(n))
      + static_cast<std::size_t>(j);
}

[[nodiscard]] Matrix dense_matrix(int n, const std::vector<double>& a)
{
  Matrix m;
  m.n = n;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const double v = a[at(i, j, n)];
      if (v != 0.0) {
        m.entries.push_back({.row = i, .col = j, .value = v});
      }
    }
  }
  return m;
}

/// The circulant C(i, j) = c[(i − j) mod n], zeros skipped (sparse).
[[nodiscard]] Matrix circulant_matrix(const std::vector<double>& c)
{
  const int n = static_cast<int>(c.size());
  Matrix m;
  m.n = n;
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < n; ++k) {
      const double v = c[static_cast<std::size_t>(k)];
      if (v != 0.0) {
        m.entries.push_back(
            {.row = i, .col = (((i - k) % n) + n) % n, .value = v});
      }
    }
  }
  return m;
}

[[nodiscard]] std::vector<std::string> split(const std::string& s)
{
  std::vector<std::string> out;
  std::size_t p = 0;
  while (true) {
    const auto q = s.find(':', p);
    out.push_back(s.substr(p, q == std::string::npos ? q : q - p));
    if (q == std::string::npos) {
      return out;
    }
    p = q + 1;
  }
}

[[nodiscard]] double number_or(const std::vector<std::string>& f,
                               std::size_t k,
                               double dflt)
{
  if (f.size() <= k || f[k].empty()) {
    return dflt;
  }
  try {
    return std::stod(f[k]);
  } catch (const std::exception&) {
    return dflt;
  }
}

/// Dense complex Gaussian elimination with partial pivoting (small
/// systems: the ring modes); false when singular.
template<typename C>
[[nodiscard]] bool complex_ge(std::vector<C> a, std::vector<C>& b)
{
  const auto n = b.size();
  for (std::size_t k = 0; k < n; ++k) {
    std::size_t p = k;
    for (std::size_t i = k + 1; i < n; ++i) {
      if (std::abs(a[(i * n) + k]) > std::abs(a[(p * n) + k])) {
        p = i;
      }
    }
    if (std::abs(a[(p * n) + k]) == 0) {
      return false;
    }
    if (p != k) {
      for (std::size_t j = 0; j < n; ++j) {
        std::swap(a[(k * n) + j], a[(p * n) + j]);
      }
      std::swap(b[k], b[p]);
    }
    for (std::size_t i = k + 1; i < n; ++i) {
      const C f = a[(i * n) + k] / a[(k * n) + k];
      for (std::size_t j = k; j < n; ++j) {
        a[(i * n) + j] -= f * a[(k * n) + j];
      }
      b[i] -= f * b[k];
    }
  }
  for (std::size_t k = n; k-- > 0;) {
    C s = b[k];
    for (std::size_t j = k + 1; j < n; ++j) {
      s -= a[(k * n) + j] * b[j];
    }
    b[k] = s / a[(k * n) + k];
  }
  return true;
}

// ---- generators of the circulant variants ----

[[nodiscard]] std::vector<double> random_ints(int n,
                                              std::uint32_t seed,
                                              int lo,
                                              int hi)
{
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> u(lo, hi);
  std::vector<double> c(static_cast<std::size_t>(n));
  for (auto& v : c) {
    v = u(rng);
  }
  return c;
}

/// The banded periodic circulant: c_0 = 2w + 1, c_(±k) uniform in
/// (−1, 1) for k = 1..w (strictly diagonally dominant).
[[nodiscard]] std::vector<double> band_column(int n, int w, std::uint32_t seed)
{
  std::vector<double> c(static_cast<std::size_t>(n), 0.0);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  c[0] = (2.0 * w) + 1.0;
  for (int k = 1; k <= w && 2 * k < n; ++k) {
    c[static_cast<std::size_t>(k)] = u(rng);
    c[static_cast<std::size_t>(n - k)] = u(rng);
  }
  return c;
}

// ---- signals ----

[[nodiscard]] Cld pole_of(const Mode& m, double dt)
{
  const LD w = 2.0L * k_pi * m.f_hz;
  const LD z = m.zeta;
  const Cld s(-z * w, w * std::sqrt(1.0L - (z * z)));
  return std::exp(s * static_cast<LD>(dt));
}

// ---- Loewner ----

struct Pair
{
  double f_hz;
  double zeta;
  Cld residue;
};

[[nodiscard]] std::vector<Pair> loewner_model(const std::string& model)
{
  if (model == "em2") {
    return {
        {.f_hz = 0.3, .zeta = 0.05, .residue = {1.0L, 0.2L}},
        {.f_hz = 1.1, .zeta = 0.08, .residue = {0.5L, -0.1L}},
    };
  }
  if (model == "rlc6") {
    return {
        {.f_hz = 0.3, .zeta = 0.05, .residue = {1.0L, 0.2L}},
        {.f_hz = 1.1, .zeta = 0.08, .residue = {0.5L, -0.1L}},
        {.f_hz = 2.5, .zeta = 0.15, .residue = {0.25L, 0.05L}},
    };
  }
  return {};
}

[[nodiscard]] Cld continuous_pole(const Pair& p)
{
  const LD w = 2.0L * k_pi * p.f_hz;
  const LD z = p.zeta;
  return {-z * w, w * std::sqrt(1.0L - (z * z))};
}

/// H(s) = Σ ρ/(s − p) + conj: real for real s.
[[nodiscard]] LD transfer(const std::vector<Pair>& model, LD s)
{
  LD h = 0;
  for (const auto& p : model) {
    const Cld pole = continuous_pole(p);
    h += 2.0L * (p.residue / (Cld(s, 0) - pole)).real();
  }
  return h;
}

// ---- GKO ----

struct Gen
{
  std::vector<Cd> t;
  std::vector<Cd> s;
  std::vector<std::vector<Cd>> g;  // n x r
  std::vector<std::vector<Cd>> h;  // n x r
};

[[nodiscard]] Cd dot(const std::vector<Cd>& a, const std::vector<Cd>& b)
{
  Cd r = 0;
  for (std::size_t k = 0; k < a.size(); ++k) {
    r += a[k] * b[k];
  }
  return r;
}

/// GKO with partial pivoting; x of C x = rhs (complex).
[[nodiscard]] bool gko_core(Gen c, std::vector<Cd>& rhs, double* growth)
{
  const std::size_t n = c.t.size();
  double cmax = 0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      cmax = std::max(cmax, std::abs(dot(c.g[i], c.h[j]) / (c.t[i] - c.s[j])));
    }
  }
  std::vector<Cd> lmat(n * n, Cd {});
  std::vector<Cd> umat(n * n, Cd {});
  std::vector<Cd> l(n);
  double umax = 0;
  for (std::size_t k = 0; k < n; ++k) {
    std::size_t q = k;
    for (std::size_t i = k; i < n; ++i) {
      l[i] = dot(c.g[i], c.h[k]) / (c.t[i] - c.s[k]);
      if (std::abs(l[i]) > std::abs(l[q])) {
        q = i;
      }
    }
    if (q != k) {
      std::swap(c.g[k], c.g[q]);
      std::swap(c.t[k], c.t[q]);
      std::swap(l[k], l[q]);
      std::swap(rhs[k], rhs[q]);
      for (std::size_t j = 0; j < k; ++j) {
        std::swap(lmat[(k * n) + j], lmat[(q * n) + j]);
      }
    }
    const Cd d = l[k];
    if (std::abs(d) == 0.0) {
      return false;
    }
    umat[(k * n) + k] = d;
    umax = std::max(umax, std::abs(d));
    lmat[(k * n) + k] = 1.0;
    for (std::size_t j = k + 1; j < n; ++j) {
      const Cd u = dot(c.g[k], c.h[j]) / (c.t[k] - c.s[j]);
      umat[(k * n) + j] = u;
      umax = std::max(umax, std::abs(u));
      for (std::size_t r = 0; r < c.h[j].size(); ++r) {
        c.h[j][r] -= c.h[k][r] * (u / d);
      }
    }
    for (std::size_t i = k + 1; i < n; ++i) {
      const Cd li = l[i] / d;
      lmat[(i * n) + k] = li;
      for (std::size_t r = 0; r < c.g[i].size(); ++r) {
        c.g[i][r] -= li * c.g[k][r];
      }
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      rhs[i] -= lmat[(i * n) + j] * rhs[j];
    }
  }
  for (std::size_t i = n; i-- > 0;) {
    for (std::size_t j = i + 1; j < n; ++j) {
      rhs[i] -= umat[(i * n) + j] * rhs[j];
    }
    rhs[i] /= umat[(i * n) + i];
  }
  if (growth != nullptr) {
    *growth = cmax > 0 ? umax / cmax : 0.0;
  }
  return true;
}

[[nodiscard]] bool finite_all(const std::vector<double>& x)
{
  return std::ranges::all_of(x, [](double v) { return std::isfinite(v); });
}

}  // namespace

// ---- circulant ----

std::optional<std::vector<double>> circulant_column(const std::string& variant,
                                                    int n)
{
  const auto f = split(variant);
  const auto& kind = f[0];
  const auto seed = static_cast<std::uint32_t>(number_or(f, 1, 1));
  if (n < 3) {
    return std::nullopt;
  }
  std::vector<double> c(static_cast<std::size_t>(n), 0.0);
  if (kind == "laplacian") {
    c[0] = 2.0 + number_or(f, 1, 0.0);
    c[1] = -1.0;
    c[(static_cast<std::size_t>(n) - 1)] = -1.0;
    return c;
  }
  if (kind.starts_with("band")) {
    const int w =
        std::max(1, static_cast<int>(number_or({kind.substr(4)}, 0, 2)));
    return band_column(n, w, seed);
  }
  // the dense integer variants: resample until the rank is the intended one
  for (std::uint32_t s = seed; s < seed + 200; ++s) {
    c = random_ints(n, s, -5, 5);
    int want = n;
    if (kind == "zero_sum") {
      double t = 0;
      for (int j = 1; j < n; ++j) {
        t += c[static_cast<std::size_t>(j)];
      }
      c[0] = -t;
      want = n - 1;
    } else if (kind == "zero_sum2") {
      if (n % 2 != 0) {
        return std::nullopt;
      }
      double e = 0;
      double o = 0;
      for (int j = 2; j < n; ++j) {
        (j % 2 == 0 ? e : o) += c[static_cast<std::size_t>(j)];
      }
      c[0] = -e;
      c[1] = -o;
      want = n - 2;
    } else if (kind != "random") {
      return std::nullopt;
    }
    if (circulant_spectrum(c).rank == want) {
      return c;
    }
  }
  return std::nullopt;
}

CirculantSpectrum circulant_spectrum(const std::vector<double>& c)
{
  const int n = static_cast<int>(c.size());
  CirculantSpectrum out;
  LD csum = 0;
  for (const double v : c) {
    csum += std::abs(static_cast<LD>(v));
  }
  const LD zero = 1e3L * std::numeric_limits<LD>::epsilon() * csum;
  out.lambda.resize(static_cast<std::size_t>(n));
  LD lmax = 0;
  LD lmin = std::numeric_limits<LD>::infinity();
  for (int k = 0; k < n; ++k) {
    Cld s = 0;
    for (int j = 0; j < n; ++j) {
      s += static_cast<LD>(c[static_cast<std::size_t>(j)])
          * unit_root(static_cast<long long>(j) * k, n);
    }
    out.lambda[static_cast<std::size_t>(k)] = s;
    const LD a = std::abs(s);
    out.sigma.push_back(static_cast<double>(a));
    lmax = std::max(lmax, a);
    lmin = std::min(lmin, a);
    if (a > zero) {
      ++out.rank;
    }
  }
  std::ranges::sort(out.sigma, std::greater {});
  const double inf = std::numeric_limits<double>::infinity();
  if (out.rank < n) {
    out.kappa1 = inf;
    out.kappa2 = inf;
    return out;
  }
  out.kappa2 = static_cast<double>(lmax / lmin);
  // C^-1 is circulant with first column d_i = (1/n) Σ_k ω^(−ik) / λ_k
  LD dnorm = 0;
  for (int i = 0; i < n; ++i) {
    Cld d = 0;
    for (int k = 0; k < n; ++k) {
      d += unit_root(-static_cast<long long>(i) * k, n)
          / out.lambda[static_cast<std::size_t>(k)];
    }
    dnorm += std::abs(d) / n;
  }
  out.kappa1 = static_cast<double>(csum * dnorm);
  return out;
}

std::optional<std::vector<double>> circulant_solve(const std::vector<double>& c,
                                                   const std::vector<double>& b)
{
  const auto sp = circulant_spectrum(c);
  const int n = static_cast<int>(c.size());
  if (sp.rank < n) {
    return std::nullopt;
  }
  std::vector<Cld> q(static_cast<std::size_t>(n));
  for (int k = 0; k < n; ++k) {
    Cld s = 0;
    for (int i = 0; i < n; ++i) {
      s += static_cast<LD>(b[static_cast<std::size_t>(i)])
          * unit_root(static_cast<long long>(i) * k, n);
    }
    q[static_cast<std::size_t>(k)] = s / sp.lambda[static_cast<std::size_t>(k)];
  }
  std::vector<double> x(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    Cld s = 0;
    for (int k = 0; k < n; ++k) {
      s += q[static_cast<std::size_t>(k)]
          * unit_root(-static_cast<long long>(i) * k, n);
    }
    x[static_cast<std::size_t>(i)] = static_cast<double>(s.real() / n);
  }
  return x;
}

// ---- Toeplitz-plus-Hankel ----

std::vector<long double> neumann_eigenvalues(int n, double shift)
{
  std::vector<LD> l(static_cast<std::size_t>(n));
  for (int k = 0; k < n; ++k) {
    // fl(2 + s) − 2: the shift the stored diagonal really carries
    const LD s = static_cast<LD>(2.0 + shift) - 2.0L;
    l[static_cast<std::size_t>(k)] = s + 2.0L - (2.0L * std::cos(k_pi * k / n));
  }
  return l;
}

std::optional<std::vector<double>> neumann_solve(double shift,
                                                 const std::vector<double>& b)
{
  const int n = static_cast<int>(b.size());
  const auto lam = neumann_eigenvalues(n, shift);
  // v_k(j) = cos(πk(j + 1/2)/n), ‖v_0‖² = n, ‖v_k‖² = n/2
  std::vector<LD> x(static_cast<std::size_t>(n), 0.0L);
  for (int k = 0; k < n; ++k) {
    const LD l = lam[static_cast<std::size_t>(k)];
    if (std::abs(l) <= 1e3L * std::numeric_limits<LD>::epsilon() * 4.0L) {
      return std::nullopt;
    }
    LD bk = 0;
    for (int j = 0; j < n; ++j) {
      bk += static_cast<LD>(b[static_cast<std::size_t>(j)])
          * std::cos(k_pi * k * (j + 0.5L) / n);
    }
    const LD coef = bk / ((k == 0 ? n : n / 2.0L) * l);
    for (int j = 0; j < n; ++j) {
      x[static_cast<std::size_t>(j)] +=
          coef * std::cos(k_pi * k * (j + 0.5L) / n);
    }
  }
  return std::vector<double>(x.begin(), x.end());
}

// ---- signals ----

std::optional<SignalCase> signal_case(const std::string& name)
{
  const Mode ia {.f_hz = 0.3, .zeta = 0.05, .amp = 1.0, .phase = 0.3};
  const Mode local {.f_hz = 1.1, .zeta = 0.08, .amp = 0.5, .phase = -0.7};
  const Mode high {.f_hz = 2.5, .zeta = 0.15, .amp = 0.25, .phase = 1.1};
  if (name == "inter_area") {
    return SignalCase {.modes = {ia}};
  }
  if (name == "two_area") {
    return SignalCase {.modes = {ia, local}};
  }
  if (name == "three_mode") {
    return SignalCase {.modes = {ia, local, high}};
  }
  if (name == "double_pole") {
    Mode d = ia;
    d.double_pole = true;
    return SignalCase {.modes = {d}};
  }
  return std::nullopt;
}

int signal_rank(const SignalCase& s)
{
  int r = 0;
  for (const auto& m : s.modes) {
    r += m.double_pole ? 4 : 2;
  }
  return r;
}

std::vector<Cld> signal_poles(const SignalCase& s)
{
  std::vector<Cld> z;
  for (const auto& m : s.modes) {
    const Cld p = pole_of(m, s.dt);
    const int mult = m.double_pole ? 2 : 1;
    for (int k = 0; k < mult; ++k) {
      z.push_back(p);
      z.push_back(std::conj(p));
    }
  }
  return z;
}

std::vector<double> signal_samples(const SignalCase& s,
                                   int count,
                                   double snr_db,
                                   std::uint32_t seed)
{
  std::vector<double> y(static_cast<std::size_t>(count), 0.0);
  for (const auto& m : s.modes) {
    const Cld z = pole_of(m, s.dt);
    const Cld r = std::polar<LD>(m.amp, m.phase);
    Cld zk = 1;
    for (int k = 0; k < count; ++k) {
      LD v = (r * zk).real();
      if (m.double_pole) {
        v += 0.05L * k * (r * zk).real();
      }
      y[static_cast<std::size_t>(k)] += static_cast<double>(v);
      zk *= z;
    }
  }
  if (snr_db >= 0.0 && count > 0) {
    double p = 0;
    for (const double v : y) {
      p += v * v;
    }
    p /= count;
    const double sigma = std::sqrt(p / std::pow(10.0, snr_db / 10.0));
    std::mt19937 rng(seed);
    std::normal_distribution<double> g(0.0, sigma);
    for (auto& v : y) {
      v += g(rng);
    }
  }
  return y;
}

Tall hankel_of(const std::vector<double>& y, int rows, int shift)
{
  Tall t;
  const int cols = static_cast<int>(y.size()) - rows + 1 - shift;
  t.rows = rows;
  t.cols = std::max(0, cols);
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < t.cols; ++j) {
      t.entries.push_back(
          {.row = i,
           .col = j,
           .value = y[static_cast<std::size_t>(i) + j + shift]});
    }
  }
  return t;
}

Matrix square_hankel(const std::vector<double>& y)
{
  const int n = (static_cast<int>(y.size()) + 1) / 2;
  Matrix m;
  m.n = n;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const double v = y[static_cast<std::size_t>(i) + j];
      if (v != 0.0) {
        m.entries.push_back({.row = i, .col = j, .value = v});
      }
    }
  }
  return m;
}

// ---- Cauchy-like / Loewner ----

std::optional<CauchyLike> cauchy_like_generators(const std::string& name, int n)
{
  const auto f = split(name);
  CauchyLike c;
  if (f[0] == "cauchy_like" && f.size() >= 3) {
    const int r = std::max(1, static_cast<int>(number_or(f, 1, 1)));
    const auto seed = static_cast<std::uint32_t>(number_or(f, 3, 1));
    auto [x, y] = cauchy_nodes(f[2], n, seed);
    if (x.empty()) {
      return std::nullopt;
    }
    c.x = std::move(x);
    c.y = std::move(y);
    std::mt19937 rng(seed + 7U);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (int i = 0; i < n; ++i) {
      std::vector<double> g(static_cast<std::size_t>(r), 1.0);
      std::vector<double> h(static_cast<std::size_t>(r), 1.0);
      for (int k = 1; k < r; ++k) {
        g[static_cast<std::size_t>(k)] = u(rng);
        h[static_cast<std::size_t>(k)] = u(rng);
      }
      c.g.push_back(std::move(g));
      c.h.push_back(std::move(h));
    }
    return c;
  }
  if (f[0] == "loewner" && f.size() >= 2) {
    const auto model = loewner_model(f[1]);
    if (model.empty()) {
      return std::nullopt;
    }
    const bool shifted = f.size() >= 3 && f[2] == "shifted";
    // real, interlaced sample points in [0.1, 20] rad/s: right μ_i,
    // left λ_j
    const double step = 19.9 / (2.0 * n);
    for (int i = 0; i < n; ++i) {
      const double mu = 0.1 + (2.0 * i * step);
      const double la = mu + step;
      const auto v = static_cast<double>(transfer(model, mu));
      const auto w = static_cast<double>(transfer(model, la));
      c.x.push_back(mu);
      c.y.push_back(la);
      // 𝕃: (v_i − w_j)/(μ_i − λ_j); 𝕃s: (μ_i v_i − λ_j w_j)/(μ_i − λ_j)
      c.g.push_back({shifted ? mu * v : v, 1.0});
      c.h.push_back({1.0, shifted ? -la * w : -w});
    }
    return c;
  }
  return std::nullopt;
}

std::vector<Cld> loewner_poles(const std::string& model)
{
  std::vector<Cld> p;
  for (const auto& m : loewner_model(model)) {
    const Cld s = continuous_pole(m);
    p.push_back(s);
    p.push_back(std::conj(s));
  }
  return p;
}

namespace
{

GkoResult gko_solve_raw(const CauchyLike& c, const std::vector<double>& b)
{
  Gen g;
  for (std::size_t i = 0; i < c.x.size(); ++i) {
    g.t.emplace_back(c.x[i]);
    g.s.emplace_back(c.y[i]);
    g.g.emplace_back(c.g[i].begin(), c.g[i].end());
    g.h.emplace_back(c.h[i].begin(), c.h[i].end());
  }
  std::vector<Cd> rhs(b.begin(), b.end());
  GkoResult r;
  r.ok = gko_core(std::move(g), rhs, &r.growth);
  if (r.ok) {
    for (const auto& v : rhs) {
      r.x.push_back(v.real());
    }
    r.ok = finite_all(r.x);
  }
  return r;
}

GkoResult gko_toeplitz_raw(const std::vector<double>& col,
                           const std::vector<double>& row,
                           const std::vector<double>& b)
{
  const int n = static_cast<int>(col.size());
  GkoResult r;
  if (n < 2 || row.size() != col.size() || b.size() != col.size()) {
    return r;
  }
  // t_m = T(i, j) with m = i − j
  const auto tm = [&](int m) -> double
  {
    return m >= 0 ? col[static_cast<std::size_t>(m)]
                  : row[static_cast<std::size_t>(-m)];
  };
  // Z_1 T − T Z_(−1) = e_0 r0^T + cv e_(n−1)^T
  std::vector<double> r0(static_cast<std::size_t>(n));
  std::vector<double> cv(static_cast<std::size_t>(n), 0.0);
  for (int j = 0; j + 1 < n; ++j) {
    r0[static_cast<std::size_t>(j)] = tm(n - 1 - j) - tm(-j - 1);
  }
  r0[(static_cast<std::size_t>(n) - 1)] = 2.0 * tm(0);
  for (int i = 1; i < n; ++i) {
    cv[static_cast<std::size_t>(i)] = tm(i - n) + tm(i);
  }
  // F_kj = ω^(kj)/√n, D0 = diag(θ^j), θ = e^(−iπ/n); C = F T D0^-1 F^*
  // has D1 C − C θD1 = (F G)(B^T D0^-1 F^*), D1 = diag(ω^k)
  const LD sq = std::sqrt(static_cast<LD>(n));
  const auto theta = [&](long long j)
  { return std::polar<LD>(1.0L, -k_pi * static_cast<LD>(j) / n); };
  Gen g;
  std::vector<Cd> fb(static_cast<std::size_t>(n));
  for (int k = 0; k < n; ++k) {
    const Cld w = unit_root(k, n);
    g.t.emplace_back(w);
    g.s.emplace_back(theta(1) * w);
    Cld fc = 0;
    Cld fbk = 0;
    Cld br = 0;
    for (int j = 0; j < n; ++j) {
      const Cld e = unit_root(static_cast<long long>(k) * j, n);
      fc += e * static_cast<LD>(cv[static_cast<std::size_t>(j)]);
      fbk += e * static_cast<LD>(b[static_cast<std::size_t>(j)]);
      br += static_cast<LD>(r0[static_cast<std::size_t>(j)]) / theta(j)
          * std::conj(e);
    }
    // row k of F G: (F e_0)_k = 1/√n, (F cv)_k; row k of (B^T D0^-1 F^*)^T:
    // (r0^T D0^-1 F^*)_k, (e_(n−1)^T D0^-1 F^*)_k
    const Cld be = std::conj(unit_root(static_cast<long long>(k) * (n - 1), n))
        / theta(n - 1);
    g.g.push_back(
        {Cd(static_cast<double>(1.0L / sq), 0.0), static_cast<Cd>(fc / sq)});
    g.h.push_back({static_cast<Cd>(br / sq), static_cast<Cd>(be / sq)});
    fb[static_cast<std::size_t>(k)] = static_cast<Cd>(fbk / sq);
  }
  if (!gko_core(std::move(g), fb, &r.growth)) {
    return r;
  }
  // x = D0^-1 F^* y
  for (int j = 0; j < n; ++j) {
    Cld s = 0;
    for (int k = 0; k < n; ++k) {
      s += std::conj(unit_root(static_cast<long long>(k) * j, n))
          * static_cast<Cld>(fb[static_cast<std::size_t>(k)]);
    }
    r.x.push_back(static_cast<double>((s / (sq * theta(j))).real()));
  }
  r.ok = finite_all(r.x);
  return r;
}

/// The a-posteriori check of a GKO solve (GKO is not backward stable:
/// the generators may grow, Sweet & Brent 1995): the normwise backward
/// error ω = ‖b − A x‖∞ / (‖A‖∞ ‖x‖∞ + ‖b‖∞) in long double, κ1 by
/// Hager–Higham's estimator (GKO solves with A and Aᵀ, at most 5 steps)
/// and a forward-error estimate ‖d‖∞ / ‖x‖∞ from one more solve A d =
/// b − A x.  Refused (ok = false, x kept for diagnostics only) when
/// ω > k_gko_berr_c eps, when κ1 max(ω, eps) > 1e-6 (the forward bound)
/// or when the refinement estimate exceeds 1e-6: never a wrong x.
template<typename MatVec, typename Solve, typename SolveT>
void gko_check(GkoResult& r,
               const std::vector<double>& b,
               const MatVec& matvec,
               const Solve& solve,
               const SolveT& solve_t)
{
  if (!r.ok) {
    return;
  }
  const auto n = b.size();
  LD na = 0;  // ‖A‖∞
  LD na1 = 0;  // ‖A‖1
  const auto ax = matvec(r.x, &na, &na1);
  LD nr = 0;
  LD nx = 0;
  LD nb = 0;
  std::vector<double> res(n);
  for (std::size_t i = 0; i < n; ++i) {
    const LD ri = static_cast<LD>(b[i]) - ax[i];
    res[i] = static_cast<double>(ri);
    nr = std::max(nr, std::abs(ri));
    nx = std::max(nx, std::abs(static_cast<LD>(r.x[i])));
    nb = std::max(nb, std::abs(static_cast<LD>(b[i])));
  }
  const LD den = (na * nx) + nb;
  r.berr = den > 0 ? static_cast<double>(nr / den) : 0.0;
  // Hager–Higham: ‖A^-1‖1 >= ‖A^-1 v‖1 / ‖v‖1, v from sign steps
  double inv1 = std::numeric_limits<double>::infinity();
  {
    std::vector<double> v(n, 1.0 / static_cast<double>(n));
    double est = 0;
    for (int it = 0; it < 5; ++it) {
      const auto y = solve(v);
      if (!y.ok) {
        break;
      }
      double e1 = 0;
      std::vector<double> sg(n);
      for (std::size_t i = 0; i < n; ++i) {
        e1 += std::abs(y.x[i]);
        sg[i] = y.x[i] >= 0.0 ? 1.0 : -1.0;
      }
      if (it > 0 && e1 <= est) {
        est = std::max(est, e1);
        inv1 = est;
        break;
      }
      est = e1;
      inv1 = est;
      const auto z = solve_t(sg);
      if (!z.ok) {
        inv1 = std::numeric_limits<double>::infinity();
        break;
      }
      std::size_t jm = 0;
      double zt = 0;
      for (std::size_t i = 0; i < n; ++i) {
        zt += z.x[i] * v[i];
        if (std::abs(z.x[i]) > std::abs(z.x[jm])) {
          jm = i;
        }
      }
      if (std::abs(z.x[jm]) <= zt) {
        break;
      }
      std::ranges::fill(v, 0.0);
      v[jm] = 1.0;
    }
  }
  r.kappa1_est = static_cast<double>(na1) * inv1;
  const auto d = solve(res);
  LD nd = std::numeric_limits<LD>::infinity();
  if (d.ok) {
    nd = 0;
    for (const double v : d.x) {
      nd = std::max(nd, std::abs(static_cast<LD>(v)));
    }
  }
  r.fwd_est = nx > 0 ? static_cast<double>(nd / nx) : 0.0;
  constexpr double eps = std::numeric_limits<double>::epsilon();
  if (!(r.berr <= k_gko_berr_c * eps)
      || !(r.kappa1_est * std::max(r.berr, eps) <= 1e-6)
      || !(r.fwd_est <= 1e-6))
  {
    r.ok = false;
  }
}

}  // namespace

GkoResult gko_solve(const CauchyLike& c, const std::vector<double>& b)
{
  auto r = gko_solve_raw(c, b);
  const auto n = c.x.size();
  gko_check(
      r,
      b,
      [&](const std::vector<double>& x, LD* na, LD* na1)
      {
        std::vector<LD> y(n, 0.0L);
        std::vector<LD> cs(n, 0.0L);
        *na = 0;
        for (std::size_t i = 0; i < n; ++i) {
          LD rs = 0;
          for (std::size_t j = 0; j < n; ++j) {
            LD gh = 0;
            for (std::size_t k = 0; k < c.g[i].size(); ++k) {
              gh += static_cast<LD>(c.g[i][k]) * static_cast<LD>(c.h[j][k]);
            }
            const LD v =
                gh / (static_cast<LD>(c.x[i]) - static_cast<LD>(c.y[j]));
            y[i] += v * static_cast<LD>(x[j]);
            rs += std::abs(v);
            cs[j] += std::abs(v);
          }
          *na = std::max(*na, rs);
        }
        *na1 = std::ranges::max(cs);
        return y;
      },
      [&](const std::vector<double>& rhs) { return gko_solve_raw(c, rhs); },
      [&](const std::vector<double>& rhs)
      {
        // Cᵀ_ij = h_iᵀ g_j / (x_j − y_i): nodes (y, x), generators (−h, g)
        CauchyLike t;
        t.x = c.y;
        t.y = c.x;
        t.g = c.h;
        for (auto& row : t.g) {
          for (auto& v : row) {
            v = -v;
          }
        }
        t.h = c.g;
        return gko_solve_raw(t, rhs);
      });
  return r;
}

GkoResult gko_toeplitz_solve(const std::vector<double>& col,
                             const std::vector<double>& row,
                             const std::vector<double>& b)
{
  auto r = gko_toeplitz_raw(col, row, b);
  const auto n = col.size();
  gko_check(
      r,
      b,
      [&](const std::vector<double>& x, LD* na, LD* na1)
      {
        std::vector<LD> y(n, 0.0L);
        std::vector<LD> cs(n, 0.0L);
        *na = 0;
        for (std::size_t i = 0; i < n; ++i) {
          LD rs = 0;
          for (std::size_t j = 0; j < n; ++j) {
            const auto v = static_cast<LD>(i >= j ? col[i - j] : row[j - i]);
            y[i] += v * static_cast<LD>(x[j]);
            rs += std::abs(v);
            cs[j] += std::abs(v);
          }
          *na = std::max(*na, rs);
        }
        *na1 = std::ranges::max(cs);
        return y;
      },
      [&](const std::vector<double>& rhs)
      { return gko_toeplitz_raw(col, row, rhs); },
      [&](const std::vector<double>& rhs)
      {
        // Tᵀ: the first column of T is the first row of Tᵀ
        const auto& col_t = row;
        const auto& row_t = col;
        return gko_toeplitz_raw(col_t, row_t, rhs);
      });
  return r;
}

std::optional<std::pair<std::vector<double>, std::vector<double>>>
toeplitz_vectors(const Matrix& m)
{
  const int n = m.n;
  std::vector<double> a(static_cast<std::size_t>(n) * n, 0.0);
  for (const auto& e : m.entries) {
    a[at(e.row, e.col, n)] += e.value;
  }
  std::vector<double> col(static_cast<std::size_t>(n));
  std::vector<double> row(static_cast<std::size_t>(n));
  for (int k = 0; k < n; ++k) {
    col[static_cast<std::size_t>(k)] = a[at(k, 0, n)];
    row[static_cast<std::size_t>(k)] = a[at(0, k, n)];
  }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const double want = i >= j ? col[static_cast<std::size_t>(i - j)]
                                 : row[static_cast<std::size_t>(j - i)];
      if (a[at(i, j, n)] != want) {
        return std::nullopt;
      }
    }
  }
  return std::pair {std::move(col), std::move(row)};
}

// ---- power systems ----

namespace
{

// Ω/km, a 230 kV single-circuit flat line, earth return in the mutual
constexpr Cld k_zs {0.09L, 0.76L};
constexpr Cld k_zm {0.06L, 0.30L};
constexpr Cld k_zm2 {0.06L, 0.25L};  // between the circuits of a double line

/// The real form [[R, −X], [X, R]] of a complex n x n matrix.
[[nodiscard]] Matrix real_form(int n, const std::vector<Cld>& z)
{
  std::vector<double> a(static_cast<std::size_t>(4) * n * n, 0.0);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const Cld v = z[at(i, j, n)];
      const auto re = static_cast<double>(v.real());
      const auto im = static_cast<double>(v.imag());
      a[at(i, j, 2 * n)] = re;
      a[at(i, n + j, 2 * n)] = -im;
      a[at(n + i, j, 2 * n)] = im;
      a[at(n + i, n + j, 2 * n)] = re;
    }
  }
  return dense_matrix(2 * n, a);
}

[[nodiscard]] std::vector<Cld> line_z(const std::string& name)
{
  const int n = name == "double6" ? 6 : 3;
  std::vector<Cld> z(static_cast<std::size_t>(n) * n);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const bool same = (i / 3) == (j / 3);
      if (!same) {
        z[at(i, j, n)] = k_zm2;
      } else {
        z[at(i, j, n)] = i == j ? k_zs : k_zm;
      }
    }
  }
  return z;
}

struct Ring
{
  std::vector<double> a0;  // b x b
  int coupled_from {0};  // last bus of a section
  double w {5.0};  // coupling susceptance
};

[[nodiscard]] Ring ring_blocks(int b)
{
  Ring r;
  r.coupled_from = b - 1;
  r.a0.assign(static_cast<std::size_t>(b) * b, 0.0);
  const auto add = [&](int i, int j, double v)
  {
    r.a0[at(i, i, b)] += v;
    r.a0[at(j, j, b)] += v;
    r.a0[at(i, j, b)] -= v;
    r.a0[at(j, i, b)] -= v;
  };
  for (int i = 0; i + 1 < b; ++i) {
    add(i, i + 1, 10.0 + i);
  }
  if (b > 3) {
    add(0, b / 2, 3.0);  // a loop inside the section
  }
  r.a0[at(0, 0, b)] += 0.5;  // shunt: nonsingular
  r.a0[at(b - 1, b - 1, b)] += r.w;  // the coupling to the next section
  r.a0[at(0, 0, b)] += r.w;  // and from the previous one
  return r;
}

}  // namespace

SequenceImpedance line_sequence(const std::string& name)
{
  SequenceImpedance s;
  s.z1 = k_zs - k_zm;
  if (name == "double6") {
    s.z0 = k_zs + (2.0L * k_zm) + (3.0L * k_zm2);
    s.z0_other = k_zs + (2.0L * k_zm) - (3.0L * k_zm2);
  } else {
    s.z0 = k_zs + (2.0L * k_zm);
    s.z0_other = s.z0;
  }
  return s;
}

std::optional<std::vector<double>> ring_solve(int block,
                                              int sections,
                                              const std::vector<double>& rhs)
{
  const int b = block;
  const int kk = sections;
  const auto r = ring_blocks(b);
  std::vector<Cld> xhat(static_cast<std::size_t>(kk) * b);
  for (int m = 0; m < kk; ++m) {
    // S_m = A0 − w ω^(−m) e_last e_0^T − w ω^(m) e_0 e_last^T
    std::vector<Cld> s(r.a0.begin(), r.a0.end());
    s[at(b - 1, 0, b)] -= static_cast<LD>(r.w) * unit_root(-m, kk);
    s[at(0, b - 1, b)] -= static_cast<LD>(r.w) * unit_root(m, kk);
    std::vector<Cld> bh(static_cast<std::size_t>(b), Cld {});
    for (int k = 0; k < kk; ++k) {
      const Cld e = unit_root(static_cast<long long>(k) * m, kk);
      for (int i = 0; i < b; ++i) {
        bh[static_cast<std::size_t>(i)] +=
            static_cast<LD>(rhs[at(k, i, b)]) * e;
      }
    }
    if (!complex_ge(std::move(s), bh)) {
      return std::nullopt;
    }
    for (int i = 0; i < b; ++i) {
      xhat[at(m, i, b)] = bh[static_cast<std::size_t>(i)];
    }
  }
  std::vector<double> x(static_cast<std::size_t>(kk) * b);
  for (int k = 0; k < kk; ++k) {
    for (int i = 0; i < b; ++i) {
      Cld v = 0;
      for (int m = 0; m < kk; ++m) {
        v += xhat[at(m, i, b)] * unit_root(-static_cast<long long>(k) * m, kk);
      }
      x[at(k, i, b)] = static_cast<double>(v.real() / kk);
    }
  }
  return x;
}

// ---- the generator ----

// ---- block Toeplitz ----

namespace
{

/// Dense real Gaussian elimination with partial pivoting: A X = B, A
/// n x n, B n x r (row-major, overwritten by X); false when singular.
template<typename T>
[[nodiscard]] bool dense_solve(std::vector<T> a,
                               std::vector<T>& rhs,
                               int n,
                               int r)
{
  for (int k = 0; k < n; ++k) {
    int piv = k;
    for (int i = k + 1; i < n; ++i) {
      if (std::abs(a[at(i, k, n)]) > std::abs(a[at(piv, k, n)])) {
        piv = i;
      }
    }
    if (a[at(piv, k, n)] == T {0}) {
      return false;
    }
    if (piv != k) {
      for (int j = 0; j < n; ++j) {
        std::swap(a[at(k, j, n)], a[at(piv, j, n)]);
      }
      for (int j = 0; j < r; ++j) {
        std::swap(rhs[at(k, j, r)], rhs[at(piv, j, r)]);
      }
    }
    for (int i = k + 1; i < n; ++i) {
      const T l = a[at(i, k, n)] / a[at(k, k, n)];
      for (int j = k; j < n; ++j) {
        a[at(i, j, n)] -= l * a[at(k, j, n)];
      }
      for (int j = 0; j < r; ++j) {
        rhs[at(i, j, r)] -= l * rhs[at(k, j, r)];
      }
    }
  }
  for (int k = n - 1; k >= 0; --k) {
    for (int j = 0; j < r; ++j) {
      T v = rhs[at(k, j, r)];
      for (int i = k + 1; i < n; ++i) {
        v -= a[at(k, i, n)] * rhs[at(i, j, r)];
      }
      rhs[at(k, j, r)] = v / a[at(k, k, n)];
    }
  }
  return true;
}

/// C = A B (n x n), row-major.
template<typename T>
[[nodiscard]] std::vector<T> matmul(const std::vector<T>& a,
                                    const std::vector<T>& b,
                                    int n)
{
  std::vector<T> c(static_cast<std::size_t>(n) * n, T {0});
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < n; ++k) {
      const T v = a[at(i, k, n)];
      if (v == T {0}) {
        continue;
      }
      for (int j = 0; j < n; ++j) {
        c[at(i, j, n)] += v * b[at(k, j, n)];
      }
    }
  }
  return c;
}

/// The b x b block (bi, bj) of an n x n row-major matrix.
template<typename T>
[[nodiscard]] std::vector<T> block_of(
    const std::vector<T>& m, int n, int b, int bi, int bj)
{
  std::vector<T> out(static_cast<std::size_t>(b) * b);
  for (int i = 0; i < b; ++i) {
    for (int j = 0; j < b; ++j) {
      out[at(i, j, b)] = m[at((bi * b) + i, (bj * b) + j, n)];
    }
  }
  return out;
}

/// b x b helpers for the block Levinson recursion.
template<typename T>
using Blk = std::vector<T>;

template<typename T>
[[nodiscard]] Blk<T> btrans(const Blk<T>& x, int b)
{
  Blk<T> t(x.size());
  for (int i = 0; i < b; ++i) {
    for (int j = 0; j < b; ++j) {
      t[at(j, i, b)] = x[at(i, j, b)];
    }
  }
  return t;
}

template<typename T>
void bsub(Blk<T>& x, const Blk<T>& y)
{
  for (std::size_t k = 0; k < x.size(); ++k) {
    x[k] -= y[k];
  }
}

/// K = D V^-1 (Kᵀ = V^-ᵀ Dᵀ); false when V is singular.
template<typename T>
[[nodiscard]] bool right_div(const Blk<T>& d, const Blk<T>& v, int b, Blk<T>& k)
{
  k = btrans(d, b);
  if (!dense_solve(btrans(v, b), k, b, b)) {
    return false;
  }
  k = btrans(k, b);
  return true;
}

/// Whittle's recursion in T arithmetic: forward predictors A_j and
/// backward B_j of order m + 1 from those of order m.
template<typename T>
[[nodiscard]] std::optional<std::vector<T>> levinson_in(
    const std::vector<double>& gamma, int b, int p)
{
  const auto bb = static_cast<std::size_t>(b) * b;
  const auto gam = [&](int k) -> Blk<T>
  {
    const auto u = static_cast<std::size_t>(std::abs(k));
    Blk<T> g(bb);
    for (std::size_t q = 0; q < bb; ++q) {
      g[q] = static_cast<T>(gamma[(bb * u) + q]);
    }
    return k >= 0 ? g : btrans(g, b);
  };
  std::vector<Blk<T>> fa;  // forward A_j, j = 1..m
  std::vector<Blk<T>> ba;  // backward B_j
  Blk<T> vf = gam(0);
  Blk<T> vb = gam(0);
  for (int m = 0; m < p; ++m) {
    // Δ = Γ(m + 1) − Σ_j A_j Γ(m + 1 − j)
    Blk<T> d = gam(m + 1);
    for (int j = 1; j <= m; ++j) {
      bsub(d, matmul(fa[static_cast<std::size_t>(j) - 1], gam(m + 1 - j), b));
    }
    Blk<T> kf;
    Blk<T> kb;
    if (!right_div(d, vb, b, kf) || !right_div(btrans(d, b), vf, b, kb)) {
      return std::nullopt;
    }
    auto na = fa;
    auto nb = ba;
    for (int j = 1; j <= m; ++j) {
      bsub(na[static_cast<std::size_t>(j) - 1],
           matmul(kf, ba[static_cast<std::size_t>(m - j)], b));
      bsub(nb[static_cast<std::size_t>(j) - 1],
           matmul(kb, fa[static_cast<std::size_t>(m - j)], b));
    }
    na.push_back(kf);
    nb.push_back(kb);
    bsub(vf, matmul(kf, btrans(d, b), b));
    bsub(vb, matmul(kb, d, b));
    fa = std::move(na);
    ba = std::move(nb);
  }
  std::vector<T> x(static_cast<std::size_t>(p) * bb);
  for (int j = 0; j < p; ++j) {
    for (int r = 0; r < b; ++r) {
      for (int c = 0; c < b; ++c) {
        x[at((j * b) + c, r, b)] = fa[static_cast<std::size_t>(j)][at(r, c, b)];
      }
    }
  }
  return x;
}

/// The 2-D DFT of an m x m field, separable (rows, then columns).
[[nodiscard]] std::vector<Cld> dft2(const std::vector<Cld>& f, int m, int sign)
{
  std::vector<Cld> t(f.size());
  for (int a = 0; a < m; ++a) {
    for (int l = 0; l < m; ++l) {
      Cld s = 0;
      for (int e = 0; e < m; ++e) {
        s +=
            f[at(a, e, m)] * unit_root(sign * static_cast<long long>(e) * l, m);
      }
      t[at(a, l, m)] = s;
    }
  }
  std::vector<Cld> out(f.size());
  for (int k = 0; k < m; ++k) {
    for (int l = 0; l < m; ++l) {
      Cld s = 0;
      for (int a = 0; a < m; ++a) {
        s +=
            t[at(a, l, m)] * unit_root(sign * static_cast<long long>(a) * k, m);
      }
      out[at(k, l, m)] = s;
    }
  }
  return out;
}

/// The kernel of `bttb:` / `bccb:` at the offset (d1, d2).
[[nodiscard]] double kernel2(const std::string& kind,
                             double ell,
                             int d1,
                             int d2)
{
  if (kind == "exp") {
    return std::exp(-std::hypot(d1, d2) / ell);
  }
  // stencil9: the 9-point Laplacian, shifted by `ell`
  if (d1 == 0 && d2 == 0) {
    return 8.0 + ell;
  }
  return std::abs(d1) <= 1 && std::abs(d2) <= 1 ? -1.0 : 0.0;
}

}  // namespace

std::optional<VarCase> var_case(const std::string& spec)
{
  const auto f = split(spec);
  const int b = static_cast<int>(number_or(f, 0, 0));
  const int p = static_cast<int>(number_or(f, 1, 0));
  const double rho = number_or(f, 2, 0.5);
  const auto seed = static_cast<std::uint32_t>(number_or(f, 3, 1));
  if (b < 1 || p < 1 || b * p > 400 || rho < 0.0 || rho >= 1.0) {
    return std::nullopt;
  }
  // A_j = 0.8·2^-j I + off-diagonal coupling with row sums <= 0.1·2^-j:
  // Σ_j ‖A_j‖∞ < 0.9, so the VAR is stable
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  const int n = b * p;
  std::vector<LD> comp(static_cast<std::size_t>(n) * n, 0.0L);
  VarCase vc {.b = b, .p = p};
  vc.a.assign(static_cast<std::size_t>(n) * b, 0.0);
  for (int j = 1; j <= p; ++j) {
    const double w = std::ldexp(1.0, -j);
    for (int r = 0; r < b; ++r) {
      for (int c = 0; c < b; ++c) {
        double v = 0.8 * w;
        if (r != c) {
          v = b > 1 ? 0.1 * w * u(rng) / (b - 1) : 0.0;
        }
        comp[at(r, ((j - 1) * b) + c, n)] = v;
        vc.a[at(((j - 1) * b) + c, r, b)] = v;  // A_jᵀ
      }
    }
  }
  for (int k = b; k < n; ++k) {
    comp[at(k, k - b, n)] = 1.0L;
  }
  // Σ = F Σ Fᵀ + G Q Gᵀ by doubling: Σ += F Σ Fᵀ, F = F²
  std::vector<LD> sig(static_cast<std::size_t>(n) * n, 0.0L);
  for (int r = 0; r < b; ++r) {
    for (int c = 0; c < b; ++c) {
      sig[at(r, c, n)] = ((r == c ? 1.0L : 0.0L) * (1.0L - rho)) + rho;
    }
  }
  auto fk = comp;
  for (int it = 0; it < 200; ++it) {
    std::vector<LD> ft(fk.size());
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        ft[at(j, i, n)] = fk[at(i, j, n)];
      }
    }
    const auto add = matmul(matmul(fk, sig, n), ft, n);
    LD amax = 0;
    for (std::size_t k = 0; k < sig.size(); ++k) {
      sig[k] += add[k];
      amax = std::max(amax, std::abs(add[k]));
    }
    fk = matmul(fk, fk, n);
    if (amax == 0.0L) {
      break;
    }
  }
  // Γ(k) = block (0, k) for k < p; Γ(p) = Σ_j A_j Γ(p − j)
  std::vector<std::vector<LD>> g;
  g.reserve(static_cast<std::size_t>(p) + 1);
  for (int k = 0; k < p; ++k) {
    g.push_back(block_of(sig, n, b, 0, k));
  }
  std::vector<LD> gp(static_cast<std::size_t>(b) * b, 0.0L);
  for (int j = 1; j <= p; ++j) {
    const auto aj = block_of(comp, n, b, 0, j - 1);
    const auto prod = matmul(aj, g[static_cast<std::size_t>(p - j)], b);
    for (std::size_t k = 0; k < gp.size(); ++k) {
      gp[k] += prod[k];
    }
  }
  g.push_back(gp);
  for (const auto& gk : g) {
    for (const LD v : gk) {
      vc.gamma.push_back(static_cast<double>(v));
    }
  }
  // Y_k = Γ(k)ᵀ, k = 1..p
  vc.rhs.assign(static_cast<std::size_t>(n) * b, 0.0);
  for (int k = 1; k <= p; ++k) {
    for (int r = 0; r < b; ++r) {
      for (int c = 0; c < b; ++c) {
        vc.rhs[at(((k - 1) * b) + r, c, b)] =
            static_cast<double>(g[static_cast<std::size_t>(k)][at(c, r, b)]);
      }
    }
  }
  return vc;
}

std::optional<std::vector<double>> block_levinson(
    const std::vector<double>& gamma, int b, int p)
{
  // Levinson-type recursions are only weakly stable (Cybenko 1980): on
  // near-collinear sites the double recursion lost 4 more digits than
  // GEPP.  Its error is estimated against the same recursion in long
  // double (2^11 times more precise) and the answer refused beyond 1e-6:
  // never a wrong x.
  auto xd = levinson_in<double>(gamma, b, p);
  const auto xl = levinson_in<LD>(gamma, b, p);
  if (!xd || !xl) {
    return std::nullopt;
  }
  LD diff = 0;
  LD norm = 0;
  for (std::size_t k = 0; k < xd->size(); ++k) {
    diff = std::max(diff, std::abs(static_cast<LD>((*xd)[k]) - (*xl)[k]));
    norm = std::max(norm, std::abs((*xl)[k]));
  }
  if (!(diff <= 1e-6L * norm)) {
    return std::nullopt;
  }
  return xd;
}

CirculantSpectrum bccb_spectrum(const std::vector<double>& c, int m)
{
  const auto n = static_cast<std::size_t>(m) * m;
  CirculantSpectrum out;
  std::vector<Cld> f(n);
  LD csum = 0;
  for (std::size_t k = 0; k < n; ++k) {
    f[k] = static_cast<LD>(c[k]);
    csum += std::abs(static_cast<LD>(c[k]));
  }
  out.lambda = dft2(f, m, 1);
  const LD zero = 1e3L * std::numeric_limits<LD>::epsilon() * csum;
  LD lmax = 0;
  LD lmin = std::numeric_limits<LD>::infinity();
  for (const auto& l : out.lambda) {
    const LD a = std::abs(l);
    out.sigma.push_back(static_cast<double>(a));
    lmax = std::max(lmax, a);
    lmin = std::min(lmin, a);
    out.rank += a > zero ? 1 : 0;
  }
  std::ranges::sort(out.sigma, std::greater {});
  if (std::cmp_less(out.rank, n)) {
    out.kappa1 = std::numeric_limits<double>::infinity();
    out.kappa2 = out.kappa1;
    return out;
  }
  out.kappa2 = static_cast<double>(lmax / lmin);
  // C^-1 is BCCB: its first column the inverse 2-D DFT of 1 / λ
  std::vector<Cld> r(n);
  for (std::size_t k = 0; k < n; ++k) {
    r[k] = Cld {1} / out.lambda[k];
  }
  const auto d = dft2(r, m, -1);
  LD dnorm = 0;
  for (const auto& v : d) {
    dnorm += std::abs(v) / static_cast<LD>(n);
  }
  out.kappa1 = static_cast<double>(csum * dnorm);
  return out;
}

// ---- symmetric Toeplitz ----

std::optional<ArCase> ar_case(const std::string& spec, int n)
{
  const auto f = split(spec);
  const int p = static_cast<int>(number_or(f, 0, 0));
  const double rmax = number_or(f, 1, 0.9);
  const auto seed = static_cast<std::uint32_t>(number_or(f, 2, 1));
  if (p < 1 || p > 64 || n < p || rmax <= 0.0 || rmax >= 1.0) {
    return std::nullopt;
  }
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(0.15, 0.85);
  // poles: a pair (or one real pole) at rmax, the rest at 0.6
  std::vector<Cld> z;
  for (int k = 0; std::cmp_less(z.size(), p); ++k) {
    const LD r = k == 0 ? rmax : 0.6L;
    if (p - static_cast<int>(z.size()) == 1) {
      z.emplace_back(k == 0 ? r : -r, 0.0L);
    } else {
      const LD th = k_pi * static_cast<LD>(u(rng));
      z.push_back(std::polar(r, th));
      z.push_back(std::polar(r, -th));
    }
  }
  // Π (1 − z_i B) = 1 + c_1 B + .. + c_p B^p, φ_j = −c_j
  std::vector<Cld> c(static_cast<std::size_t>(p) + 1, Cld {0});
  c[0] = 1;
  for (std::size_t i = 0; i < z.size(); ++i) {
    for (std::size_t j = i + 1; j-- > 0;) {
      c[j + 1] -= z[i] * c[j];
    }
  }
  std::vector<LD> phi(static_cast<std::size_t>(p) + 1, 0.0L);
  ArCase out;
  for (int j = 1; j <= p; ++j) {
    phi[static_cast<std::size_t>(j)] = -c[static_cast<std::size_t>(j)].real();
    out.phi.push_back(static_cast<double>(phi[static_cast<std::size_t>(j)]));
  }
  // γ(k) − Σ_j φ_j γ(|k − j|) = δ_k0, k = 0..p
  const int q = p + 1;
  std::vector<LD> mat(static_cast<std::size_t>(q) * q, 0.0L);
  std::vector<LD> g(static_cast<std::size_t>(q), 0.0L);
  g[0] = 1.0L;
  for (int k = 0; k < q; ++k) {
    mat[at(k, k, q)] += 1.0L;
    for (int j = 1; j <= p; ++j) {
      mat[at(k, std::abs(k - j), q)] -= phi[static_cast<std::size_t>(j)];
    }
  }
  if (!dense_solve(mat, g, q, 1)) {
    return std::nullopt;
  }
  g.resize(static_cast<std::size_t>(n) + 1);
  for (int k = q; k <= n; ++k) {
    LD v = 0;
    for (int j = 1; j <= p; ++j) {
      v +=
          phi[static_cast<std::size_t>(j)] * g[static_cast<std::size_t>(k - j)];
    }
    g[static_cast<std::size_t>(k)] = v;
  }
  for (const LD v : g) {
    out.gamma.push_back(static_cast<double>(v));
  }
  out.rhs.assign(out.gamma.begin() + 1, out.gamma.end());
  out.x.assign(static_cast<std::size_t>(n), 0.0);
  std::ranges::copy(out.phi, out.x.begin());
  // S(ω) = 1 / |φ(e^iω)|² on a fine grid plus the pole angles (the
  // peaks are 1 − r wide: a grid alone misses them near a unit root)
  std::vector<LD> ws;
  for (int k = 0; k <= 4096; ++k) {
    ws.push_back(k_pi * static_cast<LD>(k) / 4096.0L);
  }
  for (const auto& zi : z) {
    ws.push_back(std::abs(std::arg(zi)));
  }
  LD smax = 0;
  LD smin = std::numeric_limits<LD>::infinity();
  for (const LD w : ws) {
    Cld a = 1;
    for (int j = 1; j <= p; ++j) {
      a -= phi[static_cast<std::size_t>(j)] * std::polar(1.0L, -w * j);
    }
    const LD sv = 1.0L / std::norm(a);
    smax = std::max(smax, sv);
    smin = std::min(smin, sv);
  }
  out.spectral_ratio = static_cast<double>(smax / smin);
  return out;
}

std::vector<double> tridiag_toeplitz_eigenvalues(int n, double a, double b)
{
  std::vector<double> l;
  for (int k = 1; k <= n; ++k) {
    l.push_back(static_cast<double>(
        a + (2.0L * b * std::cos(k_pi * k / static_cast<LD>(n + 1)))));
  }
  std::ranges::sort(l);
  return l;
}

// ---- non-symmetric Toeplitz ----

std::vector<Cld> tridiag_toeplitz_eigenvalues_c(int n,
                                                double a,
                                                double c,
                                                double b)
{
  const Cld r = std::sqrt(Cld {static_cast<LD>(b) * static_cast<LD>(c)});
  std::vector<Cld> out;
  for (int k = 1; k <= n; ++k) {
    out.push_back(static_cast<LD>(a)
                  + (2.0L * r * std::cos(k_pi * k / static_cast<LD>(n + 1))));
  }
  return out;
}

std::vector<double> triangular_toeplitz_coeffs(double rho, int band, int n)
{
  // band w >= 1: (1 − rho z)(1 + z/2)^(w−1); w = 0: (1 − rho z)/(1 + z/2)
  std::vector<double> a(static_cast<std::size_t>(std::max(n, 1)), 0.0);
  a[0] = 1.0;
  if (n > 1) {
    a[1] = -rho;
  }
  if (band >= 1) {
    for (int m = 1; m < band; ++m) {
      for (std::size_t k = a.size(); k-- > 1;) {
        a[k] += 0.5 * a[k - 1];
      }
    }
  } else {
    for (std::size_t k = 1; k < a.size(); ++k) {
      a[k] -= 0.5 * a[k - 1];
    }
  }
  return a;
}

std::optional<std::vector<double>> lower_toeplitz_solve(
    const std::vector<double>& a, const std::vector<double>& b)
{
  if (a.empty() || a[0] == 0.0) {
    return std::nullopt;
  }
  const auto n = b.size();
  std::vector<LD> sv(n, 0.0L);
  for (std::size_t k = 0; k < n; ++k) {
    LD v = k == 0 ? 1.0L : 0.0L;
    for (std::size_t j = 1; j <= k && j < a.size(); ++j) {
      v -= static_cast<LD>(a[j]) * sv[k - j];
    }
    sv[k] = v / static_cast<LD>(a[0]);
  }
  std::vector<double> x(n);
  for (std::size_t i = 0; i < n; ++i) {
    LD v = 0;
    for (std::size_t j = 0; j <= i; ++j) {
      v += sv[i - j] * static_cast<LD>(b[j]);
    }
    x[i] = static_cast<double>(v);
  }
  return x;
}

namespace
{

template<typename T>
[[nodiscard]] std::optional<std::vector<T>> trench_in(
    const std::vector<double>& col,
    const std::vector<double>& row,
    const std::vector<double>& b)
{
  const auto n = b.size();
  if (n == 0 || col[0] == 0.0) {
    return std::nullopt;
  }
  const auto t = [&](std::size_t i, std::size_t j) -> T
  { return static_cast<T>(i >= j ? col[i - j] : row[j - i]); };
  // T_k f = e_1, T_k g = e_k, T_k x = b(0..k−1)
  std::vector<T> f {T {1} / t(0, 0)};
  std::vector<T> g {f[0]};
  std::vector<T> x {static_cast<T>(b[0]) * f[0]};
  for (std::size_t k = 1; k < n; ++k) {
    T ef = 0;  // row k of T_(k+1) times [f; 0]
    T eb = 0;  // row 0 of T_(k+1) times [0; g]
    for (std::size_t j = 0; j < k; ++j) {
      ef += t(k, j) * f[j];
      eb += t(0, j + 1) * g[j];
    }
    const T den = T {1} - (ef * eb);
    if (den == T {0}) {
      return std::nullopt;  // breakdown: a singular leading minor
    }
    std::vector<T> nf(k + 1);
    std::vector<T> ng(k + 1);
    for (std::size_t j = 0; j <= k; ++j) {
      const T fj = j < k ? f[j] : T {0};
      const T gj = j > 0 ? g[j - 1] : T {0};
      nf[j] = (fj - (ef * gj)) / den;
      ng[j] = (gj - (eb * fj)) / den;
    }
    T r = static_cast<T>(b[k]);
    for (std::size_t j = 0; j < k; ++j) {
      r -= t(k, j) * x[j];
    }
    x.push_back(T {0});
    for (std::size_t j = 0; j <= k; ++j) {
      x[j] += r * ng[j];
    }
    f = std::move(nf);
    g = std::move(ng);
  }
  return x;
}

}  // namespace

std::optional<std::vector<double>> toeplitz_levinson(
    const std::vector<double>& col,
    const std::vector<double>& row,
    const std::vector<double>& b)
{
  auto xd = trench_in<double>(col, row, b);
  const auto xl = trench_in<LD>(col, row, b);
  if (!xd || !xl) {
    return std::nullopt;
  }
  LD diff = 0;
  LD norm = 0;
  for (std::size_t k = 0; k < xd->size(); ++k) {
    diff = std::max(diff, std::abs(static_cast<LD>((*xd)[k]) - (*xl)[k]));
    norm = std::max(norm, std::abs((*xl)[k]));
  }
  if (!(diff <= 1e-6L * norm) || !std::isfinite(static_cast<double>(norm))) {
    return std::nullopt;
  }
  return xd;
}

// ---- block lower-triangular Toeplitz: the all-at-once BDF system ----

std::optional<SpaceTime> spacetime_blocks(const Matrix& newton,
                                          const Matrix& reinit,
                                          int blocks,
                                          int order,
                                          double h,
                                          double alpha_dump)
{
  const auto nb = static_cast<std::size_t>(newton.n);
  if (newton.n != reinit.n || blocks < 1 || (order != 1 && order != 2)) {
    return std::nullopt;
  }
  // the differential rows: unit rows of R where M has more
  std::vector<int> nz_r(nb, 0);
  std::vector<char> unit_r(nb, 0);
  for (const auto& e : reinit.entries) {
    if (e.value != 0.0) {
      const auto i = static_cast<std::size_t>(e.row);
      ++nz_r[i];
      unit_r[i] = static_cast<char>(e.row == e.col && e.value == 1.0);
    }
  }
  std::vector<double> dm(nb, 0.0);
  for (const auto& e : newton.entries) {
    if (e.row == e.col) {
      dm[static_cast<std::size_t>(e.row)] += e.value;
    }
  }
  SpaceTime st;
  st.blocks = blocks;
  st.mass_alpha.assign(nb, 0.0);
  for (std::size_t i = 0; i < nb; ++i) {
    if (nz_r[i] == 1 && unit_r[i] != 0 && dm[i] != 1.0) {
      st.mass_alpha[i] = dm[i];
      ++st.differential;
    }
  }
  if (st.differential == 0) {
    return std::nullopt;
  }
  const double beta0 = order == 1 ? 1.0 : 2.0 / 3.0;
  const double r =
      h > 0.0 && alpha_dump > 0.0 ? 1.0 / (h * beta0 * alpha_dump) : 1.0;
  st.sub = order == 1 ? std::vector<double> {-r}
                      : std::vector<double> {-4.0 / 3.0 * r, 1.0 / 3.0 * r};
  st.diag.n = newton.n;
  st.diag.entries = newton.entries;
  if (r != 1.0) {
    for (std::size_t i = 0; i < nb; ++i) {
      if (st.mass_alpha[i] != 0.0) {
        st.diag.entries.push_back({.row = static_cast<gtlu::Index>(i),
                                   .col = static_cast<gtlu::Index>(i),
                                   .value = (r - 1.0) * st.mass_alpha[i]});
      }
    }
  }
  finish(st.diag);
  return st;
}

Matrix spacetime_matrix(const SpaceTime& st, double alpha_circ)
{
  const auto nb = st.diag.n;
  Matrix m;
  m.n = nb * st.blocks;
  for (int t = 0; t < st.blocks; ++t) {
    const auto off = static_cast<gtlu::Index>(t) * nb;
    for (const auto& e : st.diag.entries) {
      m.entries.push_back(
          {.row = off + e.row, .col = off + e.col, .value = e.value});
    }
    for (std::size_t j = 1; j <= st.sub.size(); ++j) {
      const int s = t - static_cast<int>(j);
      const bool wrap = s < 0;
      if (wrap && !(alpha_circ > 0.0)) {
        continue;
      }
      const auto coff = static_cast<gtlu::Index>(wrap ? s + st.blocks : s) * nb;
      const double c = st.sub[j - 1] * (wrap ? alpha_circ : 1.0);
      for (gtlu::Index i = 0; i < nb; ++i) {
        const double v = st.mass_alpha[static_cast<std::size_t>(i)];
        if (v != 0.0) {
          m.entries.push_back(
              {.row = off + i, .col = coff + i, .value = c * v});
        }
      }
    }
  }
  finish(m);
  return m;
}

std::optional<std::vector<double>> spacetime_forward_solve(
    const SpaceTime& st, const std::vector<double>& b)
{
  const auto nb = static_cast<std::size_t>(st.diag.n);
  std::vector<double> v;
  assemble(st.diag, st.diag.entries, 1.0, v);
  auto sym = gtlu::analyze(gtlu::Backend::builtin, st.diag.pattern, {});
  if (!sym) {
    return std::nullopt;
  }
  gtlu::Numeric num(*sym);
  if (!num.factor(v)) {
    return std::nullopt;
  }
  std::vector<double> x(b.size(), 0.0);
  std::vector<double> rhs(nb);
  for (std::size_t t = 0; std::cmp_less(t, st.blocks); ++t) {
    for (std::size_t i = 0; i < nb; ++i) {
      double r = b[(t * nb) + i];
      for (std::size_t j = 1; j <= st.sub.size() && j <= t; ++j) {
        r -= st.sub[j - 1] * st.mass_alpha[i] * x[((t - j) * nb) + i];
      }
      rhs[i] = r;
    }
    if (!num.solve(v, rhs)) {
      return std::nullopt;
    }
    std::ranges::copy(rhs, x.begin() + static_cast<std::ptrdiff_t>(t * nb));
  }
  return x;
}

// ---- Yule–Walker on real inflows ----

std::optional<InflowSeries> plp_inflows(const std::filesystem::path& plpaflce)
{
  std::string text;
  try {
    text = read_text(plpaflce);
  } catch (const std::exception&) {
    return std::nullopt;
  }
  std::istringstream in(text);
  std::string line;
  // plants: name, then rows "<month> <block> q_1 .. q_H"
  struct Plant
  {
    std::string name {};
    std::vector<int> month {};
    std::vector<std::vector<double>> q {};
  };
  std::vector<Plant> plants;
  int hyd = 0;
  bool header = true;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::istringstream ls(line);
    if (header) {
      int np = 0;
      ls >> np >> hyd;
      header = false;
      continue;
    }
    const auto q1 = line.find('\'');
    if (q1 != std::string::npos) {
      const auto q2 = line.find('\'', q1 + 1);
      plants.push_back({.name = line.substr(q1 + 1, q2 - q1 - 1)});
      continue;
    }
    if (plants.empty()) {
      continue;
    }
    std::vector<double> v;
    double x = 0;
    while (ls >> x) {
      v.push_back(x);
    }
    if (std::cmp_equal(v.size(), hyd + 2)) {
      plants.back().month.push_back(static_cast<int>(v[0]));
      plants.back().q.emplace_back(v.begin() + 2, v.end());
    }
  }
  if (hyd < 2 || plants.empty()) {
    return std::nullopt;
  }
  struct Ranked
  {
    double mean {0};
    std::string name {};
    std::vector<double> z {};
  };
  std::vector<Ranked> ok;
  for (const auto& pl : plants) {
    // month groups: consecutive rows with one month code; the first 12
    std::vector<std::vector<double>> mq;  // [group][hydrology]
    std::vector<int> cnt;
    for (std::size_t r = 0; r < pl.month.size(); ++r) {
      if (r == 0 || pl.month[r] != pl.month[r - 1]) {
        if (mq.size() == 12) {
          break;
        }
        mq.emplace_back(static_cast<std::size_t>(hyd), 0.0);
        cnt.push_back(0);
      }
      for (int h = 0; h < hyd; ++h) {
        mq.back()[static_cast<std::size_t>(h)] +=
            pl.q[r][static_cast<std::size_t>(h)];
      }
      ++cnt.back();
    }
    if (mq.size() != 12) {
      continue;
    }
    bool flat = false;
    double total = 0;
    std::vector<double> mu(12);
    std::vector<double> sd(12);
    for (std::size_t m = 0; m < 12; ++m) {
      for (auto& v : mq[m]) {
        v /= cnt[m];
      }
      double a = 0;
      for (const double v : mq[m]) {
        a += v;
      }
      mu[m] = a / hyd;
      double var = 0;
      for (const double v : mq[m]) {
        var += (v - mu[m]) * (v - mu[m]);
      }
      sd[m] = std::sqrt(var / hyd);
      flat = flat || !(sd[m] > 1e-9 * std::max(1.0, std::abs(mu[m])));
      total += mu[m];
    }
    if (flat) {
      continue;
    }
    Ranked rk {.mean = total / 12.0, .name = pl.name, .z = {}};
    for (int h = 0; h < hyd; ++h) {
      for (std::size_t m = 0; m < 12; ++m) {
        if (h + 1 == hyd && m == 11) {
          break;  // the last January wraps to the first year
        }
        rk.z.push_back((mq[m][static_cast<std::size_t>(h)] - mu[m]) / sd[m]);
      }
    }
    ok.push_back(std::move(rk));
  }
  std::ranges::stable_sort(
      ok, [](const Ranked& a, const Ranked& b) { return a.mean > b.mean; });
  InflowSeries out;
  for (auto& r : ok) {
    out.names.push_back(r.name);
    out.mean.push_back(r.mean);
    out.z.push_back(std::move(r.z));
  }
  return out;
}

std::optional<VarCase> inflow_yule_walker(const InflowSeries& s,
                                          int b,
                                          int p,
                                          int first)
{
  if (b < 1 || p < 1 || first < 0 || std::cmp_greater(first + b, s.z.size())) {
    return std::nullopt;
  }
  const auto ns = s.z[static_cast<std::size_t>(first)].size();
  if (std::cmp_less_equal(ns, p)) {
    return std::nullopt;
  }
  const auto ub = static_cast<std::size_t>(b);
  // Γ̂(k)_rs = (1/N) Σ_t z_r(t) z_s(t − k), k = 0..p
  VarCase v;
  v.b = b;
  v.p = p;
  v.gamma.assign((static_cast<std::size_t>(p) + 1) * ub * ub, 0.0);
  for (int k = 0; k <= p; ++k) {
    const auto uk = static_cast<std::size_t>(k);
    for (std::size_t r = 0; r < ub; ++r) {
      const auto& zr = s.z[static_cast<std::size_t>(first) + r];
      for (std::size_t c = 0; c < ub; ++c) {
        const auto& zc = s.z[static_cast<std::size_t>(first) + c];
        LD a = 0;
        for (std::size_t t = uk; t < ns; ++t) {
          a += static_cast<LD>(zr[t]) * static_cast<LD>(zc[t - uk]);
        }
        v.gamma[(uk * ub * ub) + (r * ub) + c] =
            static_cast<double>(a / static_cast<LD>(ns));
      }
    }
  }
  // Y = [Γ(1)ᵀ; ..; Γ(p)ᵀ]
  v.rhs.assign(static_cast<std::size_t>(p) * ub * ub, 0.0);
  for (std::size_t k = 1; std::cmp_less_equal(k, p); ++k) {
    for (std::size_t r = 0; r < ub; ++r) {
      for (std::size_t c = 0; c < ub; ++c) {
        v.rhs[((((k - 1) * ub) + r) * ub) + c] =
            v.gamma[(k * ub * ub) + (c * ub) + r];
      }
    }
  }
  return v;
}

Matrix var_matrix(const VarCase& v)
{
  // R(bi, bj) = Γ(bj − bi), Γ(−k) = Γ(k)ᵀ
  const int nn = v.b * v.p;
  const auto bb = static_cast<std::size_t>(v.b) * v.b;
  std::vector<double> a(static_cast<std::size_t>(nn) * nn);
  for (int bi = 0; bi < v.p; ++bi) {
    for (int bj = 0; bj < v.p; ++bj) {
      const int k = std::abs(bj - bi);
      for (int r = 0; r < v.b; ++r) {
        for (int c = 0; c < v.b; ++c) {
          const auto src = bj >= bi ? at(r, c, v.b) : at(c, r, v.b);
          a[at((bi * v.b) + r, (bj * v.b) + c, nn)] =
              v.gamma[(bb * static_cast<std::size_t>(k)) + src];
        }
      }
    }
  }
  auto m = dense_matrix(nn, a);
  finish(m);
  return m;
}

std::optional<Matrix> make_structured(const std::string& name, int n)
{
  const auto f = split(name);
  const auto& head = f[0];
  const auto tail =
      name.size() > head.size() ? name.substr(head.size() + 1) : std::string {};
  std::optional<Matrix> m;
  std::string family = "structured:toeplitz";
  if (head == "circulant") {
    const auto c = circulant_column(tail, n);
    if (!c) {
      return std::nullopt;
    }
    m = circulant_matrix(*c);
  } else if (head == "toeplitz" && f.size() >= 2 && f[1] == "ar") {
    // the Yule–Walker matrix of an AR(p), order n
    const auto ar = ar_case(name.substr(std::string("toeplitz:ar:").size()), n);
    if (!ar) {
      return std::nullopt;
    }
    std::vector<double> a(static_cast<std::size_t>(n) * n);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        a[at(i, j, n)] = ar->gamma[static_cast<std::size_t>(std::abs(i - j))];
      }
    }
    m = dense_matrix(n, a);
  } else if (head == "toeplitz" && f.size() >= 2 && f[1] == "indef") {
    // symmetric indefinite: a singular leading principal minor (Levinson
    // breaks down there), the whole matrix regular.  zero_diag:
    // tridiag(1, 0, 1), n even (λ_k = 2 cos(kπ/(n+1)) != 0); minor2:
    // t_0 = t_1 = 1 (the 2 x 2 minor is singular), the rest random
    std::vector<double> t(static_cast<std::size_t>(n), 0.0);
    if (f.size() >= 3 && f[2] == "zero_diag" && n % 2 == 0 && n >= 2) {
      t[1] = 1.0;
    } else if (f.size() >= 3 && f[2] == "minor2" && n >= 3) {
      std::mt19937 rng(static_cast<std::uint32_t>(number_or(f, 3, 1)));
      std::uniform_real_distribution<double> u(-0.5, 0.5);
      t[0] = 1.0;
      t[1] = 1.0;
      for (std::size_t k = 2; k < t.size(); ++k) {
        t[k] = u(rng);
      }
    } else {
      return std::nullopt;
    }
    std::vector<double> a(static_cast<std::size_t>(n) * n);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        a[at(i, j, n)] = t[static_cast<std::size_t>(std::abs(i - j))];
      }
    }
    m = dense_matrix(n, a);
  } else if (head == "toeplitz" && f.size() >= 2
             && (f[1] == "grcar" || f[1] == "convdiff" || f[1] == "lower"
                 || f[1] == "upper" || f[1] == "deconv"))
  {
    // non-symmetric Toeplitz: t[n − 1 + d] = T(i, i − d)
    std::vector<double> t(static_cast<std::size_t>(2 * n) - 1, 0.0);
    const auto put = [&](int d, double v)
    {
      if (std::abs(d) < n) {
        const int k = n - 1 + d;
        t[static_cast<std::size_t>(k)] = v;
      }
    };
    if (f[1] == "grcar") {
      const int k = static_cast<int>(number_or(f, 2, 3));
      put(1, -1.0);
      for (int d = 0; d <= k; ++d) {
        put(-d, 1.0);
      }
    } else if (f[1] == "convdiff") {
      const double pe = number_or(f, 2, 1.0);
      put(0, 2.0);
      put(1, -1.0 - (pe / 2.0));
      put(-1, -1.0 + (pe / 2.0));
    } else if (f[1] == "lower" || f[1] == "upper") {
      const auto a = triangular_toeplitz_coeffs(
          number_or(f, 2, 0.9), static_cast<int>(number_or(f, 3, 2)), n);
      const int sgn = f[1] == "lower" ? 1 : -1;
      for (int k = 0; k < n; ++k) {
        put(sgn * k, a[static_cast<std::size_t>(k)]);
      }
    } else {
      const double sp = number_or(f, 2, 2.0);
      const double sm = number_or(f, 3, sp);
      for (int d = -(n - 1); d < n; ++d) {
        const double sg = d >= 0 ? sp : sm;
        const double v =
            std::exp(-(static_cast<double>(d) * d) / (2 * sg * sg));
        if (v > 1e-300) {
          put(d, v);
        }
      }
    }
    m = Matrix {};
    m->n = n;
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        const double v = t[static_cast<std::size_t>(n - 1 + i - j)];
        if (v != 0.0) {
          m->entries.push_back({.row = i, .col = j, .value = v});
        }
      }
    }
  } else if (head == "toeplitz" && f.size() >= 2 && f[1] == "tridiag") {
    const double a = number_or(f, 2, 2.0);
    const double b = number_or(f, 3, -1.0);
    m = Matrix {};
    m->n = n;
    for (int i = 0; i < n; ++i) {
      m->entries.push_back({.row = i, .col = i, .value = a});
      if (i + 1 < n) {
        m->entries.push_back({.row = i, .col = i + 1, .value = b});
        m->entries.push_back({.row = i + 1, .col = i, .value = b});
      }
    }
  } else if (head == "toeplitz") {
    m = make_gallery(tail, n);
  } else if (head == "hankel") {
    m = tail.starts_with("circulant") || tail.starts_with("toeplitz")
        ? make_structured(tail, n)
        : make_structured("toeplitz:" + tail, n);
    if (!m) {
      return std::nullopt;
    }
    for (auto& e : m->entries) {
      e.row = m->n - 1 - e.row;  // the row flip of a Toeplitz is Hankel
    }
  } else if (head == "th" && f.size() >= 2 && f[1] == "neumann") {
    const double s = number_or(f, 2, 0.0);
    m = Matrix {};
    m->n = n;
    for (int i = 0; i < n; ++i) {
      const bool end = i == 0 || i == n - 1;
      m->entries.push_back(
          {.row = i, .col = i, .value = (end ? 1.0 : 2.0) + s});
      if (i + 1 < n) {
        m->entries.push_back({.row = i, .col = i + 1, .value = -1.0});
        m->entries.push_back({.row = i + 1, .col = i, .value = -1.0});
      }
    }
    if (s == 0.0) {
      m->rank = n - 1;  // the null space: the ones (λ_0 = 0 of the DCT)
    }
  } else if (head == "th" && f.size() >= 2 && f[1] == "chebyshev_moments") {
    // ν_m = ∫_{-1}^{1} T_m dx = 2/(1 − m²) (m even), 0 (odd);
    // M_ij = (ν_(i+j) + ν_|i−j|)/2
    const auto nu = [](int k) -> double
    { return k % 2 != 0 ? 0.0 : 2.0 / (1.0 - (static_cast<double>(k) * k)); };
    std::vector<double> a(static_cast<std::size_t>(n) * n);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        a[at(i, j, n)] = 0.5 * (nu(i + j) + nu(std::abs(i - j)));
      }
    }
    m = dense_matrix(n, a);
  } else if (head == "moment_hankel" && f.size() >= 2) {
    std::vector<double> mu(static_cast<std::size_t>(2 * n), 0.0);
    if (f[1] == "legendre") {  // w = 1 on [−1, 1]
      for (int k = 0; k < 2 * n; k += 2) {
        mu[static_cast<std::size_t>(k)] = 2.0 / (k + 1.0);
      }
    } else if (f[1] == "chebyshev") {  // w = 1/√(1 − x²): π (k−1)!!/k!!
      double v = std::numbers::pi;
      for (int k = 0; k < 2 * n; k += 2) {
        mu[static_cast<std::size_t>(k)] = v;
        v *= (k + 1.0) / (k + 2.0);
      }
    } else if (f[1] == "laguerre") {  // w = e^−x on [0, ∞): k!
      double v = 1.0;
      for (int k = 0; k < 2 * n; ++k) {
        mu[static_cast<std::size_t>(k)] = v;
        v *= k + 1.0;
      }
    } else {
      return std::nullopt;
    }
    std::vector<double> a(static_cast<std::size_t>(n) * n);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        a[at(i, j, n)] = mu[static_cast<std::size_t>(i) + j];
      }
    }
    m = dense_matrix(n, a);
  } else if (head == "signal_hankel" && f.size() >= 3) {
    const auto sc = signal_case(f[1]);
    if (!sc) {
      return std::nullopt;
    }
    const double snr = f[2] == "clean" ? -1.0 : number_or(f, 2, -1.0);
    m = square_hankel(signal_samples(*sc, (2 * n) - 1, snr));
    m->rank = snr < 0 ? std::min(n, signal_rank(*sc)) : -1;
  } else if (head == "cauchy_like" || head == "loewner") {
    const auto c = cauchy_like_generators(name, n);
    if (!c) {
      return std::nullopt;
    }
    std::vector<double> a(static_cast<std::size_t>(n) * n);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        double s = 0;
        for (std::size_t k = 0; k < c->g[0].size(); ++k) {
          s += c->g[static_cast<std::size_t>(i)][k]
              * c->h[static_cast<std::size_t>(j)][k];
        }
        a[at(i, j, n)] = s
            / (c->x[static_cast<std::size_t>(i)]
               - c->y[static_cast<std::size_t>(j)]);
      }
    }
    m = dense_matrix(n, a);
    family = "structured:cauchy";
    if (head == "loewner") {
      const auto order = static_cast<int>(loewner_poles(f[1]).size());
      m->rank = std::min(n, order);
    }
  } else if (head == "line" && f.size() >= 2
             && (f[1] == "transposed3" || f[1] == "double6"))
  {
    const int k = f[1] == "double6" ? 6 : 3;
    m = real_form(k, line_z(f[1]));
  } else if (head == "ring") {
    const int b = std::max(2, static_cast<int>(number_or(f, 1, 4)));
    const int kk = std::max(3, n / b);
    const auto r = ring_blocks(b);
    m = Matrix {};
    m->n = kk * b;
    for (int k = 0; k < kk; ++k) {
      for (int i = 0; i < b; ++i) {
        for (int j = 0; j < b; ++j) {
          const double v = r.a0[at(i, j, b)];
          if (v != 0.0) {
            m->entries.push_back(
                {.row = (k * b) + i, .col = (k * b) + j, .value = v});
          }
        }
      }
      const int next = ((k + 1) % kk) * b;
      m->entries.push_back(
          {.row = (k * b) + r.coupled_from, .col = next, .value = -r.w});
      m->entries.push_back(
          {.row = next, .col = (k * b) + r.coupled_from, .value = -r.w});
    }
  } else if (head == "block_toeplitz" && f.size() >= 2 && f[1] == "var") {
    // the multichannel Yule–Walker matrix R of a VAR(p) on b sites
    const auto vc =
        var_case(name.substr(std::string("block_toeplitz:var:").size()));
    if (!vc) {
      return std::nullopt;
    }
    m = var_matrix(*vc);
  } else if ((head == "bttb" || head == "bccb") && f.size() >= 2
             && (f[1] == "exp" || f[1] == "stencil9"))
  {
    // 2-D stationary covariance / convolution on an m x m grid; bccb:
    // the periodic (wrap-around) relative, exact spectrum by the 2-D DFT
    const int mm = static_cast<int>(std::lround(std::sqrt(n)));
    const double ell = number_or(f, 2, f[1] == "exp" ? 2.0 : 0.0);
    const bool periodic = head == "bccb";
    m = Matrix {};
    m->n = mm * mm;
    const auto wrap = [&](int d)
    {
      return periodic ? std::min(((d % mm) + mm) % mm, ((-d % mm) + mm) % mm)
                      : d;
    };
    for (int i1 = 0; i1 < mm; ++i1) {
      for (int i2 = 0; i2 < mm; ++i2) {
        for (int j1 = 0; j1 < mm; ++j1) {
          for (int j2 = 0; j2 < mm; ++j2) {
            const double v = kernel2(f[1], ell, wrap(i1 - j1), wrap(i2 - j2));
            if (v != 0.0) {
              m->entries.push_back(
                  {.row = (i1 * mm) + i2, .col = (j1 * mm) + j2, .value = v});
            }
          }
        }
      }
    }
  } else {
    return std::nullopt;
  }
  if (!m) {
    return std::nullopt;
  }
  m->name = std::format("structured:{}:{}", name, m->n);
  m->family = family;
  m->kind = "gallery";
  finish(*m);
  return m;
}

}  // namespace gtlu_bench
