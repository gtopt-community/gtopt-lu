// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_complex_kernels.cpp
 * @brief     The scalar-templated kernels: the double instance is the
 *            real backend bit for bit; the complex one on real data
 *            agrees with it to rounding
 *
 * src/sparse_lu_kernels.hpp is the builtin LU written once for double
 * and std::complex<double>.  Its double instance must perform the real
 * kernels' operations in the same order, so the real backend can move
 * onto it without a numerical change: every option set (static order,
 * relative / absolute pivots, growth limit, perturbation, 2x2 blocks,
 * scaling, threshold pivoting with each ordering, the fallback) is run
 * through both and the factor status, failing column, statistics and
 * the solves with A and Aᵀ are compared with ==.
 */

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_complex.hpp>

#include "../src/sparse_lu_kernels.hpp"
#include "complex_test_support.hpp"

namespace sparse_lu_complex_kernels_test
{
using namespace gtlu;
using namespace gtlu_complex_test;

namespace
{

/// A random real sparse matrix: `dominance` > 1 diagonally dominant,
/// < 1 needs pivoting; `zero_diag` permutes the rows so the diagonal is
/// structurally zero in places.
Mat<double> random_real(Index n,
                        int per_row,
                        double dominance,
                        std::uint64_t seed,
                        bool zero_diag = false)
{
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<Index> col(0, n - 1);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> d(ux(n) * ux(n));
  for (Index r = 0; r < n; ++r) {
    double sum = 0.0;
    for (int k = 0; k < per_row; ++k) {
      const Index c = col(rng);
      if (c != r) {
        d[(ux(r) * ux(n)) + ux(c)] = u(rng);
      }
    }
    for (Index c = 0; c < n; ++c) {
      if (c != r) {
        sum += std::abs(d[(ux(r) * ux(n)) + ux(c)]);
      }
    }
    d[(ux(r) * ux(n)) + ux(r)] =
        (u(rng) < 0 ? -1.0 : 1.0) * std::max(dominance * sum, 1e-3);
  }
  if (zero_diag) {
    // a cyclic row shift of the first half: zero diagonal there
    const Index h = n / 2;
    std::vector<double> p(d.size());
    for (Index r = 0; r < n; ++r) {
      const Index src = r < h ? (r + 1) % h : r;
      for (Index c = 0; c < n; ++c) {
        p[(ux(r) * ux(n)) + ux(c)] = d[(ux(src) * ux(n)) + ux(c)];
      }
    }
    d = std::move(p);
  }
  return from_dense(n, d, !zero_diag);
}

// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
int g_compared = 0;  // option sets x matrices actually compared

struct Outcome
{
  Status status {Status::ok};
  Index col {-1};
  double growth {-1.0};
  double row_growth {-1.0};
  Index row_growth_row {-1};
  double pivot_ratio {-1.0};
  std::int32_t perturbations {0};
  std::int32_t blocks {0};
  std::int32_t fell_back {0};
  std::vector<double> x {}, xt {};
};

Outcome via_numeric(const SymbolicPtr& sym,
                    std::span<const double> values,
                    std::span<const double> b,
                    bool refactor_twice)
{
  Outcome o;
  Numeric lu(sym);
  auto ok = lu.factor(values);
  if (ok && refactor_twice) {
    ok = lu.refactor(values);
  }
  const auto& st = lu.stats();
  o.growth = st.last_growth;
  o.row_growth = st.last_row_growth;
  o.row_growth_row = st.last_row_growth_row;
  o.pivot_ratio = st.last_pivot_ratio;
  o.perturbations = st.last_perturbations;
  o.blocks = st.last_block_pivots;
  o.fell_back = st.last_threshold_fallback;
  if (!ok) {
    o.status = ok.error().status;
    o.col = ok.error().col ? ok.error().col.value_of() : -1;
    return o;
  }
  o.x.assign(b.begin(), b.end());
  o.xt.assign(b.begin(), b.end());
  // the raw triangular solves (the facade's non-finite checks aside)
  REQUIRE(lu.solve(o.x));
  REQUIRE(lu.solve_transpose(o.xt));
  return o;
}

Outcome via_template(const SymbolicPtr& sym,
                     std::span<const double> values,
                     std::span<const double> b,
                     bool refactor_twice)
{
  Outcome o;
  const auto* s = detail::builtin_symbolic(*sym);
  REQUIRE(s != nullptr);
  detail::LuNumeric<double> f;
  detail::lu_create<double>(*s, sym->options(), f);
  Index index = -1;
  auto st = detail::lu_factor<double>(*s, f, values.data(), &index);
  if (st == Status::ok && refactor_twice) {
    st = detail::lu_refactor<double>(*s, f, values.data(), &index);
  }
  o.growth = f.growth;
  o.row_growth = f.row_growth;
  o.row_growth_row = f.row_growth_row;
  o.pivot_ratio = f.pivot_ratio;
  o.perturbations = f.perturbations;
  o.blocks = f.nblocks;
  o.fell_back = f.fell_back ? 1 : 0;
  if (st != Status::ok) {
    o.status = st;
    o.col = index;
    return o;
  }
  o.x.assign(b.begin(), b.end());
  o.xt.assign(b.begin(), b.end());
  detail::lu_solve<double>(*s, f, o.x.data(), SolveOp::none);
  detail::lu_solve<double>(*s, f, o.xt.data(), SolveOp::transpose);
  return o;
}

void check_identical(const Mat<double>& a, const Options& opts)
{
  auto sym = analyze(Backend::builtin, a.pattern, opts);
  if (!sym) {
    // only a structurally zero diagonal under the static order (no
    // fallback) is an acceptable reason not to compare
    CHECK(sym.error().status == Status::singular);
    return;
  }
  ++g_compared;
  std::vector<double> b(ux(a.n));
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = std::sin(static_cast<double>(i) + 0.5);
  }
  for (const bool twice : {false, true}) {
    const auto r = via_numeric(*sym, a.values, b, twice);
    const auto t = via_template(*sym, a.values, b, twice);
    CHECK(r.status == t.status);
    CHECK(r.col == t.col);
    CHECK(r.growth == t.growth);
    CHECK(r.row_growth == t.row_growth);
    CHECK(r.row_growth_row == t.row_growth_row);
    CHECK(r.pivot_ratio == t.pivot_ratio);
    CHECK(r.perturbations == t.perturbations);
    CHECK(r.blocks == t.blocks);
    CHECK(r.fell_back == t.fell_back);
    CHECK(r.x == t.x);  // bit for bit
    CHECK(r.xt == t.xt);
  }
}

std::vector<std::pair<std::string, Options>> option_sets(Index n)
{
  std::vector<std::pair<std::string, Options>> sets;
  sets.emplace_back("default", Options {});
  sets.emplace_back("absolute", Options {.pivot_mode = PivotMode::absolute});
  sets.emplace_back("absolute_nogrowth",
                    Options {
                        .pivot_mode = PivotMode::absolute,
                        .growth_limit = 0.0,
                    });
  sets.emplace_back("tight_growth", Options {.growth_limit = 2.0});
  sets.emplace_back("perturb",
                    Options {
                        .pivot_tolerance = 1e-9,
                        .refine_max_iter = 2,
                        .pivot_perturbation = true,
                    });
  sets.emplace_back("scaled", Options {.scaling = Scaling::max});
  for (const auto o : {Ordering::natural, Ordering::btf, Ordering::btf_md}) {
    sets.emplace_back(std::string("threshold_") + std::string(ordering_name(o)),
                      Options {
                          .pivoting = Pivoting::threshold,
                          .ordering = o,
                      });
    sets.emplace_back(
        std::string("threshold_scaled_") + std::string(ordering_name(o)),
        Options {
            .pivoting = Pivoting::threshold,
            .ordering = o,
            .threshold_u = 1.0,
            .scaling = Scaling::max,
        });
  }
  sets.emplace_back("fallback", Options {.threshold_fallback = true});
  sets.emplace_back("fallback_scaled",
                    Options {
                        .threshold_fallback = true,
                        .scaling = Scaling::max,
                    });
  std::vector<Index> pairs;
  for (Index k = 0; k + 1 < n; k += 2) {
    pairs.push_back(k);
  }
  sets.emplace_back("blocks", Options {.block_pivot_starts = pairs});
  sets.emplace_back("blocks_perturb",
                    Options {
                        .pivot_tolerance = 1e-9,
                        .refine_max_iter = 2,
                        .pivot_perturbation = true,
                        .block_pivot_starts = pairs,
                    });
  return sets;
}

}  // namespace

TEST_CASE(
    "complex kernels: the double instance is the real backend bit "
    "for bit")  // NOLINT
{
  std::vector<std::pair<std::string, Mat<double>>> mats;
  mats.emplace_back("dominant", random_real(60, 4, 1.5, 11));
  mats.emplace_back("weak", random_real(60, 5, 0.3, 12));
  mats.emplace_back("very_weak", random_real(40, 6, 0.02, 13));
  mats.emplace_back("zero_diag",
                    random_real(50, 4, 1.2, 14, /*zero_diag=*/true));
  {
    // tiny pivots by construction: a_kk = 1e-10 on every third row
    auto m = random_real(45, 3, 0.8, 15);
    for (Index i = 0; i < m.n; i += 3) {
      m.dense[(ux(i) * ux(m.n)) + ux(i)] = 1e-10;
    }
    refresh_values(m);
    mats.emplace_back("tiny_pivots", m);
  }
  {
    // bad row scaling (the equilibration's case)
    auto m = random_real(40, 4, 1.1, 16);
    for (Index i = 0; i < m.n; ++i) {
      for (Index c = 0; c < m.n; ++c) {
        m.dense[(ux(i) * ux(m.n)) + ux(c)] *=
            std::ldexp(1.0, ((i % 7) * 9) - 27);
      }
    }
    refresh_values(m);
    mats.emplace_back("bad_scaling", m);
  }
  {
    // a NaN in the values: the same invalid_value report
    auto m = random_real(20, 3, 1.5, 17);
    m.values[7] = std::nan("");
    mats.emplace_back("nan", m);
  }
  g_compared = 0;
  for (const auto& [mname, m] : mats) {
    for (const auto& [oname, opts] : option_sets(m.n)) {
      CAPTURE(mname);
      CAPTURE(oname);
      check_identical(m, opts);
    }
  }
  // 7 matrices x 16 option sets, minus the static sets on zero_diag
  CHECK(g_compared >= 100);
}

TEST_CASE(
    "complex kernels: complex values with zero imaginary part "
    "agree with the real factor")  // NOLINT
{
  const auto a = random_real(80, 5, 0.4, 21);
  std::vector<Complex> cv(a.values.begin(), a.values.end());
  std::vector<double> b(ux(a.n));
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = std::cos(0.3 * static_cast<double>(i));
  }
  for (const auto& [oname, opts] : option_sets(a.n)) {
    CAPTURE(oname);
    auto sym = analyze(Backend::builtin, a.pattern, opts);
    REQUIRE(sym);
    Numeric r(*sym);
    ComplexNumeric c(*sym);  // the same Symbolic
    const auto okr = r.factor(a.values);
    const auto okc = c.factor(cv);
    REQUIRE(okr.has_value() == okc.has_value());
    if (!okr) {
      CHECK(okr.error().status == okc.error().status);
      continue;
    }
    CHECK(r.stats().last_block_pivots == c.stats().last_block_pivots);
    CHECK(r.stats().last_perturbations == c.stats().last_perturbations);
    CHECK(r.fill_nnz() == c.fill_nnz());
    for (const auto op : {SolveOp::none, SolveOp::transpose}) {
      std::vector<double> xr = b;
      std::vector<Complex> xc(b.begin(), b.end());
      if (op == SolveOp::none) {
        REQUIRE(r.solve(xr));
      } else {
        REQUIRE(r.solve_transpose(xr));
      }
      REQUIRE(c.solve(op, xc));
      double diff = 0.0;
      double scale = 0.0;
      for (std::size_t i = 0; i < xr.size(); ++i) {
        diff = std::max(diff, std::abs(xc[i] - Complex {xr[i], 0.0}));
        scale = std::max(scale, std::abs(xr[i]));
        CHECK(xc[i].imag() == 0.0);
      }
      // only the quotients differ (Smith: a·(1/b) vs a/b), 1 ulp each
      CHECK(diff <= 1e6 * k_eps * scale);
    }
  }
}

}  // namespace sparse_lu_complex_kernels_test

namespace sparse_lu_complex_kernels_test
{

TEST_CASE("complex kernels: the perturbed pivot keeps the phase of d_k")
// NOLINT
{
  // [[ε e^{jπ/3}, 1], [1, 1]]: d_0 = ε e^{jπ/3} fails the relative test
  const Complex tiny = std::polar(1e-14, std::numbers::pi / 3.0);
  const auto a = from_dense<Complex>(
      2, {tiny, Complex {1.0, 0.0}, Complex {1.0, 0.0}, Complex {1.0, 0.0}});
  auto sym = analyze(Backend::builtin,
                     a.pattern,
                     Options {
                         .pivot_tolerance = 1e-10,
                         .growth_limit = 0.0,
                         .refine_max_iter = 1,
                         .pivot_perturbation = true,
                     });
  REQUIRE(sym);
  const auto* s = detail::builtin_symbolic(**sym);
  REQUIRE(s != nullptr);
  detail::LuNumeric<Complex> f;
  detail::lu_create<Complex>(*s, (*sym)->options(), f);
  Index index = -1;
  REQUIRE(detail::lu_factor<Complex>(*s, f, a.values.data(), &index)
          == Status::ok);
  CHECK(f.perturbations == 1);
  // |d_0| = sqrt(eps)·s_0 = 2^-26 (s_0 = max |row 0| = 1), arg d_0 = π/3
  CHECK(std::abs(f.d[0]) == doctest::Approx(0x1p-26));
  CHECK(std::arg(f.d[0]) == doctest::Approx(std::numbers::pi / 3.0));
  // d = 0 exactly: the perturbation is +sqrt(eps)·s (phase 0)
  const auto z = from_dense<Complex>(
      2,
      {Complex {}, Complex {1.0, 0.0}, Complex {1.0, 0.0}, Complex {1.0, 0.0}});
  detail::LuNumeric<Complex> g;
  detail::lu_create<Complex>(*s, (*sym)->options(), g);
  REQUIRE(detail::lu_factor<Complex>(*s, g, z.values.data(), &index)
          == Status::ok);
  CHECK(g.d[0] == Complex {0x1p-26, 0.0});
}

}  // namespace sparse_lu_complex_kernels_test
