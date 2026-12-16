// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * The real-case matrices (test/data/real, extracted at configure time
 * into GTLU_REAL_DATA_DIR): the matrices gtopt and gtopt-dynamics hand
 * to the LU, each scaled (what the host's LU gets) and raw (physical
 * units), with the scales Dr, Dc of scaled = Dr·raw·Dc.
 *
 * Per matrix: the scaling identity; then for {scaled, raw} x gtlu
 * scaling {none, max} x pivoting {static_order, threshold}: factor,
 * solve and solve_transpose against a known solution (backward error),
 * refactor on perturbed values, and condest.  The host's own setting
 * (scaled, no gtlu scaling, static order) and every threshold run must
 * succeed; the static-order runs on raw values are reported, not
 * required (a static order judged on unscaled pivots may refuse them).
 * One summary line per run goes to stdout (GTLU_REAL_REPORT=1).
 */

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

#include "real/mm_io.hpp"

namespace
{

using gtlu::Index;
using gtlu::Options;
using gtlu::Pattern;
using gtlu::Pivoting;
using gtlu::Scaling;

constexpr double eps = std::numeric_limits<double>::epsilon();
/// The round-off floor of the spec: c·eps, c = 1e3.
constexpr double berr_floor = 1e3 * eps;

[[nodiscard]] bool report_on()
{
  // NOLINTNEXTLINE(concurrency-mt-unsafe): read once per test, no setenv
  const char* v = std::getenv("GTLU_REAL_REPORT");
  return v != nullptr && *v != '\0' && *v != '0';
}

struct RunResult
{
  bool factored {false};
  std::string error;
  double berr {-1.0};
  double berr_t {-1.0};
  double berr_refactor {-1.0};
  double condest {-1.0};
  double growth {-1.0};
  int perturbations {0};
  std::size_t fill {0};
};

[[nodiscard]] std::vector<double> x_true_of(Index n)
{
  // deterministic, sign-varying, no zeros
  std::vector<double> x(static_cast<std::size_t>(n));
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] = 1.0 + (0.5 * std::sin(0.37 * static_cast<double>(i + 1)));
    if (i % 3 == 1) {
      x[i] = -x[i];
    }
  }
  return x;
}

[[nodiscard]] double solve_berr(gtlu::Numeric& num,
                                const Pattern& p,
                                std::span<const double> values,
                                bool transpose)
{
  const auto x = x_true_of(p.n);
  std::vector<double> b(x.size());
  gtlu::multiply(p, values, x, b, transpose);
  std::vector<double> y = b;
  const auto r =
      transpose ? num.solve_transpose(values, y) : num.solve(values, y);
  if (!r) {
    return std::numeric_limits<double>::infinity();
  }
  return gtlu::backward_error(p, values, y, b, transpose)
      .value_or(std::numeric_limits<double>::infinity());
}

[[nodiscard]] RunResult run(const Pattern& p,
                            std::span<const double> values,
                            Scaling scaling,
                            Pivoting pivoting)
{
  RunResult out;
  Options opts;
  opts.scaling = scaling;
  opts.pivoting = pivoting;
  opts.refine_max_iter = 3;  // the spec's omega_ref
  auto sym = gtlu::analyze(gtlu::Backend::builtin, p, opts);
  if (!sym) {
    out.error = sym.error().message;
    return out;
  }
  gtlu::Numeric num(*sym);
  if (auto f = num.factor(values); !f) {
    out.error = f.error().message;
    return out;
  }
  out.factored = true;
  out.growth = num.stats().last_growth;
  out.perturbations = num.stats().last_perturbations;
  out.fill = num.fill_nnz();
  out.berr = solve_berr(num, p, values, /*transpose=*/false);
  out.berr_t = solve_berr(num, p, values, /*transpose=*/true);
  if (auto c = num.condest(values)) {
    out.condest = *c;
  }
  // refactor on the same pattern, perturbed values (a Newton step)
  std::vector<double> v2(values.begin(), values.end());
  for (std::size_t q = 0; q < v2.size(); ++q) {
    v2[q] *= 1.0 + (1e-3 * std::sin(static_cast<double>(q)));
  }
  if (auto f = num.refactor(v2); !f) {
    if (auto g = num.factor(v2); !g) {
      out.berr_refactor = std::numeric_limits<double>::infinity();
      return out;
    }
  }
  out.berr_refactor = solve_berr(num, p, v2, /*transpose=*/false);
  return out;
}

[[nodiscard]] std::string_view name_of(Scaling s)
{
  return s == Scaling::none ? "none" : "max";
}

[[nodiscard]] std::string_view name_of(Pivoting p)
{
  return p == Pivoting::static_order ? "static" : "threshold";
}

/// What a matrix kind must pass.  The host matrices of gtopt and
/// gtopt-dynamics (AC Jacobians, B / PTDF, DAE) are factored with the
/// static order by their host: that run and every threshold run must
/// succeed.  LP bases come from a simplex code, whose LU pivots by
/// threshold: only the threshold runs are required.  Barrier KKT systems
/// near the optimum are singular to working precision by construction:
/// reported only.
struct KindPolicy
{
  bool strict {true};
  bool static_host {true};
};

[[nodiscard]] KindPolicy policy_of(std::string_view kind)
{
  if (kind.starts_with("kkt")) {
    return {.strict = false, .static_host = false};
  }
  if (kind.starts_with("lp_basis")) {
    return {.strict = true, .static_host = false};
  }
  return {};
}

/// Factor / solve / refactor every matrix under @p dir (only the ones in
/// its kinds.txt when @p listed_only); the per-kind policy decides what
/// must succeed.
void check_cases(const std::filesystem::path& dir, bool listed_only)
{
  const auto cases = gtlu::mm::list_cases(dir);
  if (cases.empty()) {
    MESSAGE("no real-case matrices under " << dir.string());
    return;
  }
  const bool report = report_on();
  const auto kinds = gtlu::mm::read_kinds(dir);
  for (const auto& c : cases) {
    const auto kit = kinds.find(c.name + ".mtx");
    if (listed_only && kit == kinds.end()) {
      continue;
    }
    CAPTURE(c.name);
    const std::string kind = kit == kinds.end() ? "" : kit->second;
    const auto policy = policy_of(kind);
    const auto scaled = gtlu::mm::read_coordinate(c.scaled);
    REQUIRE(scaled.has_value());
    std::optional<gtlu::mm::CscMatrix> raw;
    if (!c.raw.empty() && !c.dr.empty() && !c.dc.empty()) {
      raw = gtlu::mm::read_coordinate(c.raw);
      const auto dr = gtlu::mm::read_vector(c.dr);
      const auto dc = gtlu::mm::read_vector(c.dc);
      REQUIRE(raw.has_value());
      REQUIRE(dr.has_value());
      REQUIRE(dc.has_value());
      const auto& sp = scaled->pattern;
      REQUIRE(raw->pattern == sp);
      REQUIRE(std::cmp_equal(dr->size(), sp.n));
      REQUIRE(std::cmp_equal(dc->size(), sp.n));
      // the scaling identity, to round-off
      double worst = 0.0;
      for (Index j = 0; j < sp.n; ++j) {
        for (Index q = sp.col_ptr[j]; q < sp.col_ptr[j + 1]; ++q) {
          const auto uq = static_cast<std::size_t>(q);
          const double s = scaled->values[uq];
          const double t = (*dr)[static_cast<std::size_t>(sp.row_idx[q])]
              * raw->values[uq] * (*dc)[static_cast<std::size_t>(j)];
          const double den = std::max(std::abs(s), 1e-300);
          worst = std::max(worst, std::abs(s - t) / den);
        }
      }
      CHECK(worst <= 8.0 * eps);
    }
    struct Variant
    {
      std::string_view name;
      const gtlu::mm::CscMatrix* m;
    };
    std::vector<Variant> variants {
        {.name = "scaled", .m = &*scaled},
    };
    if (raw) {
      variants.push_back({.name = "raw", .m = &*raw});
    }
    for (const auto& v : variants) {
      for (const auto scaling : {Scaling::none, Scaling::max}) {
        for (const auto piv : {Pivoting::static_order, Pivoting::threshold}) {
          CAPTURE(v.name);
          CAPTURE(name_of(scaling));
          CAPTURE(name_of(piv));
          const auto r = run(v.m->pattern, v.m->values, scaling, piv);
          const bool host = v.name == "scaled" && scaling == Scaling::none
              && piv == Pivoting::static_order;
          const bool required = policy.strict
              && ((host && policy.static_host) || piv == Pivoting::threshold);
          if (report) {
            std::println(
                "REAL {} n={} nnz={} variant={} scaling={} pivoting={} "
                "factored={} berr={:.3g} berr_t={:.3g} berr_refactor={:.3g} "
                "condest={:.3g} growth={:.3g} perturbations={} fill={} {}",
                c.name,
                v.m->pattern.n,
                v.m->pattern.nnz(),
                v.name,
                name_of(scaling),
                name_of(piv),
                r.factored,
                r.berr,
                r.berr_t,
                r.berr_refactor,
                r.condest,
                r.growth,
                r.perturbations,
                r.fill,
                r.error);
          }
          if (required) {
            REQUIRE_MESSAGE(r.factored, r.error);
          }
          if (r.factored && policy.strict) {
            CHECK(r.berr <= berr_floor);
            CHECK(r.berr_t <= berr_floor);
            CHECK(r.berr_refactor <= berr_floor);
            CHECK(r.condest > 0.0);
            CHECK(std::isfinite(r.condest));
            if (v.name == "scaled") {
              CHECK(r.condest < 1.0 / eps);
            }
          }
        }
      }
    }
  }
}

}  // namespace

TEST_CASE("real matrices: scaled = Dr*raw*Dc, factor / solve / refactor")
{
  check_cases(GTLU_REAL_DATA_DIR, /*listed_only=*/false);
}

TEST_CASE("real matrices: fetch-only T2 store")  // NOLINT
{
  // the big LP bases / KKT systems not in the bundle: a copy of the
  // staging store under GTLU_REAL_GENERATED_DIR (env overrides), with its
  // own kinds.txt; skipped when absent
  // NOLINTNEXTLINE(concurrency-mt-unsafe): read once per test, no setenv
  const char* env = std::getenv("GTLU_REAL_GENERATED_DIR");
  const std::filesystem::path root =
      env != nullptr && *env != '\0' ? env : GTLU_REAL_GENERATED_DIR;
  std::error_code ec;
  if (!std::filesystem::exists(root / "kinds.txt", ec)) {
    MESSAGE("no fetch-only T2 store under " << root.string());
    return;
  }
  check_cases(root, /*listed_only=*/true);
}

namespace
{

/// The Newton matrices of a generated sequence dir, in run order.
[[nodiscard]] std::vector<std::filesystem::path> sequence_files(
    const std::filesystem::path& dir)
{
  std::vector<std::filesystem::path> out;
  for (const auto& de : std::filesystem::directory_iterator(dir)) {
    const auto name = de.path().filename().string();
    if (name.starts_with("newton_") && name.ends_with(".mtx")) {
      out.push_back(de.path());
    }
  }
  std::ranges::sort(out);
  return out;
}

}  // namespace

TEST_CASE("real matrices: generated refactor sequences")  // NOLINT
{
  // GTLU_REAL_GENERATED_DIR (env) overrides the configure-time default
  // NOLINTNEXTLINE(concurrency-mt-unsafe): read once per test, no setenv
  const char* env = std::getenv("GTLU_REAL_GENERATED_DIR");
  const std::filesystem::path root =
      env != nullptr && *env != '\0' ? env : GTLU_REAL_GENERATED_DIR;
  std::error_code ec;
  if (!std::filesystem::is_directory(root, ec)) {
    MESSAGE("no generated sequences under " << root.string());
    return;
  }
  const bool report = report_on();
  for (const auto& de : std::filesystem::directory_iterator(root)) {
    if (!de.is_directory() || !de.path().filename().string().ends_with("_seq"))
    {
      continue;
    }
    const auto files = sequence_files(de.path());
    if (files.empty()) {
      continue;
    }
    const auto seq = de.path().filename().string();
    CAPTURE(seq);
    const auto first = gtlu::mm::read_coordinate(files.front());
    REQUIRE(first.has_value());
    const auto& p = first->pattern;
    // the host's options (gtopt-dynamics: defaults, static order), then
    // threshold pivoting
    for (const auto pivoting : {Pivoting::static_order, Pivoting::threshold}) {
      Options opts;
      opts.pivoting = pivoting;
      opts.refine_max_iter = 3;
      auto sym = gtlu::analyze(gtlu::Backend::builtin, p, opts);
      REQUIRE(sym.has_value());
      gtlu::Numeric num(*sym);
      REQUIRE(num.factor(first->values).has_value());
      double worst_berr =
          solve_berr(num, p, first->values, /*transpose=*/false);
      double worst_growth = num.stats().last_growth;
      int refactors = 0;
      int refactor_fallbacks = 0;
      int perturbations = num.stats().last_perturbations;
      for (std::size_t k = 1; k < files.size(); ++k) {
        CAPTURE(files[k].filename().string());
        const auto m = gtlu::mm::read_coordinate(files[k]);
        REQUIRE(m.has_value());
        // one pattern for the whole sequence
        REQUIRE(m->pattern.col_ptr == p.col_ptr);
        REQUIRE(m->pattern.row_idx == p.row_idx);
        if (num.refactor(m->values)) {
          ++refactors;
        } else {
          ++refactor_fallbacks;
          REQUIRE(num.factor(m->values).has_value());
        }
        worst_growth = std::max(worst_growth, num.stats().last_growth);
        perturbations += num.stats().last_perturbations;
        const double b = solve_berr(num, p, m->values, /*transpose=*/false);
        worst_berr = std::max(worst_berr, b);
        CHECK(b <= berr_floor);
      }
      if (report) {
        std::println(
            "REALSEQ {} n={} nnz={} matrices={} pivoting={} refactors={} "
            "fallbacks={} perturbations={} max_growth={:.3g} max_berr={:.3g}",
            seq,
            p.n,
            p.nnz(),
            files.size(),
            pivoting == Pivoting::static_order ? "static" : "threshold",
            refactors,
            refactor_fallbacks,
            perturbations,
            worst_growth,
            worst_berr);
      }
    }
  }
}
