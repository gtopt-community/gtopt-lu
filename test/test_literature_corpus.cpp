// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_literature_corpus.cpp
 * @brief     The T0 literature corpus (test/data/literature): public
 *            SuiteSparse matrices and HiGHS simplex / IPM workloads on
 *            Netlib LPs, through factor / solve / solve_transpose /
 *            refactor, and the replay of the simplex basis updates
 *
 * The corpus, its sources and licences: test/data/literature/README.md
 * and NOTICE (CC-BY 4.0, SuiteSparse Matrix Collection).  T1 / T2 are
 * fetched (tools/literature/fetch_corpus.py), never bundled; they run
 * in gtlu_bench / tools/literature/bench_literature.sh.
 *
 * Every matrix is solved with threshold partial pivoting + BTF / minimum
 * degree (several have a zero diagonal) and up to 3 refinement steps;
 * the componentwise backward error must reach the FAIL line of
 * docs/benchmarks.md (1e-8), and the share at the c·eps floor is
 * reported.  An entry tagged structurally_singular must not factor
 * silently.  The basis replay runs on the BasisLu of feat/simplex-lu
 * when <gtlu/basis_lu.hpp> exists; without it each update is checked
 * by a fresh factor of the updated basis.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>
#include <nlohmann/json.hpp>

#if __has_include(<gtlu/basis_lu.hpp>)
#  include <gtlu/basis_lu.hpp>
#  define GTLU_CORPUS_HAS_BASIS_LU 1
#else
#  define GTLU_CORPUS_HAS_BASIS_LU 0
#endif

using namespace gtlu;

namespace gtlu::literature_corpus_tests
{

namespace
{

namespace fs = std::filesystem;
using Vec = std::vector<double>;

constexpr double k_eps = std::numeric_limits<double>::epsilon();
constexpr double k_floor = 1e3 * k_eps;  // the c·eps PASS floor
constexpr double k_fail = 1e-8;  // the FAIL line of the bench spec

[[nodiscard]] fs::path corpus_dir()
{
  return {GTLU_LITERATURE_DATA_DIR};
}

struct Coo
{
  int n_rows {0};
  int n_cols {0};
  std::vector<int> r {};
  std::vector<int> c {};
  Vec v {};
  std::string error {};
};

/// Matrix Market coordinate real / integer / pattern, general /
/// symmetric / skew-symmetric (the mirrored half added).
[[nodiscard]] Coo read_mtx(const fs::path& file)
{
  Coo m;
  std::ifstream in(file);
  std::string line;
  if (!in || !std::getline(in, line)) {
    m.error = "cannot read " + file.string();
    return m;
  }
  std::istringstream h(line);
  std::string banner;
  std::string object;
  std::string format;
  std::string field;
  std::string symmetry;
  h >> banner >> object >> format >> field >> symmetry;
  if (banner != "%%MatrixMarket" || format != "coordinate") {
    m.error = "not a coordinate Matrix Market file";
    return m;
  }
  const bool pattern = field == "pattern";
  const bool general = symmetry == "general";
  const double mirror = symmetry == "skew-symmetric" ? -1.0 : 1.0;
  while (std::getline(in, line) && (line.empty() || line.front() == '%')) {}
  long rows = 0;
  long cols = 0;
  long nnz = 0;
  std::istringstream sz(line);
  if (!(sz >> rows >> cols >> nnz) || rows <= 0 || cols <= 0 || nnz < 0
      || rows > 50'000'000 || cols > 50'000'000)
  {
    m.error = "bad size line";
    return m;
  }
  m.n_rows = static_cast<int>(rows);
  m.n_cols = static_cast<int>(cols);
  for (long k = 0; k < nnz; ++k) {
    long i = 0;
    long j = 0;
    double v = 1.0;
    if (!(in >> i >> j) || (!pattern && !(in >> v)) || i < 1 || i > rows
        || j < 1 || j > cols)
    {
      m.error = std::format("bad entry {}", k);
      return m;
    }
    m.r.push_back(static_cast<int>(i - 1));
    m.c.push_back(static_cast<int>(j - 1));
    m.v.push_back(v);
    if (!general && i != j) {
      m.r.push_back(static_cast<int>(j - 1));
      m.c.push_back(static_cast<int>(i - 1));
      m.v.push_back(mirror * v);
    }
  }
  return m;
}

struct Sys
{
  Pattern pattern {};
  Vec values {};
};

[[nodiscard]] Sys to_sys(const Coo& m)
{
  RawPatternBuilder pb(m.n_rows);
  for (std::size_t k = 0; k < m.v.size(); ++k) {
    pb.add(m.r[k], m.c[k]);
  }
  IndexVector<Index> slot;
  Sys s {
      .pattern = pb.finish(slot),
      .values = {},
  };
  s.values.assign(static_cast<std::size_t>(s.pattern.nnz()), 0.0);
  for (const Index k : indices(slot)) {
    s.values[static_cast<std::size_t>(slot[k])] +=
        m.v[static_cast<std::size_t>(k)];
  }
  return s;
}

[[nodiscard]] Vec mul(const Sys& s, const Vec& x, bool transpose)
{
  Vec y(x.size(), 0.0);
  const auto& p = s.pattern;
  for (Index c = 0; c < p.n; ++c) {
    for (Index q = p.col_ptr[c]; q < p.col_ptr[c + 1]; ++q) {
      const auto r = static_cast<std::size_t>(p.row_idx[q]);
      const auto cc = static_cast<std::size_t>(c);
      const double v = s.values[static_cast<std::size_t>(q)];
      if (transpose) {
        y[cc] += v * x[r];
      } else {
        y[r] += v * x[cc];
      }
    }
  }
  return y;
}

[[nodiscard]] Vec random_vec(std::size_t n, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec x(n);
  for (auto& v : x) {
    v = u(rng);
  }
  return x;
}

[[nodiscard]] Options corpus_options()
{
  Options o;
  o.pivoting = Pivoting::threshold;
  o.ordering = Ordering::btf_md;
  o.threshold_u = 0.1;
  o.refine_max_iter = 3;
  return o;
}

struct Outcome
{
  bool factored {false};
  double berr {std::numeric_limits<double>::infinity()};
  double berr_t {std::numeric_limits<double>::infinity()};
  double berr_refactor {std::numeric_limits<double>::infinity()};
  std::string note {};
};

/// Factor, solve, solve_transpose (refined) and refactor with perturbed
/// values; the worst componentwise backward errors.
[[nodiscard]] Outcome run_one(const Sys& s)
{
  Outcome out;
  auto sym = analyze(Backend::builtin, s.pattern, corpus_options());
  if (!sym) {
    out.note = "analyze: " + sym.error().message;
    return out;
  }
  Numeric num(*sym);
  if (auto ok = num.factor(s.values); !ok) {
    out.note = "factor: " + ok.error().message;
    return out;
  }
  out.factored = true;
  const auto n = static_cast<std::size_t>(s.pattern.n);
  const auto x_true = random_vec(n, 7U);
  for (const bool tr : {false, true}) {
    const Vec b = mul(s, x_true, tr);
    Vec x = b;
    const auto ok =
        tr ? num.solve_transpose(s.values, x) : num.solve(s.values, x);
    if (!ok) {
      out.note +=
          std::format(" solve{}: {}", tr ? "_t" : "", ok.error().message);
      continue;
    }
    const auto be = backward_error(s.pattern, s.values, x, b, tr);
    (tr ? out.berr_t : out.berr) = be.value_or(out.berr);
  }
  // refactor: same pattern, values scaled by (1 + 1e-3 u)
  Vec v2 = s.values;
  std::mt19937 rng(11U);  // NOLINT(bugprone-random-generator-seed)
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (auto& v : v2) {
    v *= 1.0 + (1e-3 * u(rng));
  }
  auto rf = num.refactor(v2);
  if (!rf) {
    out.note += " refactor fell back to factor";
    rf = num.factor(v2);
  }
  if (rf) {
    const Sys s2 {
        .pattern = s.pattern,
        .values = v2,
    };
    const Vec b = mul(s2, x_true, /*transpose=*/false);
    Vec x = b;
    if (num.solve(v2, x)) {
      out.berr_refactor =
          backward_error(s.pattern, v2, x, b).value_or(out.berr_refactor);
    }
  }
  return out;
}

[[nodiscard]] nlohmann::json load_index()
{
  std::ifstream in(corpus_dir() / "index.json");
  REQUIRE(in.good());
  auto doc = nlohmann::json::parse(in);
  REQUIRE(doc.value("version", 0) == 1);
  return doc;
}

[[nodiscard]] bool has_tag(const nlohmann::json& e, const std::string& t)
{
  const auto tags = e.value("tags", std::vector<std::string> {});
  return std::ranges::find(tags, t) != tags.end();
}

/// The m x m basis of [A I] (`basic[j]` >= n: slack e_(basic[j]-n)).
[[nodiscard]] Sys basis_of(const Coo& a, const std::vector<int>& basic)
{
  // column lists of A
  std::vector<std::vector<std::pair<int, double>>> cols(
      static_cast<std::size_t>(a.n_cols));
  for (std::size_t k = 0; k < a.v.size(); ++k) {
    cols[static_cast<std::size_t>(a.c[k])].emplace_back(a.r[k], a.v[k]);
  }
  Coo b;
  b.n_rows = a.n_rows;
  b.n_cols = a.n_rows;
  for (std::size_t p = 0; p < basic.size(); ++p) {
    const int j = basic[p];
    if (j < a.n_cols) {
      for (const auto& [r, v] : cols[static_cast<std::size_t>(j)]) {
        b.r.push_back(r);
        b.c.push_back(static_cast<int>(p));
        b.v.push_back(v);
      }
    } else {
      b.r.push_back(j - a.n_cols);
      b.c.push_back(static_cast<int>(p));
      b.v.push_back(1.0);
    }
  }
  return to_sys(b);
}

/// Known gtlu defects the corpus found, kept as expected failures until
/// the fix lands: the test fails once one of them is fixed, so the entry
/// is removed with the fix.
///  - msc01050: kappa_1 ~ 9e15; the default relative pivot test
///    (1e-12 x the row max) refuses column 1011, while KLU, PivotMode::
///    absolute and pivot_tolerance 1e-16 factor it at berr ~ 1e-15.
[[nodiscard]] bool known_issue(std::string_view name) noexcept
{
  return name == "ss/Boeing/msc01050";
}

}  // namespace

TEST_CASE("literature corpus T0: factor / solve / solve_transpose / refactor")
{
  const auto doc = load_index();
  int count = 0;
  int at_floor = 0;
  int singular_ok = 0;
  int known = 0;
  for (const auto& e : doc.at("matrices")) {
    if (e.value("tier", std::string("T0")) != "T0" || e.value("fetch", false)) {
      continue;
    }
    const auto name = e.at("name").get<std::string>();
    CAPTURE(name);
    std::vector<fs::path> files {corpus_dir()
                                 / e.at("path").get<std::string>()};
    for (const auto& s : e.value("sequence", std::vector<std::string> {})) {
      files.push_back(corpus_dir() / s);
    }
    for (const auto& f : files) {
      const auto m = read_mtx(f);
      REQUIRE_MESSAGE(m.error.empty(), m.error);
      if (m.n_rows != m.n_cols) {
        continue;  // an LP constraint matrix (workload source)
      }
      const auto s = to_sys(m);
      const auto r = run_one(s);
      ++count;
      if (has_tag(e, "structurally_singular")) {
        // a singular input must never factor and solve silently
        CHECK((!r.factored || !(r.berr <= k_fail)));
        ++singular_ok;
        continue;
      }
      CAPTURE(r.note);
      if (known_issue(name)) {
        // expected failure: passes while the defect is there
        CHECK_FALSE((r.factored && r.berr <= k_fail));
        ++known;
        continue;
      }
      CHECK(r.factored);
      CHECK(r.berr <= k_fail);
      CHECK(r.berr_t <= k_fail);
      CHECK(r.berr_refactor <= k_fail);
      if (r.berr <= k_floor && r.berr_t <= k_floor) {
        ++at_floor;
      }
    }
  }
  MESSAGE(std::format(
      "literature T0: {} matrices, {} at the c*eps floor, {} singular "
      "refused, {} known issues",
      count,
      at_floor,
      singular_ok,
      known));
  CHECK(count > 0);
}

TEST_CASE("literature corpus T0: simplex basis update replay")
{
  const auto doc = load_index();
  int sequences = 0;
  int updates = 0;
  int refactors = 0;
  for (const auto& e : doc.at("matrices")) {
    if (e.value("tier", std::string("T0")) != "T0"
        || e.value("kind", std::string()) != "lp_basis_seq"
        || e.value("variant", std::string()) != "scaled")
    {
      continue;
    }
    const auto name = e.at("name").get<std::string>();
    CAPTURE(name);
    for (const auto& rp : e.value("updates", std::vector<std::string> {})) {
      std::ifstream in(corpus_dir() / rp);
      REQUIRE(in.good());
      const auto rep = nlohmann::json::parse(in);
      const auto dir = (corpus_dir() / rp).parent_path();
      const auto a = read_mtx(dir / rep.at("matrix").get<std::string>());
      REQUIRE(a.error.empty());
      auto basic = rep.at("basis").get<std::vector<int>>();
      REQUIRE(static_cast<int>(basic.size()) == a.n_rows);
      const auto ups = rep.at("updates").get<std::vector<std::vector<int>>>();
      ++sequences;
#if GTLU_CORPUS_HAS_BASIS_LU
      // feat/simplex-lu: Forrest-Tomlin updates on one factor
      std::vector<Index> col_ptr(static_cast<std::size_t>(a.n_cols) + 1, 0);
      std::vector<Index> row_idx(a.v.size());
      std::vector<double> vals(a.v.size());
      for (const int c : a.c) {
        ++col_ptr[static_cast<std::size_t>(c) + 1];
      }
      std::partial_sum(col_ptr.begin(), col_ptr.end(), col_ptr.begin());
      {
        auto pos = col_ptr;
        for (std::size_t k = 0; k < a.v.size(); ++k) {
          const auto q =
              static_cast<std::size_t>(pos[static_cast<std::size_t>(a.c[k])]++);
          row_idx[q] = a.r[k];
          vals[q] = a.v[k];
        }
      }
      const CscView av {
          .n_rows = a.n_rows,
          .n_cols = a.n_cols,
          .col_ptr = col_ptr,
          .row_idx = row_idx,
          .values = vals,
      };
      std::vector<Index> bidx(basic.begin(), basic.end());
      BasisLu lu;
      REQUIRE(lu.factor(av, bidx).has_value());
      SparseVec x(a.n_rows);
      for (const auto& u : ups) {
        const int j = u[0];
        const int p = u[1];
        x.clear();
        if (j < a.n_cols) {
          for (Index q = col_ptr[static_cast<std::size_t>(j)];
               q < col_ptr[static_cast<std::size_t>(j) + 1];
               ++q)
          {
            x.push(row_idx[static_cast<std::size_t>(q)],
                   vals[static_cast<std::size_t>(q)]);
          }
        } else {
          x.push(j - a.n_cols, 1.0);
        }
        lu.ftran(x, /*save_spike=*/true);
        const auto st = lu.update(x, p);
        bidx[static_cast<std::size_t>(p)] = j;
        basic[static_cast<std::size_t>(p)] = j;
        ++updates;
        if (st != UpdateStatus::ok) {
          ++refactors;
          REQUIRE(lu.factor(av, bidx).has_value());
        }
      }
      // the updated factor solves the final basis
      const auto bs = basis_of(a, basic);
      const auto x_true = random_vec(static_cast<std::size_t>(a.n_rows), 3U);
      Vec rhs = mul(bs, x_true, /*transpose=*/false);
      Vec sol = rhs;
      lu.ftran(std::span<double>(sol));
      CHECK(backward_error(bs.pattern, bs.values, sol, rhs).value_or(1.0)
            <= k_fail);
#else
      // no BasisLu yet: every updated basis is factored afresh (a few
      // per sequence, the last one always)
      const std::size_t stride = std::max<std::size_t>(1, ups.size() / 8);
      for (std::size_t k = 0; k < ups.size(); ++k) {
        basic[static_cast<std::size_t>(ups[k][1])] = ups[k][0];
        ++updates;
        if ((k + 1) % stride != 0 && k + 1 != ups.size()) {
          continue;
        }
        const auto bs = basis_of(a, basic);
        const auto r = run_one(bs);
        ++refactors;
        CAPTURE(k);
        CAPTURE(r.note);
        CHECK(r.factored);
        CHECK(r.berr <= k_fail);
        CHECK(r.berr_t <= k_fail);
      }
#endif
    }
  }
  MESSAGE(std::format(
      "literature T0 replay: {} segments, {} updates, {} (re)factors{}",
      sequences,
      updates,
      refactors,
      GTLU_CORPUS_HAS_BASIS_LU ? " (BasisLu)" : " (fresh factors)"));
  CHECK(sequences > 0);
}

}  // namespace gtlu::literature_corpus_tests
