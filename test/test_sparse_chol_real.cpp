// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_chol_real.cpp
 * @brief     The symmetric factorisations on symmetric versions of the
 *            real matrices: DC B matrices, grounded Laplacians, A^T A,
 *            A D A^T with IPM-like D, barrier KKT systems, and the
 *            saddle-point [D1 A^T; A -D2] of the LP bases, each against
 *            gtlu's LU (solution, fill, memory and time ratios)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Opt-in: GTLU_REAL_MATRICES_DIR = the real-case matrix tree (private:
 * link, not embed; never committed).  Without it every case is skipped.
 * The ratios are printed (MESSAGE) for the report; the checks are the
 * stability rules of the benchmark spec (berr after refinement at the
 * c·eps floor, forward error within c·eps·kappa, the inertia when it is
 * known) and "a failure is reported, never a NaN".
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_chol.hpp>
#include <gtlu/sparse_lu.hpp>

#include "chol_test_support.hpp"

namespace gtlu::chol_test
{

namespace
{

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

std::optional<fs::path> real_dir()
{
  const char* env = std::getenv("GTLU_REAL_MATRICES_DIR");
  if (env == nullptr || *env == '\0' || !fs::is_directory(env)) {
    return std::nullopt;
  }
  return fs::path(env);
}

std::vector<fs::path> find(const fs::path& root,
                           const std::string& needle,
                           std::uintmax_t max_bytes)
{
  std::vector<fs::path> out;
  for (const auto& e : fs::recursive_directory_iterator(
           root, fs::directory_options::skip_permission_denied))
  {
    const auto name = e.path().filename().string();
    if (e.is_regular_file() && name.ends_with(".mtx") && name.contains(needle)
        && e.file_size() <= max_bytes)
    {
      out.push_back(e.path());
    }
  }
  std::ranges::sort(out);
  return out;
}

double median_factor_seconds(auto&& factor_once, int reps = 5)
{
  std::vector<double> t;
  for (int r = 0; r < reps; ++r) {
    const auto t0 = Clock::now();
    factor_once();
    t.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
  }
  std::ranges::sort(t);
  return t[t.size() / 2];
}

/// What `compare` asserts.
struct Expect
{
  std::optional<Inertia> inertia {};
  bool must_factor {true};  ///< a factor failure is an error
  bool report_only {false};  ///< print, check nothing numerical
  bool check_fwd {true};  ///< check the forward error too
};

/// Factor and solve `m` with `opts`, the same with the LU (threshold,
/// BTF + MD, full pattern); check and print the comparison.
void compare(const std::string& name,
             const SymMat& m,
             const chol::Options& opts,
             const Expect& expect = {})
{
  const auto& inertia = expect.inertia;
  const bool must_factor = expect.must_factor;
  const bool report_only = expect.report_only;
  const bool check_fwd = expect.check_fwd;
  const auto x_true = random_vector(ux(m.n()), 42);
  auto o = opts;
  o.refine_max_iter = std::max(o.refine_max_iter, 3);
  const auto r = check_solve(m, o, x_true);
  if (!r.factored) {
    MESSAGE(name << ": " << chol::factorization_name(o.factorization)
                 << " not factored, status " << static_cast<int>(r.status));
    CHECK((r.status == Status::not_positive_definite
           || r.status == Status::singular || r.status == Status::tiny_pivot));
    if (must_factor) {
      CHECK(r.factored);
    }
    return;
  }
  if (!report_only) {
    CHECK(r.berr <= 1e3 * k_eps);
    if (check_fwd) {
      CHECK(r.fwd <= fwd_bound(r.condest));
    }
  }
  if (inertia) {
    CHECK(Inertia {.pos = r.stats.last_positive,
                   .neg = r.stats.last_negative,
                   .zero = r.stats.last_zero}
          == *inertia);
  }
  // LU on the full pattern
  auto [fp, fv] = to_full(m);
  auto ls = analyze(Backend::builtin,
                    fp,
                    {.refine_max_iter = 3,
                     .pivoting = Pivoting::threshold,
                     .ordering = Ordering::btf_md});
  if (!ls) {
    MESSAGE(name << ": LU analyze fails (" << ls.error().message
                 << "); symmetric berr " << r.berr << " inertia "
                 << r.stats.last_positive << "/" << r.stats.last_negative << "/"
                 << r.stats.last_zero);
    return;
  }
  Numeric ln(*ls);
  if (!ln.factor(fv)) {
    MESSAGE(name << ": the LU fails where the symmetric factor works (berr "
                 << r.berr << ", fwd " << r.fwd << ")");
    return;
  }
  const auto b = sym_mul(m, x_true);
  auto xl = b;
  REQUIRE(ln.solve(fv, xl).has_value());
  double err = 0.0;
  double nx = 0.0;
  for (std::size_t i = 0; i < xl.size(); ++i) {
    err = std::max(err, std::abs(xl[i] - x_true[i]));
    nx = std::max(nx, std::abs(x_true[i]));
  }
  const double lu_fwd = err / nx;
  if (!report_only && check_fwd) {
    CHECK(lu_fwd <= fwd_bound(r.condest));
  }

  auto cs = chol::analyze(m.p, o);
  REQUIRE(cs.has_value());
  chol::Numeric cn(*cs);
  const double tc =
      median_factor_seconds([&] { CHECK(cn.refactor(m.v).has_value()); });
  const double tl =
      median_factor_seconds([&] { CHECK(ln.factor(fv).has_value()); });
  MESSAGE(name << " [" << chol::factorization_name(o.factorization) << "/"
               << chol::pivoting_name((*cs)->pivoting()) << "] n=" << m.n()
               << " nnz(tri)=" << m.p.nnz() << " | condest " << r.condest
               << " berr0 " << r.berr0 << " berr " << r.berr << " fwd " << r.fwd
               << " (LU fwd " << lu_fwd << ")"
               << " | fill nnz(L)/nnz(L+U) "
               << static_cast<double>(cn.fill_nnz())
              / static_cast<double>(ln.fill_nnz())
               << " mem "
               << static_cast<double>(cn.memory_bytes())
              / static_cast<double>(ln.memory_bytes())
               << " time " << tc / tl << " (" << tc << " s vs " << tl
               << " s) flops(chol) " << (*cs)->flops() << " | 2x2 "
               << r.stats.last_two_by_two << " delayed " << r.stats.last_delayed
               << " regularized " << r.stats.last_regularized << " inertia "
               << r.stats.last_positive << "/" << r.stats.last_negative << "/"
               << r.stats.last_zero);
}

/// A grounding per island of the Laplacian-like Bbus (its islands are
/// singular blocks): the island's largest diagonal added to the diagonal
/// of its first bus (an isolated bus without any entry gets 1).
SymMat ground(SymMat m)
{
  const auto n = ux(m.n());
  std::vector<Index> root(n);
  for (std::size_t i = 0; i < n; ++i) {
    root[i] = static_cast<Index>(i);
  }
  const auto find_root = [&](Index i)
  {
    while (root[ux(i)] != i) {
      root[ux(i)] = root[ux(root[ux(i)])];
      i = root[ux(i)];
    }
    return i;
  };
  std::vector<double> big(n, 0.0);
  std::vector<Index> diag_slot(n, -1);
  for (Index j = 0; j < m.n(); ++j) {
    for (Index q = m.p.col_ptr[j]; q < m.p.col_ptr[j + 1]; ++q) {
      const Index i = m.p.row_idx[q];
      if (i == j) {
        diag_slot[ux(j)] = q;
      } else if (m.v[ux(q)] != 0.0) {
        root[ux(find_root(i))] = find_root(j);
      }
    }
  }
  for (Index j = 0; j < m.n(); ++j) {
    if (diag_slot[ux(j)] >= 0) {
      const auto r = ux(find_root(j));
      big[r] = std::max(big[r], std::abs(m.v[ux(diag_slot[ux(j)])]));
    }
  }
  std::vector<char> done(n, 0);
  for (Index j = 0; j < m.n(); ++j) {
    const auto r = ux(find_root(j));
    if (done[r] == 0 && diag_slot[ux(j)] >= 0) {
      done[r] = 1;
      m.v[ux(diag_slot[ux(j)])] += big[r] > 0.0 ? big[r] : 1.0;
    }
  }
  return m;
}

SymMat load_sym(const fs::path& f)
{
  bool symmetric = false;
  auto r = read_mtx(f, &symmetric);
  if (!r || !symmetric) {
    CHECK(false);  // a bad file in the tree
    return {};
  }
  for (Index i = 0; i < r->rows; ++i) {  // every diagonal slot present
    r->t.push_back({.row = i, .col = i, .value = 0.0});
  }
  return sym_from_triplets(r->rows, r->t);
}

}  // namespace

TEST_CASE("chol real: DC B matrices (SPD) and grounded Bbus")  // NOLINT
{
  const auto dir = real_dir();
  if (!dir) {
    MESSAGE("GTLU_REAL_MATRICES_DIR unset: skipped");
    return;
  }
  for (const auto& f : find(*dir, "_Bred_pu", 1U << 24U)) {
    compare(f.stem().string(), load_sym(f), {});
  }
  for (const auto& f : find(*dir, "_Bbus_", 1U << 24U)) {
    compare(f.stem().string() + "+ground", ground(load_sym(f)), {});
  }
}

TEST_CASE("chol real: A^T A and A D A^T of the LP bases")  // NOLINT
{
  const auto dir = real_dir();
  if (!dir) {
    MESSAGE("GTLU_REAL_MATRICES_DIR unset: skipped");
    return;
  }
  auto g = make_rng(2026);
  for (const auto& f : find(*dir / "basis", "_optimal", 1U << 21U)) {
    if (f.parent_path().filename() != "raw") {
      continue;
    }
    const auto read = read_mtx(f);
    if (!read) {
      CHECK(false);
      continue;
    }
    const Rect& a = *read;
    const auto name = f.stem().string();
    // A^T A: kappa squared, beyond 1/eps for the near-singular bases
    // (where condest also fails): backward stability is checked, the
    // forward error only reported; a reported NPD is acceptable
    compare(name + " AtA",
            normal_matrix(a),
            {},
            {.must_factor = false, .check_fwd = false});
    // A D A^T, D in 1e-4..1e4 (a middle IPM iterate): checked
    const auto d4 = log_uniform(ux(a.cols), 1e-4, 1e4, g);
    compare(name + " ADAt 1e4",
            normal_matrix(transpose(a), d4),
            {},
            {.must_factor = false, .check_fwd = false});
    // D in 1e-8..1e8 (a late iterate): kappa beyond 1/eps, so only
    // reported (an IPM lives with it through its own error control)
    const auto d8 = log_uniform(ux(a.cols), 1e-8, 1e8, g);
    const auto adat = normal_matrix(transpose(a), d8);
    compare(name + " ADAt 1e8",
            adat,
            {},
            {.must_factor = false, .report_only = true});
    // the IPM remedy when LL^T breaks down: LDL^T + dynamic δ
    compare(name + " ADAt 1e8",
            adat,
            {.factorization = chol::Factorization::ldlt,
             .regularization = chol::Regularization::dynamic,
             .delta = 1e-14,
             .pivot_signs = std::vector<std::int8_t>(ux(adat.n()), 1),
             .refine_max_iter = 5},
            {.must_factor = false, .report_only = true});
  }
}

TEST_CASE("ldlt real: saddle-point [D1 A^T; A -D2] of the LP bases")  // NOLINT
{
  const auto dir = real_dir();
  if (!dir) {
    MESSAGE("GTLU_REAL_MATRICES_DIR unset: skipped");
    return;
  }
  auto g = make_rng(7);
  for (const auto& f : find(*dir / "basis", "_optimal", 1U << 21U)) {
    if (f.parent_path().filename() != "raw") {
      continue;
    }
    const auto read = read_mtx(f);
    if (!read) {
      CHECK(false);
      continue;
    }
    const Rect& a = *read;
    const auto name = f.stem().string();
    const Index n = a.cols;
    const Index m = a.rows;
    for (const double spread : {1e2, 1e8}) {
      const auto kk = kkt(a,
                          log_uniform(ux(n), 1.0 / spread, spread, g),
                          log_uniform(ux(m), 1.0 / spread, spread, g));
      const Inertia expect {.pos = n, .neg = m, .zero = 0};
      const auto tag = name + " KKT D 1e"
          + std::to_string(static_cast<int>(std::log10(spread)));
      compare(tag,
              kk,
              {.factorization = chol::Factorization::ldlt,
               .pivoting = chol::SymmetricPivoting::rook},
              {.inertia = expect});
      std::vector<std::int8_t> signs(ux(n + m), 1);
      std::fill(signs.begin() + n, signs.end(), -1);
      compare(
          tag,
          kk,
          {.factorization = chol::Factorization::ldlt, .pivot_signs = signs},
          {.inertia = expect});
    }
  }
}

TEST_CASE("ldlt real: barrier KKT systems (normal and augmented)")  // NOLINT
{
  const auto dir = real_dir();
  if (!dir) {
    MESSAGE("GTLU_REAL_MATRICES_DIR unset: skipped");
    return;
  }
  for (const auto& f : find(*dir / "basis", "_kkt_tol", 1U << 23U)) {
    const auto name =
        f.parent_path().filename().string() + "/" + f.stem().string();
    const auto m = load_sym(f);
    if (name.ends_with("_normal")) {
      compare(name, m, {}, {.must_factor = false, .report_only = true});
      compare(name,
              m,
              {.factorization = chol::Factorization::ldlt,
               .regularization = chol::Regularization::dynamic,
               .delta = 1e-14,
               .pivot_signs = std::vector<std::int8_t>(ux(m.n()), 1),
               .refine_max_iter = 5},
              {.must_factor = false, .report_only = true});
    } else {
      compare(name,
              m,
              {.factorization = chol::Factorization::ldlt,
               .pivoting = chol::SymmetricPivoting::rook},
              {.must_factor = false, .report_only = true});
    }
  }
}

}  // namespace gtlu::chol_test
