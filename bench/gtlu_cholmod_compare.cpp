// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      gtlu_cholmod_compare.cpp
 * @brief     External comparison of gtlu::chol with a SYSTEM copy of
 *            CHOLMOD (opt-in, -DGTLU_BENCH_CHOLMOD=ON)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 *   gtlu_cholmod_compare [--ldl] [--reps N] FILE.mtx...
 *
 * A measuring tool only: this executable calls the installed CHOLMOD
 * through its public C API (dynamically linked, never part of the gtlu
 * library, never built by default) to time it next to gtlu::chol on the
 * same symmetric Matrix Market files.  Reports nnz(L), the factor time
 * (median of N) and the backward error of both.  `--ldl`: CHOLMOD's
 * simplicial L D L^T (no pivoting) against gtlu's static L D L^T, for
 * quasi-definite matrices; default: L L^T on both (CHOLMOD supernodal).
 */

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <print>
#include <string>
#include <string_view>
#include <vector>

#include <gtlu/sparse_chol.hpp>
#include <suitesparse/cholmod.h>

#include "chol_test_support.hpp"

namespace
{

using Clock = std::chrono::steady_clock;

double median(std::vector<double> v)
{
  std::ranges::sort(v);
  return v.empty() ? 0.0 : v[v.size() / 2];
}

double seconds_since(Clock::time_point t0)
{
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

}  // namespace

int main(int argc, char** argv)
{
  using namespace gtlu::chol_test;
  bool ldl = false;
  int reps = 5;
  std::vector<std::string> files;
  for (int i = 1; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--ldl") {
      ldl = true;
    } else if (a == "--reps" && i + 1 < argc) {
      reps = std::stoi(argv[++i]);
    } else {
      files.emplace_back(a);
    }
  }
  cholmod_common c;
  cholmod_start(&c);
  c.supernodal = ldl ? CHOLMOD_SIMPLICIAL : CHOLMOD_AUTO;
  c.final_ll = ldl ? 0 : 1;
  std::println("{:<60} {:>7} {:>10} {:>10} {:>10} {:>10} {:>9} {:>9}",
               "matrix",
               "n",
               "nnzL_gtlu",
               "nnzL_chm",
               "t_gtlu",
               "t_chm",
               "berr_g",
               "berr_c");
  for (const auto& f : files) {
    bool symmetric = false;
    auto r = read_mtx(f, &symmetric);
    if (!r || !symmetric) {
      std::println(stderr, "skip {}: not a symmetric Matrix Market file", f);
      continue;
    }
    for (gtlu::Index i = 0; i < r->rows; ++i) {
      r->t.push_back({.row = i, .col = i, .value = 0.0});
    }
    const auto m = sym_from_triplets(r->rows, r->t);
    const auto n = static_cast<std::size_t>(m.n());
    const std::vector<double> ones(n, 1.0);
    const auto b = sym_mul(m, ones);

    // gtlu::chol
    gtlu::chol::Options o;
    if (ldl) {
      o.factorization = gtlu::chol::Factorization::ldlt;
      o.pivoting = gtlu::chol::SymmetricPivoting::none;
    }
    auto sym = gtlu::chol::analyze(m.p, o);
    double tg = -1.0;
    double bg = -1.0;
    std::size_t lg = 0;
    if (sym) {
      gtlu::chol::Numeric num(*sym);
      std::vector<double> t;
      bool ok = true;
      for (int k = 0; k < reps && ok; ++k) {
        const auto t0 = Clock::now();
        ok = num.factor(m.v).has_value();
        t.push_back(seconds_since(t0));
      }
      if (ok) {
        tg = median(t);
        lg = num.fill_nnz();
        auto x = b;
        if (num.solve(x)) {
          bg = gtlu::chol::backward_error(
                   m.p, gtlu::chol::Triangle::lower, m.v, x, b)
                   .value_or(-1.0);
        }
      }
    }

    // CHOLMOD on the same lower triangle (stype = -1)
    cholmod_sparse* a = cholmod_allocate_sparse(
        n, n, static_cast<size_t>(m.p.nnz()), 1, 1, -1, CHOLMOD_REAL, &c);
    auto* ap = static_cast<int*>(a->p);
    auto* ai = static_cast<int*>(a->i);
    auto* ax = static_cast<double*>(a->x);
    for (std::size_t j = 0; j <= n; ++j) {
      ap[j] = m.p.col_ptr[static_cast<gtlu::Index>(j)];
    }
    for (gtlu::Index q = 0; q < m.p.nnz(); ++q) {
      ai[q] = m.p.row_idx[q];
      ax[q] = m.v[static_cast<std::size_t>(q)];
    }
    double tc = -1.0;
    double bc = -1.0;
    std::size_t lc = 0;
    cholmod_factor* l = cholmod_analyze(a, &c);
    if (l != nullptr) {
      std::vector<double> t;
      for (int k = 0; k < reps; ++k) {
        const auto t0 = Clock::now();
        cholmod_factorize(a, l, &c);
        t.push_back(seconds_since(t0));
      }
      if (c.status == CHOLMOD_OK && l->minor == n) {
        tc = median(t);
        lc = static_cast<std::size_t>(c.lnz);
        cholmod_dense* bd = cholmod_allocate_dense(n, 1, n, CHOLMOD_REAL, &c);
        std::copy(b.begin(), b.end(), static_cast<double*>(bd->x));
        cholmod_dense* xd = cholmod_solve(CHOLMOD_A, l, bd, &c);
        if (xd != nullptr) {
          const auto* xp = static_cast<const double*>(xd->x);
          const std::vector<double> x(xp, xp + n);
          bc = gtlu::chol::backward_error(
                   m.p, gtlu::chol::Triangle::lower, m.v, x, b)
                   .value_or(-1.0);
          cholmod_free_dense(&xd, &c);
        }
        cholmod_free_dense(&bd, &c);
      }
      cholmod_free_factor(&l, &c);
    }
    cholmod_free_sparse(&a, &c);
    std::string name = f;
    if (name.size() > 60) {
      name = name.substr(name.size() - 60);
    }
    std::println(
        "{:<60} {:>7} {:>10} {:>10} {:>10.3e} {:>10.3e} {:>9.2e} "
        "{:>9.2e}",
        name,
        n,
        lg,
        lc,
        tg,
        tc,
        bg,
        bc);
  }
  cholmod_finish(&c);
  return 0;
}
