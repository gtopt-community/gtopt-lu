// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      svd_lapack_check.cpp
 * @brief     Optional cross-check of gtlu::dense_svd against the system
 *            LAPACK's dgesvd (built only when CMake finds LAPACK; LAPACK
 *            is never linked into gtlu)
 *
 * Prescribed-spectrum matrices (bench/support/svd_cases.hpp), every
 * spectrum, κ 1e2..1e14, tall / wide / square: both SVDs are backward
 * stable, so |σ_i(gtlu) − σ_i(LAPACK)| <= c eps σ_max.  Exit 0 on
 * agreement, 1 otherwise; one line per case on stdout.
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <print>
#include <tuple>
#include <utility>
#include <vector>

#include <gtlu/dense_svd.hpp>

#include "support/svd_cases.hpp"

// The Fortran interface of LAPACK's dgesvd (declaration only).
extern "C" void dgesvd_(const char* jobu,
                        const char* jobvt,
                        const int* m,
                        const int* n,
                        double* a,
                        const int* lda,
                        double* s,
                        double* u,
                        const int* ldu,
                        double* vt,
                        const int* ldvt,
                        double* work,
                        const int* lwork,
                        int* info);

namespace
{

int run()
{
  using namespace gtlu_svd;
  constexpr double eps = std::numeric_limits<double>::epsilon();
  int bad = 0;
  Rng rng(17);
  for (const auto& [m, n] :
       {std::pair {80, 50}, std::pair {50, 80}, std::pair {120, 120}})
  {
    for (const Spectrum sp : all_spectra) {
      for (int e = 2; e <= 14; e += 4) {
        const double kappa = std::pow(10.0, e);
        const auto sig = make_spectrum(sp, std::min(m, n), kappa, rng);
        const auto p = prescribed_dense(m, n, sig, 23);
        auto mine = gtlu::dense_svd(m, n, p.a.a);
        std::vector<double> a = p.a.a;
        std::vector<double> s(static_cast<std::size_t>(std::min(m, n)));
        const char job = 'N';
        int info = 0;
        int lwork = -1;
        double wq = 0.0;
        int one = 1;
        dgesvd_(&job,
                &job,
                &m,
                &n,
                a.data(),
                &m,
                s.data(),
                nullptr,
                &one,
                nullptr,
                &one,
                &wq,
                &lwork,
                &info);
        lwork = static_cast<int>(wq);
        std::vector<double> work(static_cast<std::size_t>(lwork));
        dgesvd_(&job,
                &job,
                &m,
                &n,
                a.data(),
                &m,
                s.data(),
                nullptr,
                &one,
                nullptr,
                &one,
                work.data(),
                &lwork,
                &info);
        double diff = 0.0;
        if (mine && info == 0) {
          for (std::size_t i = 0; i < s.size(); ++i) {
            diff = std::max(diff, std::abs(mine->sigma[i] - s[i]));
          }
        }
        const bool ok = mine && info == 0 && diff <= 500.0 * eps * s[0];
        bad += ok ? 0 : 1;
        std::println("{} {}x{} {} kappa={:.0e} max|dsigma|/sigma_max={:.2e}",
                     ok ? "ok  " : "FAIL",
                     m,
                     n,
                     spectrum_name(sp),
                     kappa,
                     diff / s[0]);
      }
    }
  }
  return bad == 0 ? 0 : 1;
}

}  // namespace

int main()
{
  try {
    return run();
  } catch (...) {
    std::ignore = std::fputs("gtlu_svd_lapack_check: exception\n", stderr);
  }
  return 1;
}
