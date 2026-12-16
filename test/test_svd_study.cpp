// SPDX-License-Identifier: MIT OR Apache-2.0
// The SVD-referenced studies (bench/support/svd_study.hpp): the
// assertions that turn `gtlu_svd_ref study` into a regression test.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

#include "support/svd_study.hpp"

using namespace gtlu_svd;

namespace
{

constexpr double eps = std::numeric_limits<double>::epsilon();

}  // namespace

TEST_CASE("svd study: condest is a lower bound of kappa1")  // NOLINT
{
  const auto rows = condest_study();
  REQUIRE(rows.size() >= 20);
  for (const auto& r : rows) {
    CAPTURE(r.name);
    REQUIRE(r.ok);
    // Hager–Higham evaluates ‖A^-1 x‖1 at feasible x: a lower bound of
    // ‖A^-1‖1, up to the rounding of the solves (κ eps relative)
    CHECK(r.ratio1() <= 1.0 + 1e-8 + (100.0 * eps * r.kappa1));
    // documented "almost always within a factor 3"
    CHECK(r.ratio1() >= 1.0 / 3.0);
    // against κ2 only the norm equivalence holds: κ2 / n <= κ1 <= n κ2
    const auto nn = static_cast<double>(r.n);
    CHECK(r.condest <= nn * r.kappa2 * (1.0 + 1e-8));
    CHECK(r.condest >= r.kappa2 / (3.0 * nn));
  }
}

TEST_CASE("svd study: accuracy against kappa")  // NOLINT
{
  const auto rows = kappa_sweep();
  const auto find = [&](double kappa,
                        const std::string& problem,
                        const std::string& method) -> const SweepRow*
  {
    for (const auto& r : rows) {
      if (r.kappa == kappa && r.problem == problem && r.method == method) {
        return &r;
      }
    }
    return nullptr;
  };
  for (int e = 2; e <= 12; e += 2) {
    const double kappa = std::pow(10.0, e);
    CAPTURE(kappa);
    const double ke = kappa * eps;
    for (const char* m : {"lu_threshold",
                          "lu_threshold_refine",
                          "lu_static_perturb",
                          "svd_jacobi"})
    {
      CAPTURE(m);
      const auto* r = find(kappa, "square", m);
      REQUIRE(r != nullptr);
      CHECK(r->ok);
      CHECK(r->kappa_ref == doctest::Approx(kappa).epsilon(0.01));
      // LU: a few κ eps; the Jacobi solve accumulates its rotations
      CHECK(r->error <= (std::string(m) == "svd_jacobi" ? 2e3 : 1e2) * ke);
    }
    // zero residual: QR and the scaled augmented system are κ eps, the
    // normal equations κ² eps (while that is < 1)
    for (const char* m : {"qr_householder", "augmented_lu_scaled"}) {
      CAPTURE(m);
      const auto* r = find(kappa, "lsq_zero_res", m);
      REQUIRE(r != nullptr);
      CHECK(r->error <= 1e3 * ke);
    }
    if (kappa * ke < 1e-2) {
      for (const char* m : {"normal_lu", "normal_cholesky", "augmented_lu"}) {
        CAPTURE(m);
        const auto* r = find(kappa, "lsq_zero_res", m);
        REQUIRE(r != nullptr);
        CHECK(r->error <= 1e2 * kappa * ke);
        CHECK(r->error >= 1e-3 * kappa * ke);  // the squaring is real
      }
      // with a residual every method is κ² eps (Golub–Van Loan §5.3.8)
      for (const char* m : {"qr_householder",
                            "normal_lu",
                            "augmented_lu",
                            "augmented_lu_scaled",
                            "svd_jacobi"})
      {
        CAPTURE(m);
        const auto* r = find(kappa, "lsq_res", m);
        REQUIRE(r != nullptr);
        CHECK(r->error <= 1e2 * kappa * ke);
      }
    }
  }
}

TEST_CASE("svd study: rank detection agrees with the SVD")  // NOLINT
{
  const auto rows = rank_study();
  for (const auto& r : rows) {
    CAPTURE(r.name);
    CHECK(r.rank_svd == r.rank_true);
    // QR with column pivoting: |r_kk| tracks σ_k within modest factors,
    // so it may differ by one at the tolerance boundary
    CHECK(std::abs(r.rank_qrcp - r.rank_svd) <= 1);
    // pivoted Cholesky of A^T A sees σ² against n eps σ_max²
    CHECK(std::abs(r.rank_chol - r.rank_svd_chol_tol) <= 4);
    const bool exact_gap =
        r.name.starts_with("rank_") || r.name.starts_with("two_");
    if (exact_gap && r.rank_svd_lu_tol < r.n) {
      // σ_{r+1..n} at roundoff, far below the LU tolerance: every LU
      // variant reports the deficiency
      CHECK(r.lu_static != gtlu::Status::ok);
      CHECK(r.lu_threshold != gtlu::Status::ok);
      CHECK(r.lu_perturbed >= 1);
    }
    if (r.rank_svd_lu_tol == r.n) {
      // full rank at the LU tolerance: threshold pivoting factors it
      CHECK(r.lu_threshold == gtlu::Status::ok);
    }
  }
}

TEST_CASE("svd study: pseudo-inverse and minimum-norm solutions")  // NOLINT
{
  const auto rows = pinv_study();
  for (const auto& r : rows) {
    CAPTURE(r.name);
    CAPTURE(r.method);
    const bool full = r.name.starts_with("full");
    if (r.method == "svd_jacobi" || r.method == "cod_qrcp") {
      CHECK(r.ok);
      CHECK(r.error <= 1e-8);
    }
    if (full
        && (r.method == "qr_householder" || r.method == "augmented_lu_scaled"))
    {
      CHECK(r.error <= 1e-8);
    }
    if (!full && r.method == "augmented_lu_delta") {
      // Tikhonov bias (δ / σ_r)² = 1e-4
      CHECK(r.error <= 1e-3);
    }
    // a least-squares solution (same residual), not the minimum-norm
    // one: the null-space component is arbitrary.  With a roundoff pivot
    // floor in the LU the factor may instead reject the
    // cancelled pivot: then it fails, never a wrong answer
    if (!full && r.ok
        && (r.method == "normal_lu" || r.method == "augmented_lu"))
    {
      CHECK(std::abs(r.residual_gap) <= 1e-10);
    }
    if (r.ok) {
      CHECK(r.residual_gap >= -1e-10);  // nobody beats the LS residual
    }
  }
}

TEST_CASE("svd study: perturbation bounds hold under noise")  // NOLINT
{
  const auto rows = noise_study();
  REQUIRE(rows.size() == 27);
  for (const auto& r : rows) {
    CAPTURE(r.kappa);
    CAPTURE(r.eps_a);
    CAPTURE(r.eps_b);
    const double floor = 10.0 * r.rounding;
    if (std::isfinite(r.bound2)) {
      CHECK(r.observed <= (r.bound2 * 1.01) + floor);
    }
    const bool linear = r.kappa * r.eps_a <= 1e-3;
    if (linear) {
      // componentwise (Skeel) bound, first order
      CHECK(r.observed_inf <= (r.skeel * 1.05) + floor);
      // the first-order SVD prediction is the observed error
      if (r.observed > 100.0 * r.rounding) {
        CHECK(r.first_order == doctest::Approx(r.observed).epsilon(0.1));
      }
      // Skeel is sharper than the κ2 bound for componentwise noise on b
      if (r.eps_a == 0.0) {
        CHECK(r.skeel <= r.bound2);
      }
    }
  }
}
