// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      kronecker.cpp
 * @brief     Kronecker products and sums, exact references
 */

#include <format>

#include "kronecker.hpp"

#include "gallery.hpp"

namespace gtlu_bench
{

Matrix kron(const Matrix& a, const Matrix& b)
{
  Matrix m;
  m.n = a.n * b.n;
  for (const auto& ea : a.entries) {
    for (const auto& eb : b.entries) {
      m.entries.push_back({.row = (ea.row * b.n) + eb.row,
                           .col = (ea.col * b.n) + eb.col,
                           .value = ea.value * eb.value});
    }
  }
  m.name = std::format("kron({},{})", a.name, b.name);
  m.family = "kronecker";
  m.kind = "kronecker";
  finish(m);
  return m;
}

Matrix kron_sum(const Matrix& a, const Matrix& b)
{
  Matrix m;
  m.n = a.n * b.n;
  for (const auto& ea : a.entries) {
    for (gtlu::Index k = 0; k < b.n; ++k) {
      m.entries.push_back({.row = (ea.row * b.n) + k,
                           .col = (ea.col * b.n) + k,
                           .value = ea.value});
    }
  }
  for (gtlu::Index k = 0; k < a.n; ++k) {
    for (const auto& eb : b.entries) {
      m.entries.push_back({.row = (k * b.n) + eb.row,
                           .col = (k * b.n) + eb.col,
                           .value = eb.value});
    }
  }
  m.name = std::format("kronsum({},{})", a.name, b.name);
  m.family = "kronecker";
  m.kind = "kronecker";
  finish(m);
  return m;
}

Matrix periods(const Matrix& a, int t, double coupling)
{
  Matrix m;
  m.n = a.n * t;
  for (int p = 0; p < t; ++p) {
    for (const auto& e : a.entries) {
      m.entries.push_back({.row = (p * a.n) + e.row,
                           .col = (p * a.n) + e.col,
                           .value = e.value});
    }
    if (coupling != 0.0 && p + 1 < t) {
      for (gtlu::Index k = 0; k < a.n; ++k) {
        m.entries.push_back({.row = (p * a.n) + k,
                             .col = ((p + 1) * a.n) + k,
                             .value = coupling});
        m.entries.push_back({.row = ((p + 1) * a.n) + k,
                             .col = (p * a.n) + k,
                             .value = coupling});
      }
    }
  }
  m.name = std::format("periods({},{},{:g})", a.name, t, coupling);
  m.family = "kronecker";
  m.kind = "kronecker";
  finish(m);
  return m;
}

std::optional<std::vector<double>> kron_solve(const Matrix& a,
                                              const Matrix& b,
                                              const std::vector<double>& rhs,
                                              double* kappa1)
{
  const auto na = static_cast<std::size_t>(a.n);
  const auto nb = static_cast<std::size_t>(b.n);
  // X (nb x na, column-major = rhs); Y = B^-1 X column by column
  std::vector<double> y(nb * na);
  double ka = 0.0;
  double kb = 0.0;
  for (std::size_t j = 0; j < na; ++j) {
    const std::vector<double> col(
        rhs.begin() + static_cast<std::ptrdiff_t>(j * nb),
        rhs.begin() + static_cast<std::ptrdiff_t>((j + 1) * nb));
    const auto s =
        reference_solve(b, col, /*transpose=*/false, j == 0 ? &kb : nullptr);
    if (!s) {
      return std::nullopt;
    }
    std::ranges::copy(*s, y.begin() + static_cast<std::ptrdiff_t>(j * nb));
  }
  // Z = Y A^-T: row i of Z = A^-1 (row i of Y)
  std::vector<double> z(nb * na);
  for (std::size_t i = 0; i < nb; ++i) {
    std::vector<double> row(na);
    for (std::size_t j = 0; j < na; ++j) {
      row[j] = y[(j * nb) + i];
    }
    const auto s =
        reference_solve(a, row, /*transpose=*/false, i == 0 ? &ka : nullptr);
    if (!s) {
      return std::nullopt;
    }
    for (std::size_t j = 0; j < na; ++j) {
      z[(j * nb) + i] = (*s)[j];
    }
  }
  if (kappa1 != nullptr) {
    *kappa1 = ka * kb;
  }
  return z;
}

}  // namespace gtlu_bench
