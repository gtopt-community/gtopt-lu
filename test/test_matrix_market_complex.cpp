// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_matrix_market_complex.cpp
 * @brief     Complex Matrix Market (bench/complex/mm_io.hpp): write / read
 *            round trips, `complex symmetric` vs `complex general`, the
 *            hermitian and skew-symmetric expansions, malformed files
 */

#include <complex>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_complex.hpp>
#include <unistd.h>

#include "../bench/complex/mm_io.hpp"
#include "complex_test_support.hpp"

namespace matrix_market_complex_test
{
using namespace gtlu;
using namespace gtlu_complex_test;

namespace
{

std::filesystem::path scratch(const std::string& tag)
{
  return std::filesystem::temp_directory_path()
      / ("gtlu_mm_" + tag + "_" + std::to_string(::getpid()) + ".mtx");
}

gtlu_mm::Matrix to_mm(const Mat<Complex>& a)
{
  gtlu_mm::Matrix m {.rows = a.n, .cols = a.n, .complex = true};
  for (Index c = 0; c < a.n; ++c) {
    for (Index q = a.pattern.col_ptr[c]; q < a.pattern.col_ptr[c + 1]; ++q) {
      m.entries.push_back(
          {.row = a.pattern.row_idx[q], .col = c, .value = a.values[ux(q)]});
    }
  }
  return m;
}

std::string first_line(const std::filesystem::path& p)
{
  std::ifstream in(p);
  std::string line;
  std::getline(in, line);
  return line;
}

}  // namespace

TEST_CASE("complex Matrix Market: Ybus round trip as complex symmetric")
// NOLINT
{
  const auto y = ybus(ieee14());
  const auto path = scratch("ybus");
  REQUIRE(gtlu_mm::write(path.string(), to_mm(y)));
  CHECK(first_line(path)
        == "%%MatrixMarket matrix coordinate complex symmetric");
  const auto back_opt = gtlu_mm::read(path.string());
  REQUIRE(back_opt.has_value());
  const auto back = back_opt.value_or(gtlu_mm::Matrix {});
  CHECK(back.complex);
  CHECK(back.symmetry == "symmetric");
  const auto [p, v] = gtlu_mm::to_csc<Complex>(back);
  CHECK(p == y.pattern);
  CHECK(v == y.values);  // 17 digits: exact
  std::filesystem::remove(path);
}

TEST_CASE("complex Matrix Market: a phase shifter writes complex general")
// NOLINT
{
  auto net = ieee14();
  net.branches[7].shift_deg = 3.0;
  const auto y = ybus(net);
  const auto path = scratch("ps");
  REQUIRE(gtlu_mm::write(path.string(), to_mm(y)));
  CHECK(first_line(path) == "%%MatrixMarket matrix coordinate complex general");
  const auto back_opt = gtlu_mm::read(path.string());
  REQUIRE(back_opt.has_value());
  const auto back = back_opt.value_or(gtlu_mm::Matrix {});
  const auto [p, v] = gtlu_mm::to_csc<Complex>(back);
  CHECK(p == y.pattern);
  CHECK(v == y.values);
  std::filesystem::remove(path);
}

TEST_CASE("complex Matrix Market: hermitian, skew-symmetric, real, errors")
// NOLINT
{
  const auto path = scratch("forms");
  const auto put = [&](const std::string& text)
  {
    std::ofstream out(path);
    out << text;
  };
  put("%%MatrixMarket matrix coordinate complex hermitian\n% c\n2 2 2\n"
      "1 1 2 0\n2 1 1 3\n");
  {
    const auto m_opt = gtlu_mm::read(path.string());
    REQUIRE(m_opt.has_value());
    const auto m = m_opt.value_or(gtlu_mm::Matrix {});
    const auto [p, v] = gtlu_mm::to_csc<Complex>(m);
    // column 0: (0,0)=2, (1,0)=1+3j; column 1: (0,1)=conj = 1−3j
    REQUIRE(v.size() == 3);
    CHECK(v[0] == Complex {2.0, 0.0});
    CHECK(v[1] == Complex {1.0, 3.0});
    CHECK(v[2] == Complex {1.0, -3.0});
  }
  put("%%MatrixMarket matrix coordinate real skew-symmetric\n2 2 1\n2 1 4\n");
  {
    const auto m_opt = gtlu_mm::read(path.string());
    REQUIRE(m_opt.has_value());
    const auto m = m_opt.value_or(gtlu_mm::Matrix {});
    CHECK_FALSE(m.complex);
    const auto [p, v] = gtlu_mm::to_csc<double>(m);
    REQUIRE(v.size() == 2);
    CHECK(v[0] == 4.0);
    CHECK(v[1] == -4.0);
  }
  for (const auto* bad :
       {
           "%%MatrixMarket matrix array complex general\n2 2\n",
           "%%MatrixMarket matrix coordinate complex general\n2 2 1\n3 1 1 1\n",
           "%%MatrixMarket matrix coordinate complex general\n2 2 1\n1 1 1\n",
           "%%MatrixMarket matrix coordinate complex general\n2 2 2\n1 1 1 0\n",
           "%%MatrixMarket matrix coordinate quaternion general\n1 1 0\n",
       })
  {
    put(bad);
    std::string why;
    CHECK_FALSE(gtlu_mm::read(path.string(), &why).has_value());
    CHECK_FALSE(why.empty());
  }
  std::filesystem::remove(path);
}

TEST_CASE("complex Matrix Market: the read matrix factors and solves")
// NOLINT
{
  const auto y = ybus(ieee14());
  const auto path = scratch("solve");
  REQUIRE(gtlu_mm::write(path.string(), to_mm(y)));
  const auto m_opt = gtlu_mm::read(path.string());
  REQUIRE(m_opt.has_value());
  const auto m = m_opt.value_or(gtlu_mm::Matrix {});
  auto [p, v] = gtlu_mm::to_csc<Complex>(m);
  auto sym = analyze(Backend::builtin, p, {});
  REQUIRE(sym);
  ComplexNumeric lu(*sym);
  REQUIRE(lu.factor(v));
  std::vector<Complex> x(14, Complex {1.0, -0.5});
  const auto b = x;
  REQUIRE(lu.solve(x));
  CHECK(backward_error(p, v, x, b).value_or(1.0) <= 1e3 * k_eps);
  std::filesystem::remove(path);
}

}  // namespace matrix_market_complex_test
