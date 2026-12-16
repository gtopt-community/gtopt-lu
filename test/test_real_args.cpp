// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * `gtlu_bench --real [DIR] [REPS]` argument handling (gtlu::mm::
 * parse_real_args): an empty DIR falls back to the default bundle dir;
 * the Matrix Market reader's `real symmetric` support.
 */

#include <filesystem>
#include <format>
#include <fstream>
#include <string_view>
#include <vector>

#include <doctest/doctest.h>
#include <unistd.h>

#include "real/mm_io.hpp"

TEST_CASE("bench --real arguments")  // NOLINT
{
  using gtlu::mm::parse_real_args;
  constexpr std::string_view def = "/default/real";
  using Args = std::vector<std::string_view>;

  SUBCASE("no arguments: default dir, 10 reps")
  {
    const auto a = parse_real_args(Args {}, def);
    CHECK(a.dir == def);
    CHECK(a.reps == 10);
  }
  SUBCASE("empty dir falls back to the default")
  {
    const auto a = parse_real_args(Args {""}, def);
    CHECK(a.dir == def);
    const auto b = parse_real_args(Args {"", "3"}, def);
    CHECK(b.dir == def);
    CHECK(b.reps == 3);
  }
  SUBCASE("explicit dir and reps")
  {
    const auto a = parse_real_args(Args {"/x", "25"}, def);
    CHECK(a.dir == "/x");
    CHECK(a.reps == 25);
  }
  SUBCASE("bad reps: 10")
  {
    CHECK(parse_real_args(Args {"/x", ""}, def).reps == 10);
    CHECK(parse_real_args(Args {"/x", "abc"}, def).reps == 10);
    CHECK(parse_real_args(Args {"/x", "5x"}, def).reps == 10);
    CHECK(parse_real_args(Args {"/x", "0"}, def).reps == 10);
    CHECK(parse_real_args(Args {"/x", "-4"}, def).reps == 10);
  }
}

TEST_CASE("mm reader: real symmetric is mirrored")  // NOLINT
{
  const auto path = std::filesystem::temp_directory_path()
      / std::format("gtlu_mm_sym_{}.mtx", ::getpid());
  {
    std::ofstream os(path);
    os << "%%MatrixMarket matrix coordinate real symmetric\n"
          "% lower triangle only\n"
          "3 3 4\n1 1 4.0\n2 1 -1.0\n2 2 4.0\n3 3 2.0\n";
  }
  const auto m = gtlu::mm::read_coordinate(path);
  std::filesystem::remove(path);
  REQUIRE(m.has_value());
  const auto mat = m.value_or(gtlu::mm::CscMatrix {});
  CHECK(mat.pattern.nnz() == 5);  // (2,1) mirrored to (1,2)
  double sum = 0.0;
  for (const double v : mat.values) {
    sum += v;
  }
  CHECK(sum == doctest::Approx(8.0));
}
