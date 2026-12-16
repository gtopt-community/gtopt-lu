// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      mm_io.hpp
 * @brief     Matrix Market coordinate files, real and complex: read and
 *            write (header-only; gtlu_bench_complex and the tests)
 *
 * The format of the NIST Matrix Market (R. F. Boisvert, R. Pozo and K.
 * Remington, "The Matrix Market Exchange Formats: Initial Design",
 * NISTIR 5935, 1996): `%%MatrixMarket matrix coordinate <field>
 * <symmetry>`, field real | integer | complex | pattern, symmetry general
 * | symmetric | skew-symmetric | hermitian; 1-based indices; a symmetric
 * file stores the lower triangle and is expanded on reading (complex
 * symmetric: a_ji = a_ij; hermitian: a_ji = conj(a_ij); skew: −a_ij).
 */

#pragma once

#include <array>
#include <charconv>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace gtlu_mm
{

using Complex = std::complex<double>;

/// One stored entry (0-based), duplicates summed by `to_csc`.
struct Entry
{
  gtlu::Index row {0};
  gtlu::Index col {0};
  Complex value {};
};

struct Matrix
{
  gtlu::Index rows {0};
  gtlu::Index cols {0};
  bool complex {false};  ///< the file's field was complex
  std::string symmetry {"general"};
  std::vector<Entry> entries {};  ///< expanded (both triangles)
};

namespace detail
{
inline std::string lower(std::string s)
{
  for (auto& c : s) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return s;
}

/// The next whitespace-separated token of `line` from `pos`.
inline std::string_view token(std::string_view line, std::size_t& pos)
{
  while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) {
    ++pos;
  }
  const std::size_t start = pos;
  while (pos < line.size() && line[pos] != ' ' && line[pos] != '\t'
         && line[pos] != '\r')
  {
    ++pos;
  }
  return line.substr(start, pos - start);
}

template<class T>
inline bool parse(std::string_view s, T& out)
{
  const auto* first = s.data();
  const auto* last = first + s.size();
  const auto [ptr, ec] = std::from_chars(first, last, out);
  return ec == std::errc {} && ptr == last;
}
}  // namespace detail

/// Read a coordinate Matrix Market file; nullopt (with `why`) on any
/// format error.
[[nodiscard]] inline std::optional<Matrix> read(const std::string& path,
                                                std::string* why = nullptr)
{
  const auto fail = [&](std::string msg) -> std::optional<Matrix>
  {
    if (why != nullptr) {
      *why = path + ": " + std::move(msg);
    }
    return std::nullopt;
  };
  std::ifstream in(path);
  if (!in) {
    return fail("cannot open");
  }
  std::string line;
  if (!std::getline(in, line)) {
    return fail("empty file");
  }
  std::istringstream hs(line);
  std::string tag;
  std::string object;
  std::string format;
  std::string field;
  std::string symmetry;
  hs >> tag >> object >> format >> field >> symmetry;
  if (tag != "%%MatrixMarket" || detail::lower(object) != "matrix"
      || detail::lower(format) != "coordinate")
  {
    return fail("not a coordinate Matrix Market matrix");
  }
  field = detail::lower(field);
  symmetry = detail::lower(symmetry);
  if (field != "real" && field != "integer" && field != "complex"
      && field != "pattern")
  {
    return fail("unsupported field " + field);
  }
  if (symmetry != "general" && symmetry != "symmetric"
      && symmetry != "skew-symmetric" && symmetry != "hermitian")
  {
    return fail("unsupported symmetry " + symmetry);
  }
  Matrix m;
  m.complex = field == "complex";
  m.symmetry = symmetry;
  // size line after the comments
  std::int64_t nnz = -1;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '%') {
      continue;
    }
    std::size_t pos = 0;
    std::int64_t r = 0;
    std::int64_t c = 0;
    if (!detail::parse(detail::token(line, pos), r)
        || !detail::parse(detail::token(line, pos), c)
        || !detail::parse(detail::token(line, pos), nnz) || r < 0 || c < 0
        || r >= std::numeric_limits<gtlu::Index>::max()
        || c >= std::numeric_limits<gtlu::Index>::max() || nnz < 0)
    {
      return fail("bad size line");
    }
    m.rows = static_cast<gtlu::Index>(r);
    m.cols = static_cast<gtlu::Index>(c);
    break;
  }
  if (nnz < 0) {
    return fail("no size line");
  }
  m.entries.reserve(static_cast<std::size_t>(nnz)
                    * (symmetry == "general" ? 1 : 2));
  for (std::int64_t k = 0; k < nnz; ++k) {
    if (!std::getline(in, line)) {
      return fail("fewer entries than declared");
    }
    if (line.empty() || line[0] == '%') {
      --k;
      continue;
    }
    std::size_t pos = 0;
    std::int64_t r = 0;
    std::int64_t c = 0;
    double re = 1.0;
    double im = 0.0;
    if (!detail::parse(detail::token(line, pos), r)
        || !detail::parse(detail::token(line, pos), c))
    {
      return fail("bad entry line " + std::to_string(k + 1));
    }
    if (field != "pattern") {
      if (!detail::parse(detail::token(line, pos), re)) {
        return fail("bad value on entry " + std::to_string(k + 1));
      }
      if (m.complex && !detail::parse(detail::token(line, pos), im)) {
        return fail("bad imaginary part on entry " + std::to_string(k + 1));
      }
    }
    if (r < 1 || c < 1 || r > m.rows || c > m.cols) {
      return fail("entry " + std::to_string(k + 1) + " out of range");
    }
    const auto ri = static_cast<gtlu::Index>(r - 1);
    const auto ci = static_cast<gtlu::Index>(c - 1);
    const Complex v {re, im};
    m.entries.push_back({.row = ri, .col = ci, .value = v});
    if (ri != ci && symmetry != "general") {
      Complex mirror = -v;  // skew-symmetric
      if (symmetry == "symmetric") {
        mirror = v;
      } else if (symmetry == "hermitian") {
        mirror = std::conj(v);
      }
      m.entries.push_back({.row = ci, .col = ri, .value = mirror});
    }
  }
  return m;
}

/// true when every entry (r, c, v) has its mirror (c, r, v) (complex
/// symmetric, not Hermitian), duplicates summed first.
[[nodiscard]] inline bool is_symmetric(const Matrix& m)
{
  std::map<std::pair<gtlu::Index, gtlu::Index>, Complex> sum;
  for (const auto& e : m.entries) {
    sum[{e.row, e.col}] += e.value;
  }
  for (const auto& [rc, v] : sum) {
    const auto it = sum.find({rc.second, rc.first});
    if (it == sum.end() || it->second != v) {
      return false;
    }
  }
  return true;
}

/// Write `m` as `complex symmetric` (lower triangle only) when `complex`
/// and symmetric, `complex general` / `real general` otherwise.  17
/// significant digits: a write / read round trip is exact.
[[nodiscard]] inline bool write(const std::string& path,
                                const Matrix& m,
                                bool complex = true)
{
  std::ofstream out(path);
  if (!out) {
    return false;
  }
  const bool sym = m.rows == m.cols && is_symmetric(m);
  out << "%%MatrixMarket matrix coordinate " << (complex ? "complex" : "real")
      << ' ' << (sym ? "symmetric" : "general") << '\n';
  out << "% written by gtopt-lu (bench/complex/mm_io.hpp)\n";
  std::size_t count = 0;
  for (const auto& e : m.entries) {
    count += (!sym || e.row >= e.col) ? 1 : 0;
  }
  out << m.rows << ' ' << m.cols << ' ' << count << '\n';
  std::array<char, 64> buf {};
  const auto num = [&](double v)
  {
    const auto res = std::to_chars(buf.data(), buf.data() + buf.size(), v);
    return std::string_view(buf.data(),
                            static_cast<std::size_t>(res.ptr - buf.data()));
  };
  for (const auto& e : m.entries) {
    if (sym && e.row < e.col) {
      continue;
    }
    out << (e.row + 1) << ' ' << (e.col + 1) << ' ' << num(e.value.real());
    if (complex) {
      out << ' ' << num(e.value.imag());
    }
    out << '\n';
  }
  return static_cast<bool>(out);
}

/// The CSC pattern of a square `m` (duplicates summed) and its values.
template<class T>
[[nodiscard]] std::pair<gtlu::Pattern, std::vector<T>> to_csc(const Matrix& m)
{
  gtlu::RawPatternBuilder pb(m.rows);
  for (const auto& e : m.entries) {
    pb.add(e.row, e.col);
  }
  gtlu::IndexVector<gtlu::Index> slot;
  auto p = pb.finish(slot);
  std::vector<T> values(static_cast<std::size_t>(p.nnz()), T {});
  for (std::size_t k = 0; k < m.entries.size(); ++k) {
    const auto q = static_cast<std::size_t>(slot[static_cast<gtlu::Index>(k)]);
    if constexpr (std::is_same_v<T, double>) {
      values[q] += m.entries[k].value.real();
    } else {
      values[q] += m.entries[k].value;
    }
  }
  return {std::move(p), std::move(values)};
}

}  // namespace gtlu_mm
