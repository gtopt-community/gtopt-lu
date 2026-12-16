// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      svd_mtx.cpp
 * @brief     Minimal Matrix Market reader (see svd_mtx.hpp)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <format>
#include <fstream>
#include <memory>
#include <sstream>
#include <string_view>
#include <utility>

#include "svd_mtx.hpp"

namespace gtlu_svd
{

namespace
{

[[nodiscard]] std::string lower(std::string s)
{
  std::ranges::transform(s,
                         s.begin(),
                         [](unsigned char c)
                         { return static_cast<char>(std::tolower(c)); });
  return s;
}

/// The `-dc` tool of a compressed extension, nullptr for none.
[[nodiscard]] const char* decompressor(std::string_view ext) noexcept
{
  if (ext == ".gz") {
    return "gzip";
  }
  if (ext == ".zst") {
    return "zstd";
  }
  if (ext == ".xz") {
    return "xz";
  }
  if (ext == ".bz2") {
    return "bzip2";
  }
  return nullptr;
}

/// The whole file, decompressed through `<tool> -dc` for .gz / .zst /
/// .xz / .bz2 (the path single-quoted for the shell).
[[nodiscard]] std::variant<std::string, std::string> slurp(
    const std::filesystem::path& p)
{
  const std::string ext = lower(p.extension().string());
  const char* tool = decompressor(ext);
  if (tool == nullptr) {
    const std::ifstream in(p, std::ios::binary);
    if (!in) {
      return std::variant<std::string, std::string>(
          std::in_place_index<1>, std::format("cannot open {}", p.string()));
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return std::variant<std::string, std::string>(std::in_place_index<0>,
                                                  ss.str());
  }
  std::string quoted(1, '\'');
  for (const char c : p.string()) {
    if (c == '\'') {
      quoted += "'\\''";
    } else {
      quoted += c;
    }
  }
  quoted += '\'';
  const std::string cmd = std::format("{} -dc {}", tool, quoted);
  const std::unique_ptr<FILE, int (*)(FILE*)> pipe(
      popen(cmd.c_str(), "r"),  // NOLINT(bugprone-command-processor): the
                                // decompressor, path quoted
      pclose);
  if (!pipe) {
    return std::variant<std::string, std::string>(
        std::in_place_index<1>, std::format("cannot run {}", cmd));
  }
  std::string out;
  std::array<char, std::size_t {1} << 16U> buf {};
  std::size_t got = 0;
  while ((got = std::fread(buf.data(), 1, buf.size(), pipe.get())) > 0) {
    out.append(buf.data(), got);
  }
  return std::variant<std::string, std::string>(std::in_place_index<0>,
                                                std::move(out));
}

}  // namespace

std::variant<Sparse, std::string> read_mtx(const std::filesystem::path& p)
{
  auto text = slurp(p);
  if (text.index() == 1) {
    return std::get<1>(text);
  }
  std::istringstream in(std::get<0>(text));
  std::string line;
  if (!std::getline(in, line)) {
    return std::string("empty file");
  }
  std::istringstream hs(lower(line));
  std::string banner;
  std::string object;
  std::string format;
  std::string field;
  std::string symmetry;
  hs >> banner >> object >> format >> field >> symmetry;
  if (banner != "%%matrixmarket" || object != "matrix") {
    return std::string("not a Matrix Market matrix");
  }
  if (field != "real" && field != "integer" && field != "double") {
    return std::format(
        "field '{}' not supported (pattern values are the "
        "loader's own)",
        field);
  }
  const bool sym = symmetry == "symmetric";
  const bool skew = symmetry == "skew-symmetric";
  if (!sym && !skew && symmetry != "general") {
    return std::format("symmetry '{}' not supported", symmetry);
  }
  while (std::getline(in, line)) {
    if (!line.empty() && line[0] != '%') {
      break;
    }
  }
  std::istringstream ss(line);
  Sparse s;
  if (format == "coordinate") {
    long long nnz = 0;
    if (!(ss >> s.rows >> s.cols >> nnz) || s.rows < 0 || s.cols < 0 || nnz < 0)
    {
      return std::string("bad size line");
    }
    s.entries.reserve(static_cast<std::size_t>(nnz) * (sym || skew ? 2 : 1));
    for (long long k = 0; k < nnz; ++k) {
      long long i = 0;
      long long j = 0;
      double v = 0.0;
      if (!(in >> i >> j >> v) || i < 1 || j < 1 || i > s.rows || j > s.cols) {
        return std::format("bad entry {}", k + 1);
      }
      const auto r = static_cast<Index>(i - 1);
      const auto c = static_cast<Index>(j - 1);
      s.entries.push_back({.row = r, .col = c, .value = v});
      if ((sym || skew) && r != c) {
        s.entries.push_back({.row = c, .col = r, .value = skew ? -v : v});
      }
    }
  } else if (format == "array") {
    if (!(ss >> s.rows >> s.cols) || s.rows < 0 || s.cols < 0) {
      return std::string("bad size line");
    }
    for (Index j = 0; j < s.cols; ++j) {
      for (Index i = (sym || skew) ? j : 0; i < s.rows; ++i) {
        double v = 0.0;
        if (!(in >> v)) {
          return std::string("short array");
        }
        if (v != 0.0) {
          s.entries.push_back({.row = i, .col = j, .value = v});
          if ((sym || skew) && i != j) {
            s.entries.push_back({.row = j, .col = i, .value = skew ? -v : v});
          }
        }
      }
    }
  } else {
    return std::format("format '{}' not supported", format);
  }
  // merge duplicates (the format allows them in some writers)
  std::ranges::sort(s.entries,
                    [](const Triplet& a, const Triplet& b)
                    { return a.col != b.col ? a.col < b.col : a.row < b.row; });
  std::vector<Triplet> merged;
  merged.reserve(s.entries.size());
  for (const auto& e : s.entries) {
    if (!merged.empty() && merged.back().row == e.row
        && merged.back().col == e.col)
    {
      merged.back().value += e.value;
    } else {
      merged.push_back(e);
    }
  }
  s.entries = std::move(merged);
  return s;
}

}  // namespace gtlu_svd
