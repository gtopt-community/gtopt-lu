// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      mm_io.hpp
 * @brief     Minimal Matrix Market reader for the real-case matrices
 *
 * Reads `coordinate real general` / `real symmetric` (one triangle,
 * mirrored) (1-based, one entry per line) into a
 * gtlu `Pattern` plus values in CSC order, and `array real general`
 * n x 1 vectors (the Dr / Dc scales).  Test and bench only: no
 * dependency of the library.
 */

#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace gtlu::mm
{

struct CscMatrix
{
  Pattern pattern;
  std::vector<double> values;  ///< by CSC slot
  std::vector<std::string> comments;  ///< the '%' lines, '%' stripped
};

namespace detail
{

/// Header line + comments; false when the banner is not @p kind with
/// `real general` or, when @p symmetric is not null, `real symmetric`
/// (then *symmetric says which).
inline bool read_header(std::istream& is,
                        std::string_view kind,
                        std::vector<std::string>& comments,
                        bool* symmetric = nullptr)
{
  std::string line;
  if (!std::getline(is, line) || !line.starts_with("%%MatrixMarket matrix")
      || !line.contains(kind))
  {
    return false;
  }
  const bool sym = line.contains("real symmetric");
  const bool accepted =
      line.contains("real general") || (sym && symmetric != nullptr);
  if (!accepted) {
    return false;
  }
  if (symmetric != nullptr) {
    *symmetric = sym;
  }
  while (is.peek() == '%') {
    std::getline(is, line);
    comments.push_back(line.size() > 2 ? line.substr(2) : std::string {});
  }
  return true;
}

}  // namespace detail

/// A sparse matrix; nullopt on a malformed file.  Duplicates are summed.
[[nodiscard]] inline std::optional<CscMatrix> read_coordinate(
    const std::filesystem::path& path)
{
  std::ifstream is(path);
  CscMatrix m;
  bool symmetric = false;
  if (!is || !detail::read_header(is, "coordinate", m.comments, &symmetric)) {
    return std::nullopt;
  }
  long nr = 0;
  long nc = 0;
  long nnz = 0;
  if (!(is >> nr >> nc >> nnz) || nr != nc || nr <= 0 || nnz < 0) {
    return std::nullopt;
  }
  struct E
  {
    Index r;
    Index c;
    double v;
  };
  std::vector<E> e;
  e.reserve(static_cast<std::size_t>(nnz));
  for (long k = 0; k < nnz; ++k) {
    long r = 0;
    long c = 0;
    double v = 0.0;
    if (!(is >> r >> c >> v) || r < 1 || c < 1 || r > nr || c > nc) {
      return std::nullopt;
    }
    e.push_back({
        .r = static_cast<Index>(r - 1),
        .c = static_cast<Index>(c - 1),
        .v = v,
    });
    if (symmetric && r != c) {  // one triangle stored: mirror it
      e.push_back({
          .r = static_cast<Index>(c - 1),
          .c = static_cast<Index>(r - 1),
          .v = v,
      });
    }
  }
  RawPatternBuilder pb(static_cast<Index>(nr));
  for (const auto& x : e) {
    pb.add(x.r, x.c);
  }
  IndexVector<Index> slot;
  m.pattern = pb.finish(slot);
  m.values.assign(static_cast<std::size_t>(m.pattern.nnz()), 0.0);
  for (std::size_t k = 0; k < e.size(); ++k) {
    m.values[static_cast<std::size_t>(slot[static_cast<Index>(k)])] += e[k].v;
  }
  return m;
}

/// An n x 1 dense vector; nullopt on a malformed file.
[[nodiscard]] inline std::optional<std::vector<double>> read_vector(
    const std::filesystem::path& path)
{
  std::ifstream is(path);
  std::vector<std::string> comments;
  if (!is || !detail::read_header(is, "array", comments)) {
    return std::nullopt;
  }
  long n = 0;
  long one = 0;
  if (!(is >> n >> one) || one != 1 || n <= 0) {
    return std::nullopt;
  }
  std::vector<double> v(static_cast<std::size_t>(n));
  for (auto& x : v) {
    if (!(is >> x)) {
      return std::nullopt;
    }
  }
  return v;
}

/// The arguments of `gtlu_bench --real [DIR] [REPS]`: an absent or
/// empty DIR is @p default_dir, an absent, empty, non-numeric or < 1
/// REPS is 10.
struct RealArgs
{
  std::string dir;
  int reps {10};
};

[[nodiscard]] inline RealArgs parse_real_args(
    std::span<const std::string_view> args, std::string_view default_dir)
{
  RealArgs out {.dir = std::string {default_dir}};
  if (!args.empty() && !args[0].empty()) {
    out.dir = std::string {args[0]};
  }
  if (args.size() > 1) {
    int v {};
    const auto s = args[1];
    if (auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
        ec == std::errc {} && p == s.data() + s.size() && v >= 1)
    {
      out.reps = v;
    }
  }
  return out;
}

/// `kinds.txt` of the bundle: "<path relative to the data dir> <kind>"
/// per line (index.json's kind of every stored matrix).  Empty when the
/// file is missing.
[[nodiscard]] inline std::map<std::string, std::string> read_kinds(
    const std::filesystem::path& dir)
{
  std::map<std::string, std::string> out;
  std::ifstream is(dir / "kinds.txt");
  std::string path;
  std::string kind;
  while (is >> path >> kind) {
    out.emplace(std::move(path), std::move(kind));
  }
  return out;
}

/// One real-case matrix: the scaled one (what the host's LU gets), the
/// raw one (physical units) and the scales, scaled = Dr·raw·Dc.
struct RealCase
{
  std::string name;  ///< file stem of the scaled matrix
  std::filesystem::path scaled;
  std::filesystem::path raw;
  std::filesystem::path dr;
  std::filesystem::path dc;
};

/// The cases under @p dir (recursively): every `<stem>.mtx` that is not
/// itself a `_raw` / `_dr` / `_dc` file, sorted by name.  Missing
/// companions are left empty.
[[nodiscard]] inline std::vector<RealCase> list_cases(
    const std::filesystem::path& dir)
{
  std::vector<RealCase> out;
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) {
    return out;
  }
  for (const auto& de : std::filesystem::recursive_directory_iterator(dir)) {
    const auto& p = de.path();
    if (p.extension() != ".mtx") {
      continue;
    }
    const auto stem = p.stem().string();
    if (stem.ends_with("_raw") || stem.ends_with("_dr") || stem.ends_with("_dc")
        || stem.ends_with("_row_scale") || stem.ends_with("_col_scale"))
    {
      continue;
    }
    RealCase c;
    c.name =
        std::filesystem::relative(p, dir).replace_extension().generic_string();
    c.scaled = p;
    const auto base = p.parent_path() / stem;
    for (auto [suffix, field] : {std::pair {"_raw.mtx", &c.raw},
                                 std::pair {"_dr.mtx", &c.dr},
                                 std::pair {"_dc.mtx", &c.dc}})
    {
      if (const auto f = std::filesystem::path(base.string() + suffix);
          std::filesystem::exists(f))
      {
        *field = f;
      }
    }
    out.push_back(std::move(c));
  }
  std::ranges::sort(out, {}, &RealCase::name);
  return out;
}

}  // namespace gtlu::mm
