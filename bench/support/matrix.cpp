// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      matrix.cpp
 * @brief     Matrix Market reader and generated cases (no JSON)
 */

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <fstream>
#include <memory>
#include <numbers>
#include <print>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "matrix.hpp"

namespace gtlu_bench
{

namespace fs = std::filesystem;

void finish(Matrix& m)
{
  gtlu::RawPatternBuilder pb(m.n);
  for (const auto& e : m.entries) {
    pb.add(e.row, e.col);
  }
  m.pattern = pb.finish(m.slot);
}

void assemble(const Matrix& m,
              const std::vector<Entry>& entries,
              double scale,
              std::vector<double>& values)
{
  values.assign(static_cast<std::size_t>(m.pattern.nnz()), 0.0);
  gtlu::Index k = 0;
  for (const auto& e : entries) {
    const auto s = static_cast<std::size_t>(m.slot[k++]);
    values[s] += e.row == e.col ? e.value : e.value * scale;
  }
}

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

/// The decompressor of `p` by its extension, empty for a plain file.
[[nodiscard]] std::string_view decompressor(const fs::path& p)
{
  const auto ext = p.extension().string();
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
  return {};
}

[[nodiscard]] bool is_mtx(const fs::path& p)
{
  const auto stem = decompressor(p).empty() ? p : p.stem();
  return stem.extension() == ".mtx";
}

/// The whole text of `p`, through `<tool> -dc` when compressed.
[[nodiscard]] std::string slurp(const fs::path& p)
{
  const auto tool = decompressor(p);
  if (tool.empty()) {
    const std::ifstream in(p, std::ios::binary);
    if (!in) {
      throw std::runtime_error("cannot open " + p.string());
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return std::move(ss).str();
  }
  // the path in single quotes; a quote inside is closed, escaped, reopened
  std::string quoted = "'";
  for (const char c : p.string()) {
    quoted += c == '\'' ? std::string(R"('\'')") : std::string(1, c);
  }
  quoted += '\'';
  const auto cmd = std::format("{} -dc {}", tool, quoted);
  // a fixed decompressor (gzip / zstd / xz / bzip2 by the extension) on
  // a single-quoted path
  // NOLINTNEXTLINE(bugprone-command-processor)
  const std::unique_ptr<FILE, int (*)(FILE*)> pipe(popen(cmd.c_str(), "r"),
                                                   pclose);
  if (!pipe) {
    throw std::runtime_error("cannot run " + cmd);
  }
  std::string text;
  std::array<char, std::size_t {1} << 16U> buf {};
  std::size_t got = 0;
  while ((got = std::fread(buf.data(), 1, buf.size(), pipe.get())) > 0) {
    text.append(buf.data(), got);
  }
  return text;
}

struct Banner
{
  std::string object, format, field, symmetry;
};

[[nodiscard]] std::optional<Banner> banner(std::istream& in)
{
  std::string line;
  if (!std::getline(in, line)) {
    return std::nullopt;
  }
  std::istringstream h(line);
  std::string tag;
  Banner b;
  h >> tag >> b.object >> b.format >> b.field >> b.symmetry;
  if (tag != "%%MatrixMarket") {
    return std::nullopt;
  }
  b.object = lower(b.object);
  b.format = lower(b.format);
  b.field = lower(b.field);
  b.symmetry = lower(b.symmetry);
  return b;
}

/// The first non-comment line.
[[nodiscard]] std::string data_line(std::istream& in)
{
  std::string line;
  while (std::getline(in, line) && (line.empty() || line.front() == '%')) {}
  return line;
}

/// A deterministic value in [-1, 1) (pattern matrices).
class Lcg
{
public:
  [[nodiscard]] double next() noexcept
  {
    m_s_ = (m_s_ * 6364136223846793005ULL) + 1442695040888963407ULL;
    return (static_cast<double>(m_s_ >> 11U) * 0x1.0p-53 * 2.0) - 1.0;
  }

private:
  std::uint64_t m_s_ {0x9E3779B97F4A7C15ULL};
};

}  // namespace

std::string read_text(const fs::path& p)
{
  return slurp(p);
}

std::optional<Matrix> read_mtx(const fs::path& p)
{
  std::istringstream in(slurp(p));
  const auto b = banner(in);
  if (!b || b->object != "matrix" || b->format != "coordinate"
      || (b->field != "real" && b->field != "integer" && b->field != "pattern")
      || (b->symmetry != "general" && b->symmetry != "symmetric"
          && b->symmetry != "skew-symmetric"))
  {
    std::println(
        stderr, "{}: not a supported Matrix Market matrix", p.string());
    return std::nullopt;
  }
  std::int64_t rows = 0;
  std::int64_t cols = 0;
  std::int64_t nnz = 0;
  std::istringstream size_line(data_line(in));
  if (!(size_line >> rows >> cols >> nnz) || rows != cols || rows <= 0
      || rows > INT32_MAX || nnz < 0)
  {
    std::println(stderr, "{}: not square (or a bad size line)", p.string());
    return std::nullopt;
  }
  const bool pattern_only = b->field == "pattern";
  Matrix m;
  m.name = p.filename().string();
  m.n = static_cast<gtlu::Index>(rows);
  m.entries.reserve(static_cast<std::size_t>(nnz) * 2);
  Lcg lcg;
  std::vector<double> row_abs(static_cast<std::size_t>(rows), 0.0);
  for (std::int64_t k = 0; k < nnz; ++k) {
    std::int64_t i = 0;
    std::int64_t j = 0;
    double v = 0.0;
    if (!(in >> i >> j) || (!pattern_only && !(in >> v)) || i < 1 || i > rows
        || j < 1 || j > rows)
    {
      std::println(stderr, "{}: bad entry {}", p.string(), k);
      return std::nullopt;
    }
    if (pattern_only) {
      v = i == j ? 0.0 : lcg.next();
    }
    const auto r = static_cast<gtlu::Index>(i - 1);
    const auto c = static_cast<gtlu::Index>(j - 1);
    m.entries.push_back({.row = r, .col = c, .value = v});
    row_abs[static_cast<std::size_t>(r)] += std::abs(v);
    if (r != c && b->symmetry != "general") {
      const double w = b->symmetry == "symmetric" ? v : -v;
      m.entries.push_back({.row = c, .col = r, .value = w});
      row_abs[static_cast<std::size_t>(c)] += std::abs(w);
    }
  }
  if (pattern_only) {  // a dominant diagonal on every row
    for (gtlu::Index r = 0; r < m.n; ++r) {
      m.entries.push_back({
          .row = r,
          .col = r,
          .value = row_abs[static_cast<std::size_t>(r)] + 1.0,
      });
    }
  }
  finish(m);
  return m;
}

std::optional<std::vector<double>> read_mtx_vector(const fs::path& p)
{
  std::istringstream in(slurp(p));
  const auto b = banner(in);
  if (!b || b->object != "matrix" || b->format != "array"
      || (b->field != "real" && b->field != "integer"))
  {
    return std::nullopt;
  }
  std::int64_t rows = 0;
  std::int64_t cols = 0;
  std::istringstream size_line(data_line(in));
  if (!(size_line >> rows >> cols) || rows <= 0 || cols != 1) {
    return std::nullopt;
  }
  std::vector<double> x(static_cast<std::size_t>(rows));
  for (auto& v : x) {
    if (!(in >> v)) {
      return std::nullopt;
    }
  }
  return x;
}

std::vector<Matrix> load_path(const fs::path& p)
{
  std::vector<fs::path> files;
  if (fs::is_directory(p)) {
    for (const auto& e : fs::recursive_directory_iterator(p)) {
      if (e.is_regular_file() && is_mtx(e.path())) {
        files.push_back(e.path());
      }
    }
    std::ranges::sort(files);
  } else {
    files.push_back(p);
  }
  std::vector<Matrix> out;
  for (const auto& f : files) {
    if (auto m = read_mtx(f)) {
      out.push_back(std::move(*m));
    }
  }
  return out;
}

// ---- generated cases (the provisional T0, docs/benchmarks.md) ----

namespace
{

void add(Matrix& m, gtlu::Index r, gtlu::Index c, double v)
{
  m.entries.push_back({.row = r, .col = c, .value = v});
}

/// 5-point upwind convection-diffusion on a k x k grid.
void make_grid(Matrix& m, int k)
{
  m.n = k * k;
  const auto id = [k](int i, int j) { return (i * k) + j; };
  for (int i = 0; i < k; ++i) {
    for (int j = 0; j < k; ++j) {
      const int r = id(i, j);
      add(m, r, r, 4.5);
      if (i > 0) {
        add(m, r, id(i - 1, j), -1.3);
      }
      if (i + 1 < k) {
        add(m, r, id(i + 1, j), -0.7);
      }
      if (j > 0) {
        add(m, r, id(i, j - 1), -1.2);
      }
      if (j + 1 < k) {
        add(m, r, id(i, j + 1), -0.8);
      }
    }
  }
}

/// A DC power-flow-like Jacobian of a meshed ring of `nb` buses with
/// chords: the [dP/dθ dP/dV; dQ/dθ dQ/dV] block structure, non-symmetric
/// (loading on the dQ rows), the slack bus kept as a unit row.
void make_ring_jacobian(Matrix& m, int nb, std::mt19937& rng)
{
  std::uniform_real_distribution<double> x(0.05, 0.3);
  std::vector<std::pair<int, int>> branches;
  branches.reserve(static_cast<std::size_t>(nb)
                   + (static_cast<std::size_t>(nb) / 5) + 1);
  for (int i = 0; i < nb; ++i) {
    branches.emplace_back(i, (i + 1) % nb);
  }
  for (int i = 0; i + (nb / 3) < nb; i += 5) {
    branches.emplace_back(i, i + (nb / 3));
  }
  m.n = 2 * nb;
  std::vector<double> diag(static_cast<std::size_t>(nb), 0.0);
  for (const auto& [a, b] : branches) {
    const double bij = 1.0 / x(rng);
    diag[static_cast<std::size_t>(a)] += bij;
    diag[static_cast<std::size_t>(b)] += bij;
    if (a != 0 && b != 0) {
      add(m, a, b, -bij);  // dP/dθ
      add(m, b, a, -bij);
      add(m, nb + a, nb + b, -0.9 * bij);  // dQ/dV
      add(m, nb + b, nb + a, -1.1 * bij);
      add(m, a, nb + b, 0.05 * bij);  // dP/dV coupling
      add(m, nb + b, a, -0.08 * bij);  // dQ/dθ coupling
    }
  }
  for (int i = 0; i < nb; ++i) {
    const auto d = diag[static_cast<std::size_t>(i)];
    add(m, i, i, i == 0 ? 1.0 : d);
    add(m, nb + i, nb + i, i == 0 ? 1.0 : (1.05 * d) - 0.2);
  }
}

/// A saddle-point (KKT) matrix [H A^T; A -δI]: indefinite, needs
/// pivoting beyond the diagonal.
void make_saddle(Matrix& m, int nh, std::mt19937& rng)
{
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  const int nc = nh / 2;
  m.n = nh + nc;
  for (int i = 0; i < nh; ++i) {
    add(m, i, i, 2.0 + std::abs(u(rng)));
    if (i + 1 < nh) {
      add(m, i, i + 1, 0.3);
      add(m, i + 1, i, 0.3);
    }
  }
  for (int c = 0; c < nc; ++c) {
    for (const int j : {2 * c, (2 * c) + 1, ((3 * c) + 1) % nh}) {
      const double a = u(rng);
      add(m, nh + c, j, a);
      add(m, j, nh + c, a);
    }
    add(m, nh + c, nh + c, -1e-8);
  }
}

}  // namespace

std::optional<Matrix> generate(const std::string& name,
                               int size,
                               std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Matrix m;
  m.name = std::format("gen:{}:{}", name, size);
  m.family = "generated";
  if (name == "grid") {
    make_grid(m, size);
  } else if (name == "tridiag") {
    m.n = size;
    for (int i = 0; i < size; ++i) {
      add(m, i, i, 4.0 + (0.01 * i));
      if (i > 0) {
        add(m, i, i - 1, -1.0);
      }
      if (i + 1 < size) {
        add(m, i, i + 1, -1.5);
      }
    }
  } else if (name == "random") {
    m.n = size;
    std::uniform_int_distribution<int> col(0, size - 1);
    for (int i = 0; i < size; ++i) {
      add(m, i, i, 6.0);
      for (int k = 0; k < 4; ++k) {
        add(m, i, col(rng), u(rng));
      }
    }
  } else if (name == "arrow") {  // dense last row / column
    m.n = size;
    for (int i = 0; i < size; ++i) {
      add(m, i, i, i + 1 < size ? 2.0 : static_cast<double>(size));
      if (i + 1 < size) {
        add(m, i, size - 1, 0.5 * u(rng));
        add(m, size - 1, i, 0.5 * u(rng));
      }
    }
  } else if (name == "ring_jacobian") {
    m.kind = "jacobian_ac";
    make_ring_jacobian(m, size, rng);
  } else if (name == "saddle") {
    m.kind = "kkt";
    make_saddle(m, size, rng);
  } else if (name == "block_pairs") {
    // a small diagonal on each declared 2x2 pair (0.05 against
    // off-diagonals near 2): the static 1x1 order grows, the declared
    // block pivots do not
    m.n = 2 * size;
    for (int k = 0; k < size; ++k) {
      const int a = 2 * k;
      add(m, a, a + 1, 2.0 + u(rng));
      add(m, a + 1, a, 1.5 + u(rng));
      add(m, a, a, 0.05 * (1.0 + std::abs(u(rng))));
      add(m, a + 1, a + 1, 0.05 * (1.0 + std::abs(u(rng))));
      if (k + 1 < size) {
        add(m, a, a + 2, 0.1);
        add(m, a + 2, a, 0.1);
      }
      m.block_pivot_starts.push_back(a);
    }
  } else {
    return std::nullopt;
  }
  finish(m);
  return m;
}

}  // namespace gtlu_bench
