// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      synthetic.cpp
 * @brief     Synthetic cases made on the fly from a base matrix
 */

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <format>
#include <random>
#include <string>
#include <utility>

#include "synthetic.hpp"

#include "lsq.hpp"

namespace gtlu_bench
{

namespace
{

constexpr std::array<std::pair<Transform, std::string_view>, 11> k_names {{
    {Transform::values_noise, "values_noise"},
    {Transform::drift, "drift"},
    {Transform::bad_scaling, "bad_scaling"},
    {Transform::near_singular_col, "near_singular_col"},
    {Transform::near_singular_row, "near_singular_row"},
    {Transform::pivot_hostile, "pivot_hostile"},
    {Transform::pattern_perturbation, "pattern_perturbation"},
    {Transform::rhs_noise, "rhs-noise"},
    {Transform::values_rhs_noise, "values+rhs-noise"},
    {Transform::lsq_normal_lu, "lsq-normal_lu"},
    {Transform::lsq_augmented_lu, "lsq-augmented_lu"},
}};

constexpr int k_drift_steps = 10;

/// FNV-1a over the case identity: the seed of its random stream.
[[nodiscard]] std::uint64_t case_seed(std::string_view name,
                                      Transform t,
                                      double level,
                                      std::uint32_t seed) noexcept
{
  std::uint64_t h = 0xcbf29ce484222325ULL;
  const auto mix = [&h](std::uint64_t v)
  {
    for (int i = 0; i < 8; ++i) {
      h ^= (v >> (8U * static_cast<unsigned>(i))) & 0xFFU;
      h *= 0x100000001b3ULL;
    }
  };
  for (const char c : name) {
    mix(static_cast<unsigned char>(c));
  }
  mix(static_cast<std::uint64_t>(t));
  mix(std::bit_cast<std::uint64_t>(level));
  mix(seed);
  return h;
}

/// a_ij *= 1 + sigma·u on every entry of `entries`.
void noise(std::vector<Entry>& entries, double sigma, std::mt19937_64& rng)
{
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (auto& e : entries) {
    e.value *= 1.0 + (sigma * u(rng));
  }
}

}  // namespace

std::string_view transform_name(Transform t) noexcept
{
  for (const auto& [v, name] : k_names) {
    if (v == t) {
      return name;
    }
  }
  return "unknown";
}

std::optional<Transform> parse_transform(std::string_view name) noexcept
{
  for (const auto& [v, n] : k_names) {
    if (n == name) {
      return v;
    }
  }
  return std::nullopt;
}

Matrix make_synthetic(const Matrix& base,
                      Transform t,
                      double level,
                      std::uint32_t seed,
                      double level_b)
{
  if (t == Transform::lsq_normal_lu || t == Transform::lsq_augmented_lu) {
    const bool normal = t == Transform::lsq_normal_lu;
    auto tall = make_tall(base, level, seed);
    Matrix m = normal ? normal_matrix(tall) : augmented_matrix(tall);
    m.name =
        std::format("{}~{}:{:g}:{}", base.name, transform_name(t), level, seed);
    m.tier = base.tier;
    m.family = "synthetic:" + base.family;
    m.variant = base.variant;
    m.base = base.name;
    m.transform = std::string(transform_name(t));
    m.level = level;
    m.seed = seed;
    m.lsq_route = normal ? "normal_lu" : "augmented_lu";
    if (!normal) {
      m.only_sets = {"threshold", "static_fallback"};
    }
    m.tall = std::move(tall);
    return m;
  }
  std::mt19937_64 rng(case_seed(base.name, t, level, seed));
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Matrix m;
  m.name =
      std::format("{}~{}:{:g}:{}", base.name, transform_name(t), level, seed);
  m.tier = base.tier;
  m.family = "synthetic:" + base.family;
  m.kind = base.kind;
  m.variant = base.variant;
  m.n = base.n;
  m.entries = base.entries;
  m.block_pivot_starts = base.block_pivot_starts;
  m.base = base.name;
  m.transform = std::string(transform_name(t));
  m.level = level;
  m.seed = seed;
  m.noise = base.noise;
  m.only_sets = base.only_sets;
  const auto n = static_cast<std::size_t>(base.n);
  std::uniform_int_distribution<gtlu::Index> any(0, std::max(0, base.n - 1));

  switch (t) {
    case Transform::rhs_noise:
      m.noise = {{0.0, level}};
      break;
    case Transform::values_rhs_noise:
      m.noise = {{level, level_b}};
      m.name = std::format("{}~{}:{:g},{:g}:{}",
                           base.name,
                           transform_name(t),
                           level,
                           level_b,
                           seed);
      break;
    case Transform::lsq_normal_lu:
    case Transform::lsq_augmented_lu:
      break;  // above
    case Transform::values_noise:
      noise(m.entries, level, rng);
      break;
    case Transform::drift: {
      auto walk = m.entries;
      for (int k = 0; k < k_drift_steps; ++k) {
        noise(walk, level, rng);
        Matrix step;
        step.name = std::format("{}#{}", m.name, k + 1);
        step.n = m.n;
        step.entries = walk;
        finish(step);
        m.sequence.push_back(std::move(step));
      }
      break;
    }
    case Transform::bad_scaling: {
      std::vector<double> r(n);
      std::vector<double> c(n);
      for (auto& v : r) {
        v = std::pow(10.0, level * u(rng));
      }
      for (auto& v : c) {
        v = std::pow(10.0, level * u(rng));
      }
      for (auto& e : m.entries) {
        e.value *= r[static_cast<std::size_t>(e.row)]
            * c[static_cast<std::size_t>(e.col)];
      }
      break;
    }
    case Transform::near_singular_col:
    case Transform::near_singular_row: {
      m.expect = "ill_conditioned";  // a reported failure is expected
      if (base.n < 2) {
        break;
      }
      const bool col = t == Transform::near_singular_col;
      const gtlu::Index j = any(rng);
      std::uniform_int_distribution<gtlu::Index> off(1, base.n - 1);
      const gtlu::Index k = (j + off(rng)) % base.n;
      std::vector<Entry> copies;
      for (auto& e : m.entries) {
        const auto line = col ? e.col : e.row;
        if (line == j) {
          e.value *= level;
        } else if (line == k) {
          copies.push_back(
              col ? Entry {.row = e.row, .col = j, .value = e.value}
                  : Entry {.row = j, .col = e.col, .value = e.value});
        }
      }
      m.entries.insert(m.entries.end(), copies.begin(), copies.end());
      break;
    }
    case Transform::pivot_hostile: {
      m.expect = "ill_conditioned";  // the static order may refuse it
      std::vector<char> hit(n, 0);
      const auto count = std::max<std::size_t>(1, n / 20);
      for (std::size_t i = 0; i < count; ++i) {
        hit[static_cast<std::size_t>(any(rng))] = 1;
      }
      for (auto& e : m.entries) {
        if (e.row == e.col && hit[static_cast<std::size_t>(e.row)] != 0) {
          e.value *= level;
        }
      }
      break;
    }
    case Transform::pattern_perturbation: {
      double mean = 0.0;
      for (const auto& e : m.entries) {
        mean += std::abs(e.value);
      }
      mean /= static_cast<double>(std::max<std::size_t>(1, m.entries.size()));
      const auto k = std::max<std::size_t>(
          1,
          static_cast<std::size_t>(
              std::llround(level * static_cast<double>(base.entries.size()))));
      for (std::size_t i = 0; i < k && base.n > 1; ++i) {
        const gtlu::Index r = any(rng);
        gtlu::Index c = any(rng);
        if (c == r) {
          c = (c + 1) % base.n;
        }
        m.entries.push_back(
            {.row = r, .col = c, .value = 1e-3 * mean * u(rng)});
      }
      break;
    }
  }
  finish(m);
  return m;
}

}  // namespace gtlu_bench
