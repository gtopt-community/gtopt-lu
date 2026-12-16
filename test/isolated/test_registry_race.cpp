// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_registry_race.cpp
 * @brief     The backend registry under concurrency: the probe hook, the
 *            lazy probe and the lookups race each other
 *
 * The registry is process-wide and a backend keeps its first probe
 * answer, so this file is its own executable (gtlu_test_registry_race):
 * the main suite installs a probe of its own (test_external_backend.cpp).
 * Writers flip `set_external_backend_probe` between a probe and nullptr
 * while readers call `available_backends`, `is_available`,
 * `backend_info` and `analyze` on the external backends.  Invariants:
 * the probe runs at most once per backend, a backend once seen
 * available stays available, an available `klu` analyses and solves,
 * and after the race the answers are those of the probe.  Run it under
 * ThreadSanitizer (-DGTLU_SANITIZER=thread) for the data races.
 */

#include <array>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <string>
#include <thread>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>

namespace gtlu::registry_race_tests
{
namespace
{

// the probe is a plain function pointer: its call counts are globals
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::atomic<int> g_klu_calls {0};
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::atomic<int> g_superlu_calls {0};

/// The builtin kernels under the `klu` id: a valid external table.
const Symbolic::Ops& fake_klu()
{
  static const Symbolic::Ops ops = []
  {
    auto o = *detail::builtin_ops();
    o.backend = Backend::klu;
    o.license = "test";
    return o;
  }();
  return ops;
}

ExternalBackend race_probe(Backend b)
{
  if (b == Backend::klu) {
    ++g_klu_calls;
    return ExternalBackend {
        .ops = &fake_klu(),
        .info = BackendInfo {.location = "race table"},
    };
  }
  ++g_superlu_calls;
  return ExternalBackend {
      .info = BackendInfo {.note = "superlu: not in this test"},
  };
}

}  // namespace

TEST_CASE("registry: probe hook, lazy probe and lookups race")  // NOLINT
{
  const Pattern p {
      .n = 2,
      .col_ptr = {0, 2, 4},
      .row_idx = {0, 1, 0, 1},
  };
  const std::vector<double> a {4.0, 1.0, 2.0, 3.0};  // [[4, 2], [1, 3]]

  constexpr int writers = 4;
  constexpr int readers = 12;
  constexpr int rounds = 400;
  std::array<int, readers> regressions {};
  std::array<int, readers> solve_failures {};
  std::barrier start(writers + readers);
  {
    std::vector<std::jthread> pool;
    pool.reserve(static_cast<std::size_t>(writers) + readers);
    for (int w = 0; w < writers; ++w) {
      pool.emplace_back(
          [&, w]
          {
            start.arrive_and_wait();
            for (int r = 0; r < rounds; ++r) {
              set_external_backend_probe(((r + w) % 2) == 0 ? race_probe
                                                            : nullptr);
            }
          });
    }
    for (int t = 0; t < readers; ++t) {
      pool.emplace_back(
          [&, t]
          {
            const auto tt = static_cast<std::size_t>(t);
            bool seen_klu = false;
            start.arrive_and_wait();
            for (int r = 0; r < rounds; ++r) {
              bool klu = false;
              switch ((r + t) % 4) {
                case 0:
                  klu = is_available(Backend::klu);
                  (void)is_available(Backend::superlu);
                  break;
                case 1: {
                  const auto all = available_backends();
                  klu = all.size() == 4 && all[1].available;
                  break;
                }
                case 2:
                  klu = backend_info(Backend::klu).available;
                  (void)backend_info(Backend::superlu);
                  break;
                default: {
                  auto sym = analyze(Backend::klu, p);
                  klu = sym.has_value();
                  if (klu) {
                    Numeric num(sym.value_or(nullptr));
                    std::vector<double> x {6.0, 4.0};  // A [1, 1]
                    if (!num.factor(a) || !num.solve(x)
                        || std::abs(x[0] - 1.0) > 1e-12
                        || std::abs(x[1] - 1.0) > 1e-12)
                    {
                      ++solve_failures[tt];
                    }
                  }
                  break;
                }
              }
              if (seen_klu && !klu) {
                ++regressions[tt];  // available once, then not
              }
              seen_klu = seen_klu || klu;
            }
          });
    }
  }
  for (int t = 0; t < readers; ++t) {
    CAPTURE(t);
    CHECK(regressions[static_cast<std::size_t>(t)] == 0);
    CHECK(solve_failures[static_cast<std::size_t>(t)] == 0);
  }
  CHECK(g_klu_calls.load() <= 1);
  CHECK(g_superlu_calls.load() <= 1);

  // after the race: the probe installed, each backend has its answer,
  // and the probe ran exactly once for each
  set_external_backend_probe(race_probe);
  CHECK(is_available(Backend::klu));
  CHECK(backend_info(Backend::klu).location == "race table");
  CHECK_FALSE(is_available(Backend::superlu));
  CHECK(backend_info(Backend::superlu).note == "superlu: not in this test");
  CHECK(g_klu_calls.load() == 1);
  CHECK(g_superlu_calls.load() == 1);
}

}  // namespace gtlu::registry_race_tests
