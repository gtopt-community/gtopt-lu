// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_external_backend.cpp
 * @brief     The host's external backend tables (set_external_backend_probe)
 *
 * A host (gtopt) loads KLU / SuperLU itself and hands their tables over
 * through `set_external_backend_probe`.  The probe is process-wide and a
 * backend keeps its first answer, so this file drives both external
 * slots once: `klu` gets a valid table (the builtin kernels relabelled),
 * `superlu` a stale-ABI table that the registry must refuse.
 */

#include <atomic>
#include <string>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>

namespace gtlu::external_tests
{
namespace
{

// the probe is a plain function pointer: its call counts are globals
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::atomic<int> g_klu_calls {0};
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::atomic<int> g_superlu_calls {0};

/// The options a pivoting backend runs the builtin kernels with: the
/// other tests treat `klu` as a pivoting backend once it is available.
Options pivoting(const Options& opts)
{
  auto o = opts;
  o.pivoting = Pivoting::threshold;
  o.threshold_u = opts.pivot_threshold;
  o.pivot_perturbation = false;
  o.block_pivot_starts.clear();
  o.threshold_fallback = false;
  return o;
}

Status fake_analyze(const Pattern& pattern,
                    const Options& opts,
                    void** symbolic,
                    Index* index) noexcept
{
  try {
    return detail::builtin_ops()->analyze(
        pattern, pivoting(opts), symbolic, index);
  } catch (...) {
    return Status::out_of_memory;
  }
}

Status fake_create(const Pattern& pattern,
                   const Options& opts,
                   const void* symbolic,
                   void** numeric) noexcept
{
  try {
    return detail::builtin_ops()->create(
        pattern, pivoting(opts), symbolic, numeric);
  } catch (...) {
    return Status::out_of_memory;
  }
}

/// The builtin table under the `klu` id, threshold pivoting: a valid
/// external table.
Symbolic::Ops make_fake_klu()
{
  auto ops = *detail::builtin_ops();
  ops.backend = Backend::klu;
  ops.license = "test";
  ops.analyze = fake_analyze;
  ops.create = fake_create;
  return ops;
}

/// A table of an older ABI: refused.
Symbolic::Ops make_stale_superlu()
{
  auto ops = *detail::builtin_ops();
  ops.backend = Backend::superlu;
  ops.abi = k_backend_abi - 1;
  return ops;
}

/// Built on first use (a table must outlive every Symbolic using it).
const Symbolic::Ops& fake_klu()
{
  static const Symbolic::Ops ops = make_fake_klu();
  return ops;
}

const Symbolic::Ops& stale_superlu()
{
  static const Symbolic::Ops ops = make_stale_superlu();
  return ops;
}

ExternalBackend test_probe(Backend b)
{
  if (b == Backend::klu) {
    ++g_klu_calls;
    return ExternalBackend {
        .ops = &fake_klu(),
        .info =
            BackendInfo {
                .license = "test licence",
                .location = "test table",
            },
    };
  }
  ++g_superlu_calls;
  return ExternalBackend {
      .ops = &stale_superlu(),
  };
}

}  // namespace

TEST_CASE("gtlu: external backends come from the host's probe")  // NOLINT
{
  const Pattern p {
      .n = 2,
      .col_ptr = {0, 2, 4},
      .row_idx = {0, 1, 0, 1},
  };
  const std::vector<double> a {4.0, 1.0, 2.0, 3.0};  // [[4, 2], [1, 3]]

  // Before a probe (unless another test installed one): no external
  // backend, and nothing is cached against a later probe.
  if (g_klu_calls == 0 && !is_available(Backend::klu)) {
    const auto info = backend_info(Backend::klu);
    CHECK_FALSE(info.available);
    CHECK(info.note.contains("set_external_backend_probe"));
    const auto sym = analyze(Backend::klu, p);
    REQUIRE_FALSE(sym.has_value());
    CHECK(sym.error().status == Status::unavailable);
  }

  set_external_backend_probe(test_probe);

  SUBCASE("a valid table is used, the probe asked once")
  {
    REQUIRE(is_available(Backend::klu));
    const auto info = backend_info(Backend::klu);
    CHECK(info.available);
    CHECK(info.backend == Backend::klu);
    CHECK(info.location == "test table");
    CHECK(info.license == "test licence");
    CHECK(info.version == GTLU_VERSION);  // from the table's version()
    auto sym = analyze(Backend::klu, p);
    REQUIRE(sym.has_value());
    Numeric num(sym.value_or(nullptr));
    REQUIRE(num.factor(a).has_value());
    std::vector<double> x {6.0, 4.0};  // A [1, 1] = [6, 4]
    REQUIRE(num.solve(x).has_value());
    CHECK(x[0] == doctest::Approx(1.0));
    CHECK(x[1] == doctest::Approx(1.0));
    CHECK(g_klu_calls == 1);
    (void)available_backends();
    CHECK(g_klu_calls == 1);
  }

  SUBCASE("a stale-ABI table is refused with a note")
  {
    CHECK_FALSE(is_available(Backend::superlu));
    const auto info = backend_info(Backend::superlu);
    CHECK_FALSE(info.available);
    CHECK(info.note.contains("refused"));
    CHECK_FALSE(info.license.empty());  // the registry's default
    const auto sym = analyze(Backend::superlu, p);
    REQUIRE_FALSE(sym.has_value());
    CHECK(sym.error().status == Status::unavailable);
    CHECK(g_superlu_calls == 1);
  }

  SUBCASE("a backend keeps its first answer")
  {
    (void)is_available(Backend::klu);
    (void)is_available(Backend::superlu);
    set_external_backend_probe(nullptr);
    CHECK(is_available(Backend::klu));
    CHECK_FALSE(is_available(Backend::superlu));
    set_external_backend_probe(test_probe);
    (void)available_backends();
    CHECK(g_klu_calls == 1);
    CHECK(g_superlu_calls == 1);
  }

  SUBCASE("the builtin and an unknown id never reach the probe")
  {
    CHECK(is_available(Backend::builtin));
    const auto unknown = static_cast<Backend>(200);
    CHECK_FALSE(is_available(unknown));
    CHECK(backend_info(unknown).note == "unknown backend");
  }
}

TEST_CASE("gtlu: version")  // NOLINT
{
  CHECK(version() == GTLU_VERSION);
  CHECK(backend_info(Backend::builtin).version
        == std::string("gtopt-lu ") + GTLU_VERSION);
}

}  // namespace gtlu::external_tests
