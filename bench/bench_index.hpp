// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      bench_index.hpp
 * @brief     The gtlu_bench suite index (docs/benchmarks.md, "Index")
 */

#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "support/matrix.hpp"

namespace gtlu_bench
{

/// The matrices of `index` (JSON, docs/benchmarks.md) up to `tier`
/// (cumulative: T1 = T0 + T1).  Entries whose file is missing are
/// skipped with a note in `skipped`.  Paths are relative to the index
/// directory; "${VAR}" expands an environment variable (an entry whose
/// variable is unset is skipped).
[[nodiscard]] std::vector<Matrix> load_index(const std::filesystem::path& index,
                                             const std::string& tier,
                                             std::vector<std::string>& skipped);

}  // namespace gtlu_bench
