// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      svd_mtx.hpp
 * @brief     A minimal Matrix Market reader for gtlu_svd_ref (real /
 *            integer, coordinate / array, general / symmetric /
 *            skew-symmetric; compressed through the matching `-dc` tool)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Format: R. F. Boisvert, R. Pozo and K. Remington, "The Matrix Market
 * exchange formats: initial design", NISTIR 5935 (1996).  `pattern`
 * matrices are refused: their values are made up by whoever loads
 * them (the bench loader), so the reference must come from that loader.
 */

#pragma once

#include <filesystem>
#include <string>
#include <variant>

#include "svd_cases.hpp"

namespace gtlu_svd
{

/// The matrix, or a one-line reason it was not read.
[[nodiscard]] std::variant<Sparse, std::string> read_mtx(
    const std::filesystem::path& p);

}  // namespace gtlu_svd
