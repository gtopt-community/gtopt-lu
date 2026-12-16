// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_internal.hpp
 * @brief     Helpers shared by the LU and the symmetric factorisations
 *            (private: not installed)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#pragma once

#include <string>

#include <gtlu/sparse_lu.hpp>

namespace gtlu::detail
{

/// The O(n + nnz) structural check of `analyze` (sparse_lu.cpp): what is
/// wrong with the CSC pattern `p`, or "" when it is well formed.
[[nodiscard]] std::string csc_pattern_defect(const Pattern& p);

}  // namespace gtlu::detail
