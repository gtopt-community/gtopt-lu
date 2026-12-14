// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      index_type.hpp
 * @brief     The one integer index type of gtopt-lu (`gtlu::Index`)
 * @date      Thu Dec  3 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * std::int32_t, the width KLU / SuperLU / Eigen take: dimensions, CSC
 * offsets, row / column indices and pivot positions.  The same type as
 * gtopt's `gtopt::Index` (both alias std::int32_t), so a host passes its
 * own indices through unchanged.
 */

#pragma once

#include <cstdint>

namespace gtlu
{

/** @brief Index type for large-scale sparse matrices and arrays */
using Index = std::int32_t;

}  // namespace gtlu
