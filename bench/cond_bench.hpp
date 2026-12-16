// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      cond_bench.hpp
 * @brief     The condition-estimator bench of gtlu_bench (`--cond`)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#pragma once

namespace gtlu_cond_bench
{
/// `gtlu_bench --cond <args>`: args after `--cond` (tier T0 | T1 | T2,
/// --reps N, --max-n N, --svd-max N, --verbose, Matrix Market files).
int cond_bench_main(int argc, char** argv);
}  // namespace gtlu_cond_bench
