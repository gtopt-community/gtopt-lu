// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_lu_backend.hpp
 * @brief     Backend function table of the sparse LU layer
 * @date      Sun Nov 29 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Every backend (builtin, Eigen compiled in, the external tables a host
 * loads itself: gtopt's KLU / SuperLU plugins) fills one
 * `Symbolic::Ops`.  The table uses the library's C++ types, so an
 * external backend is built against these headers; `abi` guards against
 * a stale one (the registry refuses a table whose `abi` differs).
 *
 * Contract for implementers: no global or static mutable state; the
 * symbolic object is never written after `analyze` (it is shared
 * read-only across threads); everything a factor / solve writes lives
 * in the numeric object; the entry points never throw.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

/// 2: `Ops::solve_transpose` appended (a v1 table, shorter, is refused
/// by the registry instead of read past its end).
inline constexpr std::uint32_t k_backend_abi = 2;

/// Every entry point takes the arguments of the table, whether the
/// backend needs them or not: an implementation leaves the ones it
/// ignores unnamed (`/*opts*/`) with a comment saying why.  `index`
/// receives a pivot position (LU row = column of the static order).
struct Symbolic::Ops
{
  std::uint32_t abi {k_backend_abi};
  Backend backend {Backend::builtin};
  const char* license {""};
  const char* (*version)() noexcept {nullptr};
  Status (*analyze)(const Pattern& pattern,
                    const Options& opts,
                    void** symbolic,
                    Index* index) noexcept {nullptr};
  void (*free_symbolic)(void* symbolic) noexcept {nullptr};
  std::size_t (*symbolic_bytes)(const void* symbolic) noexcept {nullptr};
  /// Allocate the numeric object and every workspace (no factor yet).
  Status (*create)(const Pattern& pattern,
                   const Options& opts,
                   const void* symbolic,
                   void** numeric) noexcept {nullptr};
  Status (*factor)(const void* symbolic,
                   void* numeric,
                   const double* values,
                   Index* index) noexcept {nullptr};
  Status (*refactor)(const void* symbolic,
                     void* numeric,
                     const double* values,
                     Index* index) noexcept {nullptr};
  Status (*solve)(const void* symbolic, void* numeric, double* rhs) noexcept {
      nullptr};
  void (*free_numeric)(void* numeric) noexcept {nullptr};
  std::size_t (*numeric_bytes)(const void* numeric) noexcept {nullptr};
  std::size_t (*fill_nnz)(const void* numeric) noexcept {nullptr};
  /// Solve A^T x = rhs in place on the factors of the last factor /
  /// refactor (no new factor; the permutations applied in reverse).
  /// nullptr: the backend has none (`Numeric::solve_transpose` returns
  /// `unavailable`).
  Status (*solve_transpose)(const void* symbolic,
                            void* numeric,
                            double* rhs) noexcept {nullptr};
};

namespace detail
{
/// The builtin backend's symbolic structure (sparse_lu.cpp).  Index
/// domains: a_ptr / l_ptr / u_ptr are indexed by LU row (n + 1 offsets);
/// a_col / l_col / u_col hold LU columns; a_pos holds the CSC slot of
/// each A entry.
struct BuiltinRows
{
  /// CSR view of A: row i = a_col / a_pos [a_ptr[i], a_ptr[i+1])
  IndexVector<Index> a_ptr, a_col, a_pos;
  /// row patterns of L (strictly lower) and U (strictly upper), sorted
  IndexVector<Index> l_ptr, l_col, u_ptr, u_col;
};
/// The builtin analysis of a valid pattern into `s`.  `fill_limit`
/// bounds nnz(L) and nnz(U) (INT32_MAX in `analyze`, where the offsets
/// must stay an Index; smaller in the tests, to reach the overflow path
/// without 2^31 entries).  ok; singular / out_of_memory with `index` the
/// row; failed on any other exception.  `block_starts` (validated by
/// the caller: increasing, disjoint pairs (k, k+1) inside [0, n)): row i
/// that reaches k or k+1 of a pair before i reaches both, so a 2x2
/// block pivot finds its multipliers' slots (`Options::
/// block_pivot_starts`); empty: the scalar structure of before.
[[nodiscard]] Status builtin_rows(
    const Pattern& p,
    Index fill_limit,
    BuiltinRows& s,
    Index& index,
    std::span<const Index> block_starts = {}) noexcept;
/// The column pre-order of `Pivoting::threshold` (sparse_lu_pivoting.cpp).
struct ColumnOrder
{
  IndexVector<Index> q {};  ///< pivot position k -> column of A
  IndexVector<Index> prefer {};  ///< k -> preferred pivot row, -1 none
  Index blocks {0};  ///< BTF diagonal blocks (natural: 1)
  Index largest_block {0};
};
/// `natural`: q = identity, the diagonal preferred.  `btf`: a maximum
/// transversal (augmenting paths, Duff's MC21 with a cheap-assignment
/// look-ahead) and Tarjan's strongly connected components of the matched
/// graph, ordered upper block triangular, the matched row preferred.
/// `singular` with `index` an unmatched column when the pattern is
/// structurally singular.  `btf_md` adds the minimum-degree order inside
/// the blocks, `btf_amd` the approximate minimum-degree order.  O(n + nnz) for
/// natural; the transversal is O(n · nnz) worst case, near O(nnz) in practice.
[[nodiscard]] Status column_order(const Pattern& p,
                                  Ordering ordering,
                                  ColumnOrder& out,
                                  Index& index) noexcept;
/// The approximate minimum-degree elimination order of a symmetric graph
/// (`adj`: sorted neighbours, no self loop), sparse_lu_pivoting.cpp.
[[nodiscard]] std::vector<Index> amd_graph_order(
    std::vector<std::vector<Index>> adj);
/// Row / column power-of-two max scaling (`Scaling::max`) of A =
/// `values`: r_i = 2^-e with max_j |a_ij| in [2^(e-1), 2^e), then c_j
/// likewise on R A.  Empty / non-finite rows or columns get 1 (the pivot
/// tests see the NaN / Inf).  r and c have n entries.
void equilibrate(const Pattern& p,
                 const double* values,
                 double* r,
                 double* c) noexcept;
/// The workspace and the result of one `Pivoting::threshold` factor.
struct ThresholdLu
{
  /// pivot position k -> the row of A pivoted there (P)
  IndexVector<Index> prow {};
  /// Gilbert–Peierls column storage (L unit lower: rows of A; U strictly
  /// upper: pivot positions) and the per-column workspace
  IndexVector<Index> pinv {}, lp {}, li {}, up {}, ui {}, mark {}, stack {},
      pstack {}, reach {};
  IndexVector<double> lx {}, ux {}, x {};
  /// `ThresholdParams::row_test`: max_j |c_ij| per row of A, by row
  IndexVector<double> rmax {};
  /// growth (as `NumericStats`), off-preferred pivots of the last factor
  double growth {-1.0};
  double row_growth {-1.0};
  Index row_growth_row {-1};
  Index growth_row {0};  ///< pivot position of max|U|
  Index off_preferred {0};
};
/// Roundoff floor of every builtin pivot test, whatever
/// `Options::pivot_tolerance` and `pivot_mode` are: a pivot with
/// |d| <= k_pivot_roundoff · s, s the magnitude its test reads (the
/// largest entry of its row, or its column, of A and of U), is noise
/// left by cancellation, not a pivot, and fails (`tiny_pivot`, or
/// `singular` when exactly 0).  c · eps with c = 1e3 (2.2e-13).  The
/// tolerance then only adds to it: `pivot_tolerance = 0` means "no
/// tolerance above roundoff".  Before, 0 accepted a roundoff pivot and
/// factored the rest of the matrix on multipliers of about 1e16.
inline constexpr double k_pivot_roundoff =
    1e3 * std::numeric_limits<double>::epsilon();

/// What `threshold_factor` judges a pivot by.
struct ThresholdParams
{
  double u {0.001};  ///< `Options::pivot_threshold`, in (0, 1]
  double tol {1e-12};  ///< `Options::pivot_tolerance`
  bool relative {true};  ///< `PivotMode::relative`: column-relative test
  /// `Options::threshold_row_test` (with `relative`): the pivot judged
  /// against the largest |entry| of its row of the (scaled) A
  bool row_test {false};
};
/// Threshold partial pivoting of C = P (R A Cs) Q, Q = `order.q`
/// (Gilbert–Peierls: per column a sparse triangular solve on the
/// reach of its pattern, then the pivot by the threshold rule), into
/// the static row layout of the builtin kernel: `rows` (a_pos the CSC
/// slots of A, so a refactor reads the caller's values), and the values
/// `l` (unit lower, by rows), `u` (strictly upper, by rows), `d`.  `r` /
/// `c`: the scaling (nullptr: none), indexed by row / column of A.
/// ok, or singular / tiny_pivot / out_of_memory with `index` the pivot
/// position (the caller maps it to `order.q`).  Allocates on the first
/// call and when the fill grows.
[[nodiscard]] Status threshold_factor(const Pattern& p,
                                      const ColumnOrder& order,
                                      const double* values,
                                      const double* r,
                                      const double* c,
                                      const ThresholdParams& prm,
                                      ThresholdLu& w,
                                      BuiltinRows& rows,
                                      IndexVector<double>& l,
                                      IndexVector<double>& u,
                                      IndexVector<double>& d,
                                      Index& index) noexcept;
/// A read-only view of the builtin factors of one `Numeric`, for the
/// kernels that solve with them outside the backend table (the
/// multi-right-hand-side and low-rank update solves, multi_rhs.cpp):
/// P R A C Q = L (D + U), L unit lower and U strictly upper, both by rows
/// in pivot order.  A solve of A x = b is y_k = rs_k b_{prow_k}, then
/// L (D + U) z = y, then x_{q_k} = cs_k z_k.  Valid until the next
/// factor / refactor of that Numeric (the arrays may be reallocated).
struct FactorView
{
  Index n {0};
  const Index* l_ptr {nullptr};  ///< row k of L: [l_ptr[k], l_ptr[k+1])
  const Index* l_col {nullptr};
  const Index* u_ptr {nullptr};  ///< row k of U
  const Index* u_col {nullptr};
  const double* l {nullptr};
  const double* u {nullptr};
  const double* d {nullptr};
  const Index* prow {nullptr};  ///< pivot k -> row of A; nullptr: k
  const Index* q {nullptr};  ///< pivot k -> column of A; nullptr: k
  const double* rs {nullptr};  ///< row scale by pivot; nullptr: 1
  const double* cs {nullptr};  ///< column scale by pivot; nullptr: 1
  /// 2x2 block pivots in the last factor: the scalar view above does not
  /// describe the factors (the multi-RHS kernels refuse it)
  bool block_pivots {false};
};
/// The view of `numeric` (a builtin numeric handle of `sym`, factored):
/// true and `out` filled, or false (another backend, no handle).
[[nodiscard]] bool builtin_factor_view(const Symbolic& sym,
                                       const void* numeric,
                                       FactorView& out) noexcept;
/// The builtin backend's table (sparse_lu.cpp).
[[nodiscard]] const Symbolic::Ops* builtin_ops() noexcept;
/// Eigen's table, or nullptr when built without Eigen.
[[nodiscard]] const Symbolic::Ops* eigen_ops() noexcept;
[[nodiscard]] const char* eigen_version() noexcept;
}  // namespace detail

}  // namespace gtlu
