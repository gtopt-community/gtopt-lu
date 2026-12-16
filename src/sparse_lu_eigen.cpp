// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_lu_eigen.cpp
 * @brief     Eigen SparseLU backend of the sparse LU layer
 * @date      Sun Nov 29 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Compiled in when configured with `-DGTLU_EIGEN=ON` (opt-in,
 * Eigen 3 header-only, MPL-2.0): a plugin would only wrap headers.  Eigen's
 * SparseLU keeps its column ordering inside the factorisation object,
 * so the shared `Symbolic` holds nothing and every `Numeric` runs
 * `analyzePattern` once on creation; `factor` and `refactor` both
 * re-pivot (`factorize`).  Built with EIGEN_DONT_PARALLELIZE: no
 * OpenMP, no global thread state.
 */

#include <gtlu/sparse_lu_backend.hpp>

#ifdef GTLU_HAS_EIGEN

#  define EIGEN_DONT_PARALLELIZE
#  include <algorithm>
#  include <cmath>
#  include <memory>
#  include <new>

#  include <Eigen/OrderingMethods>
#  include <Eigen/SparseCore>
#  include <Eigen/SparseLU>

namespace gtlu
{
namespace
{

using Mat = Eigen::SparseMatrix<double, Eigen::ColMajor, Index>;

/// SparseLU with read access to its fill counts and storage sizes.
class Lu : public Eigen::SparseLU<Mat, Eigen::COLAMDOrdering<Index>>
{
public:
  [[nodiscard]] std::size_t fill() const noexcept
  {
    return static_cast<std::size_t>(m_nnzL + m_nnzU);
  }
  /// The first pivot failing the relative test |u_jj| <= tol·s_j (s_j
  /// = max |a| over column j of the column-permuted A, the column the
  /// pivot came from) or non-finite, as a column of the caller's A; -1
  /// when every pivot passes.  SparseLU itself fails only on an exact
  /// zero, so a pivot of rounding size (a singular A) would factor "ok".
  /// The diagonal of U sits in the supernodal L store (as in Eigen's
  /// own absDeterminant).
  [[nodiscard]] Index tiny_pivot(double tol) const
  {
    for (Index j = 0; j < m_mat.cols(); ++j) {
      double s = 0.0;
      for (NCMatrix::InnerIterator it(m_mat, j); it; ++it) {
        s = std::max(s, std::abs(it.value()));
      }
      double d = 0.0;
      for (SCMatrix::InnerIterator it(m_Lstore, j); it; ++it) {
        if (it.index() == j) {
          d = it.value();
          break;
        }
      }
      if (!std::isfinite(d) || std::abs(d) <= tol * s) {
        for (Index i = 0; i < m_perm_c.indices().size(); ++i) {
          if (m_perm_c.indices()(i) == j) {
            return i;
          }
        }
        return j;
      }
    }
    return -1;
  }
  [[nodiscard]] std::size_t bytes() const noexcept
  {
    const auto& g = m_glu;
    return (sizeof(double)
            * static_cast<std::size_t>(g.lusup.size() + g.ucol.size()))
        + (sizeof(Index)
           * static_cast<std::size_t>(
               g.lsub.size() + g.usub.size() + g.xsup.size() + g.supno.size()
               + g.xlsub.size() + g.xlusup.size() + g.xusub.size()))
        + (sizeof(double) * static_cast<std::size_t>(m_mat.nonZeros()))
        + (sizeof(Index)
           * static_cast<std::size_t>(m_mat.nonZeros() + m_mat.outerSize()
                                      + m_perm_c.size() + m_perm_r.size()
                                      + m_etree.size()));
  }
};

struct Num
{
  Mat a;
  Lu lu;
  double tol {0.0};
};

Status analyze(const Pattern& /*p*/,
               const Options& /*o*/,
               void** out,
               Index* /*index*/) noexcept
{
  // nothing to share: the ordering lives in each Numeric's SparseLU
  *out = nullptr;
  return Status::ok;
}

void free_symbolic(void* /*s*/) noexcept {}

std::size_t symbolic_bytes(const void* /*s*/) noexcept
{
  return 0;
}

Status create(const Pattern& p,
              const Options& o,
              const void* /*s*/,
              void** out) noexcept
{
  try {
    auto num = std::make_unique<Num>();
    // col_ptr[n] == nnz (`analyze` checked the pattern): an Index, no
    // narrowing from the size_t row_idx.size()
    std::vector<double> zero(p.nnz(), 0.0);
    num->a = Eigen::Map<const Mat>(p.n,
                                   p.n,
                                   p.col_ptr.back(),
                                   p.col_ptr.data(),
                                   p.row_idx.data(),
                                   zero.data());
    num->a.makeCompressed();
    num->lu.setPivotThreshold(o.pivot_threshold);
    num->tol = o.pivot_tolerance;
    num->lu.analyzePattern(num->a);
    *out = num.release();
    return Status::ok;
  } catch (const std::bad_alloc&) {
    return Status::out_of_memory;
  } catch (...) {
    return Status::failed;
  }
}

Status factor(const void* /*s*/,
              void* np,
              const double* values,
              Index* index) noexcept
{
  auto& num = *static_cast<Num*>(np);
  try {
    std::copy_n(values, num.a.nonZeros(), num.a.valuePtr());
    num.lu.factorize(num.a);
  } catch (const std::bad_alloc&) {
    return Status::out_of_memory;
  } catch (...) {
    return Status::failed;
  }
  if (num.lu.info() != Eigen::Success) {
    *index = -1;
    return num.lu.info() == Eigen::NumericalIssue ? Status::singular
                                                  : Status::failed;
  }
  if (const auto k = num.lu.tiny_pivot(num.tol); k >= 0) {
    *index = k;
    return Status::tiny_pivot;
  }
  return Status::ok;
}

Status solve(const void* /*s*/, void* np, double* rhs) noexcept
{
  const auto& num = *static_cast<Num*>(np);
  try {
    Eigen::Map<Eigen::VectorXd> b(rhs, num.a.rows());
    b = num.lu.solve(b);
  } catch (...) {
    return Status::failed;
  }
  return Status::ok;
}

void free_numeric(void* np) noexcept
{
  const std::unique_ptr<Num> own {static_cast<Num*>(np)};
}

std::size_t numeric_bytes(const void* np) noexcept
{
  const auto& num = *static_cast<const Num*>(np);
  return sizeof(Num) + num.lu.bytes()
      + (sizeof(double) * static_cast<std::size_t>(num.a.nonZeros()))
      + (sizeof(Index)
         * static_cast<std::size_t>(num.a.nonZeros() + num.a.outerSize()));
}

std::size_t fill_nnz(const void* np) noexcept
{
  return static_cast<const Num*>(np)->lu.fill();
}

#  define GTLU_EIGEN_STR2(x) #x
#  define GTLU_EIGEN_STR(x) GTLU_EIGEN_STR2(x)

const char* eigen_lib_version() noexcept
{
  return GTLU_EIGEN_STR(EIGEN_WORLD_VERSION) "." GTLU_EIGEN_STR(
      EIGEN_MAJOR_VERSION) "." GTLU_EIGEN_STR(EIGEN_MINOR_VERSION);
}

constexpr Symbolic::Ops k_ops {
    .abi = k_backend_abi,
    .backend = Backend::eigen,
    .license = "MPL-2.0",
    .version = eigen_lib_version,
    .analyze = analyze,
    .free_symbolic = free_symbolic,
    .symbolic_bytes = symbolic_bytes,
    .create = create,
    .factor = factor,
    .refactor = factor,
    .solve = solve,
    .free_numeric = free_numeric,
    .numeric_bytes = numeric_bytes,
    .fill_nnz = fill_nnz,
};

}  // namespace

namespace detail
{
const Symbolic::Ops* eigen_ops() noexcept
{
  return &k_ops;
}
const char* eigen_version() noexcept
{
  return eigen_lib_version();
}
}  // namespace detail

}  // namespace gtlu

#else

namespace gtlu::detail
{
const Symbolic::Ops* eigen_ops() noexcept
{
  return nullptr;
}
const char* eigen_version() noexcept
{
  return "";
}
}  // namespace gtlu::detail

#endif
