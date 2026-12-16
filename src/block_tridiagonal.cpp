// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      block_tridiagonal.cpp
 * @brief     Block Thomas, block cyclic reduction and sparse-block
 *            Thomas (see block_tridiagonal.hpp for the literature)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Written for gtopt-lu from the cited papers and textbooks; no code is
 * taken from another solver.
 */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <utility>
#include <vector>

#include <gtlu/block_tridiagonal.hpp>

#include "dense_block_kernels.hpp"

namespace gtlu
{

namespace
{

using namespace detail::dense;

[[nodiscard]] std::size_t uz(Index i)
{
  return static_cast<std::size_t>(i);
}

[[nodiscard]] Error err(Status st, std::string msg, Index col = -1)
{
  Error e;
  e.status = st;
  if (col >= 0) {
    e.col = MaybeIdx<LuColTag> {LuCol {col}};
  }
  e.message = std::move(msg);
  return e;
}

/// block of each scalar, or empty when the partition does not fit n
[[nodiscard]] std::vector<Index> block_of(Index n, std::span<const Index> part)
{
  std::vector<Index> b;
  if (part.size() < 2 || part.front() != 0 || part.back() != n) {
    return b;
  }
  b.assign(uz(n), 0);
  for (std::size_t k = 0; k + 1 < part.size(); ++k) {
    if (part[k + 1] <= part[k]) {
      return {};
    }
    for (Index v = part[k]; v < part[k + 1]; ++v) {
      b[uz(v)] = static_cast<Index>(k);
    }
  }
  return b;
}

/// A fork-join pool with persistent workers: `run(count, fn, ctx)`
/// splits [0, count) in `threads` contiguous chunks, the caller's
/// thread taking the first; no allocation per run.
class ForkJoin
{
public:
  using Fn = void (*)(void* ctx, Index begin, Index end);

  explicit ForkJoin(int threads)
      : m_threads_(std::max(1, threads))
  {
    for (int w = 1; w < m_threads_; ++w) {
      m_workers_.emplace_back([this, w](const std::stop_token& st)
                              { loop(st, w); });
    }
  }
  ForkJoin(const ForkJoin&) = delete;
  ForkJoin& operator=(const ForkJoin&) = delete;
  ForkJoin(ForkJoin&&) = delete;
  ForkJoin& operator=(ForkJoin&&) = delete;
  ~ForkJoin()
  {
    for (auto& t : m_workers_) {
      t.request_stop();
    }
    {
      const std::scoped_lock lock(m_mutex_);
      ++m_generation_;
    }
    m_go_.notify_all();
  }

  [[nodiscard]] int threads() const noexcept { return m_threads_; }

  void run(Index count, Fn fn, void* ctx)
  {
    if (m_threads_ == 1 || count < 2) {
      fn(ctx, 0, count);
      return;
    }
    {
      const std::scoped_lock lock(m_mutex_);
      m_fn_ = fn;
      m_ctx_ = ctx;
      m_count_ = count;
      m_pending_ = m_threads_ - 1;
      ++m_generation_;
    }
    m_go_.notify_all();
    const auto [b, e] = chunk(0);
    fn(ctx, b, e);
    std::unique_lock lock(m_mutex_);
    m_done_.wait(lock, [this] { return m_pending_ == 0; });
  }

private:
  [[nodiscard]] std::pair<Index, Index> chunk(int w) const noexcept
  {
    const std::int64_t c = m_count_;
    const auto lo = static_cast<Index>((c * w) / m_threads_);
    const auto hi = static_cast<Index>((c * (w + 1)) / m_threads_);
    return {lo, hi};
  }

  void loop(const std::stop_token& st, int w)
  {
    std::uint64_t seen = 0;
    while (true) {
      std::unique_lock lock(m_mutex_);
      m_go_.wait(lock, [&] { return m_generation_ != seen; });
      seen = m_generation_;
      if (st.stop_requested()) {
        return;
      }
      const Fn fn = m_fn_;
      void* ctx = m_ctx_;
      const auto [b, e] = chunk(w);
      lock.unlock();
      fn(ctx, b, e);
      lock.lock();
      if (--m_pending_ == 0) {
        m_done_.notify_one();
      }
    }
  }

  int m_threads_;
  std::mutex m_mutex_;
  std::condition_variable m_go_;
  std::condition_variable m_done_;
  std::uint64_t m_generation_ {0};
  int m_pending_ {0};
  Fn m_fn_ {nullptr};
  void* m_ctx_ {nullptr};
  Index m_count_ {0};
  std::vector<std::jthread> m_workers_;  // last: joined first
};

/// The general sparse LU used as the fallback.
struct Fallback
{
  SymbolicPtr sym {};
  std::unique_ptr<Numeric> num {};

  [[nodiscard]] Status init(const Pattern& p)
  {
    Options o;
    o.pivoting = Pivoting::threshold;
    o.ordering = Ordering::btf_md;
    auto s = gtlu::analyze(Backend::builtin, p, o);
    if (!s) {
      return s.error().status;
    }
    sym = *s;
    num = std::make_unique<Numeric>(sym);
    return Status::ok;
  }
};

}  // namespace

bool is_block_tridiagonal(const Pattern& p, std::span<const Index> partition)
{
  const auto blk = block_of(p.n, partition);
  if (blk.empty() || p.col_ptr.size() != p.n + 1) {
    return false;
  }
  for (Index j = 0; j < p.n; ++j) {
    for (Index e = p.col_ptr[j]; e < p.col_ptr[j + 1]; ++e) {
      const Index d = blk[uz(p.row_idx[e])] - blk[uz(j)];
      if (d < -1 || d > 1) {
        return false;
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------
// dense blocks: Thomas and cyclic reduction
// ---------------------------------------------------------------------

struct BlockTridiagonal::Impl
{
  TridiagonalOptions opts {};
  Pattern pattern {};
  std::vector<Index> part {};
  Index nb {0};
  Index n {0};
  Index b_max {0};
  /// the blocks of A: D_k, L_k (m_k x m_{k−1}), U_k (m_k x m_{k+1}),
  /// row-major, at d_at / l_at / u_at; `dst[e]` = where CSC slot e goes
  std::vector<double> a {};
  std::vector<std::size_t> d_at {}, l_at {}, u_at {};
  std::vector<std::size_t> dst {};
  /// row scales of A (per scalar row: max |a_rj|)
  std::vector<double> rscale {};
  /// Thomas: S_k^-1 and G_k = S_k^-1 U_k
  std::vector<double> sinv {}, g {};
  /// scratch: one S block, its dense workspace, one block vector
  std::vector<double> s {}, xw {}, tmp {}, scw {};
  std::vector<Index> perm {};
  /// cyclic reduction (uniform b): per level the active blocks (L, D, U)
  /// of the level, the inverses of the eliminated ones, α / γ of the
  /// kept ones, and the level's rhs / solution vectors
  struct Level
  {
    Index m {0};  ///< active block rows
    std::vector<double> l {}, d {}, u {};  ///< m blocks each
    std::vector<double> inv {};  ///< (m + 1) / 2 eliminated inverses
    std::vector<double> alpha {}, gamma {};  ///< m / 2 kept
    std::vector<double> r {}, x {};  ///< m · b
    std::vector<double> scale {};  ///< m · b row scales
    /// per worker: dense workspaces of `factor_inverse` and a block
    std::vector<double> work {};
    std::vector<Index> iwork {};
  };
  std::vector<Level> levels {};
  std::unique_ptr<ForkJoin> pool {};
  /// the first failure inside a parallel level (block, status)
  std::atomic<Index> fail_block {-1};
  std::atomic<int> fail_status {0};
  Fallback fb {};
  bool use_fallback {false};
  TridiagonalStats stats {};

  [[nodiscard]] Index sz(Index k) const noexcept
  {
    return part[uz(k) + 1] - part[uz(k)];
  }
};

BlockTridiagonal::BlockTridiagonal(std::unique_ptr<Impl> impl) noexcept
    : m_impl_(std::move(impl))
{
}

BlockTridiagonal::~BlockTridiagonal() = default;

const TridiagonalStats& BlockTridiagonal::stats() const noexcept
{
  return m_impl_->stats;
}

Expected<std::unique_ptr<BlockTridiagonal>> BlockTridiagonal::analyze(
    const Pattern& p,
    std::vector<Index> partition,
    const TridiagonalOptions& opts)
{
  if (!is_block_tridiagonal(p, partition)) {
    return std::unexpected(
        err(Status::invalid,
            "block tridiagonal: the pattern has entries outside "
            "the three block diagonals of the partition"));
  }
  auto im = std::make_unique<Impl>();
  Impl& m = *im;
  m.opts = opts;
  m.pattern = p;
  m.part = std::move(partition);
  m.n = p.n;
  m.nb = static_cast<Index>(m.part.size()) - 1;
  const auto blk = block_of(p.n, m.part);
  for (Index k = 0; k < m.nb; ++k) {
    m.b_max = std::max(m.b_max, m.sz(k));
  }
  if (opts.method == TridiagonalMethod::cyclic_reduction) {
    for (Index k = 0; k < m.nb; ++k) {
      if (m.sz(k) != m.sz(0)) {
        return std::unexpected(
            err(Status::invalid, "cyclic reduction needs uniform blocks"));
      }
    }
  }
  // block storage
  std::size_t at = 0;
  m.d_at.resize(uz(m.nb));
  m.l_at.resize(uz(m.nb));
  m.u_at.resize(uz(m.nb));
  for (Index k = 0; k < m.nb; ++k) {
    const auto mk = uz(m.sz(k));
    m.d_at[uz(k)] = at;
    at += mk * mk;
    m.l_at[uz(k)] = at;
    at += k > 0 ? mk * uz(m.sz(k - 1)) : 0;
    m.u_at[uz(k)] = at;
    at += k + 1 < m.nb ? mk * uz(m.sz(k + 1)) : 0;
  }
  m.a.assign(at, 0.0);
  m.dst.resize(uz(p.nnz()));
  for (Index j = 0; j < p.n; ++j) {
    const Index jb = blk[uz(j)];
    for (Index e = p.col_ptr[j]; e < p.col_ptr[j + 1]; ++e) {
      const Index i = p.row_idx[e];
      const Index ib = blk[uz(i)];
      const auto r = uz(i - m.part[uz(ib)]);
      const auto c = uz(j - m.part[uz(jb)]);
      const auto cols = uz(m.sz(jb));
      std::size_t base = m.u_at[uz(ib)];
      if (jb == ib) {
        base = m.d_at[uz(ib)];
      } else if (jb < ib) {
        base = m.l_at[uz(ib)];
      }
      m.dst[uz(e)] = base + (r * cols) + c;
    }
  }
  m.rscale.assign(uz(p.n), 0.0);
  const auto bm = uz(m.b_max);
  m.s.assign(bm * bm, 0.0);
  m.xw.assign(bm, 0.0);
  m.tmp.assign(bm, 0.0);
  m.scw.assign(bm, 0.0);
  m.perm.assign(bm, 0);
  if (opts.method == TridiagonalMethod::thomas) {
    std::size_t sat = 0;
    std::size_t gat = 0;
    for (Index k = 0; k < m.nb; ++k) {
      sat += uz(m.sz(k)) * uz(m.sz(k));
      gat += k + 1 < m.nb ? uz(m.sz(k)) * uz(m.sz(k + 1)) : 0;
    }
    m.sinv.assign(sat, 0.0);
    m.g.assign(gat, 0.0);
  } else {
    const auto b = uz(m.sz(0));
    const int threads = std::max(1, opts.threads);
    Index active = m.nb;
    while (active > 0) {
      Impl::Level lv;
      lv.m = active;
      const auto ma = uz(active);
      lv.l.assign(ma * b * b, 0.0);
      lv.d.assign(ma * b * b, 0.0);
      lv.u.assign(ma * b * b, 0.0);
      lv.inv.assign(((ma + 1) / 2) * b * b, 0.0);
      lv.alpha.assign((ma / 2) * b * b, 0.0);
      lv.gamma.assign((ma / 2) * b * b, 0.0);
      lv.r.assign(ma * b, 0.0);
      lv.x.assign(ma * b, 0.0);
      lv.scale.assign(ma * b, 0.0);
      lv.work.assign(uz(threads) * ((b * b) + (3 * b)), 0.0);
      lv.iwork.assign(uz(threads) * b, 0);
      m.levels.push_back(std::move(lv));
      active /= 2;
    }
    m.pool = std::make_unique<ForkJoin>(threads);
  }
  if (opts.fallback) {
    if (const auto st = m.fb.init(p); st != Status::ok) {
      return std::unexpected(
          err(st,
              "block tridiagonal: the fallback sparse LU failed to "
              "analyse the pattern"));
    }
  }
  return std::unique_ptr<BlockTridiagonal>(new BlockTridiagonal(std::move(im)));
}

namespace
{

/// Thomas: S_k = D_k − L_k G_{k−1}, its inverse, G_k = S_k^-1 U_k.
Status thomas_factor(BlockTridiagonal::Impl& m, Index& bad)
{
  auto& st = m.stats;
  double d_max = 0.0;
  double s_max = 0.0;
  double cmax = 0.0;
  double rho = 0.0;
  std::size_t sat = 0;
  std::size_t gat = 0;
  std::size_t gprev = 0;
  for (Index k = 0; k < m.nb; ++k) {
    const Index mk = m.sz(k);
    const double* d = m.a.data() + m.d_at[uz(k)];
    double* s = m.s.data();
    std::copy(d, d + (static_cast<std::ptrdiff_t>(mk) * mk), s);
    for (Index e = 0; e < mk * mk; ++e) {
      d_max = std::max(d_max, std::abs(d[e]));
    }
    double norm_lu = 0.0;
    if (k > 0) {
      const Index mp = m.sz(k - 1);
      const double* l = m.a.data() + m.l_at[uz(k)];
      gemm_sub<0, 0, 0>(s, l, m.g.data() + gprev, mk, mp, mk);
      norm_lu += norm_inf(l, mk, mp);
    }
    if (k + 1 < m.nb) {
      norm_lu += norm_inf(m.a.data() + m.u_at[uz(k)], mk, m.sz(k + 1));
    }
    for (Index e = 0; e < mk * mk; ++e) {
      s_max = std::max(s_max, std::abs(s[e]));
    }
    double* inv = m.sinv.data() + sat;
    const DenseWork<double> ws {
        .perm = m.perm.data(), .sc = m.scw.data(), .x = m.xw.data()};
    const auto r = factor_inverse<0>(s,
                                     inv,
                                     m.rscale.data() + m.part[uz(k)],
                                     m.opts.pivot_tolerance,
                                     /*relative=*/true,
                                     ws,
                                     mk);
    if (r.status != Status::ok) {
      bad = k;
      return r.status;
    }
    cmax = std::max(cmax, r.cond);
    rho = std::max(rho, r.inv_norm_inf * norm_lu);
    st.max_block_cond = cmax;
    st.max_dominance = rho;
    st.growth = d_max > 0.0 ? s_max / d_max : -1.0;
    if (r.cond > m.opts.cond_limit) {
      bad = k;
      return Status::tiny_pivot;
    }
    if (m.opts.growth_limit > 0.0 && s_max > m.opts.growth_limit * d_max) {
      bad = k;
      return Status::growth;
    }
    if (k + 1 < m.nb) {
      const Index mn = m.sz(k + 1);
      gemm_set<0, 0, 0>(
          m.g.data() + gat, inv, m.a.data() + m.u_at[uz(k)], mk, mk, mn);
      gprev = gat;
      gat += uz(mk) * uz(mn);
    }
    sat += uz(mk) * uz(mk);
  }
  return Status::ok;
}

void thomas_solve(BlockTridiagonal::Impl& m, double* x)
{
  // forward: y_k = S_k^-1 (r_k − L_k y_{k−1})
  std::size_t sat = 0;
  for (Index k = 0; k < m.nb; ++k) {
    const Index mk = m.sz(k);
    double* xk = x + m.part[uz(k)];
    if (k > 0) {
      gemv_sub<0, 0>(xk,
                     m.a.data() + m.l_at[uz(k)],
                     x + m.part[uz(k) - 1],
                     mk,
                     m.sz(k - 1));
    }
    gemv_inplace<0>(xk, m.sinv.data() + sat, m.tmp.data(), mk);
    sat += uz(mk) * uz(mk);
  }
  // backward: x_k = y_k − G_k x_{k+1}
  std::size_t gat = m.g.size();
  for (Index k = m.nb - 1; k-- > 0;) {
    const Index mk = m.sz(k);
    const Index mn = m.sz(k + 1);
    gat -= uz(mk) * uz(mn);
    gemv_sub<0, 0>(
        x + m.part[uz(k)], m.g.data() + gat, x + m.part[uz(k) + 1], mk, mn);
  }
}

// ---- cyclic reduction ----

struct CrCtx
{
  BlockTridiagonal::Impl* m;
  std::size_t level;
};

/// eliminated rows p = 2i of a level: their inverses
void cr_invert(void* vctx, Index begin, Index end)
{
  const auto& c = *static_cast<CrCtx*>(vctx);
  auto& m = *c.m;
  auto& lv = m.levels[c.level];
  const Index b = m.sz(0);
  const auto bb = uz(b * b);
  // a per-call workspace slice: the chunk index of this call
  const int threads = m.pool->threads();
  const Index ne = (lv.m + 1) / 2;
  Index w = 0;
  for (int t = 0; t < threads; ++t) {
    if (begin == static_cast<Index>((std::int64_t {ne} * t) / threads)) {
      w = t;
      break;
    }
  }
  double* work = lv.work.data() + (uz(w) * (bb + (3 * uz(b))));
  const DenseWork<double> ws {.perm = lv.iwork.data() + (uz(w) * uz(b)),
                              .sc = work + bb,
                              .x = work + bb + uz(b)};
  for (Index i = begin; i < end; ++i) {
    const Index p = 2 * i;
    std::copy(
        lv.d.data() + (uz(p) * bb), lv.d.data() + (uz(p) * bb) + bb, work);
    const auto r = factor_inverse<0>(work,
                                     lv.inv.data() + (uz(i) * bb),
                                     lv.scale.data() + (uz(p) * uz(b)),
                                     m.opts.pivot_tolerance,
                                     /*relative=*/true,
                                     ws,
                                     b);
    Status st = r.status;
    if (st == Status::ok && r.cond > m.opts.cond_limit) {
      st = Status::tiny_pivot;
    }
    if (st != Status::ok) {
      Index expected = -1;
      if (m.fail_block.compare_exchange_strong(expected, p)) {
        m.fail_status.store(static_cast<int>(st));
      }
    }
  }
}

/// kept rows p = 2q + 1: α, γ and the next level's blocks
void cr_reduce(void* vctx, Index begin, Index end)
{
  const auto& c = *static_cast<CrCtx*>(vctx);
  auto& m = *c.m;
  auto& lv = m.levels[c.level];
  auto& nx = m.levels[c.level + 1];
  const Index b = m.sz(0);
  const auto bb = uz(b * b);
  for (Index q = begin; q < end; ++q) {
    const Index p = (2 * q) + 1;
    double* alpha = lv.alpha.data() + (uz(q) * bb);
    double* gamma = lv.gamma.data() + (uz(q) * bb);
    double* l2 = nx.l.data() + (uz(q) * bb);
    double* d2 = nx.d.data() + (uz(q) * bb);
    double* u2 = nx.u.data() + (uz(q) * bb);
    const double* lp = lv.l.data() + (uz(p) * bb);
    const double* up = lv.u.data() + (uz(p) * bb);
    // α = L_p D_{p−1}^-1, γ = U_p D_{p+1}^-1
    gemm_set<0, 0, 0>(alpha, lp, lv.inv.data() + (uz(q) * bb), b, b, b);
    std::copy(lv.d.data() + (uz(p) * bb), lv.d.data() + (uz(p) * bb) + bb, d2);
    // L' = −α L_{p−1}; D' −= α U_{p−1}
    std::fill(l2, l2 + bb, 0.0);
    gemm_sub<0, 0, 0>(l2, alpha, lv.l.data() + (uz(p - 1) * bb), b, b, b);
    gemm_sub<0, 0, 0>(d2, alpha, lv.u.data() + (uz(p - 1) * bb), b, b, b);
    std::fill(u2, u2 + bb, 0.0);
    if (p + 1 < lv.m) {
      gemm_set<0, 0, 0>(gamma, up, lv.inv.data() + (uz(q + 1) * bb), b, b, b);
      gemm_sub<0, 0, 0>(d2, gamma, lv.l.data() + (uz(p + 1) * bb), b, b, b);
      gemm_sub<0, 0, 0>(u2, gamma, lv.u.data() + (uz(p + 1) * bb), b, b, b);
    } else {
      std::fill(gamma, gamma + bb, 0.0);
    }
    // row scales of the reduced rows
    for (Index r = 0; r < b; ++r) {
      double s = 0.0;
      for (Index cc = 0; cc < b; ++cc) {
        const auto e = uz((r * b) + cc);
        s = std::max({s, std::abs(l2[e]), std::abs(d2[e]), std::abs(u2[e])});
      }
      nx.scale[(uz(q) * uz(b)) + uz(r)] = s;
    }
  }
}

/// rhs reduction of the kept rows
void cr_rhs(void* vctx, Index begin, Index end)
{
  const auto& c = *static_cast<CrCtx*>(vctx);
  auto& m = *c.m;
  auto& lv = m.levels[c.level];
  auto& nx = m.levels[c.level + 1];
  const Index b = m.sz(0);
  const auto bb = uz(b * b);
  for (Index q = begin; q < end; ++q) {
    const Index p = (2 * q) + 1;
    double* r2 = nx.r.data() + (uz(q) * uz(b));
    std::copy(lv.r.data() + (uz(p) * uz(b)),
              lv.r.data() + (uz(p) * uz(b)) + uz(b),
              r2);
    gemv_sub<0, 0>(r2,
                   lv.alpha.data() + (uz(q) * bb),
                   lv.r.data() + (uz(p - 1) * uz(b)),
                   b,
                   b);
    if (p + 1 < lv.m) {
      gemv_sub<0, 0>(r2,
                     lv.gamma.data() + (uz(q) * bb),
                     lv.r.data() + (uz(p + 1) * uz(b)),
                     b,
                     b);
    }
  }
}

/// back substitution of the eliminated rows p = 2i
void cr_back(void* vctx, Index begin, Index end)
{
  const auto& c = *static_cast<CrCtx*>(vctx);
  auto& m = *c.m;
  auto& lv = m.levels[c.level];
  const bool top = c.level + 1 == m.levels.size();
  const Index b = m.sz(0);
  const auto bb = uz(b * b);
  for (Index i = begin; i < end; ++i) {
    const Index p = 2 * i;
    double* xp = lv.x.data() + (uz(p) * uz(b));
    // r_p − L_p x_{p−1} − U_p x_{p+1}, then D_p^-1 times it into x_p
    double* acc = lv.r.data() + (uz(p) * uz(b));  // r is consumed
    if (!top) {
      const auto& nx = m.levels[c.level + 1];
      if (p > 0) {
        gemv_sub<0, 0>(acc,
                       lv.l.data() + (uz(p) * bb),
                       nx.x.data() + (uz(i - 1) * uz(b)),
                       b,
                       b);
      }
      if (p + 1 < lv.m) {
        gemv_sub<0, 0>(acc,
                       lv.u.data() + (uz(p) * bb),
                       nx.x.data() + (uz(i) * uz(b)),
                       b,
                       b);
      }
    }
    for (Index r = 0; r < b; ++r) {
      double s = 0.0;
      const double* row = lv.inv.data() + (uz(i) * bb) + (uz(r) * uz(b));
      for (Index cc = 0; cc < b; ++cc) {
        s += row[cc] * acc[cc];
      }
      xp[r] = s;
    }
  }
}

/// kept rows take their solution from the level above
void cr_copy_kept(BlockTridiagonal::Impl& m, std::size_t level)
{
  auto& lv = m.levels[level];
  const auto& nx = m.levels[level + 1];
  const auto b = uz(m.sz(0));
  for (Index q = 0; q < lv.m / 2; ++q) {
    const Index p = (2 * q) + 1;
    std::copy(nx.x.data() + (uz(q) * b),
              nx.x.data() + (uz(q) * b) + b,
              lv.x.data() + (uz(p) * b));
  }
}

Status cr_factor(BlockTridiagonal::Impl& m, Index& bad)
{
  const Index b = m.sz(0);
  const auto bb = uz(b * b);
  auto& l0 = m.levels.front();
  for (Index k = 0; k < m.nb; ++k) {
    std::copy(m.a.data() + m.d_at[uz(k)],
              m.a.data() + m.d_at[uz(k)] + bb,
              l0.d.data() + (uz(k) * bb));
    if (k > 0) {
      std::copy(m.a.data() + m.l_at[uz(k)],
                m.a.data() + m.l_at[uz(k)] + bb,
                l0.l.data() + (uz(k) * bb));
    }
    if (k + 1 < m.nb) {
      std::copy(m.a.data() + m.u_at[uz(k)],
                m.a.data() + m.u_at[uz(k)] + bb,
                l0.u.data() + (uz(k) * bb));
    }
  }
  std::ranges::copy(m.rscale, l0.scale.begin());
  m.fail_block.store(-1);
  for (std::size_t lvl = 0; lvl < m.levels.size(); ++lvl) {
    CrCtx ctx {.m = &m, .level = lvl};
    const Index me = (m.levels[lvl].m + 1) / 2;
    m.pool->run(me, &cr_invert, &ctx);
    if (const Index f = m.fail_block.load(); f >= 0) {
      // block index at level lvl -> an original block: the active rows
      // of a level are the original rows (2^lvl)(p + 1) − 1
      bad = static_cast<Index>(
          (static_cast<std::int64_t>(std::size_t {1} << lvl) * (f + 1)) - 1);
      return static_cast<Status>(m.fail_status.load());
    }
    if (lvl + 1 < m.levels.size()) {
      m.pool->run(m.levels[lvl].m / 2, &cr_reduce, &ctx);
    }
  }
  return Status::ok;
}

void cr_solve(BlockTridiagonal::Impl& m, double* x)
{
  auto& l0 = m.levels.front();
  std::copy(x, x + m.n, l0.r.begin());
  for (std::size_t lvl = 0; lvl + 1 < m.levels.size(); ++lvl) {
    CrCtx ctx {.m = &m, .level = lvl};
    m.pool->run(m.levels[lvl].m / 2, &cr_rhs, &ctx);
  }
  for (std::size_t lvl = m.levels.size(); lvl-- > 0;) {
    CrCtx ctx {.m = &m, .level = lvl};
    if (lvl + 1 < m.levels.size()) {
      cr_copy_kept(m, lvl);
    }
    m.pool->run((m.levels[lvl].m + 1) / 2, &cr_back, &ctx);
  }
  std::ranges::copy(l0.x, x);
}

}  // namespace

Expected<> BlockTridiagonal::factor(std::span<const double> values)
{
  Impl& m = *m_impl_;
  if (std::cmp_not_equal(values.size(), m.pattern.nnz())) {
    return std::unexpected(
        err(Status::invalid, "block tridiagonal: wrong value count"));
  }
  ++m.stats.factors;
  m.stats.last_fallback = 0;
  m.stats.unstable_block = -1;
  m.stats.unstable_status = Status::ok;
  m.stats.max_dominance = -1.0;
  m.stats.growth = -1.0;
  m.stats.max_block_cond = -1.0;
  m.use_fallback = false;
  std::ranges::fill(m.a, 0.0);
  std::ranges::fill(m.rscale, 0.0);
  for (Index j = 0; j < m.n; ++j) {
    for (Index e = m.pattern.col_ptr[j]; e < m.pattern.col_ptr[j + 1]; ++e) {
      const double v = values[uz(e)];
      if (!std::isfinite(v)) {
        return std::unexpected(
            err(Status::invalid_value, "block tridiagonal: NaN / Inf in A", j));
      }
      m.a[m.dst[uz(e)]] = v;
      auto& rs = m.rscale[uz(m.pattern.row_idx[e])];
      rs = std::max(rs, std::abs(v));
    }
  }
  Index bad = -1;
  const Status st = m.opts.method == TridiagonalMethod::thomas
      ? thomas_factor(m, bad)
      : cr_factor(m, bad);
  if (st == Status::ok) {
    return {};
  }
  m.stats.unstable_block = bad;
  m.stats.unstable_status = st;
  if (!m.opts.fallback) {
    return std::unexpected(
        err(st,
            std::format("block tridiagonal: the block recurrence is unstable "
                        "at block row {} ({})",
                        bad,
                        st == Status::growth ? "growth" : "pivot block"),
            bad >= 0 ? m.part[uz(bad)] : -1));
  }
  auto ok = m.fb.num->factor(values);
  if (!ok) {
    return std::unexpected(ok.error());
  }
  m.use_fallback = true;
  m.stats.last_fallback = 1;
  ++m.stats.fallbacks;
  return {};
}

Expected<> BlockTridiagonal::solve(std::span<double> rhs)
{
  Impl& m = *m_impl_;
  if (std::cmp_not_equal(rhs.size(), m.n)) {
    return std::unexpected(
        err(Status::invalid, "block tridiagonal: wrong rhs size"));
  }
  ++m.stats.solves;
  if (m.use_fallback) {
    return m.fb.num->solve(rhs);
  }
  if (m.opts.method == TridiagonalMethod::thomas) {
    thomas_solve(m, rhs.data());
  } else {
    cr_solve(m, rhs.data());
  }
  return {};
}

std::size_t BlockTridiagonal::memory_bytes() const noexcept
{
  const Impl& m = *m_impl_;
  std::size_t bytes = sizeof(Impl)
      + (sizeof(double)
         * (m.a.capacity() + m.rscale.capacity() + m.sinv.capacity()
            + m.g.capacity() + m.s.capacity() + m.xw.capacity()
            + m.tmp.capacity() + m.scw.capacity()))
      + (sizeof(std::size_t)
         * (m.d_at.capacity() + m.l_at.capacity() + m.u_at.capacity()
            + m.dst.capacity()));
  for (const auto& lv : m.levels) {
    bytes += sizeof(double)
        * (lv.l.capacity() + lv.d.capacity() + lv.u.capacity()
           + lv.inv.capacity() + lv.alpha.capacity() + lv.gamma.capacity()
           + lv.r.capacity() + lv.x.capacity() + lv.scale.capacity()
           + lv.work.capacity());
  }
  if (m.fb.num) {
    bytes += m.fb.num->memory_bytes();
  }
  return bytes;
}

// ---------------------------------------------------------------------
// sparse blocks: block Thomas on gtlu's sparse LU per block row
// ---------------------------------------------------------------------

struct SparseBlockTridiagonal::Impl
{
  TridiagonalOptions opts {};
  Pattern pattern {};
  std::vector<Index> part {};
  Index nb {0};
  Index n {0};
  struct Row
  {
    Index m {0};  ///< size of the block row
    /// S_k pattern (D_k ∪ R_k x C_{k−1}) and its LU
    SymbolicPtr sym {};
    std::unique_ptr<Numeric> num {};
    std::vector<double> sval {};
    bool factored {false};
    /// L_k entries (local row, local column in k−1, CSC slot of A)
    std::vector<Index> l_row {}, l_col {}, l_slot {};
    std::vector<double> l_val {};  ///< L_k values of the last factor
    /// D_k: CSC slot of A -> slot of S_k
    std::vector<Index> d_slot {}, d_dst {};
    /// U_k (towards k+1): the coupled local columns C_k of block k+1,
    /// and U_k's entries (local row, index into C_k, slot of A)
    std::vector<Index> cols {};
    std::vector<Index> u_row {}, u_ci {}, u_slot {};
    /// Z_k = S_k^-1 U_k(:, C_k), m x |C_k| column-major
    std::vector<double> z {};
    /// R_k: the coupled local rows of L_k, and the S_k slot of each
    /// (R_k[a], C_{k−1}[c]) pair, |R_k| x |C_{k−1}| row-major
    std::vector<Index> rows {};
    std::vector<Index> e_dst {};
  };
  std::vector<Row> blocks {};
  std::vector<double> col {};  ///< one column of U_k, size m_max
  std::vector<double> e {};  ///< one dense update R x C
  std::vector<double> y {};
  Fallback fb {};
  bool use_fallback {false};
  TridiagonalStats stats {};
};

SparseBlockTridiagonal::SparseBlockTridiagonal(
    std::unique_ptr<Impl> impl) noexcept
    : m_impl_(std::move(impl))
{
}

SparseBlockTridiagonal::~SparseBlockTridiagonal() = default;

const TridiagonalStats& SparseBlockTridiagonal::stats() const noexcept
{
  return m_impl_->stats;
}

Expected<std::unique_ptr<SparseBlockTridiagonal>>
SparseBlockTridiagonal::analyze(const Pattern& p,
                                std::vector<Index> partition,
                                const TridiagonalOptions& opts)
{
  if (!is_block_tridiagonal(p, partition)) {
    return std::unexpected(
        err(Status::invalid,
            "block tridiagonal: the pattern has entries outside "
            "the three block diagonals of the partition"));
  }
  auto im = std::make_unique<Impl>();
  Impl& m = *im;
  m.opts = opts;
  m.pattern = p;
  m.part = std::move(partition);
  m.n = p.n;
  m.nb = static_cast<Index>(m.part.size()) - 1;
  const auto blk = block_of(p.n, m.part);
  m.blocks.resize(uz(m.nb));
  Index m_max = 0;
  for (Index k = 0; k < m.nb; ++k) {
    m.blocks[uz(k)].m = m.part[uz(k) + 1] - m.part[uz(k)];
    m_max = std::max(m_max, m.blocks[uz(k)].m);
  }
  // classify the entries
  const std::vector<std::vector<Index>> colmark(uz(m.nb));
  for (Index j = 0; j < p.n; ++j) {
    const Index jb = blk[uz(j)];
    const Index jc = j - m.part[uz(jb)];
    for (Index e = p.col_ptr[j]; e < p.col_ptr[j + 1]; ++e) {
      const Index i = p.row_idx[e];
      const Index ib = blk[uz(i)];
      const Index ir = i - m.part[uz(ib)];
      auto& row = m.blocks[uz(ib)];
      if (ib == jb) {
        row.d_slot.push_back(e);
      } else if (jb < ib) {
        row.l_row.push_back(ir);
        row.l_col.push_back(jc);
        row.l_slot.push_back(e);
        row.rows.push_back(ir);
      } else {
        row.cols.push_back(jc);
        row.u_row.push_back(ir);
        row.u_ci.push_back(jc);
        row.u_slot.push_back(e);
      }
    }
  }
  for (auto& row : m.blocks) {
    std::ranges::sort(row.rows);
    row.rows.erase(std::ranges::unique(row.rows).begin(), row.rows.end());
    std::ranges::sort(row.cols);
    row.cols.erase(std::ranges::unique(row.cols).begin(), row.cols.end());
    for (auto& c : row.u_ci) {
      c = static_cast<Index>(std::ranges::lower_bound(row.cols, c)
                             - row.cols.begin());
    }
    m.stats.max_coupling_rank = std::max(m.stats.max_coupling_rank,
                                         static_cast<Index>(row.cols.size()));
  }
  // per block row: the pattern of S_k and its analysis
  Options lo;
  lo.pivoting = Pivoting::threshold;
  lo.ordering = Ordering::btf_md;
  for (Index k = 0; k < m.nb; ++k) {
    auto& row = m.blocks[uz(k)];
    RawPatternBuilder pb(row.m);
    for (const Index e : row.d_slot) {
      const Index j = [&]
      {
        // the column of slot e: binary search in col_ptr
        const auto it = std::ranges::upper_bound(p.col_ptr, e);
        return static_cast<Index>(it - p.col_ptr.begin()) - 1;
      }();
      pb.add(p.row_idx[e] - m.part[uz(k)], j - m.part[uz(k)]);
    }
    const auto nd = static_cast<Index>(row.d_slot.size());
    if (k > 0) {
      const auto& prev = m.blocks[uz(k) - 1];
      for (const Index r : row.rows) {
        for (const Index c : prev.cols) {
          pb.add(r, c);
        }
      }
    }
    IndexVector<Index> slot;
    auto pat = pb.finish(slot);
    row.d_dst.resize(uz(nd));
    for (Index t = 0; t < nd; ++t) {
      row.d_dst[uz(t)] = slot[t];
    }
    row.e_dst.resize(uz(slot.size() - nd));
    for (Index t = nd; t < slot.size(); ++t) {
      row.e_dst[uz(t - nd)] = slot[t];
    }
    auto s = gtlu::analyze(Backend::builtin, std::move(pat), lo);
    if (!s) {
      return std::unexpected(s.error());
    }
    row.sym = *s;
    row.num = std::make_unique<Numeric>(row.sym);
    row.sval.assign(uz(row.sym->pattern().nnz()), 0.0);
    row.z.assign(uz(row.m) * row.cols.size(), 0.0);
    row.l_val.assign(row.l_slot.size(), 0.0);
  }
  m.col.assign(uz(m_max), 0.0);
  m.e.assign(uz(m_max) * uz(m_max), 0.0);
  m.y.assign(uz(p.n), 0.0);
  if (opts.fallback) {
    if (const auto st = m.fb.init(p); st != Status::ok) {
      return std::unexpected(
          err(st, "block tridiagonal: the fallback sparse LU failed"));
    }
  }
  return std::unique_ptr<SparseBlockTridiagonal>(
      new SparseBlockTridiagonal(std::move(im)));
}

namespace
{
/// A row of S_k (in `row.sval`) whose largest entry is below
/// cancellation_limit times the row's largest entry of A.
[[nodiscard]] bool cancelled(SparseBlockTridiagonal::Impl& m,
                             Index k,
                             std::span<const double> values)
{
  auto& row = m.blocks[uz(k)];
  std::ranges::fill(m.col, 0.0);  // S_k row maxima
  std::ranges::fill(m.y, 0.0);  // A row maxima (block k part)
  const auto& sp = row.sym->pattern();
  for (Index j = 0; j < sp.n; ++j) {
    for (Index e = sp.col_ptr[j]; e < sp.col_ptr[j + 1]; ++e) {
      auto& v = m.col[uz(sp.row_idx[e])];
      v = std::max(v, std::abs(row.sval[uz(e)]));
    }
  }
  const Index o = m.part[uz(k)];
  const auto amax =
      [&](std::span<const Index> slots, const std::vector<Index>* rows)
  {
    for (std::size_t t = 0; t < slots.size(); ++t) {
      const Index r =
          rows != nullptr ? (*rows)[t] : m.pattern.row_idx[slots[t]] - o;
      auto& v = m.y[uz(r)];
      v = std::max(v, std::abs(values[uz(slots[t])]));
    }
  };
  amax(row.d_slot, nullptr);
  amax(row.l_slot, &row.l_row);
  amax(row.u_slot, &row.u_row);
  for (Index r = 0; r < row.m; ++r) {
    if (m.y[uz(r)] > 0.0
        && !(m.col[uz(r)] > m.opts.cancellation_limit * m.y[uz(r)]))
    {
      return true;
    }
  }
  return false;
}
}  // namespace

Expected<> SparseBlockTridiagonal::factor(std::span<const double> values)
{
  Impl& m = *m_impl_;
  if (std::cmp_not_equal(values.size(), m.pattern.nnz())) {
    return std::unexpected(
        err(Status::invalid, "block tridiagonal: wrong value count"));
  }
  ++m.stats.factors;
  m.stats.last_fallback = 0;
  m.stats.unstable_block = -1;
  m.stats.unstable_status = Status::ok;
  m.use_fallback = false;
  Status bad_st = Status::ok;
  Index bad = -1;
  for (Index k = 0; k < m.nb && bad < 0; ++k) {
    auto& row = m.blocks[uz(k)];
    std::ranges::fill(row.sval, 0.0);
    for (std::size_t t = 0; t < row.l_slot.size(); ++t) {
      row.l_val[t] = values[uz(row.l_slot[t])];
    }
    for (std::size_t t = 0; t < row.d_slot.size(); ++t) {
      row.sval[uz(row.d_dst[t])] += values[uz(row.d_slot[t])];
    }
    if (k > 0) {
      // E = L_k(R, :) Z_{k−1}, subtracted on R x C_{k−1}
      const auto& prev = m.blocks[uz(k) - 1];
      const std::size_t nc = prev.cols.size();
      const std::size_t nr = row.rows.size();
      std::fill(m.e.begin(), m.e.begin() + static_cast<long>(nr * nc), 0.0);
      for (std::size_t t = 0; t < row.l_slot.size(); ++t) {
        const auto a = static_cast<std::size_t>(
            std::ranges::lower_bound(row.rows, row.l_row[t])
            - row.rows.begin());
        const double v = values[uz(row.l_slot[t])];
        const double* zr = prev.z.data() + uz(row.l_col[t]);
        for (std::size_t c = 0; c < nc; ++c) {
          m.e[(a * nc) + c] += v * zr[c * uz(prev.m)];
        }
      }
      for (std::size_t t = 0; t < nr * nc; ++t) {
        row.sval[uz(row.e_dst[t])] -= m.e[t];
      }
    }
    if (cancelled(m, k, values)) {
      bad = k;
      bad_st = Status::tiny_pivot;
      break;
    }
    auto ok =
        row.factored ? row.num->refactor(row.sval) : row.num->factor(row.sval);
    if (!ok && row.factored) {
      ok = row.num->factor(row.sval);
    }
    if (!ok) {
      bad = k;
      bad_st = ok.error().status;
      row.factored = false;
      break;
    }
    row.factored = true;
    if (const double g = row.num->stats().last_growth;
        m.opts.growth_limit > 0.0 && g > m.opts.growth_limit)
    {
      bad = k;
      bad_st = Status::growth;
      break;
    }
    m.stats.growth = std::max(m.stats.growth, row.num->stats().last_growth);
    // Z_k = S_k^-1 U_k(:, C_k), one sparse solve per coupled column
    if (k + 1 < m.nb) {
      const std::size_t nc = row.cols.size();
      std::ranges::fill(row.z, 0.0);
      for (std::size_t t = 0; t < row.u_slot.size(); ++t) {
        row.z[(uz(row.u_ci[t]) * uz(row.m)) + uz(row.u_row[t])] +=
            values[uz(row.u_slot[t])];
      }
      for (std::size_t c = 0; c < nc; ++c) {
        const auto zc =
            std::span<double>(row.z).subspan(c * uz(row.m), uz(row.m));
        if (auto sv = row.num->solve(zc); !sv) {
          bad = k;
          bad_st = sv.error().status;
          break;
        }
      }
    }
  }
  if (bad < 0) {
    return {};
  }
  m.stats.unstable_block = bad;
  m.stats.unstable_status = bad_st;
  if (!m.opts.fallback) {
    return std::unexpected(
        err(bad_st,
            std::format("sparse block tridiagonal: block row {} failed", bad),
            m.part[uz(bad)]));
  }
  auto ok = m.fb.num->factor(values);
  if (!ok) {
    return std::unexpected(ok.error());
  }
  m.use_fallback = true;
  m.stats.last_fallback = 1;
  ++m.stats.fallbacks;
  return {};
}

Expected<> SparseBlockTridiagonal::solve(std::span<double> rhs)
{
  Impl& m = *m_impl_;
  if (std::cmp_not_equal(rhs.size(), m.n)) {
    return std::unexpected(
        err(Status::invalid, "block tridiagonal: wrong rhs size"));
  }
  ++m.stats.solves;
  if (m.use_fallback) {
    return m.fb.num->solve(rhs);
  }
  // forward: y_k = S_k^-1 (r_k − L_k y_{k−1})
  for (Index k = 0; k < m.nb; ++k) {
    auto& row = m.blocks[uz(k)];
    double* yk = rhs.data() + m.part[uz(k)];
    if (k > 0) {
      const double* yp = rhs.data() + m.part[uz(k) - 1];
      for (std::size_t t = 0; t < row.l_slot.size(); ++t) {
        yk[row.l_row[t]] -= row.l_val[t] * yp[row.l_col[t]];
      }
    }
    if (auto sv = row.num->solve(std::span<double>(yk, uz(row.m))); !sv) {
      return sv;
    }
  }
  // backward: x_k = y_k − Z_k x_{k+1}(C_k)
  for (Index k = m.nb - 1; k-- > 0;) {
    const auto& row = m.blocks[uz(k)];
    double* xk = rhs.data() + m.part[uz(k)];
    const double* xn = rhs.data() + m.part[uz(k) + 1];
    for (std::size_t c = 0; c < row.cols.size(); ++c) {
      const double v = xn[row.cols[c]];
      if (v != 0.0) {
        const double* zc = row.z.data() + (c * uz(row.m));
        for (Index i = 0; i < row.m; ++i) {
          xk[i] -= zc[i] * v;
        }
      }
    }
  }
  return {};
}

std::size_t SparseBlockTridiagonal::memory_bytes() const noexcept
{
  const Impl& m = *m_impl_;
  std::size_t bytes = sizeof(Impl);
  for (const auto& row : m.blocks) {
    bytes += (row.num ? row.num->memory_bytes() : 0)
        + (row.sym ? row.sym->memory_bytes() : 0)
        + (sizeof(double) * (row.sval.capacity() + row.z.capacity()));
  }
  if (m.fb.num) {
    bytes += m.fb.num->memory_bytes();
  }
  return bytes;
}

}  // namespace gtlu
