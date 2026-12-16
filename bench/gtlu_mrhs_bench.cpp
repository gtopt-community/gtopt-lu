// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      gtlu_mrhs_bench.cpp
 * @brief     Benchmark of the multi-right-hand-side and low-rank solves
 *
 *   gtlu_mrhs_bench krhs  [--reps N] [--block B] MATRIX.mtx...
 *   gtlu_mrhs_bench ptdf  [--reps N] CASE_DIR...
 *   gtlu_mrhs_bench n1    [--reps N] [--threads T] CASE_DIR...
 *
 * krhs: k right-hand sides (k = 1, 4, 16, 64, 1024): k single
 *   `Numeric::solve` calls against one `MultiSolver::solve` (and the
 *   transposes), block widths 4 / 8 / 16 / 32; results must agree bit
 *   for bit (reported).
 * ptdf: the PTDF rows of every branch of a DC case (CASE_DIR/B.mtx,
 *   CASE_DIR/branches.mtx, bench/dc_outage_cases.py): selected entries
 *   of B^-1 against n full solves (a dense block of unit vectors) and
 *   against one transpose solve per branch.
 * n1: the post-outage angles of every single-branch outage for one
 *   injection: Woodbury (prepare_branch_outage + solve_from_base, and
 *   the refined solve) against a refactor + solve per contingency, on 1
 *   and T threads; accuracy against the refactor and the backward
 *   errors of both on the formed B'.
 *
 * Rules (the gtopt-lu bench spec): Release -O3 -g, asserts off, run
 * pinned (taskset) for the single-thread numbers; 2 warm-ups, then N
 * repetitions interleaved (A B A B ...); median and IQR; the user-space
 * instruction count (perf_event_open) is the primary metric, wall time
 * the secondary one.  Output: whitespace-separated tables, one row per
 * measurement (bench/mrhs_report.py turns them into JSON).
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <print>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <gtlu/low_rank.hpp>
#include <gtlu/multi_rhs.hpp>
#include <gtlu/sparse_lu.hpp>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace
{

using gtlu::Index;
using Clock = std::chrono::steady_clock;

/// A bench call must succeed: a failure aborts the run (no silent
/// timing of an error path).
template<typename E>
void must(const E& e)
{
  if (!e) {
    std::println(stderr, "bench: a solve failed");
    std::abort();
  }
}

// ---- instruction counter ---------------------------------------------

class Counter
{
public:
  Counter()
  {
    perf_event_attr attr {};
    attr.type = PERF_TYPE_HARDWARE;
    attr.size = sizeof(attr);
    attr.config = PERF_COUNT_HW_INSTRUCTIONS;
    attr.disabled = 1;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    m_fd_ =
        static_cast<int>(syscall(  // NOLINT(cppcoreguidelines-pro-type-vararg)
            SYS_perf_event_open,
            &attr,
            0,
            -1,
            -1,
            0));
  }
  ~Counter()
  {
    if (m_fd_ >= 0) {
      close(m_fd_);
    }
  }
  Counter(const Counter&) = delete;
  Counter& operator=(const Counter&) = delete;
  Counter(Counter&&) = delete;
  Counter& operator=(Counter&&) = delete;

  [[nodiscard]] bool ok() const noexcept { return m_fd_ >= 0; }
  void start() const noexcept
  {
    if (m_fd_ >= 0) {
      ioctl(m_fd_, PERF_EVENT_IOC_RESET, 0);
      ioctl(m_fd_, PERF_EVENT_IOC_ENABLE, 0);
    }
  }
  [[nodiscard]] double stop() const noexcept
  {
    if (m_fd_ < 0) {
      return -1.0;
    }
    ioctl(m_fd_, PERF_EVENT_IOC_DISABLE, 0);
    std::uint64_t v = 0;
    if (read(m_fd_, &v, sizeof(v)) != static_cast<ssize_t>(sizeof(v))) {
      return -1.0;
    }
    return static_cast<double>(v);
  }

private:
  int m_fd_ {-1};
};

struct Sample
{
  std::vector<double> sec, ins;
};

struct Stat
{
  double med {0.0}, iqr {0.0};
};

Stat stat_of(std::vector<double> v)
{
  if (v.empty()) {
    return {};
  }
  std::ranges::sort(v);
  const auto q = [&](double f)
  {
    const double pos = f * static_cast<double>(v.size() - 1);
    const auto lo = static_cast<std::size_t>(pos);
    const auto hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + ((pos - static_cast<double>(lo)) * (v[hi] - v[lo]));
  };
  return {.med = q(0.5), .iqr = q(0.75) - q(0.25)};
}

/// Interleaved timing of several variants: 2 warm-ups, then reps rounds
/// of (v0, v1, ...).
std::vector<Sample> measure(const std::vector<std::function<void()>>& fns,
                            int reps,
                            const Counter& ctr)
{
  std::vector<Sample> out(fns.size());
  for (int w = 0; w < 2; ++w) {
    for (const auto& f : fns) {
      f();
    }
  }
  for (int r = 0; r < reps; ++r) {
    for (std::size_t i = 0; i < fns.size(); ++i) {
      ctr.start();
      const auto t0 = Clock::now();
      fns[i]();
      const double s = std::chrono::duration<double>(Clock::now() - t0).count();
      const double ins = ctr.stop();
      out[i].sec.push_back(s);
      out[i].ins.push_back(ins);
    }
  }
  return out;
}

// ---- Matrix Market ----------------------------------------------------

struct Triplet
{
  Index i, j;
  double v;
};

struct Mtx
{
  Index rows {0}, cols {0};
  std::vector<Triplet> entries;
  std::vector<double> dense;
};

bool read_mtx(const std::filesystem::path& path, Mtx& m)
{
  std::ifstream in(path);
  std::string line;
  if (!std::getline(in, line)) {
    return false;
  }
  const bool array = line.contains("array");
  const bool symmetric = line.contains("symmetric");
  while (std::getline(in, line) && (line.empty() || line[0] == '%')) {}
  std::istringstream hdr(line);
  long long nnz = 0;
  hdr >> m.rows >> m.cols;
  if (array) {
    double v = 0.0;
    while (in >> v) {
      m.dense.push_back(v);
    }
    return true;
  }
  hdr >> nnz;
  m.entries.reserve(static_cast<std::size_t>(nnz) * (symmetric ? 2 : 1));
  for (long long k = 0; k < nnz; ++k) {
    Index i = 0;
    Index j = 0;
    double v = 0.0;
    if (!(in >> i >> j >> v)) {
      return false;
    }
    m.entries.push_back({.i = i - 1, .j = j - 1, .v = v});
    if (symmetric && i != j) {
      m.entries.push_back({.i = j - 1, .j = i - 1, .v = v});
    }
  }
  return true;
}

struct System
{
  gtlu::Pattern pattern;
  gtlu::IndexVector<Index> slot;
  std::vector<double> values;
};

System assemble(Index n, const std::vector<Triplet>& es)
{
  gtlu::RawPatternBuilder pb(n);
  for (const auto& e : es) {
    pb.add(e.i, e.j);
  }
  System s;
  s.pattern = pb.finish(s.slot);
  s.values.assign(static_cast<std::size_t>(s.pattern.nnz()), 0.0);
  for (std::size_t k = 0; k < es.size(); ++k) {
    s.values[static_cast<std::size_t>(s.slot[static_cast<Index>(k)])] +=
        es[k].v;
  }
  return s;
}

gtlu::Options bench_options()
{
  gtlu::Options o;
  o.pivoting = gtlu::Pivoting::threshold;
  o.ordering = gtlu::Ordering::btf_md;
  return o;
}

std::vector<double> random_vec(std::size_t n, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> d(-1.0, 1.0);
  std::vector<double> v(n);
  for (auto& x : v) {
    x = d(rng);
  }
  return v;
}

double max_rel(std::span<const double> a, std::span<const double> b)
{
  double d = 0.0;
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    d = std::max(d, std::abs(a[i] - b[i]));
    m = std::max(m, std::abs(b[i]));
  }
  return m > 0.0 ? d / m : d;
}

struct Args
{
  std::string mode;
  int reps {10};
  int threads {0};
  Index block {0};
  std::vector<std::string> inputs;
};

// ---- krhs ---------------------------------------------------------------

int run_krhs(const Args& a, const Counter& ctr)
{
  std::println(
      "# krhs: matrix n nnz fill k op variant ins_med ins_iqr "
      "sec_med sec_iqr max_rel_diff");
  for (const auto& path : a.inputs) {
    Mtx m;
    if (!read_mtx(path, m) || m.rows != m.cols) {
      std::println(stderr, "skip {}: not a square coordinate matrix", path);
      continue;
    }
    const auto sys = assemble(m.rows, m.entries);
    auto sym =
        gtlu::analyze(gtlu::Backend::builtin, sys.pattern, bench_options());
    if (!sym) {
      std::println(stderr, "skip {}: analyze: {}", path, sym.error().message);
      continue;
    }
    gtlu::Numeric lu(*sym);
    if (auto ok = lu.factor(sys.values); !ok) {
      std::println(stderr, "skip {}: factor: {}", path, ok.error().message);
      continue;
    }
    const Index n = m.rows;
    const auto name =
        std::filesystem::path(path).parent_path().filename().string() + "/"
        + std::filesystem::path(path).stem().string();
    const std::vector<Index> widths = a.block > 0
        ? std::vector<Index> {a.block}
        : std::vector<Index> {0, 4, 8, 16, 32};
    std::vector<gtlu::MultiSolver> solvers;
    solvers.reserve(widths.size());
    for (const Index w : widths) {
      solvers.emplace_back(lu, gtlu::MultiSolveOptions {.block_size = w});
    }
    for (const Index k : {1, 4, 16, 64, 1024}) {
      if (static_cast<double>(n) * k > 4e8) {
        continue;
      }
      const auto b0 = random_vec(static_cast<std::size_t>(n) * k, 7);
      for (const bool transpose : {false, true}) {
        std::vector<double> ref = b0;
        std::vector<std::vector<double>> outs(widths.size(), b0);
        std::vector<std::function<void()>> fns;
        fns.emplace_back(
            [&]
            {
              ref = b0;
              for (Index c = 0; c < k; ++c) {
                std::span<double> const col(
                    ref.data() + (static_cast<std::ptrdiff_t>(c) * n),
                    static_cast<std::size_t>(n));
                (void)(transpose ? lu.solve_transpose(col) : lu.solve(col));
              }
            });
        for (std::size_t w = 0; w < widths.size(); ++w) {
          fns.emplace_back(
              [&, w]
              {
                outs[w] = b0;
                (void)(transpose ? solvers[w].solve_transpose(outs[w], k)
                                 : solvers[w].solve(outs[w], k));
              });
        }
        const auto samples = measure(fns, a.reps, ctr);
        for (std::size_t v = 0; v < fns.size(); ++v) {
          const auto si = stat_of(samples[v].ins);
          const auto ss = stat_of(samples[v].sec);
          std::string variant = "single";
          if (v > 0) {
            variant = widths[v - 1] == 0
                ? std::format("auto{}", solvers[v - 1].block_width(transpose))
                : std::format("block{}", widths[v - 1]);
          }
          const double diff = v == 0 ? 0.0 : max_rel(outs[v - 1], ref);
          std::println(
              "{} {} {} {} {} {} {} {:.6g} {:.3g} {:.6g} {:.3g} {:.3g}",
              name,
              n,
              sys.pattern.nnz(),
              lu.fill_nnz(),
              k,
              transpose ? "AT" : "A",
              variant,
              si.med,
              si.iqr,
              ss.med,
              ss.iqr,
              diff);
        }
      }
    }
  }
  return 0;
}

// ---- DC cases -------------------------------------------------------------

struct DcCase
{
  std::string name;
  Index n {0};
  std::vector<gtlu::DcBranch> branches;
  System b;
};

bool load_case(const std::filesystem::path& dir, DcCase& c)
{
  Mtx bm;
  Mtx br;
  if (!read_mtx(dir / "B.mtx", bm) || !read_mtx(dir / "branches.mtx", br)) {
    return false;
  }
  c.name = dir.filename().string();
  c.n = bm.rows;
  const auto nb = static_cast<std::size_t>(br.rows);
  for (std::size_t l = 0; l < nb; ++l) {
    c.branches.push_back({
        .from = static_cast<Index>(br.dense[l]),
        .to = static_cast<Index>(br.dense[nb + l]),
        .b = br.dense[(2 * nb) + l],
    });
  }
  // B from the branches, every branch's entries in the pattern (B' of
  // any outage then shares it); checked against B.mtx
  std::vector<Triplet> es;
  for (const auto& b : c.branches) {
    if (b.from >= 0) {
      es.push_back({.i = b.from, .j = b.from, .v = b.b});
    }
    if (b.to >= 0) {
      es.push_back({.i = b.to, .j = b.to, .v = b.b});
    }
    if (b.from >= 0 && b.to >= 0) {
      es.push_back({.i = b.from, .j = b.to, .v = -b.b});
      es.push_back({.i = b.to, .j = b.from, .v = -b.b});
    }
  }
  c.b = assemble(c.n, es);
  const auto file = assemble(c.n, bm.entries);
  std::vector<double> x = random_vec(static_cast<std::size_t>(c.n), 3);
  std::vector<double> y1(x.size());
  std::vector<double> y2(x.size());
  gtlu::multiply(c.b.pattern, c.b.values, x, y1);
  gtlu::multiply(file.pattern, file.values, x, y2);
  const double d = max_rel(y1, y2);
  if (d > 1e-10) {
    std::println(stderr,
                 "{}: B from the branches differs from B.mtx ({:.3g})",
                 c.name,
                 d);
  }
  return true;
}

/// B' values without branch l (the same pattern)
void values_without(const DcCase& c, Index l, std::vector<double>& v)
{
  v = c.b.values;
  // the entries of branch l are 4 consecutive (or 1) adds; find them by
  // walking the assembly order again
  std::size_t k = 0;
  for (std::size_t m = 0; m < c.branches.size(); ++m) {
    const auto& b = c.branches[m];
    const int cnt = (b.from >= 0 ? 1 : 0) + (b.to >= 0 ? 1 : 0)
        + (b.from >= 0 && b.to >= 0 ? 2 : 0);
    if (std::cmp_equal(m, l)) {
      const std::array<double, 4> sgn {1.0, 1.0, -1.0, -1.0};
      int t = 0;
      if (b.from >= 0) {
        v[static_cast<std::size_t>(c.b.slot[static_cast<Index>(k + t)])] -=
            b.b * sgn[0];
        ++t;
      }
      if (b.to >= 0) {
        v[static_cast<std::size_t>(c.b.slot[static_cast<Index>(k + t)])] -=
            b.b * sgn[1];
        ++t;
      }
      if (b.from >= 0 && b.to >= 0) {
        v[static_cast<std::size_t>(c.b.slot[static_cast<Index>(k + t)])] -=
            b.b * sgn[2];
        v[static_cast<std::size_t>(c.b.slot[static_cast<Index>(k + t + 1)])] -=
            b.b * sgn[3];
      }
      return;
    }
    k += static_cast<std::size_t>(cnt);
  }
}

/// bridges of the network with the references merged into one node
/// (iterative Tarjan): the islanding outages
std::vector<std::uint8_t> bridges(const DcCase& c)
{
  const Index g = c.n;
  const auto nv = static_cast<std::size_t>(c.n) + 1;
  std::vector<std::vector<std::pair<Index, Index>>> adj(nv);
  for (std::size_t l = 0; l < c.branches.size(); ++l) {
    const auto& b = c.branches[l];
    const Index f = b.from >= 0 ? b.from : g;
    const Index t = b.to >= 0 ? b.to : g;
    adj[static_cast<std::size_t>(f)].emplace_back(t, static_cast<Index>(l));
    adj[static_cast<std::size_t>(t)].emplace_back(f, static_cast<Index>(l));
  }
  std::vector<Index> disc(nv, -1);
  std::vector<Index> low(nv, 0);
  std::vector<std::uint8_t> is_bridge(c.branches.size(), 0);
  Index timer = 0;
  struct Frame
  {
    Index v, parent_edge;
    std::size_t it;
  };
  for (std::size_t s = 0; s < nv; ++s) {
    if (disc[s] >= 0) {
      continue;
    }
    std::vector<Frame> st {
        {.v = static_cast<Index>(s), .parent_edge = -1, .it = 0}};
    disc[s] = low[s] = timer++;
    while (!st.empty()) {
      auto& fr = st.back();
      const auto v = static_cast<std::size_t>(fr.v);
      if (fr.it < adj[v].size()) {
        const auto [w, e] = adj[v][fr.it++];
        if (e == fr.parent_edge) {
          continue;
        }
        const auto wi = static_cast<std::size_t>(w);
        if (disc[wi] < 0) {
          disc[wi] = low[wi] = timer++;
          st.push_back({.v = w, .parent_edge = e, .it = 0});
        } else {
          low[v] = std::min(low[v], disc[wi]);
        }
      } else {
        const Index pe = fr.parent_edge;
        st.pop_back();
        if (!st.empty()) {
          const auto p = static_cast<std::size_t>(st.back().v);
          low[p] = std::min(low[p], low[v]);
          if (low[v] > disc[p]) {
            is_bridge[static_cast<std::size_t>(pe)] = 1;
          }
        }
      }
    }
  }
  return is_bridge;
}

int run_ptdf(const Args& a, const Counter& ctr)
{
  std::println(
      "# ptdf: case n branches monitored method ins_med ins_iqr "
      "sec_med sec_iqr max_rel_diff");
  for (const auto& dir : a.inputs) {
    DcCase c;
    if (!load_case(dir, c)) {
      continue;
    }
    auto sym =
        gtlu::analyze(gtlu::Backend::builtin, c.b.pattern, bench_options());
    if (!sym) {
      continue;
    }
    gtlu::Numeric lu(*sym);
    if (!lu.factor(c.b.values)) {
      continue;
    }
    const Index n = c.n;
    const auto nn = static_cast<std::size_t>(n);
    if (static_cast<double>(n) * static_cast<double>(n) > 1e7) {
      std::println(stderr, "{}: n^2 too large for the full PTDF", c.name);
      continue;
    }
    gtlu::MultiSolver ms(lu);
    std::vector<double> theta(nn * nn);
    for (const int stride : {1, 4, 20}) {
      std::vector<Index> mon;
      for (std::size_t l = 0; l < c.branches.size();
           l += static_cast<std::size_t>(stride))
      {
        mon.push_back(static_cast<Index>(l));
      }
      const auto m = mon.size();
      std::vector<double> sel(m * nn);
      std::vector<double> full(m * nn);
      std::vector<double> rows(m * nn);
      std::vector<double> yt(nn * m);
      std::vector<Index> cp {0};
      std::vector<Index> ri;
      std::vector<double> rv;
      for (const Index l : mon) {
        const auto& b = c.branches[static_cast<std::size_t>(l)];
        if (b.from >= 0) {
          ri.push_back(b.from);
          rv.push_back(b.b);
        }
        if (b.to >= 0) {
          ri.push_back(b.to);
          rv.push_back(-b.b);
        }
        cp.push_back(static_cast<Index>(ri.size()));
      }
      const gtlu::SparseColumns arows {.cols = static_cast<Index>(m),
                                       .col_ptr = cp,
                                       .row_idx = ri,
                                       .values = rv};
      const auto at = [&](Index bus, std::size_t col)
      {
        return bus < 0 ? 0.0
                       : theta[(col * nn) + static_cast<std::size_t>(bus)];
      };
      std::vector<std::function<void()>> fns;
      fns.emplace_back([&] { must(gtlu::ptdf(ms, c.branches, mon, sel)); });
      fns.emplace_back(
          [&]
          {
            // n full solves: B^-1 I in one block call, then the rows
            std::ranges::fill(theta, 0.0);
            for (std::size_t k = 0; k < nn; ++k) {
              theta[(k * nn) + k] = 1.0;
            }
            must(ms.solve(theta, n));
            for (std::size_t k = 0; k < nn; ++k) {
              for (std::size_t t = 0; t < m; ++t) {
                const auto& b = c.branches[static_cast<std::size_t>(mon[t])];
                full[(k * m) + t] = b.b * (at(b.from, k) - at(b.to, k));
              }
            }
          });
      fns.emplace_back(
          [&]
          {
            // one transpose solve per monitored branch (sparse a_m):
            // row m = b_m a_m^T B^-1
            must(ms.solve_sparse(arows, yt, 0, /*transpose=*/true));
            for (std::size_t t = 0; t < m; ++t) {
              for (std::size_t k = 0; k < nn; ++k) {
                rows[(k * m) + t] = yt[(t * nn) + k];
              }
            }
          });
      const auto s = measure(fns, a.reps, ctr);
      const std::array<const char*, 3> names {
          "selected", "full_solves", "transpose_rows"};
      const std::array<double, 3> d {
          0.0, max_rel(full, sel), max_rel(rows, sel)};
      for (std::size_t v = 0; v < 3; ++v) {
        const auto si = stat_of(s[v].ins);
        const auto ss = stat_of(s[v].sec);
        std::println("{} {} {} {} {} {:.6g} {:.3g} {:.6g} {:.3g} {:.3g}",
                     c.name,
                     n,
                     c.branches.size(),
                     m,
                     names[v],
                     si.med,
                     si.iqr,
                     ss.med,
                     ss.iqr,
                     d[v]);
      }
    }
  }
  return 0;
}

// ---- N-1 ----------------------------------------------------------------

struct N1Result
{
  double wall {0.0};
  Index islanded {0};
  Index failed {0};
};

enum class N1Method : std::uint8_t
{
  woodbury,
  refactor,
  lodf,
};

/// Every single-branch outage, on `threads` threads: the largest
/// post-outage |flow| over the other branches (a screening's output),
/// into worst[l] (NaN: islanded / failed).
N1Result screen(const DcCase& c,
                const gtlu::SymbolicPtr& sym,
                const gtlu::Numeric& base,
                const std::vector<double>& theta0,
                const std::vector<double>& f0,
                const std::vector<double>& p,
                N1Method method,
                int threads,
                std::vector<double>& worst)
{
  const auto m = static_cast<Index>(c.branches.size());
  const auto mm = static_cast<std::size_t>(m);
  constexpr Index chunk = 64;
  std::atomic<Index> next {0};
  std::atomic<Index> isl {0};
  std::atomic<Index> fail {0};
  const gtlu::MultiSolver shared(base);
  const auto flow = [&](const gtlu::DcBranch& b, const double* th)
  {
    return b.b
        * ((b.from >= 0 ? th[b.from] : 0.0) - (b.to >= 0 ? th[b.to] : 0.0));
  };
  const auto worst_of = [&](Index l, const double* th)
  {
    double w = 0.0;
    for (Index k = 0; k < m; ++k) {
      if (k != l) {
        w = std::max(
            w, std::abs(flow(c.branches[static_cast<std::size_t>(k)], th)));
      }
    }
    return w;
  };
  std::vector<Index> all(mm);
  for (std::size_t k = 0; k < mm; ++k) {
    all[k] = static_cast<Index>(k);
  }
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const auto work = [&]
  {
    if (method == N1Method::lodf) {
      gtlu::MultiSolver ms(base);
      std::vector<double> tab(mm * chunk);
      std::vector<std::uint8_t> fl(chunk);
      for (Index c0 = next.fetch_add(chunk); c0 < m; c0 = next.fetch_add(chunk))
      {
        const Index c1 = std::min(m, c0 + chunk);
        const std::span<const Index> outs(all.data() + c0,
                                          static_cast<std::size_t>(c1 - c0));
        must(gtlu::lodf(ms, c.branches, outs, all, tab, fl));
        for (Index l = c0; l < c1; ++l) {
          const auto o = static_cast<std::size_t>(l - c0);
          if (fl[o] != 0) {
            isl.fetch_add(1);
            worst[static_cast<std::size_t>(l)] = nan;
            continue;
          }
          const double fl0 = f0[static_cast<std::size_t>(l)];
          double w = 0.0;
          for (std::size_t k = 0; k < mm; ++k) {
            if (std::cmp_not_equal(k, l)) {
              w = std::max(w, std::abs(f0[k] + (tab[(o * mm) + k] * fl0)));
            }
          }
          worst[static_cast<std::size_t>(l)] = w;
        }
      }
      return;
    }
    gtlu::Numeric lu(sym);
    gtlu::LowRankUpdate upd;
    std::vector<double> v;
    std::vector<double> th(p.size());
    for (Index l = next.fetch_add(1); l < m; l = next.fetch_add(1)) {
      if (method == N1Method::woodbury) {
        const std::array<gtlu::DcBranch, 1> br {
            c.branches[static_cast<std::size_t>(l)]};
        if (!gtlu::prepare_branch_outage_into(shared, br, upd)
            || upd.status() != gtlu::Status::ok)
        {
          isl.fetch_add(1);
          worst[static_cast<std::size_t>(l)] = nan;
          continue;
        }
        must(upd.solve_from_base(theta0, th));
      } else {
        values_without(c, l, v);
        // a refactor on the last pivots; a failure re-pivots (factor)
        if (!lu.factored() ? !lu.factor(v) : !lu.refactor(v)) {
          if (!lu.factor(v)) {
            fail.fetch_add(1);
            worst[static_cast<std::size_t>(l)] = nan;
            continue;
          }
        }
        th = p;
        must(lu.solve(th));
      }
      worst[static_cast<std::size_t>(l)] = worst_of(l, th.data());
    }
  };
  const auto t0 = Clock::now();
  {
    std::vector<std::jthread> ts;
    for (int t = 1; t < threads; ++t) {
      ts.emplace_back(work);
    }
    work();
  }
  return {.wall = std::chrono::duration<double>(Clock::now() - t0).count(),
          .islanded = isl.load(),
          .failed = fail.load()};
}

int run_n1(const Args& a, const Counter& ctr)
{
  const int tmax = a.threads > 0
      ? a.threads
      : static_cast<int>(std::max(1U, std::thread::hardware_concurrency() / 2));
  std::println(
      "# n1: case n branches bridges threads method sec_med sec_iqr "
      "ins_med islanded_or_failed max_rel_diff_vs_refactor");
  std::println(
      "# n1acc: case outages_ok max_rel_x_err woodbury_berr_max "
      "woodbury_refined_berr_max refactor_berr_max flag_mismatch "
      "min_rcond_ok max_rcond_island");
  for (const auto& dir : a.inputs) {
    DcCase c;
    if (!load_case(dir, c)) {
      continue;
    }
    auto sym =
        gtlu::analyze(gtlu::Backend::builtin, c.b.pattern, bench_options());
    if (!sym) {
      continue;
    }
    gtlu::Numeric lu(*sym);
    if (!lu.factor(c.b.values)) {
      continue;
    }
    const auto m = c.branches.size();
    const auto br = bridges(c);
    const auto nbridges = std::ranges::count(br, std::uint8_t {1});
    const auto p = random_vec(static_cast<std::size_t>(c.n), 11);
    auto theta0 = p;
    must(lu.solve(theta0));
    std::vector<double> f0(m);
    for (std::size_t l = 0; l < m; ++l) {
      const auto& b = c.branches[l];
      f0[l] = b.b
          * ((b.from >= 0 ? theta0[static_cast<std::size_t>(b.from)] : 0.0)
             - (b.to >= 0 ? theta0[static_cast<std::size_t>(b.to)] : 0.0));
    }
    const std::array<N1Method, 3> methods {
        N1Method::woodbury, N1Method::lodf, N1Method::refactor};
    const std::array<const char*, 3> names {"woodbury", "lodf", "refactor"};
    std::vector<std::vector<double>> worst(3, std::vector<double>(m));
    for (const int threads : {1, tmax}) {
      std::array<std::vector<double>, 3> sec;
      std::array<std::vector<double>, 3> ins;
      std::array<N1Result, 3> res;
      const int reps = std::max(3, a.reps / 2);
      for (int r = 0; r < reps + 1; ++r) {
        for (std::size_t q = 0; q < 3; ++q) {
          if (threads == 1) {
            ctr.start();
          }
          res[q] =
              screen(c, *sym, lu, theta0, f0, p, methods[q], threads, worst[q]);
          const double i1 = threads == 1 ? ctr.stop() : -1.0;
          if (r > 0) {  // the first round is the warm-up
            sec[q].push_back(res[q].wall);
            ins[q].push_back(i1);
          }
        }
      }
      for (std::size_t q = 0; q < 3; ++q) {
        const auto st = stat_of(sec[q]);
        // agreement of the screening output with the refactor's
        double d = 0.0;
        for (std::size_t l = 0; l < m; ++l) {
          if (!std::isnan(worst[q][l]) && !std::isnan(worst[2][l])) {
            d = std::max(d,
                         std::abs(worst[q][l] - worst[2][l])
                             / std::max(1e-300, std::abs(worst[2][l])));
          }
        }
        std::println("{} {} {} {} {} {} {:.6g} {:.3g} {:.6g} {} {:.3g}",
                     c.name,
                     c.n,
                     m,
                     nbridges,
                     threads,
                     names[q],
                     st.med,
                     st.iqr,
                     stat_of(ins[q]).med,
                     res[q].islanded + res[q].failed,
                     d);
      }
    }
    // accuracy: every outage, Woodbury (plain and refined) vs refactor,
    // backward errors on the formed B'
    const gtlu::MultiSolver ms(lu);
    gtlu::Numeric lu2(*sym);
    double max_err = 0.0;
    double berr_w = 0.0;
    double berr_wr = 0.0;
    double berr_r = 0.0;
    double min_rc = 1.0;
    double max_rc_isl = 0.0;
    Index ok = 0;
    Index mismatch = 0;
    std::vector<double> v;
    std::vector<double> xr(p.size());
    for (std::size_t l = 0; l < m; ++l) {
      const std::array<gtlu::DcBranch, 1> out {c.branches[l]};
      auto u = gtlu::prepare_branch_outage(
          ms, out, {.values = c.b.values, .refine_steps = 1});
      if (!u) {
        continue;
      }
      const bool flagged = u->status() != gtlu::Status::ok;
      if (flagged != (br[l] != 0)) {
        ++mismatch;
      }
      if (flagged) {
        max_rc_isl = std::max(max_rc_isl, u->capacitance_rcond());
        continue;
      }
      min_rc = std::min(min_rc, u->capacitance_rcond());
      values_without(c, static_cast<Index>(l), v);
      if (!lu2.factor(v)) {
        continue;
      }
      auto ref = p;
      must(lu2.solve(ref));
      std::vector<double> xw(p.size());
      must(u->solve_from_base(theta0, xw));
      const auto info = u->solve(p, xr);
      ++ok;
      max_err = std::max(max_err, max_rel(xw, ref));
      berr_w = std::max(
          berr_w, gtlu::backward_error(c.b.pattern, v, xw, p).value_or(1.0));
      berr_wr = std::max(
          berr_wr, gtlu::backward_error(c.b.pattern, v, xr, p).value_or(1.0));
      berr_r = std::max(
          berr_r, gtlu::backward_error(c.b.pattern, v, ref, p).value_or(1.0));
      (void)info;
    }
    std::println("{} {} {:.3g} {:.3g} {:.3g} {:.3g} {} {:.3g} {:.3g}",
                 c.name,
                 ok,
                 max_err,
                 berr_w,
                 berr_wr,
                 berr_r,
                 mismatch,
                 min_rc,
                 max_rc_isl);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv)  // NOLINT(bugprone-exception-escape)
{
  try {
    const std::vector<std::string_view> args(argv + 1, argv + argc);
    if (args.empty()) {
      std::println(stderr,
                   "usage: gtlu_mrhs_bench krhs|ptdf|n1 [--reps N] "
                   "[--threads T] [--block B] INPUT...");
      return 2;
    }
    Args a;
    a.mode = std::string(args[0]);
    for (std::size_t i = 1; i < args.size(); ++i) {
      if (args[i] == "--reps" && i + 1 < args.size()) {
        a.reps = std::stoi(std::string(args[++i]));
      } else if (args[i] == "--threads" && i + 1 < args.size()) {
        a.threads = std::stoi(std::string(args[++i]));
      } else if (args[i] == "--block" && i + 1 < args.size()) {
        a.block = std::stoi(std::string(args[++i]));
      } else {
        a.inputs.emplace_back(args[i]);
      }
    }
    const Counter ctr;
    if (!ctr.ok()) {
      std::println(stderr, "note: no perf counter (instructions = -1)");
    }
    if (a.mode == "krhs") {
      return run_krhs(a, ctr);
    }
    if (a.mode == "ptdf") {
      return run_ptdf(a, ctr);
    }
    if (a.mode == "n1") {
      return run_n1(a, ctr);
    }
    std::println(stderr, "unknown mode {}", a.mode);
    return 2;
  } catch (const std::exception& e) {
    std::println(stderr, "gtlu_mrhs_bench: {}", e.what());
    return 1;
  }
}
