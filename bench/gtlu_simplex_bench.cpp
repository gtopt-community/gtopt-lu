// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      gtlu_simplex_bench.cpp
 * @brief     Simplex-like workload for gtlu::BasisLu: a basis path of
 *            single-column replacements, sparse FTRAN / BTRAN per step
 *
 *   gtlu_simplex_bench --pair B0.mtx B1.mtx [options]
 *   gtlu_simplex_bench --lp A.mtx --start S.var [--target T.var] [options]
 *
 * The path.  `--pair`: two bases of one LP (MatrixMarket, columns = the
 * basic columns of [A | I]); the pool of columns is their union
 * (identified by content) and the path exchanges the columns of B0 that
 * are not in B1 for those of B1 that are not in B0, one at a time: each
 * entering column takes the slot, among those still to leave, of the
 * largest |alpha_p| = |(B^-1 a_q)_p| (the exchange lemma guarantees one
 * is nonzero).  `--lp`: the pool is [A | I] (A MatrixMarket, the .var
 * files list the basic variables, j >= cols(A) a logical); with
 * `--target` the exchange path toward T, else a random path (a random
 * nonbasic column enters, the leaving slot is random among |alpha_p| >=
 * 0.1 max).  The path is built once (with BasisLu) and replayed by every
 * method, so all of them see the same sequence of bases.
 *
 * Each step, as in a dual simplex iteration: BTRAN of e_p (the pivot
 * row), FTRAN of a_q (the entering column, kept for the update), then
 * `--rhs K` extra pairs (FTRAN of a random pool column, BTRAN of a random
 * unit vector; the pricing / DSE solves), then the basis change.
 *
 * Methods (`--methods a,b,...`, default all but the slow ones):
 *   ft          BasisLu, Forrest–Tomlin, solve mode automatic
 *   ft_dense    BasisLu, Forrest–Tomlin, dense sweeps only
 *   ft_reuse    as ft, the refactor reuses the current order
 *   pf          BasisLu, product-form update
 *   refactor    BasisLu factor at every step (no update)
 *   gtlu        the current gtlu builtin (threshold pivoting, btf_md):
 *               analyze + factor at every step, dense solves
 *
 * Accuracy is measured off the clock every `--check N` steps: b = B x
 * with a random x, the componentwise backward error (Oettli–Prager) of
 * FTRAN and BTRAN and the forward error.  `--dump-path FILE` writes the
 * pool, the start basis and the steps (text) for an external reference
 * replay (HiGHS HFactor; never linked here); `--path FILE` replays one.
 *
 * Recorded sequences (literature corpus, index entries of kind
 * lp_basis_seq): `--replay replay_K.json [--raw]` replays one recorded
 * INVERT basis and its entering / leaving pairs in place of a built
 * path; `--index INDEX.json [--filter S] [--tier T] [--variant V]` lists
 * the replay files of the matching entries, and `--pick K` replays the
 * K-th of them.
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <print>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtlu/basis_lu.hpp>
#include <gtlu/sparse_lu.hpp>
#include <nlohmann/json.hpp>

#ifdef __linux__
#  include <linux/perf_event.h>
#  include <sys/ioctl.h>
#  include <sys/syscall.h>
#  include <unistd.h>
#endif

namespace
{

using gtlu::Index;
using Clock = std::chrono::steady_clock;

[[nodiscard]] double since(Clock::time_point t0)
{
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

constexpr std::size_t ux(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

/// Listed entries of a solve result below 1e-12 in magnitude (roundoff
/// fill that a simplex code would carry into PRICE).
[[nodiscard]] std::int64_t count_tiny(const gtlu::SparseVec& v)
{
  std::int64_t n = 0;
  if (v.count < 0) {
    for (const double a : v.array) {
      n += a != 0.0 && std::abs(a) < 1e-12 ? 1 : 0;
    }
    return n;
  }
  for (Index t = 0; t < v.count; ++t) {
    const double a = v.array[v.index[t]];
    n += a != 0.0 && std::abs(a) < 1e-12 ? 1 : 0;
  }
  return n;
}

/// Wall time and, with `--instr` on Linux, the user-space instructions
/// retired (perf_event_open) of the measured sections: the instruction
/// count is the noise-robust metric of the benchmark rule.  `--cycles`
/// counts user-space CPU cycles instead.
class Probe
{
public:
  explicit Probe(bool instr, bool cycles = false)
  {
#ifdef __linux__
    if (instr || cycles) {
      perf_event_attr a {};
      a.type = PERF_TYPE_HARDWARE;
      a.size = sizeof a;
      a.config = cycles ? PERF_COUNT_HW_CPU_CYCLES : PERF_COUNT_HW_INSTRUCTIONS;
      a.disabled = 1;
      a.exclude_kernel = 1;
      a.exclude_hv = 1;
      m_fd_ = static_cast<int>(
          syscall(SYS_perf_event_open, &a, 0, -1, -1, 0));  // NOLINT
    }
#else
    (void)instr;
    (void)cycles;
#endif
  }
  Probe(const Probe&) = delete;
  Probe& operator=(const Probe&) = delete;
  Probe(Probe&&) = delete;
  Probe& operator=(Probe&&) = delete;
  ~Probe()
  {
#ifdef __linux__
    if (m_fd_ >= 0) {
      close(m_fd_);
    }
#endif
  }
  [[nodiscard]] Clock::time_point begin() const
  {
#ifdef __linux__
    if (m_fd_ >= 0) {
      ioctl(m_fd_, PERF_EVENT_IOC_ENABLE, 0);  // NOLINT
    }
#endif
    return Clock::now();
  }
  void end(Clock::time_point t0, double& t, std::int64_t& ins)
  {
    t += since(t0);
#ifdef __linux__
    if (m_fd_ >= 0) {
      ioctl(m_fd_, PERF_EVENT_IOC_DISABLE, 0);  // NOLINT
      std::int64_t v = 0;
      if (read(m_fd_, &v, sizeof v) == sizeof v) {
        ins += v - m_last_;
        m_last_ = v;
      }
    }
#else
    (void)ins;
#endif
  }

private:
  int m_fd_ {-1};
  std::int64_t m_last_ {0};
};

/// Columns in CSC (m rows).
struct Pool
{
  Index m {0};
  std::vector<Index> cp {0};
  std::vector<Index> ri;
  std::vector<double> v;

  [[nodiscard]] Index ncols() const
  {
    return static_cast<Index>(cp.size()) - 1;
  }
  [[nodiscard]] gtlu::CscView view() const
  {
    return {
        .n_rows = m,
        .n_cols = ncols(),
        .col_ptr = cp,
        .row_idx = ri,
        .values = v,
    };
  }
  void add_col(std::span<const Index> rows, std::span<const double> vals)
  {
    ri.insert(ri.end(), rows.begin(), rows.end());
    v.insert(v.end(), vals.begin(), vals.end());
    cp.push_back(static_cast<Index>(ri.size()));
  }
};

struct Coo
{
  Index rows {0};
  Index cols {0};
  std::vector<Index> cp;  // CSC after read
  std::vector<Index> ri;
  std::vector<double> v;
};

/// MatrixMarket coordinate real general -> CSC (rows sorted per column).
[[nodiscard]] Coo read_mtx(const std::string& path)
{
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot open " + path);
  }
  std::string line;
  while (std::getline(in, line) && !line.empty() && line[0] == '%') {}
  std::istringstream hdr(line);
  Coo c;
  std::int64_t nnz = 0;
  hdr >> c.rows >> c.cols >> nnz;
  std::vector<Index> r(static_cast<std::size_t>(nnz));
  std::vector<Index> col(static_cast<std::size_t>(nnz));
  std::vector<double> val(static_cast<std::size_t>(nnz));
  for (std::int64_t k = 0; k < nnz; ++k) {
    const auto s = static_cast<std::size_t>(k);
    in >> r[s] >> col[s] >> val[s];
    --r[s];
    --col[s];
  }
  c.cp.assign(ux(c.cols) + 1, 0);
  for (const Index j : col) {
    ++c.cp[ux(j) + 1];
  }
  for (Index j = 0; j < c.cols; ++j) {
    c.cp[ux(j) + 1] += c.cp[ux(j)];
  }
  c.ri.resize(static_cast<std::size_t>(nnz));
  c.v.resize(static_cast<std::size_t>(nnz));
  std::vector<Index> at(c.cp.begin(), c.cp.end() - 1);
  for (std::size_t k = 0; k < r.size(); ++k) {
    const auto q = ux(at[ux(col[k])]++);
    c.ri[q] = r[k];
    c.v[q] = val[k];
  }
  // sort rows inside each column (content identity)
  std::vector<std::pair<Index, double>> tmp;
  for (Index j = 0; j < c.cols; ++j) {
    tmp.clear();
    for (Index q = c.cp[ux(j)]; q < c.cp[ux(j) + 1]; ++q) {
      tmp.emplace_back(c.ri[ux(q)], c.v[ux(q)]);
    }
    std::ranges::sort(tmp);
    for (std::size_t t = 0; t < tmp.size(); ++t) {
      c.ri[ux(c.cp[ux(j)]) + t] = tmp[t].first;
      c.v[ux(c.cp[ux(j)]) + t] = tmp[t].second;
    }
  }
  return c;
}

[[nodiscard]] std::vector<Index> read_var(const std::string& path)
{
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot open " + path);
  }
  std::vector<Index> v;
  Index x = 0;
  while (in >> x) {
    v.push_back(x);
  }
  return v;
}

struct Step
{
  Index leave;  ///< pool column leaving
  Index enter;  ///< pool column entering
  Index extra_col;  ///< pool column of the extra FTRAN
  Index extra_var;  ///< basic pool column whose slot gets the extra BTRAN
};

struct Problem
{
  Pool pool;
  std::vector<Index> start;  ///< pool ids, slot order
  std::vector<Step> steps;
  std::string name;
};

/// Pool from the union of the columns of two bases (by content).
void load_pair(Problem& pb,
               const std::string& f0,
               const std::string& f1,
               std::vector<Index>& target)
{
  const auto b0 = read_mtx(f0);
  const auto b1 = read_mtx(f1);
  if (b0.rows != b1.rows || b0.rows != b0.cols || b1.rows != b1.cols) {
    throw std::runtime_error("--pair: two square bases of one size");
  }
  pb.pool.m = b0.rows;
  std::unordered_map<std::uint64_t, std::vector<Index>> by_hash;
  const auto hash_col = [](const Coo& c, Index j)
  {
    std::uint64_t h = 1469598103934665603ULL;
    for (Index q = c.cp[ux(j)]; q < c.cp[ux(j) + 1]; ++q) {
      const auto r = static_cast<std::uint64_t>(c.ri[ux(q)]);
      std::uint64_t bits = 0;
      const double x = c.v[ux(q)];
      std::memcpy(&bits, &x, sizeof bits);
      h = (h ^ r) * 1099511628211ULL;
      h = (h ^ bits) * 1099511628211ULL;
    }
    return h;
  };
  const auto intern = [&](const Coo& c, Index j) -> Index
  {
    const auto h = hash_col(c, j);
    const Index b = c.cp[ux(j)];
    const Index e = c.cp[ux(j) + 1];
    for (const Index id : by_hash[h]) {
      const Index pb0 = pb.pool.cp[ux(id)];
      const Index pe0 = pb.pool.cp[ux(id) + 1];
      if (pe0 - pb0 == e - b
          && std::equal(pb.pool.ri.begin() + pb0,
                        pb.pool.ri.begin() + pe0,
                        c.ri.begin() + b)
          && std::equal(pb.pool.v.begin() + pb0,
                        pb.pool.v.begin() + pe0,
                        c.v.begin() + b))
      {
        return id;
      }
    }
    const Index id = pb.pool.ncols();
    pb.pool.add_col(std::span(c.ri).subspan(ux(b), ux(e - b)),
                    std::span(c.v).subspan(ux(b), ux(e - b)));
    by_hash[h].push_back(id);
    return id;
  };
  for (Index j = 0; j < b0.cols; ++j) {
    pb.start.push_back(intern(b0, j));
  }
  for (Index j = 0; j < b1.cols; ++j) {
    target.push_back(intern(b1, j));
  }
}

/// Pool [A | I].
void load_lp(Problem& pb,
             const std::string& fa,
             const std::string& fs,
             const std::string& ft,
             std::vector<Index>& target)
{
  const auto a = read_mtx(fa);
  pb.pool.m = a.rows;
  pb.pool.cp = a.cp;
  pb.pool.ri = a.ri;
  pb.pool.v = a.v;
  for (Index i = 0; i < a.rows; ++i) {
    const std::array<Index, 1> r {i};
    const std::array<double, 1> one {1.0};
    pb.pool.add_col(r, one);
  }
  pb.start = read_var(fs);
  if (!ft.empty()) {
    target = read_var(ft);
  }
}

/// The path: exchange toward `target` (non-empty) or random.
void make_path(Problem& pb,
               const std::vector<Index>& target,
               Index max_steps,
               std::uint32_t seed)
{
  const Index m = pb.pool.m;
  const Index nc = pb.pool.ncols();
  std::mt19937 rng(seed);
  std::vector<Index> basic = pb.start;
  std::vector<Index> slot_of(ux(nc), -1);
  for (Index s = 0; s < m; ++s) {
    slot_of[ux(basic[ux(s)])] = s;
  }
  std::vector<std::uint8_t> in_target(ux(nc), 0);
  for (const Index c : target) {
    in_target[ux(c)] = 1;
  }
  std::vector<Index> entering;
  for (const Index c : target) {
    if (slot_of[ux(c)] < 0) {
      entering.push_back(c);
    }
  }
  std::ranges::shuffle(entering, rng);
  gtlu::BasisLu lu;
  if (auto f = lu.factor(pb.pool.view(), basic); !f) {
    throw std::runtime_error("start basis: " + f.error().message);
  }
  gtlu::SparseVec x(m);
  std::uniform_int_distribution<Index> any_col(0, nc - 1);
  std::uniform_int_distribution<Index> any_slot(0, m - 1);
  std::size_t next = 0;
  Index fails = 0;
  while (std::cmp_less(pb.steps.size(), max_steps)) {
    Index q = -1;
    if (!target.empty()) {
      if (next >= entering.size()) {
        break;
      }
      q = entering[next++];
    } else {
      q = any_col(rng);
      while (slot_of[ux(q)] >= 0) {
        q = any_col(rng);
      }
    }
    x.clear();
    for (Index t = pb.pool.cp[ux(q)]; t < pb.pool.cp[ux(q) + 1]; ++t) {
      x.push(pb.pool.ri[ux(t)], pb.pool.v[ux(t)]);
    }
    lu.ftran(x, /*save_spike=*/true);
    double amax = 0.0;
    for (Index t = 0; t < x.count; ++t) {
      const Index s = x.index[t];
      if (target.empty() || in_target[ux(basic[ux(s)])] == 0) {
        amax = std::max(amax, std::abs(x.array[s]));
      }
    }
    if (amax < 1e-9) {
      if (!target.empty() && ++fails < 1000) {
        entering.push_back(q);  // later, after other exchanges
      }
      continue;
    }
    Index p = -1;
    if (!target.empty()) {
      double best = 0.0;
      for (Index t = 0; t < x.count; ++t) {
        const Index s = x.index[t];
        const double a = std::abs(x.array[s]);
        if (in_target[ux(basic[ux(s)])] == 0 && a > best) {
          best = a;
          p = s;
        }
      }
    } else {
      std::vector<Index> cand;
      for (Index t = 0; t < x.count; ++t) {
        const Index s = x.index[t];
        if (std::abs(x.array[s]) >= 0.1 * amax) {
          cand.push_back(s);
        }
      }
      p = cand[ux(std::uniform_int_distribution<Index>(
          0, static_cast<Index>(cand.size()) - 1)(rng))];
    }
    const Index leave = basic[ux(p)];
    Index extra_col = any_col(rng);
    while (slot_of[ux(extra_col)] >= 0) {
      extra_col = any_col(rng);
    }
    const Index extra_var = basic[ux(any_slot(rng))];
    pb.steps.push_back({
        .leave = leave,
        .enter = q,
        .extra_col = extra_col,
        .extra_var = extra_var,
    });
    const auto st = lu.update(x, p);
    basic[ux(p)] = q;
    slot_of[ux(q)] = p;
    slot_of[ux(leave)] = -1;
    if (st != gtlu::UpdateStatus::ok) {
      if (auto f = lu.factor(pb.pool.view(), basic); !f) {
        throw std::runtime_error("path basis singular: " + f.error().message);
      }
    }
  }
}

void dump_path(const Problem& pb, const std::string& file)
{
  std::ofstream out(file);
  const auto& p = pb.pool;
  std::println(out, "gtlu-path 1");
  std::println(out, "{} {} {}", p.m, p.ncols(), p.ri.size());
  for (const Index c : p.cp) {
    std::print(out, "{} ", c);
  }
  std::println(out);
  for (const Index r : p.ri) {
    std::print(out, "{} ", r);
  }
  std::println(out);
  for (const double v : p.v) {
    std::print(out, "{:.17g} ", v);
  }
  std::println(out);
  std::println(out, "{}", pb.start.size());
  for (const Index s : pb.start) {
    std::print(out, "{} ", s);
  }
  std::println(out);
  std::println(out, "{}", pb.steps.size());
  for (const auto& s : pb.steps) {
    std::println(
        out, "{} {} {} {}", s.leave, s.enter, s.extra_col, s.extra_var);
  }
}

/// Reads a path written by dump_path (no path search: the replay of a
/// recorded or earlier built path, and a profile of the replay alone).
void load_path(Problem& pb, const std::string& file)
{
  std::ifstream in(file);
  std::string magic;
  int ver = 0;
  in >> magic >> ver;
  if (!in || magic != "gtlu-path" || ver != 1) {
    throw std::runtime_error(file + ": not a gtlu-path 1 file");
  }
  Index m = 0;
  Index nc = 0;
  std::int64_t nnz = 0;
  in >> m >> nc >> nnz;
  if (!in || m <= 0 || nc < 0 || nnz < 0) {
    throw std::runtime_error(file + ": bad sizes");
  }
  auto& p = pb.pool;
  p.m = m;
  p.cp.assign(ux(nc) + 1, 0);
  p.ri.assign(static_cast<std::size_t>(nnz), 0);
  p.v.assign(static_cast<std::size_t>(nnz), 0.0);
  for (auto& x : p.cp) {
    in >> x;
  }
  for (auto& x : p.ri) {
    in >> x;
  }
  for (auto& x : p.v) {
    in >> x;
  }
  std::size_t ns = 0;
  in >> ns;
  pb.start.assign(ns, 0);
  for (auto& x : pb.start) {
    in >> x;
  }
  std::size_t nsteps = 0;
  in >> nsteps;
  pb.steps.assign(nsteps, Step {});
  for (auto& st : pb.steps) {
    in >> st.leave >> st.enter >> st.extra_col >> st.extra_var;
  }
  if (!in || std::cmp_not_equal(ns, m)) {
    throw std::runtime_error(file + ": truncated path");
  }
  pb.name = file;
}

// ------------------------------------------------- recorded sequences

/// Reads one recorded basis sequence (a replay_K.json of the literature
/// corpus, entries of kind lp_basis_seq): `matrix` (A, Matrix Market,
/// relative to the file; `matrix_raw` with `raw`), `basis` (column of
/// [A I] per position, j >= n the slack e_(j-n)) and `updates` ([j, p]:
/// column j enters at position p).  The extra FTRAN / BTRAN of each step
/// are drawn as make_path draws them (`seed`).
void load_replay(Problem& pb,
                 const std::string& file,
                 bool raw,
                 std::uint32_t seed)
{
  std::ifstream in(file);
  if (!in) {
    throw std::runtime_error(file + ": cannot open");
  }
  const auto rep = nlohmann::json::parse(in);
  const auto dir = std::filesystem::path(file).parent_path();
  const auto mat = rep.at(raw ? "matrix_raw" : "matrix").get<std::string>();
  pb.steps.clear();
  {
    // the pool is [A I]: load_lp without the start / target files
    const auto a = read_mtx((dir / mat).string());
    pb.pool = Pool {};
    pb.pool.m = a.rows;
    pb.pool.cp = a.cp;
    pb.pool.ri = a.ri;
    pb.pool.v = a.v;
    for (Index i = 0; i < a.rows; ++i) {
      const std::array<Index, 1> r {i};
      const std::array<double, 1> one {1.0};
      pb.pool.add_col(r, one);
    }
  }
  const Index m = pb.pool.m;
  const Index nc = pb.pool.ncols();
  pb.start = rep.at("basis").get<std::vector<Index>>();
  if (std::cmp_not_equal(pb.start.size(), m)) {
    throw std::runtime_error(file + ": basis size is not m");
  }
  std::vector<Index> basic = pb.start;
  std::vector<Index> slot_of(ux(nc), -1);
  for (Index s = 0; s < m; ++s) {
    const Index c = basic[ux(s)];
    if (c < 0 || c >= nc) {
      throw std::runtime_error(file + ": basis column out of range");
    }
    slot_of[ux(c)] = s;
  }
  std::mt19937 rng(seed);
  std::uniform_int_distribution<Index> any_col(0, nc - 1);
  std::uniform_int_distribution<Index> any_slot(0, m - 1);
  // the recorded pivots are checked on the way: a recorded exchange whose
  // pivot is (near) zero makes the basis singular (the recording solver
  // repaired it at its next INVERT); the replay stops before it
  gtlu::BasisLu lu;
  if (auto f = lu.factor(pb.pool.view(), basic); !f) {
    throw std::runtime_error(file + ": start basis: " + f.error().message);
  }
  gtlu::SparseVec x(m);
  const auto& ups = rep.at("updates");
  for (const auto& u : ups) {
    const auto j = u.at(0).get<Index>();
    const auto p = u.at(1).get<Index>();
    if (j < 0 || j >= nc || p < 0 || p >= m) {
      throw std::runtime_error(file + ": update out of range");
    }
    x.clear();
    for (Index t = pb.pool.cp[ux(j)]; t < pb.pool.cp[ux(j) + 1]; ++t) {
      x.push(pb.pool.ri[ux(t)], pb.pool.v[ux(t)]);
    }
    lu.ftran(x, /*save_spike=*/true);
    double amax = 0.0;
    for (Index t = 0; t < x.count; ++t) {
      amax = std::max(amax, std::abs(x.array[x.index[t]]));
    }
    if (!(std::abs(x.array[p]) > 1e-9 * amax)) {
      std::println(
          "replay: step {} of {} has a zero pivot (singular "
          "basis next); {} steps kept",
          pb.steps.size(),
          ups.size(),
          pb.steps.size());
      break;
    }
    const Index leave = basic[ux(p)];
    Index extra_col = any_col(rng);
    while (slot_of[ux(extra_col)] >= 0 && m < nc) {
      extra_col = any_col(rng);
    }
    pb.steps.push_back({
        .leave = leave,
        .enter = j,
        .extra_col = extra_col,
        .extra_var = basic[ux(any_slot(rng))],
    });
    basic[ux(p)] = j;
    slot_of[ux(leave)] = -1;
    slot_of[ux(j)] = p;
    if (lu.update(x, p) != gtlu::UpdateStatus::ok) {
      if (auto f = lu.factor(pb.pool.view(), basic); !f) {
        throw std::runtime_error(file + ": " + f.error().message);
      }
    }
  }
  pb.name = file;
}

/// The replay files of the lp_basis_seq entries of a corpus index
/// (`matrices[]`; paths relative to the index's directory) whose name
/// contains `filter`, of tier `tier` and variant `variant` (empty: any).
[[nodiscard]] std::vector<std::string> index_replays(const std::string& index,
                                                     const std::string& filter,
                                                     const std::string& tier,
                                                     const std::string& variant)
{
  std::ifstream in(index);
  if (!in) {
    throw std::runtime_error(index + ": cannot open");
  }
  const auto doc = nlohmann::json::parse(in);
  const auto root = std::filesystem::path(index).parent_path();
  std::vector<std::string> out;
  for (const auto& e : doc.at("matrices")) {
    if (e.value("kind", std::string()) != "lp_basis_seq") {
      continue;
    }
    const auto name = e.value("name", std::string());
    if (!filter.empty() && !name.contains(filter)) {
      continue;
    }
    if (!tier.empty() && e.value("tier", std::string()) != tier) {
      continue;
    }
    if (!variant.empty() && e.value("variant", std::string()) != variant) {
      continue;
    }
    for (const auto& rp : e.value("updates", std::vector<std::string> {})) {
      out.push_back((root / rp).string());
    }
  }
  return out;
}

// ---------------------------------------------------------------- accuracy

/// B of `basic` as CSC (for the residuals and the gtlu baseline).
void basis_csc(const Pool& p,
               const std::vector<Index>& basic,
               std::vector<Index>& cp,
               std::vector<Index>& ri,
               std::vector<double>& v)
{
  cp.assign(1, 0);
  ri.clear();
  v.clear();
  for (const Index c : basic) {
    for (Index q = p.cp[ux(c)]; q < p.cp[ux(c) + 1]; ++q) {
      ri.push_back(p.ri[ux(q)]);
      v.push_back(p.v[ux(q)]);
    }
    cp.push_back(static_cast<Index>(ri.size()));
  }
}

struct Accuracy
{
  double berr_ftran {0.0};
  double berr_btran {0.0};
  double fwd_ftran {0.0};
  double fwd_btran {0.0};
  void merge(const Accuracy& o)
  {
    berr_ftran = std::max(berr_ftran, o.berr_ftran);
    berr_btran = std::max(berr_btran, o.berr_btran);
    fwd_ftran = std::max(fwd_ftran, o.fwd_ftran);
    fwd_btran = std::max(fwd_btran, o.fwd_btran);
  }
};

/// Componentwise backward error max_i |b − B x|_i / (|B||x| + |b|)_i and
/// the forward error ||x − x_true|| / ||x_true||, through `solve`
/// (FTRAN: B x = b; BTRAN: B^T y = c).
template<class Solve>
[[nodiscard]] std::pair<double, double> accuracy_of(
    const Pool& p,
    const std::vector<Index>& basic,
    bool transpose,
    std::mt19937& rng,
    Solve solve)
{
  const Index m = p.m;
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> xt(ux(m));
  for (auto& a : xt) {
    a = u(rng);
  }
  std::vector<double> b(ux(m), 0.0);
  std::vector<double> den(ux(m), 0.0);
  const auto apply = [&](const std::vector<double>& x,
                         std::vector<double>& y,
                         std::vector<double>* ad)
  {
    std::ranges::fill(y, 0.0);
    if (ad != nullptr) {
      std::ranges::fill(*ad, 0.0);
    }
    for (Index s = 0; s < m; ++s) {
      const Index c = basic[ux(s)];
      for (Index q = p.cp[ux(c)]; q < p.cp[ux(c) + 1]; ++q) {
        const Index r = p.ri[ux(q)];
        const double a = p.v[ux(q)];
        if (transpose) {
          y[ux(s)] += a * x[ux(r)];
          if (ad != nullptr) {
            (*ad)[ux(s)] += std::abs(a * x[ux(r)]);
          }
        } else {
          y[ux(r)] += a * x[ux(s)];
          if (ad != nullptr) {
            (*ad)[ux(r)] += std::abs(a * x[ux(s)]);
          }
        }
      }
    }
  };
  apply(xt, b, nullptr);
  std::vector<double> x = b;
  solve(x);
  std::vector<double> bx(ux(m));
  apply(x, bx, &den);
  double berr = 0.0;
  double fe = 0.0;
  double xn = 0.0;
  for (Index i = 0; i < m; ++i) {
    const double r = std::abs(b[ux(i)] - bx[ux(i)]);
    const double d = den[ux(i)] + std::abs(b[ux(i)]);
    if (r > 0.0) {
      berr = std::max(berr, d > 0.0 ? r / d : 1.0);
    }
    fe = std::max(fe, std::abs(x[ux(i)] - xt[ux(i)]));
    xn = std::max(xn, std::abs(xt[ux(i)]));
  }
  return {berr, fe / xn};
}

// ---------------------------------------------------------------- replay

struct Result
{
  std::string method;
  double t_btran {0.0};  ///< s, sum over steps
  double t_ftran {0.0};
  double t_extra {0.0};
  double t_update {0.0};  ///< the updates
  double t_factor {0.0};  ///< the refactors
  double t_total {0.0};
  std::int64_t i_btran {0};  ///< instructions (--instr) or cycles
  const char* counter {"instructions"};  ///< what the i_* fields count
  std::int64_t i_ftran {0};
  std::int64_t i_extra {0};
  std::int64_t i_update {0};
  std::int64_t i_factor {0};
  /// result nonzeros summed over the steps: BTRAN(e_p), FTRAN(a_q),
  /// extra FTRAN, extra BTRAN
  std::array<std::int64_t, 4> res_nnz {};
  /// entries with |x| < 1e-12 in the BTRAN e_p / FTRAN a_q results
  std::array<std::int64_t, 2> res_tiny {};
  std::int64_t refactors {0};
  std::int64_t factor_work {0};  ///< BasisLuStats::factor_work, summed
  /// BasisLuStats::solve_work_since_factor (solves and updates), summed
  std::int64_t solve_work {0};
  std::int64_t unstable {0};
  std::int64_t steps {0};
  double avg_factor_nnz {0.0};
  Accuracy acc {};
  gtlu::BasisLuStats stats {};
};

struct Config
{
  Index rhs {1};
  Index check {0};
  Index update_limit {100};
  double drop {1e-14};
  bool instr {false};
  bool cycles {false};  ///< count cycles instead of instructions
  std::uint32_t seed {1};
  double hyper_density {gtlu::BasisLuOptions {}.hyper_density};
  bool drop_in_solves {true};
  bool park {true};
  double hyper_budget {gtlu::BasisLuOptions {}.hyper_budget};
  double headroom {gtlu::BasisLuOptions {}.storage_headroom};
  double roundoff {gtlu::BasisLuOptions {}.roundoff_drop};
  std::string solve_modes {"a,h,d"};  ///< compare_solves: auto/hyper/dense
};

[[nodiscard]] Result replay_basislu(const Problem& pb,
                                    const std::string& method,
                                    const Config& cfg)
{
  gtlu::BasisLuOptions o;
  o.update_limit = cfg.update_limit;
  o.drop_tolerance = cfg.drop;
  o.hyper_density = cfg.hyper_density;
  o.drop_in_solves = cfg.drop_in_solves;
  o.park_rejected_rows = cfg.park;
  o.hyper_budget = cfg.hyper_budget;
  o.storage_headroom = cfg.headroom;
  o.roundoff_drop = cfg.roundoff;
  bool every = false;
  bool reuse = false;
  if (method == "ft_dense") {
    o.solve_mode = gtlu::SolveMode::dense;
  } else if (method == "ft_hyper") {
    o.solve_mode = gtlu::SolveMode::hypersparse;
  } else if (method == "pf") {
    o.update = gtlu::UpdateMethod::product_form;
  } else if (method == "refactor") {
    every = true;
  } else if (method == "ft_reuse") {
    reuse = true;
  }
  const Index m = pb.pool.m;
  const auto view = pb.pool.view();
  std::vector<Index> basic = pb.start;
  std::vector<Index> slot_of(ux(pb.pool.ncols()), -1);
  for (Index s = 0; s < m; ++s) {
    slot_of[ux(basic[ux(s)])] = s;
  }
  gtlu::BasisLu lu(o);
  Probe probe(cfg.instr, cfg.cycles);
  Result res;
  res.counter = cfg.cycles ? "cycles" : "instructions";
  res.method = method;
  if (auto f = lu.factor(view, basic); !f) {
    throw std::runtime_error("factor: " + f.error().message);
  }
  gtlu::SparseVec ep(m);
  gtlu::SparseVec aq(m);
  gtlu::SparseVec ex(m);
  std::mt19937 rng(cfg.seed);
  double nnz_sum = 0.0;
  for (std::size_t k = 0; k < pb.steps.size(); ++k) {
    const auto& st = pb.steps[k];
    const Index p = slot_of[ux(st.leave)];
    auto t0 = probe.begin();
    ep.clear();
    ep.push(p, 1.0);
    lu.btran(ep);
    probe.end(t0, res.t_btran, res.i_btran);
    res.res_nnz[0] += ep.count;
    res.res_tiny[0] += count_tiny(ep);
    t0 = probe.begin();
    aq.clear();
    for (Index t = pb.pool.cp[ux(st.enter)]; t < pb.pool.cp[ux(st.enter) + 1];
         ++t)
    {
      aq.push(pb.pool.ri[ux(t)], pb.pool.v[ux(t)]);
    }
    lu.ftran(aq, /*save_spike=*/true);
    probe.end(t0, res.t_ftran, res.i_ftran);
    res.res_nnz[1] += aq.count;
    res.res_tiny[1] += count_tiny(aq);
    t0 = probe.begin();
    for (Index r = 0; r < cfg.rhs; ++r) {
      ex.clear();
      for (Index t = pb.pool.cp[ux(st.extra_col)];
           t < pb.pool.cp[ux(st.extra_col) + 1];
           ++t)
      {
        ex.push(pb.pool.ri[ux(t)], pb.pool.v[ux(t)]);
      }
      lu.ftran(ex);
      res.res_nnz[2] += ex.count;
      ex.clear();
      ex.push(slot_of[ux(st.extra_var)], 1.0);
      lu.btran(ex);
      res.res_nnz[3] += ex.count;
    }
    probe.end(t0, res.t_extra, res.i_extra);
    t0 = probe.begin();
    basic[ux(p)] = st.enter;
    slot_of[ux(st.enter)] = p;
    slot_of[ux(st.leave)] = -1;
    gtlu::UpdateStatus us = gtlu::UpdateStatus::refactor_needed;
    if (!every) {
      us = lu.update(aq, p);
    }
    probe.end(t0, res.t_update, res.i_update);
    if (us != gtlu::UpdateStatus::ok) {
      res.solve_work += lu.stats().solve_work_since_factor;
      t0 = probe.begin();
      res.unstable += us == gtlu::UpdateStatus::unstable ? 1 : 0;
      ++res.refactors;
      const auto f = reuse && us == gtlu::UpdateStatus::refactor_needed
          ? lu.refactor(view, basic)
          : lu.factor(view, basic);
      if (!f) {
        throw std::runtime_error("refactor: " + f.error().message);
      }
      probe.end(t0, res.t_factor, res.i_factor);
      res.factor_work += lu.stats().factor_work;
    }
    nnz_sum +=
        static_cast<double>(lu.l_nnz() + lu.u_nnz() + lu.update_nnz() + m);
    if (cfg.check > 0 && (k + 1) % static_cast<std::size_t>(cfg.check) == 0) {
      Accuracy a;  // off the clock
      std::tie(a.berr_ftran, a.fwd_ftran) = accuracy_of(
          pb.pool,
          basic,
          /*transpose=*/false,
          rng,
          [&](std::vector<double>& x) { lu.ftran(std::span<double>(x)); });
      std::tie(a.berr_btran, a.fwd_btran) = accuracy_of(
          pb.pool,
          basic,
          /*transpose=*/true,
          rng,
          [&](std::vector<double>& x) { lu.btran(std::span<double>(x)); });
      res.acc.merge(a);
    }
  }
  res.t_total =
      res.t_btran + res.t_ftran + res.t_extra + res.t_update + res.t_factor;
  res.steps = static_cast<std::int64_t>(pb.steps.size());
  res.avg_factor_nnz = nnz_sum / std::max(1.0, static_cast<double>(res.steps));
  res.stats = lu.stats();
  res.solve_work += res.stats.solve_work_since_factor;

  return res;
}

/// A gtlu solve that must succeed (the factor did).
void check_ok(const gtlu::Expected<>& r)
{
  if (!r) {
    throw std::runtime_error("gtlu solve: " + r.error().message);
  }
}

/// The current gtlu builtin LU: a new pattern every step (analyze +
/// factor, threshold pivoting with btf_md), dense solves.
[[nodiscard]] Result replay_gtlu(const Problem& pb, const Config& cfg)
{
  const Index m = pb.pool.m;
  std::vector<Index> basic = pb.start;
  std::vector<Index> slot_of(ux(pb.pool.ncols()), -1);
  for (Index s = 0; s < m; ++s) {
    slot_of[ux(basic[ux(s)])] = s;
  }
  const gtlu::Options opts {
      .pivoting = gtlu::Pivoting::threshold,
      .ordering = gtlu::Ordering::btf_md,
  };
  std::vector<Index> cp;
  std::vector<Index> ri;
  std::vector<double> v;
  Probe probe(cfg.instr, cfg.cycles);
  Result res;
  res.counter = cfg.cycles ? "cycles" : "instructions";
  res.method = "gtlu";
  std::unique_ptr<gtlu::Numeric> num;
  const auto refactor = [&]
  {
    basis_csc(pb.pool, basic, cp, ri, v);
    gtlu::Pattern pat;
    pat.n = m;
    pat.col_ptr = gtlu::IndexVector<Index>(cp.begin(), cp.end());
    // analyze wants sorted rows per column: the pool columns are sorted
    pat.row_idx = gtlu::IndexVector<Index>(ri.begin(), ri.end());
    auto sym = gtlu::analyze(gtlu::Backend::builtin, std::move(pat), opts);
    if (!sym) {
      throw std::runtime_error("gtlu analyze: " + sym.error().message);
    }
    num = std::make_unique<gtlu::Numeric>(*sym);
    if (auto f = num->factor(v); !f) {
      throw std::runtime_error("gtlu factor: " + f.error().message);
    }
  };
  refactor();
  std::vector<double> d(ux(m), 0.0);
  std::mt19937 rng(cfg.seed);
  double nnz_sum = 0.0;
  for (std::size_t k = 0; k < pb.steps.size(); ++k) {
    const auto& st = pb.steps[k];
    const Index p = slot_of[ux(st.leave)];
    auto t0 = probe.begin();
    std::ranges::fill(d, 0.0);
    d[ux(p)] = 1.0;
    check_ok(num->solve_transpose(d));
    probe.end(t0, res.t_btran, res.i_btran);
    t0 = probe.begin();
    std::ranges::fill(d, 0.0);
    for (Index t = pb.pool.cp[ux(st.enter)]; t < pb.pool.cp[ux(st.enter) + 1];
         ++t)
    {
      d[ux(pb.pool.ri[ux(t)])] = pb.pool.v[ux(t)];
    }
    check_ok(num->solve(d));
    probe.end(t0, res.t_ftran, res.i_ftran);
    t0 = probe.begin();
    for (Index r = 0; r < cfg.rhs; ++r) {
      std::ranges::fill(d, 0.0);
      for (Index t = pb.pool.cp[ux(st.extra_col)];
           t < pb.pool.cp[ux(st.extra_col) + 1];
           ++t)
      {
        d[ux(pb.pool.ri[ux(t)])] = pb.pool.v[ux(t)];
      }
      check_ok(num->solve(d));
      std::ranges::fill(d, 0.0);
      d[ux(slot_of[ux(st.extra_var)])] = 1.0;
      check_ok(num->solve_transpose(d));
    }
    probe.end(t0, res.t_extra, res.i_extra);
    t0 = probe.begin();
    basic[ux(p)] = st.enter;
    slot_of[ux(st.enter)] = p;
    slot_of[ux(st.leave)] = -1;
    refactor();
    ++res.refactors;
    probe.end(t0, res.t_factor, res.i_factor);
    nnz_sum += static_cast<double>(num->fill_nnz());
    if (cfg.check > 0 && (k + 1) % static_cast<std::size_t>(cfg.check) == 0) {
      Accuracy a;
      std::tie(a.berr_ftran, a.fwd_ftran) =
          accuracy_of(pb.pool,
                      basic,
                      /*transpose=*/false,
                      rng,
                      [&](std::vector<double>& x) { check_ok(num->solve(x)); });
      std::tie(a.berr_btran, a.fwd_btran) = accuracy_of(
          pb.pool,
          basic,
          /*transpose=*/true,
          rng,
          [&](std::vector<double>& x) { check_ok(num->solve_transpose(x)); });
      res.acc.merge(a);
    }
  }
  res.t_total =
      res.t_btran + res.t_ftran + res.t_extra + res.t_update + res.t_factor;
  res.steps = static_cast<std::int64_t>(pb.steps.size());
  res.avg_factor_nnz = nnz_sum / std::max(1.0, static_cast<double>(res.steps));
  return res;
}

/// One factor of the start basis: BasisLu (Markowitz + triangular
/// phase) vs the gtlu builtin threshold LU with btf_md / btf orders.
void compare_factor(const Problem& pb, Index reps)
{
  const Index m = pb.pool.m;
  std::vector<Index> cp;
  std::vector<Index> ri;
  std::vector<double> v;
  basis_csc(pb.pool, pb.start, cp, ri, v);
  const gtlu::CscView bv {
      .n_rows = m,
      .n_cols = m,
      .col_ptr = cp,
      .row_idx = ri,
      .values = v,
  };
  std::println("factor of the start basis (m = {}, nnz = {}), best of {}:",
               m,
               ri.size(),
               reps);
  std::println("  {:<26} {:>11} {:>11} {:>11} {:>10} {:>9} {:>9}",
               "method",
               "analyze ms",
               "factor ms",
               "total ms",
               "L+U+diag",
               "kernel",
               "growth");
  {
    gtlu::BasisLu lu;
    double best = 1e300;
    for (Index r = 0; r < reps; ++r) {
      const auto t0 = Clock::now();
      if (auto f = lu.factor(bv); !f) {
        std::println("  BasisLu factor failed: {}", f.error().message);
        return;
      }
      best = std::min(best, since(t0));
    }
    std::println("  {:<26} {:>11} {:>11.3f} {:>11.3f} {:>10} {:>9} {:>9.2e}",
                 "BasisLu Markowitz",
                 "-",
                 1e3 * best,
                 1e3 * best,
                 lu.l_nnz() + lu.u_nnz() + m,
                 lu.stats().kernel_dim,
                 lu.stats().growth);
    std::println("    L {}  U {}  work Ucol/Urow/Lrow {}/{}/{}",
                 lu.l_nnz(),
                 lu.u_nnz(),
                 lu.stats().work_u_cols,
                 lu.stats().work_u_rows,
                 lu.stats().work_l_rows);
    double best_re = 1e300;
    for (Index r = 0; r < reps; ++r) {
      const auto t0 = Clock::now();
      if (const auto f = lu.refactor(bv); !f) {
        break;
      }
      best_re = std::min(best_re, since(t0));
    }
    std::println("  {:<26} {:>11} {:>11.3f} {:>11.3f} {:>10} {:>9} {:>9.2e}",
                 "BasisLu refactor (order)",
                 "-",
                 1e3 * best_re,
                 1e3 * best_re,
                 lu.l_nnz() + lu.u_nnz() + m,
                 "-",
                 lu.stats().growth);
  }
  for (const auto ord : {gtlu::Ordering::btf_md, gtlu::Ordering::btf}) {
    const gtlu::Options opts {
        .pivoting = gtlu::Pivoting::threshold,
        .ordering = ord,
    };
    double best_an = 1e300;
    double best_f = 1e300;
    std::size_t fill = 0;
    double growth = -1.0;
    for (Index r = 0; r < reps; ++r) {
      gtlu::Pattern pat;
      pat.n = m;
      pat.col_ptr = gtlu::IndexVector<Index>(cp.begin(), cp.end());
      pat.row_idx = gtlu::IndexVector<Index>(ri.begin(), ri.end());
      auto t0 = Clock::now();
      auto sym = gtlu::analyze(gtlu::Backend::builtin, std::move(pat), opts);
      best_an = std::min(best_an, since(t0));
      if (!sym) {
        std::println("  gtlu analyze failed: {}", sym.error().message);
        break;
      }
      gtlu::Numeric num(*sym);
      t0 = Clock::now();
      if (auto f = num.factor(v); !f) {
        std::println("  gtlu factor failed: {}", f.error().message);
        break;
      }
      best_f = std::min(best_f, since(t0));
      fill = num.fill_nnz();
      growth = num.stats().last_growth;
    }
    std::println(
        "  {:<26} {:>11.3f} {:>11.3f} {:>11.3f} {:>10} {:>9} {:>9.2e}",
        std::string("gtlu threshold ") + std::string(gtlu::ordering_name(ord)),
        1e3 * best_an,
        1e3 * best_f,
        1e3 * (best_an + best_f),
        fill,
        "-",
        growth);
  }
}

/// The factors applied to a dense vector, measured against a hypersparse
/// one: time per FTRAN / BTRAN of unit vectors and pool columns.
void compare_solves(const Problem& pb, Index n, const Config& cfg)
{
  const Index m = pb.pool.m;
  std::mt19937 rng(5);  // NOLINT(bugprone-random-generator-seed) reproducible
  std::uniform_int_distribution<Index> col(0, pb.pool.ncols() - 1);
  std::uniform_int_distribution<Index> slot(0, m - 1);
  std::vector<Index> cols(ux(n));
  std::vector<Index> slots(ux(n));
  for (Index k = 0; k < n; ++k) {
    cols[ux(k)] = col(rng);
    slots[ux(k)] = slot(rng);
  }
  std::println("solves on the start basis, {} right-hand sides, us each:", n);
  std::println("  {:<14} {:>12} {:>12} {:>14} {:>14}",
               "mode",
               "ftran(a_q)",
               "btran(e_p)",
               "ftran res nnz",
               "btran res nnz");
  for (const auto mode : {gtlu::SolveMode::automatic,
                          gtlu::SolveMode::hypersparse,
                          gtlu::SolveMode::dense})
  {
    char key = 'd';
    if (mode == gtlu::SolveMode::automatic) {
      key = 'a';
    } else if (mode == gtlu::SolveMode::hypersparse) {
      key = 'h';
    }
    if (!cfg.solve_modes.contains(key)) {
      continue;
    }
    gtlu::BasisLu lu(gtlu::BasisLuOptions {
        .solve_mode = mode,
        .hyper_density = cfg.hyper_density,
        .hyper_budget = cfg.hyper_budget,
    });
    if (!lu.factor(pb.pool.view(), pb.start)) {
      return;
    }
    gtlu::SparseVec v(m);
    double nz_f = 0.0;
    double nz_b = 0.0;
    std::vector<std::pair<double, Index>> each;  // (s, result nnz)
    each.reserve(ux(n));
    auto t0 = Clock::now();
    for (Index k = 0; k < n; ++k) {
      const auto t1 = Clock::now();
      v.clear();
      const Index c = cols[ux(k)];
      for (Index t = pb.pool.cp[ux(c)]; t < pb.pool.cp[ux(c) + 1]; ++t) {
        v.push(pb.pool.ri[ux(t)], pb.pool.v[ux(t)]);
      }
      lu.ftran(v);
      nz_f += v.count;
      each.emplace_back(since(t1), v.count);
    }
    const double tf = since(t0) / n;
    if (mode == gtlu::SolveMode::automatic) {
      // the tail: the heaviest 10 % of the solves
      std::ranges::sort(each, std::greater<> {});
      double all = 0.0;
      double top = 0.0;
      double top_nnz = 0.0;
      const auto ntop = std::max<std::size_t>(1, each.size() / 10);
      for (std::size_t k = 0; k < each.size(); ++k) {
        all += each[k].first;
        if (k < ntop) {
          top += each[k].first;
          top_nnz += static_cast<double>(each[k].second);
        }
      }
      std::println(
          "  ftran tail: heaviest 10% take {:.0f}% of the time, result nnz "
          "{:.0f} on average (all {:.0f})",
          all > 0.0 ? 100.0 * top / all : 0.0,
          top_nnz / static_cast<double>(ntop),
          nz_f / n);
    }
    t0 = Clock::now();
    for (Index k = 0; k < n; ++k) {
      v.clear();
      v.push(slots[ux(k)], 1.0);
      lu.btran(v);
      nz_b += v.count;
    }
    const double tb = since(t0) / n;
    const char* name = "dense";
    if (mode == gtlu::SolveMode::automatic) {
      name = "automatic";
    } else if (mode == gtlu::SolveMode::hypersparse) {
      name = "hypersparse";
    }
    std::println(
        "  {:<14} {:>12.2f} {:>12.2f} {:>14.0f} {:>14.0f}   reach "
        "{:.0f}/solve, U reach {:.0f} nonzero {:.0f}",
        name,
        1e6 * tf,
        1e6 * tb,
        nz_f / n,
        nz_b / n,
        static_cast<double>(lu.stats().hyper_reach) / (2.0 * n),
        static_cast<double>(lu.stats().hyper_reach_u) / (2.0 * n),
        static_cast<double>(lu.stats().hyper_nonzero) / (2.0 * n));
    const auto& fl = lu.stats().flops_by_stage;
    const auto& dn = lu.stats().dense_by_stage;
    std::println(
        "    per solve: flops L {:.0f} U {:.0f} | U^T {:.0f} L^T {:.0f};  "
        "dense stages L/U/UT/LT {}/{}/{}/{}",
        static_cast<double>(fl[0]) / n,
        static_cast<double>(fl[1]) / n,
        static_cast<double>(fl[2]) / n,
        static_cast<double>(fl[3]) / n,
        dn[0],
        dn[1],
        dn[2],
        dn[3]);
  }
}

void print_result(const Result& r)
{
  const double n = std::max<double>(1.0, static_cast<double>(r.steps));
  const std::int64_t itot =
      r.i_btran + r.i_ftran + r.i_extra + r.i_update + r.i_factor;
  if (itot > 0) {
    std::println(
        "  {:<10} {} per step: total {:.0f}  update {:.0f}  "
        "ftran {:.0f}  btran {:.0f}  extra {:.0f}  factor {:.0f}",
        r.method,
        r.counter,
        static_cast<double>(itot) / n,
        static_cast<double>(r.i_update) / n,
        static_cast<double>(r.i_ftran) / n,
        static_cast<double>(r.i_btran) / n,
        static_cast<double>(r.i_extra) / n,
        static_cast<double>(r.i_factor) / n);
  }
  std::println(
      "  {:<10} {:>9.3f} {:>9.2f} {:>9.2f} {:>9.2f} {:>9.2f} {:>9.2f} {:>6} "
      "{:>5} {:>10.0f} {:>8.1e} {:>8.1e} {:>8.1e} {:>8.1e}",
      r.method,
      r.t_total,
      1e6 * r.t_total / n,
      1e6 * (r.t_update + r.t_factor) / n,
      1e6 * r.t_ftran / n,
      1e6 * r.t_btran / n,
      1e6 * r.t_extra / n,
      r.refactors,
      r.unstable,
      r.avg_factor_nnz,
      r.acc.berr_ftran,
      r.acc.berr_btran,
      r.acc.fwd_ftran,
      r.acc.fwd_btran);
}

int bench_main(int argc, char** argv)
{
  std::vector<std::string_view> args(argv + 1, argv + argc);
  Problem pb;
  std::vector<Index> target;
  Index max_steps = 2000;
  Config cfg;
  Index reps = 1;
  std::string methods = "ft,ft_dense,pf,refactor";
  std::string dump;
  bool compare = true;
  bool have_path = false;
  std::string replay;
  bool replay_raw = false;
  std::string index;
  std::string filter;
  std::string tier;
  std::string variant;
  int pick = -1;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const auto a = args[i];
    const auto next = [&] -> std::string
    {
      if (i + 1 >= args.size()) {
        throw std::runtime_error(std::string(a) + " needs a value");
      }
      return std::string(args[++i]);
    };
    if (a == "--pair") {
      const auto f0 = next();
      const auto f1 = next();
      load_pair(pb, f0, f1, target);
      pb.name = f0;
    } else if (a == "--lp") {
      const auto fa = next();
      std::string fs;
      std::string ft;
      while (i + 1 < args.size()
             && (args[i + 1] == "--start" || args[i + 1] == "--target"))
      {
        const auto key = args[++i];
        (key == "--start" ? fs : ft) = next();
      }
      load_lp(pb, fa, fs, ft, target);
      pb.name = fs;
    } else if (a == "--path") {
      load_path(pb, next());
      have_path = true;
    } else if (a == "--replay") {
      replay = next();
    } else if (a == "--raw") {
      replay_raw = true;
    } else if (a == "--index") {
      index = next();
    } else if (a == "--filter") {
      filter = next();
    } else if (a == "--tier") {
      tier = next();
    } else if (a == "--variant") {
      variant = next();
    } else if (a == "--pick") {
      pick = std::stoi(next());
    } else if (a == "--steps") {
      max_steps = std::stoi(next());
    } else if (a == "--rhs") {
      cfg.rhs = std::stoi(next());
    } else if (a == "--check") {
      cfg.check = std::stoi(next());
    } else if (a == "--update-limit") {
      cfg.update_limit = std::stoi(next());
    } else if (a == "--drop") {
      cfg.drop = std::stod(next());
    } else if (a == "--seed") {
      cfg.seed = static_cast<std::uint32_t>(std::stoul(next()));
    } else if (a == "--methods") {
      methods = next();
    } else if (a == "--reps") {
      reps = std::stoi(next());
    } else if (a == "--dump-path") {
      dump = next();
    } else if (a == "--instr") {
      cfg.instr = true;
    } else if (a == "--cycles") {
      cfg.cycles = true;
    } else if (a == "--no-compare") {
      compare = false;
    } else if (a == "--hyper-budget") {
      cfg.hyper_budget = std::stod(next());
    } else if (a == "--roundoff-drop") {
      cfg.roundoff = std::stod(next());
    } else if (a == "--headroom") {
      cfg.headroom = std::stod(next());
    } else if (a == "--no-park") {
      cfg.park = false;
    } else if (a == "--no-drop-in-solves") {
      cfg.drop_in_solves = false;
    } else if (a == "--hyper-density") {
      cfg.hyper_density = std::stod(next());
    } else if (a == "--solve-modes") {
      cfg.solve_modes = next();
    } else {
      throw std::runtime_error("unknown argument " + std::string(a));
    }
  }
  if (!index.empty()) {
    const auto files = index_replays(index, filter, tier, variant);
    if (pick < 0) {
      // the list: one replay per line, for a driver loop
      for (const auto& f : files) {
        std::println("{}", f);
      }
      return files.empty() ? 1 : 0;
    }
    if (std::cmp_greater_equal(pick, files.size())) {
      throw std::runtime_error("--pick past the selected replays");
    }
    replay = files[ux(pick)];
    replay_raw = replay_raw || variant == "raw";
  }
  if (!replay.empty()) {
    load_replay(pb, replay, replay_raw, cfg.seed);
    have_path = true;
  }
  if (pb.pool.m == 0) {
    std::println(stderr,
                 "usage: gtlu_simplex_bench --pair B0.mtx B1.mtx | --lp A.mtx "
                 "--start S.var [--target T.var] | --path P [--steps N] "
                 "[--rhs K] "
                 "[--check N] [--update-limit N] [--methods a,b] [--reps R] "
                 "[--dump-path F] [--no-compare] [--hyper-density X] "
                 "[--solve-modes a,h,d] [--no-drop-in-solves] "
                 "[--hyper-budget X] [--headroom X] [--roundoff-drop C] "
                 "[--no-park] [--instr | --cycles] | "
                 "--replay R.json [--raw] | "
                 "--index INDEX.json [--filter S] [--tier T] "
                 "[--variant scaled|raw] [--pick K]");
    return 2;
  }
  const auto t0 = Clock::now();
  if (!have_path) {
    make_path(pb, target, max_steps, cfg.seed);
  } else if (std::cmp_greater(pb.steps.size(), max_steps)) {
    pb.steps.resize(ux(max_steps));
  }
  std::println(
      "gtopt-lu {}  {}  m = {}  pool = {}  steps = {}  rhs = {}  "
      "update_limit = {}  (path built in {:.2f} s)",
      gtlu::version(),
      pb.name,
      pb.pool.m,
      pb.pool.ncols(),
      pb.steps.size(),
      cfg.rhs,
      cfg.update_limit,
      since(t0));
  if (!dump.empty()) {
    dump_path(pb, dump);
  }
  if (compare) {
    compare_factor(pb, std::max<Index>(reps, 3));
    compare_solves(pb, 2000, cfg);
  }
  std::println(
      "path replay, best of {} (times in us per step; accuracy "
      "every {} steps):",
      reps,
      cfg.check);
  std::println(
      "  {:<10} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>6} {:>5} {:>10} "
      "{:>8} {:>8} {:>8} {:>8}",
      "method",
      "total s",
      "step",
      "update",
      "ftran",
      "btran",
      "extra",
      "refac",
      "unst",
      "avg nnz",
      "berrF",
      "berrB",
      "fwdF",
      "fwdB");
  std::stringstream ms(methods);
  std::string m;
  while (std::getline(ms, m, ',')) {
    if (m == "none") {
      continue;
    }
    Result best;
    for (Index r = 0; r < reps; ++r) {
      const Result res =
          m == "gtlu" ? replay_gtlu(pb, cfg) : replay_basislu(pb, m, cfg);
      if (r == 0 || res.t_total < best.t_total) {
        best = res;
      }
    }
    print_result(best);
    if (m != "gtlu" && cfg.instr && best.refactors > 0) {
      // instructions (or cycles) per work unit: the calibration of the
      // work estimates (refactors; solves and updates of the steps)
      const double fi = static_cast<double>(best.i_factor)
          / static_cast<double>(std::max<std::int64_t>(1, best.factor_work));
      const double si = static_cast<double>(best.i_ftran + best.i_btran
                                            + best.i_extra + best.i_update)
          / static_cast<double>(std::max<std::int64_t>(1, best.solve_work));
      std::println(
          "    calib: {} per unit factor {:.2f} solve {:.2f} ratio "
          "{:.3f}  (factor work {} per refactor, solve work {} "
          "per step)",
          best.counter,
          fi,
          si,
          fi / si,
          best.factor_work / best.refactors,
          best.solve_work / std::max<std::int64_t>(1, best.steps));
    }
    if (m != "gtlu") {
      const auto& s = best.stats;
      std::println(
          "    work: factor {} per solve {:.0f} since factor {}\n"
          "    stats: hyper {} dense {} eta_skips {} roundoff_drops {} "
          "bailouts {} U reach {} "
          "nonzero {} kernel {} "
          "max_update_err {:.1e} pivot_ratio {:.1e} growth {:.1e} "
          "dense L/U/UT/LT {}/{}/{}/{} work Ucol/Urow/Lrow {}/{}/{}\n"
          "    result nnz per step: ep {:.0f} aq {:.0f} ex-ftran {:.0f} "
          "ex-btran {:.0f}  (|x| < 1e-12: ep {:.1f} aq {:.1f})\n"
          "    flops per step: L {:.0f} U {:.0f} U^T {:.0f} L^T {:.0f}",
          s.factor_work,
          static_cast<double>(s.solve_work)
              / static_cast<double>(
                  std::max<std::int64_t>(1, s.ftrans + s.btrans)),
          s.solve_work_since_factor,
          s.hyper_stages,
          s.dense_stages,
          s.eta_skips,
          s.roundoff_drops,
          s.hyper_bailouts,
          s.hyper_reach_u,
          s.hyper_nonzero,
          s.kernel_dim,
          s.max_update_error,
          s.pivot_ratio,
          s.growth,
          s.dense_by_stage[0],
          s.dense_by_stage[1],
          s.dense_by_stage[2],
          s.dense_by_stage[3],
          s.work_u_cols,
          s.work_u_rows,
          s.work_l_rows,
          static_cast<double>(best.res_nnz[0])
              / static_cast<double>(best.steps),
          static_cast<double>(best.res_nnz[1])
              / static_cast<double>(best.steps),
          static_cast<double>(best.res_nnz[2])
              / static_cast<double>(best.steps),
          static_cast<double>(best.res_nnz[3])
              / static_cast<double>(best.steps),
          static_cast<double>(best.res_tiny[0])
              / static_cast<double>(best.steps),
          static_cast<double>(best.res_tiny[1])
              / static_cast<double>(best.steps),
          static_cast<double>(s.flops_by_stage[0])
              / static_cast<double>(best.steps),
          static_cast<double>(s.flops_by_stage[1])
              / static_cast<double>(best.steps),
          static_cast<double>(s.flops_by_stage[2])
              / static_cast<double>(best.steps),
          static_cast<double>(s.flops_by_stage[3])
              / static_cast<double>(best.steps));
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    return bench_main(argc, argv);
  } catch (const std::exception& e) {
    return std::fputs(e.what(), stderr) < 0 ? 2 : 1;
  }
}
