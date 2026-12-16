// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      gtlu_eig_bench.cpp
 * @brief     Eigen benchmark: shift-invert Krylov–Schur / Lanczos and
 *            the rightmost-eigenvalue search on gtlu factorisations
 *
 *   gtlu_eig_bench [--case kundur|wscc9|kundur_xK] [--j J.mtx --e E.mtx]
 *                  [--shift RE,IM]... [--nev K] [--abscissa OMEGA_MAX]
 *                  [--shift-real A] [--strategy static_blocks|threshold|both]
 *                  [--refine K] [--reps R] [--symmetric] [--write-mtx DIR]
 *
 * One `result` line per (strategy, shift) with key=value fields:
 * factorisations per converged eigenvalue, solves, times, the largest
 * true residual, the factored dimension (n, or 2n for a complex shift in
 * the real form), nnz(L+U) and the factor memory.  tools/eig_bench.py
 * drives it from an index.json ("kind": "eig" | "geig") and writes the
 * JSON report with Python's json module.  Built with -DGTLU_BUILD_BENCH=ON.
 *
 * Cases: `kundur` and `wscc9` are the literature pencils of
 * test/support/power_cases.hpp (tier T1); `kundur_xK` chains K copies of
 * the Kundur system (a scalable T2 stand-in until the CEN SEN pencils
 * are in the bundle: it measures size, fill and time, not physics; the
 * ties split each copy's defective zero eigenvalue into ±√ε pairs and
 * the chain has real eigenvalues in the right half plane, confirmed by
 * the dense solver for K = 10); --j / --e read Matrix Market files.
 * The abscissa is certified only with `certified=1` (no gap in the
 * strip or on the real segment); otherwise it is a lower bound.
 * A shift `RE,0` factors n x n; `RE,1e-300` the same operator in the
 * real 2n form: the pair times the cost of the complex path.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <print>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <gtlu/eigs.hpp>

#include "power_cases.hpp"

// The structured gallery of feat/quality-tooling (bench/support), when
// it is in the tree: CMake defines GTLU_EIG_BENCH_STRUCTURED and links
// gtlu_bench_support.  Its index tasks "eig" / "geig" for feat/eigen
// (bench/suites/index.json) are run through --structured.
#ifdef GTLU_EIG_BENCH_STRUCTURED
#  include "support/structured.hpp"
#endif

namespace
{

using gtlu::Complex;
using gtlu::Index;
using gtlu::SparseMatrix;
using Clock = std::chrono::steady_clock;

[[nodiscard]] double seconds_since(Clock::time_point t0)
{
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

/// Matrix Market "coordinate real general|symmetric", 1-based.
[[nodiscard]] SparseMatrix read_mtx(const std::filesystem::path& p)
{
  std::ifstream in(p);
  if (!in) {
    throw std::runtime_error("cannot open " + p.string());
  }
  std::string line;
  std::getline(in, line);
  const bool symmetric = line.contains("symmetric");
  while (std::getline(in, line) && !line.empty() && line[0] == '%') {}
  std::istringstream hdr(line);
  Index rows = 0;
  Index cols = 0;
  long nnz = 0;
  hdr >> rows >> cols >> nnz;
  if (rows != cols || rows <= 0) {
    throw std::runtime_error(p.string() + ": not square");
  }
  std::vector<Index> r;
  std::vector<Index> c;
  std::vector<double> v;
  for (long k = 0; k < nnz; ++k) {
    Index i = 0;
    Index j = 0;
    double x = 0.0;
    in >> i >> j >> x;
    r.push_back(i - 1);
    c.push_back(j - 1);
    v.push_back(x);
    if (symmetric && i != j) {
      r.push_back(j - 1);
      c.push_back(i - 1);
      v.push_back(x);
    }
  }
  auto m = gtlu::sparse_from_triplets(rows, r, c, v);
  if (!m) {
    throw std::runtime_error(p.string() + ": " + m.error().message);
  }
  return std::move(*m);
}

void write_mtx(const std::filesystem::path& p, const SparseMatrix& m)
{
  std::ofstream out(p);
  out.precision(17);
  out << "%%MatrixMarket matrix coordinate real general\n";
  out << m.n() << ' ' << m.n() << ' ' << m.pattern.nnz() << '\n';
  for (Index c = 0; c < m.n(); ++c) {
    for (Index q = m.pattern.col_ptr[c]; q < m.pattern.col_ptr[c + 1]; ++q) {
      out << (m.pattern.row_idx[q] + 1) << ' ' << (c + 1) << ' '
          << m.values[static_cast<std::size_t>(q)] << '\n';
    }
  }
}

struct Args
{
  std::string case_name {"kundur"};
  std::string jfile {};
  std::string efile {};
  std::vector<Complex> shifts {};
  Index nev {6};
  double abscissa {-1.0};
  double shift_real {0.0};
  std::string strategy {"both"};
  int refine {1};
  int reps {1};
  bool symmetric {false};
  std::string write_dir {};
  std::string structured {};  ///< a feat/quality-tooling gallery name
  std::string pencil {};  ///< its J for a Loewner pair (𝕃s)
  int structured_n {0};
  std::string task {"eig"};
  gtlu::ComplexForm form {gtlu::ComplexForm::native};
};

[[nodiscard]] Args parse(std::span<char*> argv)
{
  Args a;
  for (std::size_t i = 1; i < argv.size(); ++i) {
    const std::string_view k {argv[i]};
    const auto val = [&] -> std::string
    {
      if (i + 1 >= argv.size()) {
        throw std::runtime_error(std::string {k} + " needs a value");
      }
      return argv[++i];
    };
    if (k == "--case") {
      a.case_name = val();
    } else if (k == "--j") {
      a.jfile = val();
    } else if (k == "--e") {
      a.efile = val();
    } else if (k == "--shift") {
      const auto s = val();
      const auto comma = s.find(',');
      const double re = std::stod(s.substr(0, comma));
      const double im =
          comma == std::string::npos ? 0.0 : std::stod(s.substr(comma + 1));
      a.shifts.emplace_back(re, im);
    } else if (k == "--nev") {
      a.nev = std::stoi(val());
    } else if (k == "--abscissa") {
      a.abscissa = std::stod(val());
    } else if (k == "--shift-real") {
      a.shift_real = std::stod(val());
    } else if (k == "--strategy") {
      a.strategy = val();
    } else if (k == "--refine") {
      a.refine = std::stoi(val());
    } else if (k == "--reps") {
      a.reps = std::stoi(val());
    } else if (k == "--symmetric") {
      a.symmetric = true;
    } else if (k == "--write-mtx") {
      a.write_dir = val();
    } else if (k == "--structured") {
      a.structured = val();
    } else if (k == "--pencil") {
      a.pencil = val();
    } else if (k == "--n") {
      a.structured_n = std::stoi(val());
    } else if (k == "--task") {
      a.task = val();
    } else if (k == "--complex-form") {
      a.form = val() == "real2n" ? gtlu::ComplexForm::real2n
                                 : gtlu::ComplexForm::native;
    } else {
      throw std::runtime_error("unknown option " + std::string {k});
    }
  }
  return a;
}

[[nodiscard]] gtlu::test::PencilCase load_case(const Args& a)
{
  if (!a.jfile.empty()) {
    gtlu::test::PencilCase pc;
    pc.name = std::filesystem::path(a.jfile).stem().string();
    pc.j = read_mtx(a.jfile);
    pc.e = a.efile.empty() ? gtlu::sparse_diagonal(std::vector<double>(
                                 static_cast<std::size_t>(pc.j.n()), 1.0))
                           : read_mtx(a.efile);
    return pc;
  }
  if (a.case_name == "kundur") {
    return gtlu::test::kundur_two_area();
  }
  if (a.case_name == "wscc9") {
    return gtlu::test::wscc_nine_bus();
  }
  if (a.case_name.starts_with("kundur_x")) {
    const int k = std::stoi(a.case_name.substr(8));
    // tie at bus 8 (index 7), 0.1 p.u. on 100 MVA
    return gtlu::test::tile_pencil(gtlu::test::kundur_two_area(), k, 7, 0.1);
  }
  throw std::runtime_error("unknown case " + a.case_name);
}

void report(std::string_view what,
            std::string_view name,
            std::string_view strategy,
            Complex shift,
            const gtlu::EigsResult& r,
            const gtlu::ShiftSolverStats& st,
            double seconds,
            std::string_view solver)
{
  const auto conv = static_cast<double>(
      std::ranges::count_if(r.pairs, [](const auto& p) { return p.accurate; }));
  std::println(
      "result what={} case={} strategy={} shift_re={:.6g} shift_im={:.6g} "
      "nev={} found={} accurate={} converged={} restarts={} "
      "factorizations={} op_applies={} fact_per_eig={:.4g} "
      "time_s={:.6g} factor_s={:.6g} solve_s={:.6g} max_residual={:.3e} "
      "dim={} fill_nnz={} memory_bytes={} max_berr={:.3e} perturbed={} "
      "solver={}",
      what,
      name,
      strategy,
      shift.real(),
      shift.imag(),
      r.pairs.size(),
      r.pairs.size(),
      conv,
      r.converged ? 1 : 0,
      r.restarts,
      r.factorizations,
      r.op_applies,
      conv > 0 ? r.factorizations / conv : -1.0,
      seconds,
      st.factor_seconds,
      st.solve_seconds,
      r.max_residual,
      st.dim,
      st.fill_nnz,
      st.memory_bytes,
      st.max_berr,
      r.shift_perturbations,
      solver);
}

#ifdef GTLU_EIG_BENCH_STRUCTURED

[[nodiscard]] SparseMatrix sparse_of_entries(
    gtlu::Index n, const std::vector<gtlu_bench::Entry>& entries)
{
  std::vector<Index> r;
  std::vector<Index> c;
  std::vector<double> v;
  for (const auto& e : entries) {
    if (e.row < n && e.col < n) {
      r.push_back(e.row);
      c.push_back(e.col);
      v.push_back(e.value);
    }
  }
  return gtlu::sparse_from_triplets(n, r, c, v).value();
}

[[nodiscard]] std::vector<Complex> to_complex(
    const std::vector<gtlu_bench::Cld>& z)
{
  std::vector<Complex> out;
  out.reserve(z.size());
  for (const auto& x : z) {
    out.emplace_back(static_cast<double>(x.real()),
                     static_cast<double>(x.imag()));
  }
  return out;
}

/// One structured task: build J, E and the exact spectrum, run
/// shift-invert next to a few exact eigenvalues, report the forward error
/// against the exact values and the backward error.
int run_structured(const Args& a)
{
  const int n = a.structured_n;
  SparseMatrix j;
  SparseMatrix e;
  std::vector<Complex> exact;
  bool symmetric = false;
  const std::string& name = a.structured;
  if (name.starts_with("signal_hankel:")) {
    // signal_hankel:<case>:<clean|snr_db>: H1 x = z H0 x, L = n
    const auto rest = name.substr(14);
    const auto colon = rest.rfind(':');
    const auto sc = gtlu_bench::signal_case(rest.substr(0, colon));
    if (!sc) {
      throw std::runtime_error("unknown signal case " + name);
    }
    const auto lvl = rest.substr(colon + 1);
    const double snr = lvl == "clean" ? -1.0 : std::stod(lvl);
    const auto y = gtlu_bench::signal_samples(*sc, (2 * n) + 1, snr);
    j = sparse_of_entries(n, gtlu_bench::hankel_of(y, n, 1).entries);
    e = sparse_of_entries(n, gtlu_bench::hankel_of(y, n, 0).entries);
    exact = to_complex(gtlu_bench::signal_poles(*sc));
  } else if (name.starts_with("loewner:")) {
    const auto l = gtlu_bench::make_structured(name, n);
    const auto ls = gtlu_bench::make_structured(
        a.pencil.empty() ? name + ":shifted" : a.pencil, n);
    if (!l || !ls) {
      throw std::runtime_error("unknown Loewner case " + name);
    }
    e = sparse_of_entries(n, l->entries);
    j = sparse_of_entries(n, ls->entries);
    exact = to_complex(gtlu_bench::loewner_poles(name.substr(8)));
  } else if (name.starts_with("circulant:")) {
    const auto m = gtlu_bench::make_structured(name, n);
    const auto col = gtlu_bench::circulant_column(name.substr(10), n);
    if (!m || !col) {
      throw std::runtime_error("unknown circulant " + name);
    }
    j = sparse_of_entries(n, m->entries);
    e = gtlu::sparse_diagonal(
        std::vector<double>(static_cast<std::size_t>(n), 1.0));
    exact = to_complex(gtlu_bench::circulant_spectrum(*col).lambda);
  } else if (name.starts_with("th:neumann:")) {
    const auto m = gtlu_bench::make_structured(name, n);
    if (!m) {
      throw std::runtime_error("unknown T+H case " + name);
    }
    j = sparse_of_entries(n, m->entries);
    e = gtlu::sparse_diagonal(
        std::vector<double>(static_cast<std::size_t>(n), 1.0));
    for (const long double l :
         gtlu_bench::neumann_eigenvalues(n, std::stod(name.substr(11))))
    {
      exact.emplace_back(static_cast<double>(l), 0.0);
    }
    symmetric = true;
  } else {
    throw std::runtime_error("no eig task for " + name);
  }
  // shifts next to (not on) the exact eigenvalues: the smallest, the
  // largest and a middle one by modulus, moved 1e-3 of the spread
  std::vector<Complex> by_mod = exact;
  std::ranges::sort(
      by_mod, [](Complex x, Complex y) { return std::abs(x) < std::abs(y); });
  const double spread = std::max(1e-12, std::abs(by_mod.back()));
  std::vector<Complex> shifts = a.shifts;
  if (shifts.empty()) {
    for (const std::size_t k :
         {std::size_t {0}, by_mod.size() / 2, by_mod.size() - 1})
    {
      shifts.push_back(by_mod[k] + Complex {1e-3 * spread, 1e-3 * spread});
    }
  }
  const Index nev = std::min<Index>(a.nev, static_cast<Index>(n) - 2);
  for (const Complex s : shifts) {
    const auto t0 = Clock::now();
    double max_err = 0.0;
    double max_res = 0.0;
    std::size_t found = 0;
    std::string status = "ok";
    if (symmetric) {
      auto sv = gtlu::LuRealShiftSolver::create(j, e).value();
      auto r = gtlu::lanczos_shift_invert(j, e, s.real(), *sv, {.nev = nev});
      if (!r) {
        status = r.error().message;
      } else {
        found = r->pairs.size();
        for (const auto& p : r->pairs) {
          double best = 1e300;
          for (const Complex x : exact) {
            best = std::min(best, std::abs(x - p.lambda));
          }
          max_err = std::max(max_err, best);
          max_res = std::max(max_res, p.residual);
        }
      }
    } else {
      auto sv =
          gtlu::LuShiftSolver::create(j, e, {.complex_form = a.form}).value();
      auto r = gtlu::eigs_shift_invert(j, e, s, *sv, {.nev = nev});
      if (!r) {
        // a singular pencil (a clean signal Hankel of rank < L): J − σE
        // is singular at every σ; it needs the rank truncation first
        status = r.error().message;
      } else {
        found = r->pairs.size();
        for (const auto& p : r->pairs) {
          double best = 1e300;
          for (const Complex x : exact) {
            best = std::min(best, std::abs(x - p.lambda));
          }
          // noise poles of a full-rank noisy Hankel are not errors:
          // count only the returned values within 1e-2 of an exact one
          if (best < 1e-2 * std::max(1.0, std::abs(p.lambda))) {
            max_err = std::max(max_err, best);
          }
          max_res = std::max(max_res, p.residual);
        }
      }
    }
    std::println(
        "result what={} case={}@{} shift_re={:.6g} shift_im={:.6g} nev={} "
        "found={} max_err={:.3e} max_residual={:.3e} time_s={:.6g} "
        "status=\"{}\"",
        a.task,
        name,
        n,
        s.real(),
        s.imag(),
        nev,
        found,
        max_err,
        max_res,
        seconds_since(t0),
        status);
  }
  return 0;
}

#endif

int bench_main(std::span<char*> argv)
{
  const Args a = parse(argv);
  if (!a.structured.empty()) {
#ifdef GTLU_EIG_BENCH_STRUCTURED
    return run_structured(a);
#else
    std::println(
        "skip structured={} (bench/support of feat/quality-tooling "
        "not in the tree)",
        a.structured);
    return 0;
#endif
  }
  const auto t_build = Clock::now();
  const auto pc = load_case(a);
  std::println("case name={} n={} nnz_j={} nnz_e={} build_s={:.4g}",
               pc.name,
               pc.j.n(),
               pc.j.pattern.nnz(),
               pc.e.pattern.nnz(),
               seconds_since(t_build));
  if (!a.write_dir.empty()) {
    std::filesystem::create_directories(a.write_dir);
    write_mtx(std::filesystem::path(a.write_dir) / (pc.name + "_J.mtx"), pc.j);
    write_mtx(std::filesystem::path(a.write_dir) / (pc.name + "_E.mtx"), pc.e);
  }
  std::vector<gtlu::ShiftLu> strategies;
  if (a.strategy == "both" || a.strategy == "static_blocks") {
    strategies.push_back(gtlu::ShiftLu::static_blocks);
  }
  if (a.strategy == "both" || a.strategy == "threshold") {
    strategies.push_back(gtlu::ShiftLu::threshold);
  }
  const auto sname = [](gtlu::ShiftLu s)
  { return s == gtlu::ShiftLu::static_blocks ? "static_blocks" : "threshold"; };
  if (a.symmetric) {
    auto solver =
        gtlu::LuRealShiftSolver::create(pc.j, pc.e, {.refine_steps = a.refine})
            .value();
    for (const Complex s : a.shifts) {
      for (int rep = 0; rep < a.reps; ++rep) {
        const auto t0 = Clock::now();
        auto r = gtlu::lanczos_shift_invert(
            pc.j, pc.e, s.real(), *solver, {.nev = a.nev});
        if (!r) {
          std::println("error {}", r.error().message);
          return 1;
        }
        std::println(
            "result what=lanczos case={} shift_re={:.6g} found={} "
            "converged={} factorizations={} op_applies={} time_s={:.6g} "
            "max_residual={:.3e} dim={} fill_nnz={}",
            pc.name,
            s.real(),
            r->pairs.size(),
            r->converged ? 1 : 0,
            r->factorizations,
            r->op_applies,
            seconds_since(t0),
            r->max_residual,
            solver->stats().dim,
            solver->stats().fill_nnz);
      }
    }
    return 0;
  }
  for (const auto strat : strategies) {
    for (int rep = 0; rep < a.reps; ++rep) {
      auto solver = gtlu::LuShiftSolver::create(pc.j,
                                                pc.e,
                                                {.complex_form = a.form,
                                                 .strategy = strat,
                                                 .refine_steps = a.refine})
                        .value();
      for (const Complex s : a.shifts) {
        const auto t0 = Clock::now();
        auto r =
            gtlu::eigs_shift_invert(pc.j, pc.e, s, *solver, {.nev = a.nev});
        if (!r) {
          std::println("error {}", r.error().message);
          return 1;
        }
        report("eigs",
               pc.name,
               sname(strat),
               s,
               *r,
               solver->stats(),
               seconds_since(t0),
               solver->name());
      }
      if (a.abscissa > 0.0) {
        auto sv = gtlu::LuShiftSolver::create(pc.j,
                                              pc.e,
                                              {.complex_form = a.form,
                                               .strategy = strat,
                                               .refine_steps = a.refine})
                      .value();
        const auto t0 = Clock::now();
        auto r = gtlu::spectral_abscissa(pc.j,
                                         pc.e,
                                         *sv,
                                         {.shift_real = a.shift_real,
                                          .omega_max = a.abscissa,
                                          .initial_shifts = 8,
                                          .strip_halfwidth = 0.25,
                                          .eigs = {.nev = a.nev}});
        if (!r) {
          std::println("error {}", r.error().message);
          return 1;
        }
        std::println(
            "result what=abscissa case={} strategy={} shifts={} gaps={} "
            "real_gaps={} certified={} nev_used={} real_s={:.6g} "
            "complex_s={:.6g} "
            "modes={} abscissa={:.6g} rightmost_re={:.6g} rightmost_im={:.6g} "
            "min_damping={:.6g} factorizations={} refactorizations={} "
            "op_applies={} time_s={:.6g} factor_s={:.6g} solve_s={:.6g} "
            "max_residual={:.3e} dim={} fill_nnz={} memory_bytes={}",
            pc.name,
            sname(strat),
            r->shifts.size(),
            r->gaps.size(),
            r->real_gaps.size(),
            r->certified ? 1 : 0,
            r->nev_used,
            r->real_seconds,
            r->complex_seconds,
            r->modes.size(),
            r->abscissa,
            r->rightmost.real(),
            r->rightmost.imag(),
            r->min_damping,
            r->factorizations,
            r->refactorizations,
            r->op_applies,
            seconds_since(t0),
            sv->stats().factor_seconds,
            sv->stats().solve_seconds,
            r->max_residual,
            sv->stats().dim,
            sv->stats().fill_nnz,
            sv->stats().memory_bytes);
        for (const auto& m : r->modes) {
          if (m.lambda.imag() > 1e-5) {
            std::println(
                "mode case={} re={:.6g} im={:.6g} f_hz={:.5g} "
                "zeta={:.5g} residual={:.2e}",
                pc.name,
                m.lambda.real(),
                m.lambda.imag(),
                m.lambda.imag() / (2.0 * std::numbers::pi),
                gtlu::damping_ratio(m.lambda),
                m.residual);
          }
        }
      }
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    return bench_main(std::span {argv, static_cast<std::size_t>(argc)});
  } catch (const std::exception& e) {
    (void)std::fputs("gtlu_eig_bench: ", stderr);
    (void)std::fputs(e.what(), stderr);
    (void)std::fputs("\n", stderr);
    return 2;
  } catch (...) {
    return 3;
  }
}
