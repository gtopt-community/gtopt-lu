// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      highs_workload.cpp
 * @brief     Run HiGHS on a public LP / MIP so that a HiGHS build with the
 *            linear-system dump hook (HIGHS_LU_DUMP_DIR) records what it
 *            factors: simplex INVERT bases + column replacements, IPX
 *            normal-equation diagonals and basis preconditioners, HiPO
 *            augmented / normal systems, crossover bases, MIP node LPs.
 *
 *   highs_workload MODE MODEL OUTDIR [NODE_LIMIT]
 *
 * MODE: simplex | ipx | hipo_as | hipo_ne | pdlp_crossover | mip |
 *       write_mps (OUTDIR/model.mps, the LP relaxation of a MIP)
 * MODEL: an MPS file (.mps / .mps.gz) or a SuiteSparse LPnetlib directory
 *        holding NAME.mtx, NAME_b/_c/_lo/_hi.mtx (min c'x, Ax = b,
 *        lo <= x <= hi).
 * The dump directory is the caller's HIGHS_LU_DUMP_DIR; OUTDIR gets the
 * run summary (summary.txt) and, for pdlp_crossover, crossover_basis.txt
 * (the basic indices after crossover, columns then rows as n + i).
 *
 * Reference tool only: links HiGHS, never gtopt-lu.
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "Highs.h"

namespace
{

namespace fs = std::filesystem;

struct Coo
{
  long m {0};
  long n {0};
  std::vector<long> r, c;
  std::vector<double> v;
};

bool read_mm(const fs::path& p, Coo& out, std::vector<double>* dense)
{
  std::ifstream in(p);
  std::string line;
  if (!std::getline(in, line)) {
    return false;
  }
  const bool array = line.find("array") != std::string::npos;
  while (std::getline(in, line) && (line.empty() || line[0] == '%')) {}
  std::istringstream sz(line);
  long nnz = 0;
  sz >> out.m >> out.n;
  if (array) {
    dense->resize(static_cast<std::size_t>(out.m * out.n));
    for (auto& x : *dense) {
      in >> x;
    }
    return static_cast<bool>(in);
  }
  sz >> nnz;
  for (long k = 0; k < nnz; ++k) {
    long i = 0;
    long j = 0;
    double v = 0;
    in >> i >> j >> v;
    out.r.push_back(i - 1);
    out.c.push_back(j - 1);
    out.v.push_back(v);
  }
  return static_cast<bool>(in);
}

bool load_lpnetlib(const fs::path& dir, HighsLp& lp)
{
  const std::string name = dir.filename().string();
  fs::path base = dir;
  if (!fs::exists(base / (name + ".mtx"))) {
    base = dir / name;
  }
  Coo a;
  Coo dummy;
  std::vector<double> b, c, lo, hi;
  if (!read_mm(base / (name + ".mtx"), a, nullptr)
      || !read_mm(base / (name + "_b.mtx"), dummy, &b)
      || !read_mm(base / (name + "_c.mtx"), dummy, &c)
      || !read_mm(base / (name + "_lo.mtx"), dummy, &lo)
      || !read_mm(base / (name + "_hi.mtx"), dummy, &hi))
  {
    return false;
  }
  lp.num_row_ = static_cast<HighsInt>(a.m);
  lp.num_col_ = static_cast<HighsInt>(a.n);
  lp.col_cost_ = c;
  auto inf = [](double x)
  { return std::abs(x) >= 1e300 ? (x > 0 ? kHighsInf : -kHighsInf) : x; };
  for (auto& x : lo) {
    x = inf(x);
  }
  for (auto& x : hi) {
    x = inf(x);
  }
  lp.col_lower_ = lo;
  lp.col_upper_ = hi;
  lp.row_lower_ = b;
  lp.row_upper_ = b;
  // CSC from triplets
  std::vector<HighsInt> start(static_cast<std::size_t>(a.n + 1), 0);
  for (const long j : a.c) {
    ++start[static_cast<std::size_t>(j + 1)];
  }
  for (long j = 0; j < a.n; ++j) {
    start[static_cast<std::size_t>(j + 1)] +=
        start[static_cast<std::size_t>(j)];
  }
  std::vector<HighsInt> pos(start.begin(), start.end() - 1);
  std::vector<HighsInt> index(a.v.size());
  std::vector<double> value(a.v.size());
  for (std::size_t k = 0; k < a.v.size(); ++k) {
    const auto p =
        static_cast<std::size_t>(pos[static_cast<std::size_t>(a.c[k])]++);
    index[p] = static_cast<HighsInt>(a.r[k]);
    value[p] = a.v[k];
  }
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = lp.num_col_;
  lp.a_matrix_.num_row_ = lp.num_row_;
  lp.a_matrix_.start_ = start;
  lp.a_matrix_.index_ = index;
  lp.a_matrix_.value_ = value;
  return true;
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc < 4) {
    std::cerr << "usage: highs_workload MODE MODEL OUTDIR [NODE_LIMIT]\n";
    return 2;
  }
  const std::string mode = argv[1];
  const fs::path model = argv[2];
  const fs::path out = argv[3];
  fs::create_directories(out);

  Highs h;
  h.setOptionValue("output_flag", true);
  h.setOptionValue("log_file", (out / "highs.log").string());
  h.setOptionValue("log_to_console", false);
  h.setOptionValue("threads", 1);
  h.setOptionValue("random_seed", 0);
  if (fs::is_directory(model)) {
    HighsLp lp;
    if (!load_lpnetlib(model, lp)) {
      std::cerr << "cannot read LPnetlib " << model << "\n";
      return 1;
    }
    if (h.passModel(lp) == HighsStatus::kError) {
      return 1;
    }
  } else if (h.readModel(model.string()) == HighsStatus::kError) {
    std::cerr << "cannot read " << model << "\n";
    return 1;
  }
  const bool is_mip = h.getLp().isMip();
  if (mode != "mip" && is_mip) {
    // LP relaxation
    std::vector<HighsVarType> cont(static_cast<std::size_t>(h.getLp().num_col_),
                                   HighsVarType::kContinuous);
    h.changeColsIntegrality(0, h.getLp().num_col_ - 1, cont.data());
  }

  if (mode == "write_mps") {
    // the model as MPS (LP relaxation for a MIP), for other solvers' CLIs
    return h.writeModel((out / "model.mps").string()) == HighsStatus::kError
        ? 1
        : 0;
  }
  if (mode == "simplex") {
    h.setOptionValue("solver", "simplex");
    h.setOptionValue("simplex_strategy", 1);  // serial dual
  } else if (mode == "ipx") {
    h.setOptionValue("solver", "ipx");
    h.setOptionValue("run_crossover", "on");
  } else if (mode == "hipo_as" || mode == "hipo_ne") {
    h.setOptionValue("solver", "hipo");
    h.setOptionValue("hipo_system",
                     mode == "hipo_as" ? "augmented" : "normaleq");
    h.setOptionValue("run_crossover", "off");
  } else if (mode == "pdlp_crossover") {
    h.setOptionValue("solver", "pdlp");
    h.setOptionValue("pdlp_optimality_tolerance", 1e-6);
  } else if (mode == "mip") {
    h.setOptionValue("mip_max_nodes", argc > 4 ? std::atoi(argv[4]) : 2000);
    h.setOptionValue("mip_rel_gap", 0.0);
  } else {
    std::cerr << "unknown mode " << mode << "\n";
    return 2;
  }
  const HighsStatus st = h.run();
  std::ofstream sum(out / "summary.txt");
  sum << "mode " << mode << "\nmodel " << model.string() << "\nstatus "
      << static_cast<int>(st) << "\nmodel_status "
      << h.modelStatusToString(h.getModelStatus()) << "\nobjective "
      << h.getInfo().objective_function_value << "\nsimplex_iterations "
      << h.getInfo().simplex_iteration_count << "\nipm_iterations "
      << h.getInfo().ipm_iteration_count << "\npdlp_iterations "
      << h.getInfo().pdlp_iteration_count << "\nmip_nodes "
      << h.getInfo().mip_node_count << "\n";

  if (mode == "pdlp_crossover") {
    const HighsSolution sol = h.getSolution();
    h.setOptionValue("solver", "simplex");
    const HighsStatus cst = h.crossover(sol);
    sum << "crossover_status " << static_cast<int>(cst) << "\n";
    const HighsBasis& basis = h.getBasis();
    if (basis.valid) {
      std::ofstream bf(out / "crossover_basis.txt");
      const auto n = static_cast<long>(basis.col_status.size());
      long count = 0;
      std::ostringstream idx;
      for (long j = 0; j < n; ++j) {
        if (basis.col_status[static_cast<std::size_t>(j)]
            == HighsBasisStatus::kBasic)
        {
          idx << ' ' << j;
          ++count;
        }
      }
      for (std::size_t i = 0; i < basis.row_status.size(); ++i) {
        if (basis.row_status[i] == HighsBasisStatus::kBasic) {
          idx << ' ' << (n + static_cast<long>(i));
          ++count;
        }
      }
      bf << count << idx.str() << '\n';
      // a simplex cleanup from the crossover basis: its first INVERT is
      // the crossover basis in HiGHS' own scaling (dumped by the hook)
      h.setBasis(basis);
      const HighsStatus rst = h.run();
      sum << "cleanup_status " << static_cast<int>(rst)
          << "\ncleanup_iterations " << h.getInfo().simplex_iteration_count
          << "\n";
    }
  }
  return st == HighsStatus::kError ? 1 : 0;
}
