// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      bench_index.cpp
 * @brief     The gtlu_bench suite index (docs/benchmarks.md, "Index")
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "bench_index.hpp"

#include <nlohmann/json.hpp>

#include "support/gallery.hpp"
#include "support/kronecker.hpp"
#include "support/random_gen.hpp"
#include "support/singular.hpp"
#include "support/structured.hpp"
#include "support/synthetic.hpp"

namespace gtlu_bench
{

namespace fs = std::filesystem;

namespace
{

/// κ1 of a small matrix by the quad reference; ill-conditioned (or
/// singular in quad) cases are expected to warn.
void set_kappa_quad(Matrix& m)
{
  if (m.n > 2000) {
    return;
  }
  double kappa = 0.0;
  const std::vector<double> ones(static_cast<std::size_t>(m.n), 1.0);
  if (reference_solve(m, ones, /*transpose=*/false, &kappa)) {
    m.kappa_true = kappa;
    if (kappa * std::numeric_limits<double>::epsilon() > 1e-3) {
      m.expect = "ill_conditioned";
    }
  } else {
    m.expect = "ill_conditioned";
  }
}

/// A case with a known rank below n is a numerically singular case.
void mark_rank_deficient(Matrix& m)
{
  if (m.rank >= 0 && m.rank < m.n) {
    m.kind = "singular";
    m.expect = "numerical";
  }
}

/// A regular case whose static (diagonal) order hits an exact zero
/// pivot (a row-flipped Hankel, a Loewner matrix) is refused there by
/// contract: the caller's order is the pivot order.  It is measured on
/// the pivoting option sets only, tagged `static_order_fails`.
void pivot_hostile(Matrix& m)
{
  if (m.kind == "singular") {
    return;
  }
  std::vector<double> values;
  assemble(m, m.entries, 1.0, values);
  auto sym = gtlu::analyze(gtlu::Backend::builtin, m.pattern, {});
  if (sym && gtlu::Numeric(sym.value()).factor(values)) {
    return;
  }
  m.only_sets = {"threshold", "static_fallback"};
  m.tags.emplace_back("static_order_fails");
}

[[nodiscard]] int tier_rank(std::string_view t)
{
  constexpr std::array<std::string_view, 3> k_tiers {"T0", "T1", "T2"};
  const auto* const it = std::ranges::find(k_tiers, t);
  return it == k_tiers.end() ? 99 : static_cast<int>(it - k_tiers.begin());
}

/// "${VAR}/x" with VAR set: the expansion; unset: nullopt.
[[nodiscard]] std::optional<fs::path> expand(const fs::path& base,
                                             const std::string& path)
{
  std::string out;
  std::size_t i = 0;
  while (i < path.size()) {
    if (path.compare(i, 2, "${") == 0) {
      const auto end = path.find('}', i);
      if (end == std::string::npos) {
        return std::nullopt;
      }
      const auto var = path.substr(i + 2, end - i - 2);
      const char* v =
          std::getenv(var.c_str());  // NOLINT(concurrency-mt-unsafe)
      if (v == nullptr || *v == '\0') {
        return std::nullopt;
      }
      out += v;
      i = end + 1;
    } else {
      out += path[i++];
    }
  }
  const fs::path p(out);
  return p.is_absolute() ? p : base / p;
}

}  // namespace

namespace
{

/// One index entry as a matrix (a file, a generator or a synthetic case
/// of another entry); nullopt + a note in `skipped` when unavailable.
class Resolver
{
public:
  Resolver(const nlohmann::json& doc,
           fs::path base,
           std::vector<std::string>& skipped)
      : m_base_(std::move(base))
      , m_skipped_(&skipped)
  {
    for (const auto& e : doc.at("matrices")) {
      const auto name = e.at("name").get<std::string>();
      if (!m_entries_.emplace(name, e).second) {
        throw std::runtime_error("index: duplicate entry " + name);
      }
    }
  }

  [[nodiscard]] const Matrix* get(const std::string& name)
  {
    if (const auto it = m_done_.find(name); it != m_done_.end()) {
      return it->second ? &*it->second : nullptr;
    }
    if (m_active_.contains(name)) {
      throw std::runtime_error(name + ": circular synthetic base");
    }
    const auto it = m_entries_.find(name);
    if (it == m_entries_.end()) {
      m_skipped_->push_back(name + ": no such index entry");
      m_done_.emplace(name, std::nullopt);
      return nullptr;
    }
    m_active_.insert(name);
    auto m = load(name, it->second);
    m_active_.erase(name);
    const auto [pos, ok] = m_done_.emplace(name, std::move(m));
    return pos->second ? &*pos->second : nullptr;
  }

private:
  [[nodiscard]] std::optional<Matrix> load(const std::string& name,
                                           const nlohmann::json& e)
  {
    std::optional<Matrix> m;
    // an entry for another solver (feat/svd, feat/eigen, ...): its
    // generator and references are shared through this index, gtlu's LU
    // has nothing to measure
    if (const auto task = e.value("task", std::string("lu")); task != "lu") {
      m_skipped_->push_back(name + ": task " + task + " (not an LU case)");
      return std::nullopt;
    }
    if (e.contains("transform")) {
      const auto t = parse_transform(e.at("transform").get<std::string>());
      if (!t) {
        throw std::runtime_error(name + ": unknown transform");
      }
      const auto* base = get(e.at("base").get<std::string>());
      if (base == nullptr) {
        m_skipped_->push_back(name + ": base unavailable");
        return std::nullopt;
      }
      const double level = e.contains("level_a") ? e.at("level_a").get<double>()
                                                 : e.value("level", 0.0);
      m = make_synthetic(
          *base, *t, level, e.value("seed", 1U), e.value("level_b", 0.0));
    } else if (e.contains("singular")) {
      const auto& g = e.at("singular");
      m = make_singular(g.at("name").get<std::string>(),
                        g.value("size", 30),
                        g.value("seed", 1U));
      if (!m) {
        throw std::runtime_error(name + ": unknown singular generator");
      }
    } else if (e.contains("gallery")) {
      const auto& g = e.at("gallery");
      m = make_gallery(g.at("name").get<std::string>(), g.value("n", 8));
      if (!m) {
        throw std::runtime_error(name + ": unknown gallery matrix");
      }
      set_kappa_quad(*m);
    } else if (e.contains("structured")) {
      const auto& g = e.at("structured");
      const auto sname = g.at("name").get<std::string>();
      m = make_structured(sname, g.value("n", 8));
      if (!m) {
        throw std::runtime_error(name + ": unknown structured matrix");
      }
      const bool bccb = sname.starts_with("bccb:");
      if ((sname.starts_with("circulant:") && m->n <= 4096)
          || (bccb && m->n <= 40000))
      {
        // exact κ1 and rank from the DFT, at any size
        std::vector<double> c(static_cast<std::size_t>(m->n), 0.0);
        for (const auto& en : m->entries) {
          if (en.col == 0) {
            c[static_cast<std::size_t>(en.row)] = en.value;
          }
        }
        const auto sp = bccb
            ? bccb_spectrum(c, static_cast<int>(std::lround(std::sqrt(m->n))))
            : circulant_spectrum(c);
        m->rank = sp.rank;
        m->kappa_true = sp.kappa1;
        if (sp.rank == m->n
            && sp.kappa1 * std::numeric_limits<double>::epsilon() > 1e-3)
        {
          m->expect = "ill_conditioned";
        }
      } else if (sname.starts_with("toeplitz:ar:") && m->n > 500) {
        // a long record: the quad κ is O(n³) in software quad; the
        // spectral density bounds κ2 (max S / min S) instead
        const auto ar = ar_case(sname.substr(12), m->n);
        if (ar
            && ar->spectral_ratio * std::numeric_limits<double>::epsilon()
                > 1e-3)
        {
          m->expect = "ill_conditioned";
        }
      } else if (m->rank < 0) {
        set_kappa_quad(*m);
      }
      mark_rank_deficient(*m);
      pivot_hostile(*m);
    } else if (e.contains("inflow")) {
      // Yule–Walker on the CEN PLP inflow record (plpaflce.dat), fitted
      // at load time from the case repository, never stored
      const auto& g = e.at("inflow");
      const auto p = expand(m_base_, g.at("path").get<std::string>());
      if (!p || !fs::exists(*p)) {
        m_skipped_->push_back(name + ": "
                              + (p ? p->string() + " missing"
                                   : std::string("path variable unset")));
        return std::nullopt;
      }
      const auto series = plp_inflows(*p);
      const auto yw = series ? inflow_yule_walker(*series,
                                                  g.value("sites", 1),
                                                  g.value("p", 6),
                                                  g.value("first", 0))
                             : std::nullopt;
      if (!yw) {
        m_skipped_->push_back(name + ": no inflow Yule-Walker system");
        return std::nullopt;
      }
      m = var_matrix(*yw);
      m->family = "structured:toeplitz";
      m->kind = "gallery";
      set_kappa_quad(*m);
      pivot_hostile(*m);
    } else if (e.contains("spacetime")) {
      // the all-at-once BDF system of a gtopt-dynamics Newton matrix
      // (support/structured.hpp, spacetime_blocks): generated at load
      // time from the real-case bundle, never stored
      const auto& g = e.at("spacetime");
      const auto pn = expand(m_base_, g.at("newton").get<std::string>());
      const auto pr = expand(m_base_, g.at("reinit").get<std::string>());
      if (!pn || !pr || !fs::exists(*pn) || !fs::exists(*pr)) {
        m_skipped_->push_back(name + ": "
                              + (pn ? pn->string() + " missing"
                                    : std::string("path variable unset")));
        return std::nullopt;
      }
      const auto mn = read_mtx(*pn);
      const auto rn = read_mtx(*pr);
      const auto stb = mn && rn ? spacetime_blocks(*mn,
                                                   *rn,
                                                   g.value("t", 4),
                                                   g.value("order", 1),
                                                   g.value("h", 0.0),
                                                   g.value("alpha_dump", 0.0))
                                : std::nullopt;
      if (!stb) {
        m_skipped_->push_back(name + ": no space-time system");
        return std::nullopt;
      }
      m = spacetime_matrix(*stb, g.value("alpha_circ", 0.0));
      m->family = "structured:toeplitz";
      m->kind = "dae_spacetime";
    } else if (e.contains("signal_file")) {
      // a recorded ringdown (tools/signal_to_mtx.py): its square Hankel
      const auto& g = e.at("signal_file");
      const auto p = expand(m_base_, g.at("path").get<std::string>());
      if (!p || !fs::exists(*p)) {
        m_skipped_->push_back(name + ": "
                              + (p ? p->string() + " missing"
                                   : std::string("path variable unset")));
        return std::nullopt;
      }
      auto yv = read_mtx_vector(*p);
      if (!yv) {
        m_skipped_->push_back(name + ": unreadable signal");
        return std::nullopt;
      }
      auto y = std::move(*yv);
      const auto rows = g.value("rows", 0);
      if (rows > 0 && y.size() > static_cast<std::size_t>((2 * rows) - 1)) {
        y.resize(static_cast<std::size_t>((2 * rows) - 1));
      }
      if (y.size() < 3) {
        m_skipped_->push_back(name + ": signal too short");
        return std::nullopt;
      }
      m = square_hankel(y);
      m->family = "structured:toeplitz";
      m->kind = "gallery";
      finish(*m);
      set_kappa_quad(*m);
      pivot_hostile(*m);
    } else if (e.contains("random")) {
      const auto& g = e.at("random");
      m = make_random(g.at("generator").get<std::string>(),
                      g.value("params", RandomParams {}),
                      g.value("seed", 1U));
      if (!m) {
        throw std::runtime_error(name + ": unknown random generator");
      }
    } else if (e.contains("kronecker")) {
      const auto& g = e.at("kronecker");
      const auto* a = get(g.at("a").get<std::string>());
      const auto op = g.value("op", std::string("product"));
      const auto* b = op == "periods" ? a : get(g.at("b").get<std::string>());
      if (a == nullptr || b == nullptr) {
        m_skipped_->push_back(name + ": kronecker factor unavailable");
        return std::nullopt;
      }
      if (op == "product") {
        m = kron(*a, *b);
      } else if (op == "sum") {
        m = kron_sum(*a, *b);
      } else {
        m = periods(*a, g.value("t", 4), g.value("coupling", 0.0));
      }
      if (op == "product" && a->n <= 2000 && b->n <= 2000) {
        double kappa = 0.0;
        const std::vector<double> ones(static_cast<std::size_t>(m->n), 1.0);
        if (kron_solve(*a, *b, ones, &kappa)) {
          m->kappa_true = kappa;
          if (kappa * std::numeric_limits<double>::epsilon() > 1e-3) {
            m->expect = "ill_conditioned";
          }
        }
      }
    } else if (e.contains("generator")) {
      const auto& g = e.at("generator");
      m = generate(g.at("name").get<std::string>(),
                   g.value("size", 20),
                   g.value("seed", 1U));
      if (!m) {
        throw std::runtime_error(name + ": unknown generator");
      }
    } else {
      const auto p = expand(m_base_, e.at("path").get<std::string>());
      if (!p || !fs::exists(*p)) {
        m_skipped_->push_back(name + ": "
                              + (p ? p->string() + " missing"
                                   : std::string("path variable unset")));
        return std::nullopt;
      }
      m = read_mtx(*p);
      if (!m) {
        m_skipped_->push_back(name + ": unreadable");
        return std::nullopt;
      }
      for (const auto& s : e.value("sequence", nlohmann::json::array())) {
        const auto sp = expand(m_base_, s.get<std::string>());
        if (sp && fs::exists(*sp)) {
          if (auto next = read_mtx(*sp); next && next->n == m->n) {
            m->sequence.push_back(std::move(*next));
          }
        }
      }
      if (e.contains("x_true")) {
        const auto xp = expand(m_base_, e.at("x_true").get<std::string>());
        if (xp && fs::exists(*xp)) {
          m->x_true = read_mtx_vector(*xp);
        }
      }
    }
    m->name = name;
    m->tier = e.value("tier", std::string("T0"));
    m->family = e.value("family", m->family);
    if (m->kind != "singular") {  // a rank found deficient stays singular
      m->kind = e.value("kind", m->kind);
    }
    m->variant = e.value("variant", m->variant);
    for (auto& t : e.value("tags", std::vector<std::string> {})) {
      m->tags.push_back(std::move(t));
    }
    // a matrix that also belongs to another family (Hilbert is a Hankel)
    for (const auto& a : e.value("family_also", std::vector<std::string> {})) {
      m->tags.push_back("also:" + a);
    }
    if (e.contains("block_pivot_starts")) {
      m->block_pivot_starts =
          e.at("block_pivot_starts").get<std::vector<gtlu::Index>>();
    }
    return m;
  }

  fs::path m_base_;
  std::vector<std::string>* m_skipped_;
  std::map<std::string, nlohmann::json> m_entries_;
  std::map<std::string, std::optional<Matrix>> m_done_;
  std::set<std::string> m_active_;
};

}  // namespace

std::vector<Matrix> load_index(const fs::path& index,
                               const std::string& tier,
                               std::vector<std::string>& skipped)
{
  std::ifstream in(index);
  if (!in) {
    throw std::runtime_error("cannot open index " + index.string());
  }
  const auto doc = nlohmann::json::parse(in);
  if (doc.value("version", 0) != 1) {
    throw std::runtime_error(index.string() + ": index version 1 expected");
  }
  Resolver resolver(doc, index.parent_path(), skipped);
  std::vector<Matrix> out;
  for (const auto& e : doc.at("matrices")) {
    if (tier_rank(e.value("tier", std::string("T0"))) > tier_rank(tier)) {
      continue;
    }
    if (const auto* m = resolver.get(e.at("name").get<std::string>())) {
      out.push_back(*m);
    }
  }
  return out;
}

}  // namespace gtlu_bench
