# Changelog

All notable changes to gtopt-lu are documented here.  The project
follows [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-14

First release as a library of its own, extracted from
gtopt (`include/gtopt/sparse_lu*.hpp`, `source/sparse_lu*.cpp`), where
it was the sparse LU layer of the AC power flow, the AC check and the
PTDF / LODF computation.

### Added

- Namespace `gtlu`, headers under `<gtlu/...>`, CMake package
  `gtopt-lu` with the target `gtopt-lu::gtlu` (install + export,
  `find_package(gtopt-lu)` or CPM / `add_subdirectory`).
- `gtlu::set_external_backend_probe`: the hook through which a host
  supplies the backend tables it loads itself (gtopt's KLU and SuperLU
  plugins); the plugin loader stays in the host.
- A small benchmark, `gtlu_bench` (`-DGTLU_BUILD_BENCH=ON`).

### Changed

- Licence: **MIT OR Apache-2.0** (was AGPL-3.0-or-later OR the gtopt
  commercial licence inside gtopt).
- The strict index types (`Index`, `Idx`, `MaybeIdx`, `Count`,
  `IndexVector`, `ISpan`) are carried under `gtlu`: the library has no
  gtopt header and no logging dependency.
- `available_backends()` returns the list by value (an external backend
  may be registered after the first call).
- The Eigen backend is opt-in with `-DGTLU_EIGEN=ON`.

### Numerical core (as in gtopt 1.4.1)

- builtin LU: static-order up-looking factorisation with relative /
  absolute pivot tests, threshold partial pivoting (Gilbert–Peierls)
  with natural / BTF / BTF + minimum-degree column orders, the
  static-order threshold fallback, 2x2 block pivots on declared pairs,
  static-pivot perturbation, power-of-two equilibration, element-growth
  check and statistics;
- `refactor` on the pivot sequence of the last factor, `solve` and
  `solve_transpose`, iterative refinement (Oettli–Prager backward
  error), Hager–Higham 1-norm condition estimate;
- `SymbolicCache` (one shared analysis per pattern), `PatternBuilder`
  (assembly-order scatter map).
