# gtopt-lu

A sparse LU factorisation library for square, non-symmetric systems
`A x = b` in C++26: analyse a sparsity pattern once, factor and refactor
its values many times, solve with `A` or `A^T`.  It is the numerical core
of the sparse linear algebra of [gtopt](https://github.com/gtopt-community/gtopt)
(AC power flow Newton Jacobians, PTDF / LODF, LP basis matrices) and is
meant for any code that refactors the same pattern repeatedly.

- **builtin LU** (always there): static-order up-looking factorisation
  with a row-scale-invariant relative pivot test; threshold partial
  pivoting (Gilbert–Peierls) with natural, block-triangular (BTF) or
  BTF + minimum-degree column orders; optional fallback from the static
  order to threshold pivoting; 2x2 block pivots on declared pairs;
  static-pivot perturbation (Li & Demmel); power-of-two equilibration;
  element-growth check and statistics.
- **solves**: `solve`, `solve_transpose`, iterative refinement judged by
  the componentwise backward error (Oettli–Prager), Hager–Higham 1-norm
  condition estimate.
- **backend interface**: one function table (`gtlu::Symbolic::Ops`,
  `<gtlu/sparse_lu_backend.hpp>`) per backend.  Eigen's SparseLU is an
  optional compiled-in backend (`-DGTLU_EIGEN=ON`); a host may register
  tables it loads itself (gtopt loads KLU and SuperLU plugins this way)
  with `gtlu::set_external_backend_probe`.
- **threads**: a `Symbolic` is immutable and shared read-only
  (`std::shared_ptr<const Symbolic>`, `SymbolicCache`); each thread
  factors in its own `Numeric`.  No global mutable state in the kernels;
  after the first factor the builtin backend allocates nothing.
- no dependency beyond the C++ standard library (Eigen only when asked
  for).  Tests: doctest (fetched by CPM).

## Build

Requires CMake >= 3.25 and a C++26 compiler (GCC 15, Clang 22).

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
cmake --install build --prefix ~/opt/gtopt-lu
```

| Option | Default | Effect |
|---|---|---|
| `GTLU_BUILD_TESTS` | ON at top level | doctest suite `gtlu_tests` |
| `GTLU_BUILD_BENCH` | OFF | `gtlu_bench` |
| `GTLU_EIGEN` | OFF | compile the Eigen SparseLU backend in (needs Eigen 3) |
| `GTLU_WARNINGS_AS_ERRORS` | ON at top level | `-Wall -Wextra -Wpedantic -Werror` |

## Use

```cmake
find_package(gtopt-lu REQUIRED)       # or CPMAddPackage / add_subdirectory
target_link_libraries(app PRIVATE gtopt-lu::gtlu)
```

```cpp
#include <gtlu/sparse_lu.hpp>

gtlu::RawPatternBuilder pb(n);          // entries in assembly order
for (auto [i, j] : entries) pb.add(i, j);
gtlu::IndexVector<gtlu::Index> slot;    // assembly order -> CSC slot
auto pattern = pb.finish(slot);

auto sym = gtlu::analyze(gtlu::Backend::builtin, pattern, {});
if (!sym) { /* sym.error().status, .message */ }
gtlu::Numeric lu(*sym);                 // one per thread
std::vector<double> values(pattern.nnz());
// values[slot[k]] += v_k for every entry k
if (auto ok = lu.factor(values); !ok) { /* ok.error() */ }
lu.solve(rhs);                          // in place; refactor() next time
```

`gtlu::Options` selects the pivot strategy (`pivoting`, `ordering`,
`threshold_u`), the pivot test (`pivot_mode`, `pivot_tolerance`), the
growth limit, refinement, perturbation, block pivots and scaling; every
field documents its default and its validation in
`include/gtlu/sparse_lu.hpp`.

## Licence

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.  SPDX: `MIT OR Apache-2.0`.

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in gtopt-lu by you, as defined in the
Apache-2.0 license, shall be dual licensed as above, without any
additional terms or conditions.
