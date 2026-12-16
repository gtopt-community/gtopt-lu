# Bench indexes

`banded_index.json` lists the matrices of the band bench
(`"structure": "banded"`), run by `tools/band_bench.py` with
`gtlu_band_bench`.

- Real matrices: `mtx` is a path relative to `$GTLU_MATRICES_DIR`, the
  private real-case bundle (`tools/get_lu_test_matrices.sh`).  The
  entries are skipped when the directory or the file is missing.
- Generated matrices: `generator` gives family, n and seed
  (`test/band_families.hpp`).
- `tier`: `T1` holds one radial feeder Jacobian and one 1-D chain; `T2`
  holds the rest.
- `kl` / `ku`: the band expected after the router's ordering (RCM and
  border); `null` means the bench measures it.

Results are private: write them outside the repository (default
`~/tmp/gtlu-bench-results/`).

## TODO

- PCP B matrices (CEN PCP week, the transmission corridors after RCM):
  add them to `banded_index.json` as `b_ptdf`, family
  `transmission_corridor`, tier T2 (one of them in T1), when
  feat/real-cases lands with the PCP matrices in the bundle.  Until then
  the PLP B matrices (`plp_2y` / `plp_5y` / `plp_23y`, `pet27`) stand in
  for the corridor family.
