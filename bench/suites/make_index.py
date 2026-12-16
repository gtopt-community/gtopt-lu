# SPDX-License-Identifier: MIT OR Apache-2.0
"""Write bench/suites/index.json, the gtlu_bench suite (docs/benchmarks.md).

python3 bench/suites/make_index.py bench/suites/index.json
"""

import json
import sys


def build() -> list[dict]:  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    """The index entries, in order (a data table, kept flat)."""
    entries = []

    def add(name, tier, **kw):
        e = {"name": name, "tier": tier}
        e.update(kw)
        entries.append(e)

    gen = [
        ("grid", 20, "convection_diffusion"),
        ("tridiag", 200, "tridiagonal"),
        ("random", 300, "random_dominant"),
        ("arrow", 100, "arrow"),
        ("ring_jacobian", 60, "ring_jacobian"),
        ("saddle", 80, "kkt"),
        ("block_pairs", 40, "block_pairs"),
    ]
    for g, n, fam in gen:
        add(
            f"gen/{g}{n}", "T0", family=fam, generator={"name": g, "size": n, "seed": 1}
        )
    sizes = "${GTLU_TEST_MATRICES_DIR}"
    for i in range(1, 11):
        nm = f"bcspwr{i:02d}"
        add(
            f"ss/{nm}",
            "T1",
            family="power_network",
            kind="literature",
            path=f"{sizes}/{nm}/{nm}/{nm}.mtx",
        )
    for nm, t in [
        ("TSOPF_FS_b9_c1", "T1"),
        ("TSOPF_RS_b9_c6", "T2"),
        ("TSOPF_FS_b9_c6", "T2"),
    ]:
        add(f"ss/{nm}", t, family="opf", kind="kkt", path=f"{sizes}/{nm}/{nm}/{nm}.mtx")

    # synthetic
    def syn(base, tr, level, tier, seed=1, **kw):
        lv = f"{level:g}" if "level_b" not in kw else f"{level:g},{kw['level_b']:g}"
        add(
            f"syn/{base.split('/')[-1]}~{tr}:{lv}",
            tier,
            base=base,
            transform=tr,
            level=level,
            seed=seed,
            **kw,
        )

    syn("gen/grid20", "values_noise", 1e-6, "T0")
    syn("gen/tridiag200", "bad_scaling", 2, "T0")
    syn("gen/random300", "rhs-noise", 1e-8, "T0")
    syn("gen/ring_jacobian60", "values+rhs-noise", 1e-8, "T0", level_b=1e-8)
    syn("gen/tridiag200", "lsq-normal_lu", 0.5, "T0")
    syn("gen/grid20", "lsq-augmented_lu", 0.5, "T0")
    for b in ["ss/bcspwr06", "ss/TSOPF_FS_b9_c1"]:
        for s in [1e-10, 1e-6]:
            syn(b, "values_noise", s, "T1")
        syn(b, "bad_scaling", 2, "T1")
        for s in [1e-12, 1e-8]:
            syn(b, "rhs-noise", s, "T1")
        for a, bb in [(1e-12, 1e-12), (1e-8, 1e-8), (1e-12, 1e-8)]:
            syn(b, "values+rhs-noise", a, "T1", level_b=bb)
    syn("ss/bcspwr06", "lsq-normal_lu", 0.3, "T1")
    syn("ss/bcspwr06", "lsq-augmented_lu", 0.3, "T1")
    for b in ["gen/grid20", "gen/ring_jacobian60", "ss/bcspwr06"]:
        for s in [1e-3, 1e-1]:
            syn(b, "values_noise", s, "T2")
        syn(b, "drift", 1e-3, "T2")
        for d in [4, 8]:
            syn(b, "bad_scaling", d, "T2")
        for e in [1e-6, 1e-10, 1e-14]:
            syn(b, "near_singular_col", e, "T2")
            syn(b, "near_singular_row", e, "T2")
        syn(b, "pivot_hostile", 1e-8, "T2")
        for f in [0.001, 0.01]:
            syn(b, "pattern_perturbation", f, "T2")
        for s in [1e-4, 1e-2]:
            syn(b, "rhs-noise", s, "T2")
        for a, bb in [
            (1e-4, 1e-4),
            (1e-2, 1e-2),
            (1e-12, 1e-4),
            (1e-4, 1e-12),
            (1e-8, 1e-2),
            (1e-2, 1e-8),
        ]:
            syn(b, "values+rhs-noise", a, "T2", level_b=bb)
        syn(b, "lsq-normal_lu", 1.0, "T2")
        syn(b, "lsq-augmented_lu", 1.0, "T2")
    # singular
    add(
        "sing/island_b40",
        "T1",
        family="singular",
        kind="singular",
        singular={"name": "island_b", "size": 40, "seed": 1},
    )
    for nm in [
        "empty_row",
        "empty_col",
        "structural_deficient",
        "duplicate_row",
        "duplicate_col",
        "combination_row",
        "cancellation",
        "low_rank",
        "island_b",
        "laplacian",
        "ac_nose",
        "lp_basis",
        "dae_loop",
    ]:
        add(
            f"sing/{nm}200",
            "T2",
            family="singular",
            kind="singular",
            singular={"name": nm, "size": 200, "seed": 1},
        )

    # gallery
    def gal(nm, n, tier, fam="gallery"):
        add(
            f"gal/{nm}{n}",
            tier,
            family=fam,
            kind="gallery",
            gallery={"name": nm, "n": n},
        )

    def hil(n, tier):
        add(
            f"gal/hilbert{n}",
            tier,
            family="gallery",
            kind="gallery",
            family_also=["hankel"],
            gallery={"name": "hilbert", "n": n},
        )

    for n in range(4, 9):
        hil(n, "T0")
    for n in [10, 11, 12]:
        hil(n, "T1")
    for n in [13, 14, 16]:
        hil(n, "T2")
    gal("pascal", 10, "T0")
    gal("kahan", 10, "T0")
    gal("hadamard", 8, "T0")
    gal("hadamard", 16, "T0")
    gal("hadamard", 1024, "T2")
    gal("wilkinson", 50, "T1")
    for nm, n in [
        ("invhilbert", 8),
        ("lotkin", 10),
        ("frank", 12),
        ("lehmer", 50),
        ("minij", 50),
        ("pascal", 20),
        ("kahan", 50),
        ("wilkinson", 20),
    ]:
        gal(nm, n, "T2")
    gal("sparse_wilkinson", 500, "T2")
    gal("hilbert_blocks", 400, "T2")
    gal("sparse_kahan", 200, "T2")
    gal("pascal_involutory", 12, "T2")
    # vandermonde
    for s in ["equi01", "cheb"]:
        gal(f"vandermonde:{s}", 6, "T0", "gallery:vandermonde")
    for n in [20, 30, 40]:
        gal("vandermonde:cheb", n, "T1", "gallery:vandermonde")
    for s in ["equi01", "equi11", "lobatto", "clustered", "positive", "random"]:
        for n in [10, 20, 40]:
            gal(f"vandermonde:{s}", n, "T2", "gallery:vandermonde")
            gal(f"vandermonde:{s}:dual", n, "T2", "gallery:vandermonde")
    for st_ in ["cheb", "equi11"]:
        for p in [2, 3]:
            gal(f"confluent_vandermonde:{st_}:{p}", 12, "T0", "gallery:vandermonde")
    gal("confluent_vandermonde:cheb:2", 30, "T1", "gallery:vandermonde")
    gal("confluent_vandermonde:cheb:2:dual", 30, "T1", "gallery:vandermonde")
    for p in [3, 4]:
        gal(f"confluent_vandermonde:equi11:{p}", 24, "T2", "gallery:vandermonde")
        gal(f"confluent_vandermonde:equi11:{p}:dual", 24, "T2", "gallery:vandermonde")
    gal("vandermonde:nearconf1e-4", 8, "T0", "gallery:vandermonde")
    gal("vandermonde:nearconf1e-8", 8, "T2", "gallery:vandermonde")
    gal("vandermonde:nearconf1e-8", 12, "T2", "gallery:vandermonde")
    gal("naive_confluent:cheb", 10, "T2", "gallery:vandermonde")
    gal("dft", 32, "T2", "gallery:vandermonde")
    # cauchy
    gal("cauchy:interlaced", 6, "T0", "structured:cauchy")
    for s in ["clustered", "random", "hilbert"]:
        gal(f"cauchy:{s}", 12, "T2", "structured:cauchy")
    gal("cauchy:interlaced", 40, "T2", "structured:cauchy")
    gal("cauchy_like", 12, "T2", "structured:cauchy")
    # toeplitz
    gal("kms", 10, "T0", "structured:toeplitz")
    gal("kms", 1000, "T2", "structured:toeplitz")
    gal("toeplitz_bidiag", 200, "T2", "structured:toeplitz")
    for n in [16, 32, 64]:
        gal("prolate", n, "T2", "structured:toeplitz")

    # structured: Toeplitz / Hankel / circulant / T+H (one family), Cauchy-like
    def st(nm, n, tier, fam="structured:toeplitz", **kw):
        add(
            f"st/{nm}@{n}",
            tier,
            family=fam,
            kind="gallery",
            structured={"name": nm, "n": n},
            **kw,
        )

    def task(nm, n, t, branch, fam="structured:toeplitz", suffix="", **extra):
        add(
            f"task/{t}/{nm}@{n}{suffix}",
            "T1",
            family=fam,
            kind="gallery",
            task=t,
            branch=branch,
            structured={"name": nm, "n": n, **extra},
        )

    st("hankel:kms", 8, "T0")
    st("hankel:prolate", 64, "T2")
    st("hankel:circulant:random", 32, "T2")
    st("circulant:random", 16, "T0")
    st("circulant:zero_sum", 12, "T0")
    st("circulant:zero_sum2", 12, "T0")
    st("circulant:laplacian", 64, "T0")
    st("circulant:laplacian:0.5", 64, "T0")
    st("circulant:laplacian:0.5", 10000, "T1")
    st("circulant:band3", 10000, "T1")
    for sh in ["1e-12", "1e-14"]:
        st(f"circulant:laplacian:{sh}", 256, "T2")
    st("th:neumann", 32, "T0")
    st("th:neumann:0.25", 64, "T0")
    st("th:neumann:1e-12", 256, "T2")
    add(
        "st/th:neumann2d@100x100",
        "T1",
        family="structured:toeplitz",
        kind="kronecker",
        family_also=["block_toeplitz"],
        kronecker={
            "a": "st/th:neumann:0.25@100",
            "b": "st/th:neumann:0.25@100",
            "op": "sum",
        },
    )
    entries.append(
        {
            "name": "st/th:neumann:0.25@100",
            "tier": "T2",
            "family": "structured:toeplitz",
            "kind": "gallery",
            "structured": {"name": "th:neumann:0.25", "n": 100},
        }
    )
    st("moment_hankel:legendre", 8, "T0")
    st("th:chebyshev_moments", 16, "T0")
    for n in [12, 16, 20]:
        st("moment_hankel:legendre", n, "T2")
        if n != 16:
            st("th:chebyshev_moments", n, "T2")
    st("moment_hankel:laguerre", 12, "T2")
    st("moment_hankel:chebyshev", 16, "T2")
    st("signal_hankel:two_area:clean", 16, "T0")
    for sig in ["two_area:40", "two_area:20", "three_mode:40"]:
        st(f"signal_hankel:{sig}", 30, "T1")
    st("signal_hankel:double_pole:40", 20, "T1")
    st("signal_hankel:three_mode:20", 200, "T2")
    add(
        "sig/kundur_k2a_dw13",
        "T1",
        family="structured:toeplitz",
        kind="gallery",
        signal_file={"path": "${GTLU_SIGNALS_DIR}/kundur_k2a_dw13.mtx", "rows": 40},
    )
    st("toeplitz:kms", 1000, "T1")
    st("toeplitz:prolate", 1000, "T1")
    st("line:transposed3", 6, "T0", fam="structured:toeplitz")
    st("line:double6", 12, "T0")
    st("ring:5", 2000, "T1")
    for r in [1, 2, 3]:
        st(f"cauchy_like:{r}:interlaced", 8, "T0", fam="structured:cauchy")
    st("cauchy_like:2:clustered", 16, "T2", fam="structured:cauchy")
    st("cauchy_like:3:random", 32, "T2", fam="structured:cauchy")
    st("loewner:rlc6", 6, "T0", fam="structured:cauchy")
    st("loewner:rlc6", 10, "T0", fam="structured:cauchy")
    st("loewner:rlc6:shifted", 10, "T1", fam="structured:cauchy")
    st("loewner:em2", 20, "T2", fam="structured:cauchy")
    # block Toeplitz (variants of structured:toeplitz): the multichannel
    # Yule-Walker matrix of a synthetic VAR(p) (b sites, p lags), BTTB and
    # its BCCB relative (exact spectrum by the 2-D DFT)
    for spec, tier in [
        ("2:2", "T0"),
        ("3:4", "T0"),
        ("4:3:0.9", "T0"),
        ("10:6", "T1"),
        ("10:6:0.999999", "T2"),
        ("6:6:0.99999999", "T2"),
        ("10:12", "T2"),
    ]:
        b, p = (int(v) for v in spec.split(":")[:2])
        st(f"block_toeplitz:var:{spec}", b * p, tier)
    st("bttb:exp:2", 36, "T0")
    st("bccb:exp:2", 36, "T0")
    st("bccb:stencil9:0.1", 64, "T0")
    st("bttb:exp:2", 400, "T1")
    st("bttb:stencil9:0.1", 10000, "T1")
    st("bccb:stencil9:0.1", 10000, "T1")
    st("bttb:exp:20", 400, "T2")
    st("bccb:stencil9:1e-12", 1024, "T2")
    # symmetric Toeplitz: the scalar Yule-Walker matrix of a synthetic AR(p)
    # (spec p:rmax[:seed], exact x = (phi, 0..0), Levinson-Durbin the
    # structured reference), indefinite with a singular leading minor
    # (Levinson breaks down, GEPP solves it).  Dense: T1 stops at 2000.
    for spec, n, tier in [
        ("2:0.9", 32, "T0"),
        ("6:0.7", 64, "T0"),
        ("4:0.95:3", 1000, "T1"),
        ("2:0.9", 2000, "T1"),
        ("2:0.99999", 64, "T2"),
        ("4:0.999999", 200, "T2"),
        ("2:0.99999", 2000, "T2"),
    ]:
        st(f"toeplitz:ar:{spec}", n, tier)
    for nm, n, tier in [
        ("toeplitz:indef:zero_diag", 16, "T0"),
        ("toeplitz:indef:minor2", 32, "T0"),
        ("toeplitz:indef:minor2:7", 1000, "T1"),
    ]:
        st(nm, n, tier, tags=["levinson_breakdown"])
    # non-symmetric Toeplitz: Grcar, upwind convection-diffusion (Pe across
    # 2: diagonal dominance lost), triangular (lower / upper, banded / full:
    # series inversion, exact at any n), deconvolution (Gaussian blur)
    for nm, n, tier in [
        ("toeplitz:grcar:3", 32, "T0"),
        ("toeplitz:grcar:3", 1000, "T1"),
        ("toeplitz:convdiff:0.1", 64, "T0"),
        ("toeplitz:convdiff:1.9", 64, "T0"),
        ("toeplitz:convdiff:2.1", 64, "T0"),
        ("toeplitz:convdiff:10", 64, "T0"),
        ("toeplitz:convdiff:1", 1000, "T1"),
        ("toeplitz:convdiff:10", 1000, "T1"),
        ("toeplitz:convdiff:100", 1000, "T2"),
        ("toeplitz:convdiff:1000", 1000, "T2"),
        ("toeplitz:lower:0.9", 64, "T0"),
        ("toeplitz:upper:1.05:5", 64, "T0"),
        ("toeplitz:lower:1.2:0", 64, "T0"),
        ("toeplitz:lower:0.99", 1000, "T1"),
        ("toeplitz:upper:0.9:5", 1000, "T1"),
        ("toeplitz:lower:1.05:0", 1000, "T2"),
        ("toeplitz:upper:1.2", 1000, "T2"),
        ("toeplitz:deconv:1.5", 64, "T0"),
        ("toeplitz:deconv:2:1.6", 1000, "T1"),
        ("toeplitz:deconv:3", 64, "T2"),
        ("toeplitz:deconv:2.5", 1000, "T2"),
    ]:
        st(nm, n, tier)
    # Yule-Walker on real inflows: the CEN PLP record plpaflce.dat (68
    # historical hydrologies, 815 months; public CEN PLP input set, kept in
    # the case repository), fitted at load time, never stored: scalar
    # PAR(p) of single plants and the multi-site VAR(p) of the 10 largest
    aflce = "${GTOPT_CASES_DIR}/chile/medium_long_term/plp_2y/source/plpaflce.dat.xz"
    for nm, sites, p, first, tier in [
        ("inflow/par6/site0", 1, 6, 0, "T0"),
        ("inflow/par12/site3", 1, 12, 3, "T0"),
        ("inflow/par64/site0", 1, 64, 0, "T1"),
        ("inflow/var2/b4", 4, 2, 0, "T0"),
        ("inflow/var6/b10", 10, 6, 0, "T1"),
        ("inflow/var12/b10", 10, 12, 0, "T1"),
        ("inflow/var24/b10", 10, 24, 0, "T2"),
        ("inflow/par400/site0", 1, 400, 0, "T2"),
    ]:
        add(
            nm,
            tier,
            family="structured:toeplitz",
            kind="gallery",
            family_also=["block_toeplitz"] if sites > 1 else [],
            inflow={"path": aflce, "sites": sites, "p": p, "first": first},
            provenance=(
                "CEN PLP input set (plp_2y, plpaflce.dat: monthly-mean "
                "inflows of 68 historical hydrologies), public data of the "
                "Coordinador Electrico Nacional; in gtopt-cases "
                "chile/medium_long_term/plp_2y/source"
            ),
        )
    # block lower-triangular Toeplitz: the all-at-once BDF-k system of a
    # gtopt-dynamics Newton matrix (real-case bundle, GTLU_REAL_DIR),
    # generated at load time, never stored; T2 CEN is n = 190k-380k
    real = "${GTLU_REAL_DIR}"
    dae = [
        ("kundur_k2a", "dae_newton_prefault", 1e-4, 1e4, [(4, "T0"), (8, "T0")]),
        ("ieee39_ufls", "dae_newton_prefault", 1e-4, 1e4, [(16, "T1")]),
        (
            "cen_sen_2602",
            "dae_newton_fault",
            0.0,
            0.0,
            [(4, "T1"), (16, "T2"), (32, "T2")],
        ),
    ]
    for case, newton, h, ad, ts in dae:
        for t, tier in ts:
            for order in [1, 2]:
                g = {
                    "newton": f"{real}/{case}/{newton}.mtx",
                    "reinit": f"{real}/{case}/dae_reinit_fault.mtx",
                    "t": t,
                    "order": order,
                    "h": h,
                    "alpha_dump": ad,
                }
                add(
                    f"dae_st/{case}/bdf{order}/T{t}",
                    tier,
                    family="structured:toeplitz",
                    kind="dae_spacetime",
                    family_also=["block_toeplitz"],
                    spacetime=g,
                )
                if order == 2 and tier != "T2":
                    # alpha-circulant preconditioned FGMRES (ParaDiag),
                    # feat/recovered-lu-work fgmres: the preconditioner is
                    # the same entry with alpha_circ
                    add(
                        f"task/fgmres/{case}/bdf{order}/T{t}",
                        "T1",
                        family="structured:toeplitz",
                        kind="dae_spacetime",
                        task="fgmres",
                        branch="feat/recovered-lu-work",
                        spacetime=g,
                        preconditioner={"spacetime": {**g, "alpha_circ": 1e-2}},
                        reference="block forward substitution",
                    )
    # for the other solver branches: generators + exact references through this index
    for nm, n in [
        ("circulant:random", 64),
        ("circulant:laplacian:1e-14", 512),
        ("th:neumann:0.25", 256),
    ]:
        task(nm, n, "eig", "feat/eigen")
        task(nm, n, "svd", "feat/svd")
        task(nm, n, "cond", "feat/condition-estimators")
    for sig in ["two_area:clean", "two_area:40", "double_pole:40"]:
        task(f"signal_hankel:{sig}", 20, "svd", "feat/svd", shape="rect")
        task(f"signal_hankel:{sig}", 20, "geig", "feat/eigen", shape="pencil")
    task("loewner:rlc6", 10, "svd", "feat/svd", fam="structured:cauchy")
    task(
        "loewner:rlc6",
        6,
        "geig",
        "feat/eigen",
        fam="structured:cauchy",
        pencil="loewner:rlc6:shifted",
    )
    task("line:transposed3", 3, "complex-lu", "feat/complex-lu")
    task("line:double6", 6, "complex-lu", "feat/complex-lu")
    for nm in ["moment_hankel:legendre", "th:chebyshev_moments"]:
        task(nm, 16, "cholesky", "feat/cholesky")
    # SPD Toeplitz for Cholesky: KMS and AR(p) covariances
    for nm, n in [
        ("toeplitz:kms", 64),
        ("toeplitz:ar:2:0.9", 64),
        ("toeplitz:ar:2:0.999", 256),
    ]:
        task(nm, n, "cholesky", "feat/cholesky")
    # exact spectra: symmetric tridiagonal Toeplitz a + 2b cos(k pi/(n+1)),
    # upwind convection-diffusion 2 + 2 sqrt((1-Pe/2)(1+Pe/2)) cos(..)
    # (complex for Pe > 2), Grcar (non-normal, eigenvalues sensitive):
    # feat/eigen has its own grcar(n, k), tagged here as a Toeplitz
    task("toeplitz:tridiag:2:-1", 100, "eig", "feat/eigen")
    task("toeplitz:convdiff:1", 100, "eig", "feat/eigen")
    task("toeplitz:convdiff:10", 100, "eig", "feat/eigen")
    task(
        "toeplitz:grcar:3",
        100,
        "eig",
        "feat/eigen",
        generator="eig_util.hpp grcar(n, 3)",
    )
    # Tikhonov-regularised deconvolution: the augmented least-squares route
    for br in ["feat/sparse-qr", "feat/svd"]:
        for nm in ["toeplitz:deconv:2", "toeplitz:deconv:3"]:
            task(nm, 64, "lsq", br, suffix=f"/{br}", tikhonov=[1e-10, 1e-6, 1e-3])

    # random
    def rnd(gname, params, tier, seed=1):
        ps = ",".join(f"{k}={v:g}" for k, v in params.items())
        add(
            f"rnd/{gname}:{ps}:{seed}",
            tier,
            family=f"random:{gname}",
            kind="random",
            random={"generator": gname, "params": params, "seed": seed},
        )

    rnd("er", {"n": 100, "d": 4}, "T0")
    rnd("dd", {"n": 100, "d": 4}, "T0")
    rnd("geometric", {"n": 100, "d": 5, "form": 1}, "T0")
    for n in [1000, 10000, 100000]:
        rnd("geometric", {"n": n, "d": 5, "form": 1}, "T1")
    for n in [100, 1000, 10000, 100000]:
        for d in [2, 4, 8, 16]:
            for v in [0, 1, 2]:
                rnd("er", {"n": n, "d": d, "values": v}, "T2")
    for g in ["geometric", "smallworld", "radial"]:
        for form in [0, 1, 2]:
            for n in [1000, 10000]:
                if not (g == "geometric" and form == 1):  # T1 has these
                    rnd(g, {"n": n, "d": 5, "form": form}, "T2")
    rnd("er", {"n": 1000, "d": 4, "diag": 0}, "T2")
    rnd("spd", {"n": 5000, "d": 6}, "T2")
    rnd("indefinite", {"n": 5000, "d": 6, "p": 2000}, "T2")
    rnd("nonnormal", {"n": 200, "kappa": 1e8}, "T2")
    rnd("lpbasis", {"n": 5000, "d": 4}, "T2")
    # kronecker
    add(
        "kron/lehmer6xkms5",
        "T0",
        family="kronecker",
        kind="kronecker",
        kronecker={"a": "gal/lehmer6x", "b": "gal/kms5x", "op": "product"},
    )
    entries.insert(
        0,
        {
            "name": "gal/lehmer6x",
            "tier": "T2",
            "family": "gallery",
            "kind": "gallery",
            "gallery": {"name": "lehmer", "n": 6},
        },
    )
    entries.insert(
        0,
        {
            "name": "gal/kms5x",
            "tier": "T2",
            "family": "gallery",
            "kind": "gallery",
            "gallery": {"name": "kms", "n": 5},
        },
    )
    add(
        "kron/periods24_bcspwr06",
        "T1",
        family="kronecker",
        kind="kronecker",
        kronecker={"a": "ss/bcspwr06", "op": "periods", "t": 24, "coupling": 0.0},
    )
    add(
        "kron/hilbert8xpascal8",
        "T2",
        family="kronecker",
        kind="kronecker",
        kronecker={"a": "gal/hilbert8", "b": "gal/pascal8x", "op": "product"},
    )
    entries.append(
        {
            "name": "gal/pascal8x",
            "tier": "T2",
            "family": "gallery",
            "kind": "gallery",
            "gallery": {"name": "pascal", "n": 8},
        }
    )
    add(
        "kron/kms300xminij300",
        "T2",
        family="kronecker",
        kind="kronecker",
        kronecker={"a": "gal/kms300x", "b": "gal/minij300x", "op": "product"},
    )
    entries.append(
        {
            "name": "gal/kms300x",
            "tier": "T2",
            "family": "gallery",
            "kind": "gallery",
            "gallery": {"name": "kms", "n": 300},
        }
    )
    entries.append(
        {
            "name": "gal/minij300x",
            "tier": "T2",
            "family": "gallery",
            "kind": "gallery",
            "gallery": {"name": "minij", "n": 300},
        }
    )
    add(
        "kron/periods24c_bcspwr06",
        "T2",
        family="kronecker",
        kind="kronecker",
        # block tridiagonal Toeplitz: A on the diagonal, the coupling off
        family_also=["block_toeplitz"],
        kronecker={"a": "ss/bcspwr06", "op": "periods", "t": 24, "coupling": -0.5},
    )
    return entries


def main() -> int:
    """Write the index to argv[1]."""
    entries = build()
    doc = {
        "version": 1,
        "description": (
            "Provisional gtlu_bench suite: generated, synthetic, singular, gallery, "
            "random and Kronecker cases (made on the fly) and the SuiteSparse power "
            "matrices of tools/get_lu_test_matrices.sh (skipped when "
            "GTLU_TEST_MATRICES_DIR is unset). The real-case bundle adds its own "
            "index in the same format (docs/benchmarks.md)."
        ),
        "matrices": entries,
    }
    names = [e["name"] for e in entries]
    assert len(names) == len(set(names)), "duplicate index names"
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print(
        len(entries),
        {t: sum(1 for e in entries if e["tier"] == t) for t in ["T0", "T1", "T2"]},
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
