# SPDX-License-Identifier: MIT OR Apache-2.0
"""The curated literature corpus of gtopt-lu: families, matrices, sources.

Data only (no I/O).  `fetch_corpus.py` downloads what is listed here,
`build_corpus.py` turns the downloads into the index of
test/data/literature (T0, bundled) and of the fetch cache (T1, T2).

Every matrix comes from a public collection whose terms are recorded in
`SOURCES`.  `bundle` sources may be copied into the repository (T0 only,
with attribution in test/data/literature/NOTICE); every other source is
fetch-only: downloaded into ~/data/fuentes/<source>/, never committed.
"""

from __future__ import annotations

SUITESPARSE_URL = "https://sparse.tamu.edu/MM/{group}/{name}.tar.gz"

# ---------------------------------------------------------------------------
# sources and their terms
# ---------------------------------------------------------------------------
SOURCES = {
    "suitesparse": {
        "title": "SuiteSparse Matrix Collection (formerly UF Sparse Matrix Collection)",
        "url": "https://sparse.tamu.edu",
        "licence": "CC-BY-4.0",
        "bundle": True,
        "cite": "T. A. Davis and Y. Hu, The University of Florida Sparse "
        "Matrix Collection, ACM TOMS 38(1), 1:1-1:25, 2011, "
        "doi:10.1145/2049662.2049663",
        "cache": "suitesparse",
    },
    "miplib2017": {
        "title": "MIPLIB 2017",
        "url": "https://miplib.zib.de",
        "licence": "per-instance terms (collection page: CC-BY-SA-4.0); "
        "ShareAlike, so fetch-only",
        "bundle": False,
        "cite": "A. Gleixner et al., MIPLIB 2017: data-driven compilation "
        "of the 6th mixed-integer programming library, Math. Prog. Comp. "
        "13, 443-490, 2021, doi:10.1007/s12532-020-00194-3",
        "cache": "miplib2017",
    },
    "mittelmann": {
        "title": "H. Mittelmann, Benchmarks for optimization software "
        "(LP feasible / LP optimal test sets)",
        "url": "https://plato.asu.edu/ftp/lptestset/",
        "licence": "no stated licence (unclear): fetch-only",
        "bundle": False,
        "cite": "H. D. Mittelmann, Benchmarks for Optimization Software, "
        "https://plato.asu.edu/bench.html",
        "cache": "mittelmann_lp",
    },
}

# ---------------------------------------------------------------------------
# families: what each tests and why the existing corpus lacks it
# ---------------------------------------------------------------------------
# covered elsewhere (do not duplicate):
#   real bundle (feat/real-cases): AC power-flow Jacobians, B / PTDF,
#     DAE Newton matrices, gtopt LP bases (extraction agent)
#   gallery (feat/quality-tooling): dense / structured ill-conditioned
#     matrices, random sparse, singular generators, Kronecker, A^T A
#   tools/get_lu_test_matrices.sh: HB/bcspwr01..10, TSOPF b9 (c1, c6)
FAMILIES = {
    "circuit": {
        "tests": "BTF with many 1x1 / small blocks, near-symmetric pattern "
        "with unsymmetric values, dense rows / columns (supply nets), "
        "very low fill: the case KLU was designed for",
        "gap": "no circuit matrix in the real bundle (power Jacobians have "
        "one big strongly connected block) nor in the gallery",
        "papers": ["KLU2010", "LiDemmel2003"],
    },
    "chemical_process": {
        "tests": "zero diagonal, strongly unsymmetric, needs a maximum "
        "transversal / weighted matching (MC64) before any static order; "
        "high growth without pivoting",
        "gap": "every real-bundle matrix has a (nearly) zero-free diagonal; "
        "the gallery has no structurally unsymmetric sparse case",
        "papers": ["DK1999", "MA48_1996", "SuperLU1999", "KLU2010"],
    },
    "economic": {
        "tests": "unsymmetric input-output models: dense rows, wide "
        "magnitude range (badly scaled), needs scaling plus pivoting",
        "gap": "no badly scaled unsymmetric case with dense rows elsewhere",
        "papers": ["DK1999", "MA48_1996", "UMF2004"],
    },
    "cfd_pivoting": {
        "tests": "PDE stencils (2D / 3D): real fill, ordering quality "
        "(minimum degree vs nested dissection), some need pivoting "
        "(convection-dominated, zero-diagonal saddle blocks)",
        "gap": "power-network graphs are near-planar with tiny fill; the "
        "bench grid is one diagonally dominant 5-point case",
        "papers": ["SuperLU1999", "DK1999", "UMF2004", "LiDemmel2003"],
    },
    "hard_pivoting": {
        "tests": "matrices known to defeat static pivoting: high growth, "
        "kappa 1e7..1e17, needs threshold or static pivot + perturbation "
        "+ refinement",
        "gap": "the real bundle's ill-conditioned cases are few and "
        "diagonally strong; these come with published reference behaviour",
        "papers": ["LiDemmel2003", "DK1999", "SuperLU1999"],
    },
    "lp_basis_harwell": {
        "tests": "simplex basis matrices of a 1980s LP code (Harwell-Boeing "
        "bp / shl / str): nearly triangular, many slack columns, "
        "a sequence on one LP (bp_0..bp_1600)",
        "gap": "the only public historic basis sequence; complements the "
        "HiGHS / cuOpt sequences generated here",
        "papers": ["HB1989", "MA48_1996"],
    },
    "kkt_saddle": {
        "tests": "symmetric indefinite KKT / saddle-point (zero (2,2) "
        "block), quasi-definite after regularisation, dense columns "
        "(boyd1, exdata_1): 2x2 pivots, static pivot + perturbation, "
        "LDL^T (feat/cholesky)",
        "gap": "gallery KKT is 3 small synthetic cases; the real bundle "
        "has no optimisation KKT",
        "papers": ["GHS2007"],
    },
    "power_opf": {
        "tests": "OPF / transient-stability-constrained OPF KKT with dense "
        "blocks (TSOPF): supernodal-friendly, dense rows from the "
        "contingency coupling",
        "gap": "only TSOPF b9 is fetched today (tiny); b39 / b162 bring "
        "the dense-block structure at size",
        "papers": ["KLU2010"],
    },
    "spd_structural": {
        "tests": "SPD stiffness matrices, extreme kappa (msc01050 ~ 1e15): "
        "static order must stay stable without pivoting; Cholesky "
        "reference for feat/cholesky",
        "gap": "the gallery SPD cases are dense (Hilbert, Lehmer, KMS)",
        "papers": ["HB1989"],
    },
    "lp_netlib": {
        "tests": "LP constraint matrices (rectangular): the source of the "
        "simplex / IPM workloads below, not factored directly",
        "gap": "the extraction agent covers gtopt's own LPs only",
        "papers": ["Netlib1985"],
    },
    "lp_mittelmann": {
        "tests": "large public LP benchmark instances (fetch-only): "
        "source of T2 simplex / IPM / crossover workloads",
        "gap": "size and structure (QAP, multicommodity) beyond Netlib",
        "papers": ["PDLP2021", "cuOptLP2025"],
    },
    "miplib": {
        "tests": "MIPLIB 2017 instances: LP relaxations and node-LP warm "
        "starts along a branch-and-bound path (short update sequences "
        "from an existing factor)",
        "gap": "no MIP node sequence anywhere in the corpus",
        "papers": ["MIPLIB2017", "PDLP2021"],
    },
}

PAPERS = {
    "KLU2010": "T. A. Davis and E. Palamadai Natarajan, Algorithm 907: KLU, "
    "a direct sparse solver for circuit simulation problems, ACM TOMS 37(3), "
    "36:1-36:17, 2010, doi:10.1145/1824801.1824814",
    "DK1999": "I. S. Duff and J. Koster, The design and use of algorithms "
    "for permuting large entries to the diagonal of sparse matrices, SIAM "
    "J. Matrix Anal. Appl. 20(4), 889-901, 1999, "
    "doi:10.1137/S0895479897317661",
    "SuperLU1999": "J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li "
    "and J. W. H. Liu, A supernodal approach to sparse partial pivoting, "
    "SIAM J. Matrix Anal. Appl. 20(3), 720-755, 1999, "
    "doi:10.1137/S0895479895291765",
    "UMF2004": "T. A. Davis, A column pre-ordering strategy for the "
    "unsymmetric-pattern multifrontal method, ACM TOMS 30(2), 165-195, "
    "2004, doi:10.1145/992200.992205",
    "MA48_1996": "I. S. Duff and J. K. Reid, The design of MA48: a code "
    "for the direct solution of sparse unsymmetric linear systems of "
    "equations, ACM TOMS 22(2), 187-226, 1996, doi:10.1145/229473.229476",
    "LiDemmel2003": "X. S. Li and J. W. Demmel, SuperLU_DIST: a scalable "
    "distributed-memory sparse direct solver for unsymmetric linear "
    "systems, ACM TOMS 29(2), 110-140, 2003, doi:10.1145/779359.779361",
    "GHS2007": "N. I. M. Gould, J. A. Scott and Y. Hu, A numerical "
    "evaluation of sparse direct solvers for the solution of large sparse "
    "symmetric linear systems of equations, ACM TOMS 33(2), 10, 2007, "
    "doi:10.1145/1236463.1236465",
    "HB1989": "I. S. Duff, R. G. Grimes and J. G. Lewis, Sparse matrix "
    "test problems, ACM TOMS 15(1), 1-14, 1989, doi:10.1145/62038.62043",
    "Netlib1985": "D. M. Gay, Electronic mail distribution of linear "
    "programming test problems, Mathematical Programming Society COAL "
    "Newsletter 13, 10-12, 1985",
    "MIPLIB2017": "A. Gleixner et al., MIPLIB 2017, Math. Prog. Comp. 13, "
    "443-490, 2021, doi:10.1007/s12532-020-00194-3",
    "PDLP2021": "D. Applegate et al., Practical large-scale linear "
    "programming using primal-dual hybrid gradient, NeurIPS 2021, "
    "arXiv:2106.04756",
    "cuOptLP2025": "NVIDIA cuOpt LP benchmark on Mittelmann's LP test set "
    "(PDLP on GPU), https://developer.nvidia.com/blog (2025)",
}

# ---------------------------------------------------------------------------
# matrices: (group/name, family, tier, why)
# tier: T0 bundled (small, CC-BY; the whole T0 bundle, matrices and
# workloads, stays under 2 MB compressed), T1 representative (fetch),
# T2 stress
# ---------------------------------------------------------------------------
SUITESPARSE = [
    # circuit (KLU set)
    ("Rajat/rajat11", "circuit", "T0", "tiny circuit, BTF blocks"),
    ("Rajat/rajat14", "circuit", "T0", "dense row from a supply net"),
    ("Rajat/rajat19", "circuit", "T0", "unsymmetric values, small"),
    ("Sandia/oscil_dcop_01", "circuit", "T0", "DC operating point, Newton"),
    ("Hamrle/Hamrle1", "circuit", "T0", "structurally very unsymmetric"),
    ("Hamm/add20", "circuit", "T1", "adder, classic KLU / SuperLU case"),
    ("Bomhof/circuit_2", "circuit", "T1", "Philips circuit, unsymmetric"),
    ("Rajat/rajat03", "circuit", "T1", "medium, many BTF blocks"),
    ("Hamm/memplus", "circuit", "T1", "memory circuit, SuperLU set"),
    ("Grund/meg4", "circuit", "T1", "symmetric-valued circuit"),
    ("Hamrle/Hamrle2", "circuit", "T1", "zero diagonal circuit"),
    ("ATandT/onetone2", "circuit", "T1", "harmonic balance, needs pivoting"),
    ("Rajat/rajat15", "circuit", "T2", "large, dense blocks"),
    ("Hamm/scircuit", "circuit", "T2", "large, KLU paper"),
    ("Sandia/ASIC_100ks", "circuit", "T2", "ASIC, dense rows"),
    ("ATandT/twotone", "circuit", "T2", "harmonic balance, SuperLU set"),
    ("AMD/G2_circuit", "circuit", "T2", "large SPD-valued circuit"),
    ("Freescale/transient", "circuit", "T2", "transient analysis, KLU"),
    # chemical process (zero diagonal, matching)
    ("HB/west0067", "chemical_process", "T0", "MA48 / MC64 classic"),
    ("HB/west0479", "chemical_process", "T0", "zero diagonal, MC64 set"),
    ("HB/impcol_e", "chemical_process", "T0", "small, zero diagonal"),
    ("HB/west0497", "chemical_process", "T0", "MA48 BTF / MC64 set"),
    ("HB/mcfe", "hard_pivoting", "T1", "astrophysics, MA48 / SuperLU"),
    ("Zitney/radfr1", "chemical_process", "T0", "distillation column"),
    ("Mallya/lhr01", "chemical_process", "T1", "light hydrocarbon recovery"),
    ("Grund/b_dyn", "chemical_process", "T0", "dynamic simulation"),
    ("HB/west2021", "chemical_process", "T1", "MC64 set, bigger"),
    ("Zitney/rdist1", "chemical_process", "T1", "reactive distillation"),
    ("Zitney/hydr1", "chemical_process", "T1", "hydrocracking"),
    ("Mallya/lhr10", "chemical_process", "T1", "lhr at size"),
    ("Grund/bayer10", "chemical_process", "T1", "Bayer, very unsymmetric"),
    ("Grund/bayer04", "chemical_process", "T2", "Bayer, MC64 set"),
    ("Grund/bayer01", "chemical_process", "T2", "Bayer, largest"),
    ("Mallya/lhr71c", "chemical_process", "T2", "MC64 set, 1.5M nnz"),
    # economic
    ("HB/mahindas", "economic", "T0", "badly scaled, zero diagonal"),
    ("HB/orani678", "economic", "T1", "dense rows, MC64 / MA48"),
    ("Grund/poli", "economic", "T1", "nearly triangular, zero diagonal"),
    ("Hollinger/g7jac020", "economic", "T1", "economic Jacobian"),
    ("Hollinger/g7jac200sc", "economic", "T2", "scaled, large"),
    # CFD / FEM needing ordering or pivoting
    ("HB/lns_131", "cfd_pivoting", "T0", "badly scaled Navier-Stokes"),
    ("HB/lnsp_511", "cfd_pivoting", "T0", "lns permuted (pattern effect)"),
    ("HB/steam2", "cfd_pivoting", "T0", "oil reservoir, block structure"),
    ("HB/pores_2", "cfd_pivoting", "T0", "porous media, ill-conditioned"),
    ("HB/nnc666", "cfd_pivoting", "T0", "nuclear, nearly symmetric"),
    ("HB/fs_541_1", "cfd_pivoting", "T0", "badly scaled, kappa 1e17"),
    ("HB/sherman5", "cfd_pivoting", "T1", "oil reservoir, SuperLU set"),
    ("HB/saylr4", "cfd_pivoting", "T1", "3D reservoir, fill"),
    ("HB/orsreg_1", "cfd_pivoting", "T1", "oil reservoir, SuperLU / MA48"),
    ("FIDAP/ex11", "cfd_pivoting", "T2", "3D FEM, SuperLU / SuperLU_DIST"),
    ("Simon/raefsky3", "cfd_pivoting", "T2", "fluid-structure, SuperLU set"),
    ("HB/lns_3937", "cfd_pivoting", "T1", "lns at size, MC64 set"),
    ("Goodwin/goodwin", "cfd_pivoting", "T1", "FEM Navier-Stokes, SuperLU"),
    ("Bai/af23560", "cfd_pivoting", "T2", "airfoil, SuperLU set"),
    ("Shen/e40r0100", "cfd_pivoting", "T2", "driven cavity, MC64 set"),
    ("Goodwin/rim", "cfd_pivoting", "T2", "FEM, needs pivoting"),
    ("Simon/venkat01", "cfd_pivoting", "T2", "SuperLU set, large fill"),
    # hard pivoting
    ("HB/gre_1107", "hard_pivoting", "T0", "kappa ~1e7, growth"),
    ("HB/jpwh_991", "hard_pivoting", "T0", "semiconductor device"),
    ("HB/gemat11", "hard_pivoting", "T1", "power-network LP basis, zero diag"),
    ("Zhao/Zhao1", "hard_pivoting", "T2", "electromagnetics, zero diag"),
    ("Vavasis/av41092", "hard_pivoting", "T2", "SuperLU_DIST hard case"),
    ("Wang/wang3", "hard_pivoting", "T2", "semiconductor, SuperLU set"),
    # Harwell-Boeing simplex basis matrices
    ("HB/bp_0", "lp_basis_harwell", "T0", "first basis of the bp sequence"),
    ("HB/bp_1600", "lp_basis_harwell", "T0", "last basis of the bp sequence"),
    ("HB/shl_400", "lp_basis_harwell", "T0", "basis, nearly permutation"),
    ("HB/str_600", "lp_basis_harwell", "T0", "basis, structural"),
    # KKT / saddle point
    ("GHS_indef/ncvxqp1", "kkt_saddle", "T1", "nonconvex QP KKT"),
    ("GHS_indef/tuma1", "kkt_saddle", "T1", "mixed FEM saddle point"),
    ("GHS_indef/dtoc", "kkt_saddle", "T1", "optimal control KKT"),
    ("GHS_indef/qpband", "kkt_saddle", "T1", "banded QP KKT"),
    ("GHS_indef/linverse", "kkt_saddle", "T1", "statistical, indefinite"),
    ("GHS_indef/aug3dcqp", "kkt_saddle", "T1", "augmented 3D QP"),
    ("GHS_indef/stokes64", "kkt_saddle", "T1", "Stokes saddle point"),
    ("GHS_indef/exdata_1", "kkt_saddle", "T2", "dense block (2.3M nnz)"),
    ("GHS_indef/boyd1", "kkt_saddle", "T2", "dense column KKT"),
    ("GHS_indef/cont-201", "kkt_saddle", "T2", "PDE-constrained KKT"),
    ("GHS_indef/blockqp1", "kkt_saddle", "T2", "dense rows, block QP"),
    ("GHS_indef/brainpc2", "kkt_saddle", "T2", "hard indefinite"),
    # power OPF (beyond the b9 cases already fetched)
    ("TSOPF/TSOPF_RS_b162_c1", "power_opf", "T1", "OPF, dense blocks"),
    ("TSOPF/TSOPF_RS_b39_c7", "power_opf", "T1", "TSOPF, unsymmetric"),
    ("TSOPF/TSOPF_FS_b39_c7", "power_opf", "T2", "TSOPF, symmetric pattern"),
    # SPD structural
    ("Boeing/msc01050", "spd_structural", "T0", "SPD, kappa ~1e15"),
    ("Boeing/bcsstk34", "spd_structural", "T1", "SPD, dense-ish"),
    ("Boeing/crystk01", "spd_structural", "T2", "SPD, 316k nnz"),
]

# LP sources (SuiteSparse LPnetlib: A, b, c, lo, hi in the archive).  The
# matrices themselves are rectangular: they feed the solver workloads.
LPNETLIB = [
    # (name, tier of the workloads generated from it)
    ("lp_afiro", "T0"),
    ("lp_sc50a", "T0"),
    ("lp_sc105", "T0"),
    ("lp_adlittle", "T0"),
    ("lp_blend", "T0"),
    ("lp_share1b", "T0"),
    ("lp_stocfor1", "T0"),
    ("lp_israel", "T0"),
    ("lp_e226", "T0"),
    ("lp_scfxm1", "T0"),
    ("lp_kb2", "T1"),  # Ketron permission note upstream: fetch-only
    ("lp_25fv47", "T1"),
    ("lp_perold", "T1"),
    ("lp_bnl1", "T1"),
    ("lp_degen3", "T1"),
    ("lp_pilot", "T1"),
    ("lp_greenbea", "T1"),
    ("lp_d2q06c", "T1"),
    ("lp_ken_07", "T1"),
    ("lp_pds_02", "T1"),
    ("lp_qap8", "T1"),
    ("lp_fit2p", "T1"),
    ("lp_80bau3b", "T1"),
    ("lp_cre_a", "T1"),
    ("lp_osa_07", "T1"),
    ("lp_pilot87", "T2"),
    ("lp_maros_r7", "T2"),
    ("lp_dfl001", "T2"),
    ("lp_ken_13", "T2"),
    ("lp_pds_10", "T2"),
    ("lp_osa_30", "T2"),
]

# MIPLIB 2017 (fetch-only): LP relaxation workloads and B&B node LPs.
MIPLIB = [
    # (name, use)
    ("pk1", "mip_nodes"),
    ("qiu", "mip_nodes"),
    ("air05", "mip_nodes"),
    ("gen-ip002", "mip_nodes"),
    ("neos-911970", "mip_nodes"),
    ("30n20b8", "lp_relaxation"),
    ("neos-5052403-cygnet", "lp_relaxation"),
]
MIPLIB_URL = "https://miplib.zib.de/WebData/instances/{name}.mps.gz"

# Mittelmann LP benchmark (fetch-only): a few mid-size T2 instances also
# used by the PDLP and cuOpt LP benchmarks.  (nug08-3rd is left out: it
# ships in Netlib's compressed MPS, which needs the emps decoder.)
MITTELMANN = [
    ("qap15", "https://plato.asu.edu/ftp/lptestset/qap15.mps.bz2"),
    ("ex10", "https://plato.asu.edu/ftp/lptestset/ex10.mps.bz2"),
    (
        "irish-electricity",
        "https://plato.asu.edu/ftp/lptestset/irish-electricity.mps.bz2",
    ),
]


def suitesparse_url(group_name: str) -> str:
    """The Matrix Market archive URL of a SuiteSparse group/name."""
    group, name = group_name.split("/")
    return SUITESPARSE_URL.format(group=group, name=name)
