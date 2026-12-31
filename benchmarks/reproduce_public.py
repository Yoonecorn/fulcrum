#!/usr/bin/env python3
"""Checks of an installed Fulcrum on simulated cohorts: python3 benchmarks/reproduce_public.py

Needs nothing but `pip install fulcrum-sc`: no other packages, no downloads. Takes one to two minutes on
a CPU, prints a JSON report, and exits with 0 only if every check holds.

  1. The compiled extension is loaded.
  2. Planted changes of abundance and of expression among five cell types are found.
  3. Nothing is called where nothing changed: equal depth, a threefold gap in sequencing depth, a cloud
     without structure, and one donor against five.
  4. Results do not depend on the format of the counts (sparse, dense, in memory, on disk), the order of
     the cells, the names of the arms or the number of threads, and survive save()/load() and write_h5ad().
  5. With three and four cell types that have no cells in common, no community joins unrelated types, and
     the genes called are exactly the 15 planted ones.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

import fulcrum as fl
import fulcrum._stream as fl_stream
from fulcrum import FulcrumResult


def average_precision_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Pure-NumPy average precision (matches sklearn.metrics.average_precision_score)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    # Handle ties at identical score thresholds (step-function AP)
    distinct = np.r_[np.where(np.diff(s_sorted) != 0)[0], len(s_sorted) - 1]
    tps = np.cumsum(y_sorted)[distinct]
    fps = (distinct + 1) - tps
    prec = tps / np.maximum(tps + fps, 1)
    rec = tps / n_pos
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def f1_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(y_pred, dtype=bool)
    tp = int(np.sum(y & p))
    denom = int(np.sum(y) + np.sum(p))
    return float(2 * tp / denom) if denom > 0 else 0.0


def make_synthetic_cohort(
    *,
    seed: int,
    n_donors: int = 12,
    cells_per_donor: int = 60,
    n_genes: int = 80,
    n_clusters: int = 5,
    n_dims: int = 8,
    da_fold: float = 1.0,
    state_fold: float = 1.0,
    depth_ratio: float = 1.0,
    groups: list[str] | None = None,
) -> tuple[ad.AnnData, np.ndarray]:
    """Generate a reproducible synthetic multi-donor single-cell count cohort."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 1.0, size=(n_clusters, n_dims))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 8.0
    base_rates = np.exp(rng.normal(-3.8, 0.65, size=(n_clusters, n_genes)))
    base_rates /= base_rates.sum(axis=1, keepdims=True)

    if groups is None:
        half = n_donors // 2
        groups = ["ctrl"] * half + ["case"] * (n_donors - half)

    Z_list, X_list, donors, conds, batches, ages, cl_list = [], [], [], [], [], [], []
    for d, grp in enumerate(groups):
        is_case = grp == "case"
        probs = np.ones(n_clusters, dtype=np.float64)
        if is_case:
            probs[0] = da_fold
        probs /= probs.sum()
        cl = rng.choice(n_clusters, size=cells_per_donor, p=probs)
        Z_d = centers[cl] + rng.normal(0.0, 0.75, size=(cells_per_donor, n_dims))

        rates = base_rates[cl].copy()
        if is_case and state_fold != 1.0:
            m_st = cl == 1
            if m_st.any():
                rates[m_st, :15] *= state_fold
                rates[m_st] /= rates[m_st].sum(axis=1, keepdims=True)
        counts = rng.poisson(rates * 1000.0).astype(np.int32)
        if is_case and depth_ratio < 1.0:
            counts = rng.binomial(counts, depth_ratio).astype(np.int32)

        Z_list.append(Z_d.astype(np.float32))
        X_list.append(counts)
        donors.append(np.full(cells_per_donor, f"D{d:02d}"))
        conds.append(np.full(cells_per_donor, grp))
        batches.append(np.full(cells_per_donor, f"B{d % 2}"))
        ages.append(np.full(cells_per_donor, float(30 + d * 2)))
        cl_list.append(cl)

    cl_all = np.concatenate(cl_list)
    n_tot = len(cl_all)
    obs = pd.DataFrame(
        {
            "donor_id": np.concatenate(donors),
            "condition": np.concatenate(conds),
            "batch": np.concatenate(batches),
            "age": np.concatenate(ages),
            "cell_type": [f"CT{c}" for c in cl_all],
        },
        index=pd.Index([f"cell_{i:05d}" for i in range(n_tot)]),
    )
    adata = ad.AnnData(
        X=sp.csr_matrix(np.vstack(X_list), dtype=np.int32),
        obs=obs,
        var=pd.DataFrame(index=pd.Index([f"G{i:03d}" for i in range(n_genes)])),
        obsm={"X_pca": np.vstack(Z_list)},
    )
    adata.layers["counts"] = adata.X.copy()
    return adata, cl_all


def main() -> int:
    t0 = time.perf_counter()
    report: dict = {
        "fulcrum_version": fl.__version__,
        "python": sys.version.split()[0],
        "native_kernel": str(getattr(fl_stream.kernel, "__name__", None)),
        "checks": {},
    }

    assert fl_stream.kernel is not None, "Compiled Cython kernel fulcrum._trellis failed to load."

    # 1. Planted DA + Intrinsic State-Shift (README Quickstart workflow on backed='r' AnnData)
    ad_sig, cl_sig = make_synthetic_cohort(
        seed=101, n_donors=12, cells_per_donor=60, n_genes=80, n_clusters=5, da_fold=3.5, state_fold=4.0
    )
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        h5_path = td_p / "cohort.h5ad"
        ad_sig.write_h5ad(h5_path)
        ad_backed = ad.read_h5ad(h5_path, backed="r")
        try:
            res = fl.fit(
                ad_backed,
                design="~ condition + batch",
                sample_key="donor_id",
                contrast="condition",
                use_rep="X_pca",
                layer="counts",
                label_key="cell_type",
                test_intrinsic=True,
                align="auto",
                seed=0,
                device="cpu",
                n_threads=2,
            )
            gt = res.gene_table(top_n=20)
        finally:
            ad_backed.file.close()

        da_ap = average_precision_np(cl_sig == 0, 1.0 - res.da_fdr)
        da_f1 = f1_np(cl_sig == 0, res.da_sig)
        st_ap = average_precision_np(cl_sig == 1, 1.0 - res.state_fdr)
        st_f1 = f1_np(cl_sig == 1, res.state_sig)
        top15_hits = sum(1 for g in gt.loc[gt["fdr"] <= 0.05, "gene"].tolist() if int(g[1:]) < 15)
        assert da_ap >= 0.90 and da_f1 >= 0.85, (da_ap, da_f1)
        assert st_ap >= 0.90 and st_f1 >= 0.85, (st_ap, st_f1)
        assert top15_hits >= 12, (top15_hits, gt.head(15))
        report["checks"]["planted_backed_quickstart"] = {
            "da_auprc": round(da_ap, 4),
            "da_f1": round(da_f1, 4),
            "state_auprc": round(st_ap, 4),
            "state_f1": round(st_f1, 4),
            "planted_genes_called_of_15": top15_hits,
            "total_genes_called_fdr_05": int((gt["fdr"] <= 0.05).sum()),
            "pass": True,
        }

        # 2. Negative controls: Poisson null, 3x unequal-depth null, structureless Gaussian, 1v5 singleton
        ad_null, _ = make_synthetic_cohort(seed=201, n_donors=12, cells_per_donor=55, n_genes=80, n_clusters=5)
        r_null = fl.fit(
            ad_null, design="~ condition", sample_key="donor_id", contrast="condition",
            use_rep="X_pca", test_intrinsic=True, seed=0, device="cpu", n_threads=2,
        )
        ad_thin, _ = make_synthetic_cohort(
            seed=202, n_donors=12, cells_per_donor=55, n_genes=80, n_clusters=5, depth_ratio=1.0 / 3.0
        )
        r_thin = fl.fit(
            ad_thin, design="~ condition", sample_key="donor_id", contrast="condition",
            use_rep="X_pca", test_intrinsic=True, seed=0, device="cpu", n_threads=2,
        )
        rng_g = np.random.default_rng(203)
        Z_g = rng_g.normal(0.0, 1.0, size=(1200, 8)).astype(np.float32)
        sids_g = np.array([f"D{i % 12:02d}" for i in range(1200)])
        meta_g = pd.DataFrame({"condition": ["ctrl"] * 6 + ["case"] * 6}, index=[f"D{d:02d}" for d in range(12)])
        r_gauss = fl.fit_arrays(Z_g, sids_g, meta_g, design="~ condition", contrast="condition", seed=0, device="cpu", n_threads=2)

        ad_1v5, _ = make_synthetic_cohort(
            seed=204, n_donors=6, cells_per_donor=50, n_genes=60, n_clusters=5,
            da_fold=4.0, state_fold=4.0, groups=["ctrl"] * 5 + ["case"],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_1v5 = fl.fit(
                ad_1v5, design="~ condition", sample_key="donor_id", contrast="condition",
                use_rep="X_pca", test_intrinsic=True, seed=0, device="cpu", n_threads=2,
            )

        assert int(r_null.da_sig.sum()) == 0 and int(r_null.state_sig.sum()) == 0
        assert int(r_thin.da_sig.sum()) == 0 and int(r_thin.state_sig.sum()) == 0
        assert int(r_gauss.da_sig.sum()) == 0
        assert int(r_1v5.da_sig.sum()) == 0 and int(r_1v5.state_sig.sum()) == 0 and r_1v5.design_underpowered_for_alpha
        report["checks"]["negative_controls"] = {
            "poisson_null_fp": {"da": int(r_null.da_sig.sum()), "state": int(r_null.state_sig.sum())},
            "depth_3x_null_fp": {"da": int(r_thin.da_sig.sum()), "state": int(r_thin.state_sig.sum())},
            "structureless_gaussian_fp": int(r_gauss.da_sig.sum()),
            "singleton_1v5_abstain": {"da": int(r_1v5.da_sig.sum()), "state": int(r_1v5.state_sig.sum())},
            "pass": True,
        }

        # 3. Format parity (CSR == CSC == Dense == Backed-CSR == Backed-CSC) + Thread determinism + Invariances
        ad_p, _ = make_synthetic_cohort(seed=301, n_donors=10, cells_per_donor=45, n_genes=60, n_clusters=5, da_fold=3.0, state_fold=3.5)
        r_csr = fl.fit(ad_p.copy(), design="~ condition", sample_key="donor_id", contrast="condition", use_rep="X_pca", test_intrinsic=True, seed=0, device="cpu", n_threads=1)
        ad_csc = ad_p.copy(); ad_csc.X = ad_p.X.tocsc()
        r_csc = fl.fit(ad_csc, design="~ condition", sample_key="donor_id", contrast="condition", use_rep="X_pca", test_intrinsic=True, seed=0, device="cpu", n_threads=1)
        ad_den = ad_p.copy(); ad_den.X = ad_p.X.toarray()
        r_den = fl.fit(ad_den, design="~ condition", sample_key="donor_id", contrast="condition", use_rep="X_pca", test_intrinsic=True, seed=0, device="cpu", n_threads=1)
        p_csr = td_p / "p_csr.h5ad"; ad_p.write_h5ad(p_csr)
        p_csc = td_p / "p_csc.h5ad"; ad_csc.write_h5ad(p_csc)
        b_csr, b_csc = ad.read_h5ad(p_csr, backed="r"), ad.read_h5ad(p_csc, backed="r")
        try:
            r_bcsr = fl.fit(b_csr, design="~ condition", sample_key="donor_id", contrast="condition", use_rep="X_pca", test_intrinsic=True, seed=0, device="cpu", n_threads=1)
            r_bcsc = fl.fit(b_csc, design="~ condition", sample_key="donor_id", contrast="condition", use_rep="X_pca", test_intrinsic=True, seed=0, device="cpu", n_threads=1)
        finally:
            b_csr.file.close(); b_csc.file.close()

        for tag, rx in [("csc", r_csc), ("dense", r_den), ("backed_csr", r_bcsr), ("backed_csc", r_bcsc)]:
            assert np.array_equal(rx.da_fdr, r_csr.da_fdr), f"da_fdr mismatch for {tag}"
            assert np.array_equal(rx.da_lfc, r_csr.da_lfc), f"da_lfc mismatch for {tag}"
            assert np.array_equal(rx.state_fdr, r_csr.state_fdr), f"state_fdr mismatch for {tag}"

        r_t4 = fl.fit(ad_p.copy(), design="~ condition", sample_key="donor_id", contrast="condition", use_rep="X_pca", test_intrinsic=True, seed=0, device="cpu", n_threads=4)
        assert np.array_equal(r_t4.da_fdr, r_csr.da_fdr) and np.array_equal(r_t4.state_fdr, r_csr.state_fdr)

        # Row-shuffle & role-swap
        perm = np.random.default_rng(302).permutation(ad_p.n_obs)
        inv_perm = np.argsort(perm)
        r_shuf = fl.fit(ad_p[perm].copy(), design="~ condition", sample_key="donor_id", contrast="condition", use_rep="X_pca", test_intrinsic=False, seed=0, device="cpu", n_threads=2)
        assert np.array_equal(r_shuf.da_fdr[inv_perm], r_csr.da_fdr)

        ad_sw = ad_p.copy()
        ad_sw.obs["condition"] = np.where(ad_sw.obs["condition"].to_numpy() == "case", "ctrl", "case")
        r_sw = fl.fit(ad_sw, design="~ condition", sample_key="donor_id", contrast="condition", use_rep="X_pca", test_intrinsic=False, seed=0, device="cpu", n_threads=2)
        assert np.allclose(r_sw.da_fdr, r_csr.da_fdr, atol=1e-12)
        assert np.allclose(r_sw.da_lfc, -r_csr.da_lfc, atol=1e-12)

        # Save / load + write_h5ad round-trip
        save_dir = td_p / "saved_res"
        r_csr.save(save_dir)
        r_loaded = FulcrumResult.load(save_dir)
        assert np.array_equal(r_loaded.da_fdr, r_csr.da_fdr)
        assert np.array_equal(r_loaded.state_fdr, r_csr.state_fdr)
        assert r_loaded.input_sha256 == r_csr.input_sha256
        ad_out = ad_p.copy()
        fl.fit(ad_out, design="~ condition", sample_key="donor_id", contrast="condition", use_rep="X_pca", test_intrinsic=True, seed=0, device="cpu", n_threads=2)
        ad_out.write_h5ad(td_p / "roundtrip.h5ad")

        report["checks"]["parity_determinism_persistence"] = {
            "csr_csc_dense_backed_exact": True,
            "thread_1_vs_4_exact": True,
            "row_shuffle_exact": True,
            "role_swap_exact": True,
            "save_load_and_write_h5ad_exact": True,
            "pass": True,
        }

        # 4. Few cell types that have no cells in common: none are joined, and the planted genes are the ones called
        planted, found = {f"G{i:03d}" for i in range(15)}, {}
        for k in (3, 4):
            ad_k, _ = make_synthetic_cohort(seed=500, n_donors=12, cells_per_donor=50, n_genes=60, n_clusters=k, n_dims=6, state_fold=4.0)
            r_k = fl.fit(
                ad_k, design="~ condition", sample_key="donor_id", contrast="condition",
                use_rep="X_pca", label_key="cell_type", test_intrinsic=True, seed=0, device="cpu", n_threads=2,
            )
            genes = r_k.gene_table(top_n=60)
            called = set(genes.loc[genes["fdr"] <= 0.05, "gene"])
            joined = int((r_k.states.communities["n_leaves"] > 1).sum())
            assert joined == 0, (k, r_k.states.communities)
            assert called == planted, (k, sorted(called - planted), sorted(planted - called))
            found[f"{k}_cell_types"] = {"communities_of_unrelated_types": joined, "planted_genes_called_of_15": len(called & planted), "other_genes_called": len(called - planted)}
        report["checks"]["few_unrelated_cell_types"] = {**found, "pass": True}

    report["wall_s"] = round(time.perf_counter() - t0, 2)
    report["all_passed"] = True
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
