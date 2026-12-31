"""Regression tests for Intrinsic Rayleigh Subspace Variance (`sp_man = tr(S) / dims`) in `trees.share_out` & `abundance.expected`."""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import fulcrum as fl
from fulcrum import trees as tr
from fulcrum.gauge import compute_heat_trace_weights


def test_intrinsic_rayleigh_gauge_cures_submanifold_majority_lineage_inversion():
    """On a low-dimensional biological continuum (d_eff ~ 2) embedded in K = 30 noisy PCs:
    one continuous majority lineage (60% of cells, multi-modal/elongated so BIC splits it into ~8-12 Voronoi sub-leaves)
    expands 3.5x in case while 5 genuinely distinct minority cell types (40% of cells) are unchanged.
    Ambient spread = tr(S)/K collapses intra-lineage overlap G to diagonal and inverts compositional zero;
    intrinsic Rayleigh subspace variance sp_man = tr(S)/dims connects the continuum into 1 spectral component (AUROC > 0.95).
    """
    rng = np.random.default_rng(2026)
    D, K = 12, 30
    Zl, dl, yt = [], [], []
    # 5 distinct unchanged minority cell types in R^2 (plus tiny noise in PCs 2..29)
    min_centres = np.array([
        [18.0, 0.0],
        [18.0, 14.0],
        [0.0, 18.0],
        [-18.0, 14.0],
        [-18.0, 0.0],
    ])
    for d in range(D):
        is_case = d >= 6
        n_maj = int(round(360 * (3.5 if is_case else 1.0) * np.exp(rng.normal(0.0, 0.12))))
        # Elongated 6-pearl chain along x in [-8, +8], y ~ N(0, 0.6^2) so BIC splits into ~6-10 connected Voronoi leaves!
        pearls = rng.integers(0, 6, size=n_maj)
        z_maj = np.zeros((n_maj, K), dtype=np.float32)
        z_maj[:, 0] = (pearls - 2.5) * 2.4 + rng.normal(0.0, 0.65, size=n_maj)
        z_maj[:, 1] = rng.normal(0.0, 0.65, size=n_maj)
        z_maj[:, 2:] = rng.normal(0.0, 0.02, size=(n_maj, K - 2))

        z_mins = []
        for mc in min_centres:
            nm = int(round(60 * np.exp(rng.normal(0.0, 0.12))))
            zm = np.zeros((nm, K), dtype=np.float32)
            zm[:, 0] = mc[0] + rng.normal(0.0, 0.55, size=nm)
            zm[:, 1] = mc[1] + rng.normal(0.0, 0.55, size=nm)
            zm[:, 2:] = rng.normal(0.0, 0.02, size=(nm, K - 2))
            z_mins.append(zm)
        z_d = np.vstack([z_maj, *z_mins])
        Zl.append(z_d)
        dl.append(np.full(len(z_d), f"d{d}"))
        yt.append(np.r_[np.ones(n_maj, dtype=bool), np.zeros(len(z_d) - n_maj, dtype=bool)])

    Z = np.vstack(Zl)
    donors = np.concatenate(dl)
    y_true = np.concatenate(yt)
    meta = pd.DataFrame({"grp": ["ctrl"] * 6 + ["case"] * 6}, index=[f"d{d}" for d in range(D)])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = fl.fit_arrays(Z, donors, meta, design="~ grp", contrast="grp[T.ctrl]", test_intrinsic=False, align="none", seed=0)
    auroc = float(roc_auc_score(y_true, res.da_score))
    tpr = float(res.da_sig[y_true].mean())
    fdp = float(res.da_sig[~y_true].sum() / max(int(res.da_sig.sum()), 1))
    assert auroc > 0.95, f"Expected AUROC > 0.95 on majority-continuum expansion, got {auroc:.4f}"
    assert tpr > 0.90 and fdp < 0.10, f"Expected TPR > 0.90 & FDP < 0.10, got TPR={tpr:.4f}, FDP={fdp:.4f}"


def test_intrinsic_rayleigh_gauge_ambient_padding_invariance_and_label_isolation():
    """Verify share_out tree.reference is invariant to low-dimensional embedding dimension K=2 vs K=30
    and respects cell-type `label=` isolation with zero NaN/Inf on degenerate coincident leaves."""
    rng = np.random.default_rng(77)
    N, D = 1200, 6
    z2 = np.vstack([
        rng.normal([0.0, 0.0], 0.8, (400, 2)),
        rng.normal([1.6, 0.0], 0.8, (400, 2)),
        rng.normal([12.0, 0.0], 0.8, (400, 2)),
    ]).astype(np.float32)
    z30 = np.hstack([z2, np.zeros((N, 28), dtype=np.float32)])
    lf = np.repeat(np.array([0, 1, 2], dtype=np.int32), 400)
    donor = np.tile(np.arange(D, dtype=np.int32), N // D)
    n = np.bincount(donor, minlength=D)
    depth, _ = tr.effective_depth(n)
    w = np.full(N, 1.0 / N, dtype=np.float32)

    t2 = tr.share_out(z2, w, lf.copy(), donor, n, depth)
    t30 = tr.share_out(z30, w, lf.copy(), donor, n, depth)
    # Submanifold pair (0, 1) keeps connected-component suppression (~0.26 each vs leaf 2 ~0.48)
    assert float(t30.reference[2]) > 0.44 and float(t30.reference[:2].max()) < 0.28
    np.testing.assert_allclose(t30.reference, t2.reference, rtol=1e-2, atol=2e-3)
    # One connected pair has one eigenvalue, so the time log(3) / lam_1 made up for it when ambient variance (tr(S) / 30) loosened the pair: the time itself (2.2 -> 29.3) and lam_1 tell
    np.testing.assert_allclose(t30.heat[2], t2.heat[2], rtol=1e-2)
    np.testing.assert_allclose(t30.heat[0], t2.heat[0], rtol=1e-2, atol=1e-6)
    # Effects that are alike everywhere stay as they are when evened out over the overlaps
    (lam, U, _), deg = t30.heat, t30._heat_deg
    np.testing.assert_allclose((deg @ U / (1 + lam)) @ U.T / deg, 1.0, rtol=1e-9)

    # With disjoint labels [0, 1, 2], leaves 0 and 1 cannot share manifold heat-trace edges -> equal votes!
    lbl = lf.copy()
    t_lbl = tr.share_out(z30, w, lf.copy(), donor, n, depth, label=lbl)
    np.testing.assert_allclose(t_lbl.reference, np.full(3, 1.0 / 3.0), rtol=1e-5, atol=1e-6)

    # Degenerate zero-variance leaf (coincident points) produces finite positive reference weights
    z_deg = z30.copy()
    z_deg[800:] = 25.0
    t_deg = tr.share_out(z_deg, w, lf.copy(), donor, n, depth)
    assert np.all(np.isfinite(t_deg.reference)) and abs(float(t_deg.reference.sum()) - 1.0) < 1e-12


def _abundance(q: int, D: int = 24):
    """Two trees over the same donors: five leaves apart from each other, the last of which changes; and the contrast, of rank q."""
    from fulcrum.abundance import Abundance

    rng = np.random.default_rng(5)
    arm = np.arange(D) % (q + 1)
    x = np.stack([(arm == k + 1).astype(float) for k in range(q)], axis=1)
    x -= x.mean(axis=0)
    n_leaf = rng.poisson(np.where((arm > 0)[:, None] & (np.arange(5) == 4), 160, 40), size=(D, 5))
    donor, leaf = np.repeat(np.arange(D), n_leaf.sum(axis=1)), np.concatenate([np.repeat(np.arange(5), row) for row in n_leaf]).astype(np.int32)
    n = np.bincount(donor, minlength=D)
    trees = []
    for _ in range(2):
        Z = np.column_stack([leaf * 20.0, np.zeros(len(leaf))]).astype(np.float32) + rng.normal(0.0, 0.5, (len(leaf), 2)).astype(np.float32)
        trees.append(tr.share_out(Z, np.full(len(leaf), 1.0 / len(leaf), np.float32), leaf.copy(), donor, n, tr.effective_depth(n)[0]))
    cells = np.stack([t.leaf for t in trees], axis=1)
    test = Abundance(trees, cells, np.argsort(donor, kind="stable"), np.stack([n, n]), np.ones((D, 1)), x, None, None)
    test.test(cells, np.argsort(donor, kind="stable"), 0.05, 0, 200, 1)
    return test


@pytest.mark.parametrize("q", [1, 2, 3])
def test_leaf_without_overlaps_keeps_its_change(q):
    """A leaf that has cells, but no membership in the overlaps at intrinsic variance, is in no eigenvector of them. It has nobody to be evened out with: its change stays, and is not wiped to 0.
    For one contrast and for several arms (q >= 2)."""
    test = _abundance(q)
    effect, size, *_ = test.expected()
    last = [test.first[t] + 4 for t in range(2)]
    assert (size[last] > 0.5).all()

    for tree in test.trees:
        G = np.diag(tree._heat_deg ** 2)
        G[4, 4] = 0.0
        assert (tree.counts[:, 4] > 0).all()
        tree.reference, *heat = compute_heat_trace_weights(G, tree.mass, 10.0, C_leaf=tree.counts, donor_counts=tree.counts.sum(axis=1), walkers=2)
        tree.heat, tree._heat_deg = tuple(heat), np.sqrt(np.maximum(G.sum(axis=1), 1e-30))
        assert not tree.heat[1][4].any()
    effect_, size_, *_ = test.expected()
    np.testing.assert_array_equal(effect_, effect)
    np.testing.assert_allclose(size_, size, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(size_[last], np.abs(effect[last]) if q == 1 else effect_size(test, last), rtol=1e-12)


def effect_size(test, at):
    """Sizes before they are evened out: every leaf is alone if nothing overlaps."""
    saved = [(tree.heat, tree._heat_deg) for tree in test.trees]
    for tree in test.trees:
        M = len(tree)
        tree.heat, tree._heat_deg = (np.zeros(M), np.eye(M), 1.0), np.ones(M)
    out = test.expected()[1][at]
    for tree, (heat, deg) in zip(test.trees, saved):
        tree.heat, tree._heat_deg = heat, deg
    return out
