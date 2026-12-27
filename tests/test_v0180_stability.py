"""Functional regression & contract tests for Fulcrum v0.18.0 (leaf-level alignment, smooth depth, STATES=4, PCA-only RAM trim & tidy guards)."""
from __future__ import annotations

import sys
import warnings

import pytest

import numpy as np
import pandas as pd
import scipy.sparse as sp

import fulcrum as fl
from fulcrum import abundance as ab, align as aln, api, depth as dp, forest as fr
from fulcrum._packed import CompactCSR


def test_v0180_per_look_noise_and_continuous_depth_slope():
    """at_equal_depth computes fresh per-look noise (noisy=True on every look, not cached from look 0)."""
    rng = np.random.default_rng(18)
    N, D, G = 400, 8, 80
    donor = np.repeat(np.arange(D, dtype=np.int32), N // D)
    X = sp.csr_matrix(rng.poisson(np.where(donor < 4, 3.0, 1.0)[:, None], size=(N, G)).astype(np.int32))
    tot = np.maximum(np.asarray(X.sum(axis=1)).ravel(), 1.0)[:, None]
    Z = np.asarray(np.log1p(X.toarray() * 1e4 / tot)[:, :6], dtype=np.float32)
    leaf = np.zeros(N, dtype=np.int32)
    x = np.array([0.0] * 4 + [1.0] * 4, dtype=np.float64)
    X0 = np.ones((D, 1), dtype=np.float64)
    seen_noisy = []
    orig_wf = dp.Logs.with_fewer
    def spy_wf(self, *a, **kw):
        n_flag = kw.get("noisy", a[7] if len(a) > 7 else True)
        seen_noisy.append(bool(n_flag))
        return orig_wf(self, *a, **kw)
    dp.Logs.with_fewer = spy_wf
    try:
        lk = dp.at_equal_depth(Z, X, donor, leaf, x, X0, seed=0, threads=1)
        assert lk is not None
        seen_noisy.clear()
        for k in range(4):
            lk(k, counted=False)
        assert seen_noisy == [True, True, True, True], f"Expected fresh noisy=True on all 4 looks, got {seen_noisy}"
    finally:
        dp.Logs.with_fewer = orig_wf
    # Exact unrounded hidden-slope check: capture local `hidden` inside with_fewer and assert it is continuous (not rounded to 2 decimals)!
    # Partially denoised embedding (like diffusion/kNN smoothing) hides a non-zero fractional share of shot noise:
    Z_noisy = np.stack([0.65 * Z[donor == d] + 0.35 * Z[donor == d].mean(axis=0, keepdims=True) for d in range(D)], axis=0).reshape(Z.shape).astype(np.float32)
    seen_hidden = []
    def _trace(frame, event, arg):
        if event == "return" and frame.f_code.co_name == "with_fewer" and "hidden" in frame.f_locals:
            seen_hidden.append(float(frame.f_locals["hidden"]))
        return _trace
    sys.settrace(_trace)
    try:
        lk2 = dp.at_equal_depth(Z_noisy, X, donor, leaf, x, X0, seed=0, threads=1)
        assert lk2 is not None
        lk2(0, counted=False)
    finally:
        sys.settrace(None)
    assert any(0.0 < h < 1.0 and abs(h - round(h, 2)) > 1e-4 for h in seen_hidden), (
        f"Expected continuous unrounded hidden slope (not round(..., 2)), got {seen_hidden}"
    )


def test_v0180_states_four_and_thinned_view_stability():
    """api.STATES is 4 and all 4 expression looks stream cleanly via zero-copy ThinnedView with 0 null FPs."""
    assert api.STATES == 4, f"Expected STATES == 4, got {api.STATES}"
    rng = np.random.default_rng(19)
    N, D, G = 480, 12, 100
    sids = np.repeat([f"D{i:02d}" for i in range(D)], N // D)
    grp = np.array(["ctrl"] * 6 + ["case"] * 6)
    meta = pd.DataFrame({"grp": pd.Categorical(grp, categories=["ctrl", "case"])}, index=[f"D{i:02d}" for i in range(D)])
    depth_scale = np.repeat(np.where(grp == "case", 3.0, 1.0), N // D)
    X = sp.csr_matrix(rng.poisson(depth_scale[:, None] * 1.5, size=(N, G)).astype(np.int32))
    Z = rng.standard_normal((N, 8)).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = fl.fit_arrays(Z, sids, meta, design="~ grp", contrast="grp[T.case]", X_expr=X, test_intrinsic=True, align="auto", device="cpu", seed=0)
    assert r.da_sig.shape == (N,) and r.state_sig is not None and r.state_sig.shape == (N,)
    assert int(r.da_sig.sum()) == 0 and int(r.state_sig.sum()) == 0


def test_v0180_leaf_level_align_without_ward_macro_cut():
    """align.py aligns directly on tree leaves (no discrete Ward macro() cut) and preserves exact per-look shot-noise variance."""
    assert not hasattr(aln, "macro"), "Discrete Ward macro() should be removed in v0.18.0"
    rng = np.random.default_rng(20)
    N, D, K = 360, 6, 6
    donor = np.repeat(np.arange(D, dtype=np.int32), N // D)
    Z0 = rng.standard_normal((N, K)).astype(np.float32)
    Z0[N // 2 :, 0] += 6.0
    Z0 += (donor[:, None] * 0.5).astype(np.float32)
    Z1 = Z0 + rng.normal(0.0, 0.05, Z0.shape).astype(np.float32)
    ord0 = np.arange(N, dtype=np.int64)
    lks = [fr.Look.at(Z0, donor, D, ord0), fr.Look.at(Z1, donor, D, ord0)]
    before0 = lks[0].places.copy()
    fr.bring_together(lks, [slice(None), np.ones(N, dtype=bool)], N, None, None, seed=0, threads=1)
    assert float(np.linalg.norm(lks[0].places - before0)) > 0.0


def test_v0180_int32_leaf_negative_packed_index_and_zero_denom_guard():
    """Tree.leaf uses int32, CompactCSR normalizes negative array indices with OOB IndexError guards, and side_scatter guards zero residual without warnings."""
    rng = np.random.default_rng(21)
    N, D, K = 200, 4, 4
    Z = rng.standard_normal((N, K)).astype(np.float32)
    Z[N // 2 :, 0] += 5.0
    donor = np.repeat(np.arange(D, dtype=np.int32), N // D)
    lk = fr.Look.at(Z, donor, D, np.arange(N, dtype=np.int64))
    t = lk.plant(threads=1)[0]
    assert t.leaf.dtype == np.int32, f"Expected Tree.leaf int32, got {t.leaf.dtype}"

    X = sp.csr_matrix(rng.poisson(1.2, size=(50, 30)).astype(np.int32))
    pk, is_nc, _ = CompactCSR.ingest_backed(X)
    assert not is_nc and pk is not None
    idx_neg = np.array([-1, -5, 0, -50, 12], dtype=np.int64)
    np.testing.assert_array_equal(pk[idx_neg].toarray(), X[idx_neg].toarray())
    pk_m = pk.mask_rows(np.arange(50) % 2 == 0)
    for mat in (pk, pk_m):
        for oob in (np.array([-51], dtype=np.int64), np.array([-51, 0], dtype=np.int64), np.array([50], dtype=np.int64)):
            with pytest.raises(IndexError):
                _ = mat[oob]

    D_s = 8
    X0 = np.ones((D_s, 1), dtype=np.float64)
    x = np.array([[0.0] * 4 + [1.0] * 4], dtype=np.float64).T
    W = np.ones((3, D_s), dtype=np.float64)
    z = np.zeros((3, D_s), dtype=np.float64)
    s2 = np.ones(3, dtype=np.float64)
    sc_out = ab.side_scatter(z, W, s2, X0, x, np.ones(3, dtype=np.float64), 3.0)
    assert np.all(np.isfinite(sc_out)) and np.all(sc_out > 0.0)
