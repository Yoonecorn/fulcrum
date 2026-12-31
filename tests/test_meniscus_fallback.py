"""Which embedding fit() takes when none is named, and what it makes of raw counts when there is none: by Meniscus if that is installed, by a sparse PCA if not."""
from __future__ import annotations

import importlib.util
import sys
import types
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import fulcrum as fl
from fulcrum import api


def _cohort(D=8, per=60, G=60, seed=3):
    """Two populations, raw counts, no embedding."""
    rng = np.random.default_rng(seed)
    donor, pop = np.repeat(np.arange(D), per), np.tile(np.arange(per) % 2, D)
    X = sp.csr_matrix(rng.poisson(rng.gamma(1.0, 2.0, (2, G))[pop]).astype(np.int32))
    obs = pd.DataFrame({"donor": [f"d{d}" for d in donor], "condition": np.where(donor < D // 2, "a", "b")}, index=[f"c{i}" for i in range(D * per)])
    return ad.AnnData(X=X, obs=obs), pop


def _install(monkeypatch, make, fast=True):
    """A module meniscus whose model returns make(X); every call is written down. If it is not fast, it is one from before fit_embed()."""
    calls = []

    class Meniscus:
        def __init__(self, **kw):
            self.kw = kw

        def fit_transform(self, data, **kw):
            raise AssertionError("the slow way was taken")

        def fit_embed(self, data, **kw):
            calls.append((data, self.kw, kw))
            return make(data)
    if not fast:
        del Meniscus.fit_embed
    module = types.ModuleType("meniscus")
    module.Meniscus = Meniscus
    monkeypatch.setitem(sys.modules, "meniscus", module)
    return calls


def _absent(monkeypatch):
    monkeypatch.setitem(sys.modules, "meniscus", None)               # import raises ImportError


def _no_pca(monkeypatch):
    def pca(*a, **k):
        raise AssertionError("PCA was computed")
    monkeypatch.setattr(api, "compute_sparse_pca", pca)


def _taken(monkeypatch):
    """What fit() hands on as the embedding, without a test."""
    seen = []

    class Done(Exception):
        pass

    def stop(Z, **kw):
        seen.append(np.asarray(Z))
        raise Done
    monkeypatch.setattr(api, "fit_arrays", stop)

    def fit(*a, **k):
        with pytest.raises(Done):
            fl.fit(*a, **k)
        return seen[-1]
    return fit


def test_embeddings_of_meniscus_and_ventris_come_first(monkeypatch):
    a, _ = _cohort()
    rng, fit = np.random.default_rng(0), _taken(monkeypatch)
    for name in ("X_pca", "X_ventris", "X_meniscus"):                # each goes before those that are there already
        a.obsm[name] = rng.normal(size=(a.n_obs, 3)).astype(np.float32)
        np.testing.assert_array_equal(fit(a), a.obsm[name])
    np.testing.assert_array_equal(fit(a, use_rep="X_pca"), a.obsm["X_pca"])
    a.obsm["X_meniscus"] = np.zeros((a.n_obs, 0), dtype=np.float32)  # as Meniscus leaves it where it finds no structure
    np.testing.assert_array_equal(fit(a), a.obsm["X_ventris"])


@pytest.mark.parametrize("where", ["X", "layer", "raw"])
def test_meniscus_embeds_raw_counts_and_is_not_told_of_the_design(monkeypatch, where):
    a, pop = _cohort()
    counts = a.X.copy()
    if where == "raw":
        a.raw = a.copy()
    if where == "layer":
        a.layers["counts"] = counts.copy()
    if where != "X":
        a.X = np.log1p(a.X.toarray())
    Z = np.random.default_rng(1).normal(0, 0.3, (a.n_obs, 4)).astype(np.float32) + 8 * pop[:, None].astype(np.float32)
    calls = _install(monkeypatch, lambda X: Z)
    _no_pca(monkeypatch)
    obs, var, uns = a.obs.copy(), a.var.copy(), dict(a.uns)
    with pytest.warns(UserWarning, match="Meniscus embedding from raw counts"):
        r = fl.fit(a, seed=5, device="cpu", n_threads=2)
    (data, made, told), = calls
    assert made == {"device": "cpu", "seed": 5, "n_threads": 2}
    assert set(told) == {"sample_key", "copy"} and told["copy"] is True
    np.testing.assert_array_equal(told["sample_key"], a.obs["donor"].to_numpy(str))
    assert (sp.csr_matrix(data) != counts).nnz == 0
    np.testing.assert_array_equal(a.obsm["X_meniscus"], Z)
    assert "X_pca" not in a.obsm and r.n_leaves >= 2
    for now, before in ((a.obs, obs), (a.var, var), (a.uns, uns)):   # nothing is added but the results
        assert all(c in before or c.startswith("fulcrum") for c in now)


def test_without_meniscus_the_pca_is_what_it_was(monkeypatch):
    a, _ = _cohort()
    _absent(monkeypatch)
    want, fit = fl._pbx.compute_sparse_pca(a.X, n_comps=30), _taken(monkeypatch)
    with pytest.warns(UserWarning, match="30-component log1p sparse PCA"):
        np.testing.assert_array_equal(fit(a), want)
    np.testing.assert_array_equal(a.obsm["X_pca"], want)


@pytest.mark.parametrize("fault", [None, ValueError("too few cells"), RuntimeError("out of memory")])
def test_where_meniscus_gives_nothing_the_pca_is_taken_and_said(monkeypatch, fault):
    a, _ = _cohort()

    def make(X):
        if fault is None:
            return np.zeros((X.shape[0], 0), dtype=np.float32)
        raise fault
    _install(monkeypatch, make)
    want, fit = fl._pbx.compute_sparse_pca(a.X, n_comps=30), _taken(monkeypatch)
    with pytest.warns(UserWarning, match="no structure" if fault is None else str(fault)):
        np.testing.assert_array_equal(fit(a), want)
    assert "X_meniscus" not in a.obsm


def test_meniscus_without_fit_embed_is_not_used(monkeypatch):
    a, _ = _cohort()
    calls = _install(monkeypatch, lambda X: np.zeros((X.shape[0], 2)), fast=False)
    want, fit = fl._pbx.compute_sparse_pca(a.X, n_comps=30), _taken(monkeypatch)
    with pytest.warns(UserWarning, match=r"lacks fast fit_embed\(\) \(requires meniscus-sc>=0\.23\.0\); using sparse PCA instead"):
        np.testing.assert_array_equal(fit(a), want)
    assert not calls and "X_meniscus" not in a.obsm


def test_other_faults_of_meniscus_are_not_hidden(monkeypatch):
    a, _ = _cohort()

    def make(X):
        raise TypeError("a mistake")
    _install(monkeypatch, make)
    with pytest.raises(TypeError, match="a mistake"):
        fl.fit(a)


def test_samples_that_are_not_known_are_refused_before_meniscus_runs(monkeypatch):
    a, _ = _cohort()
    calls = _install(monkeypatch, lambda X: np.zeros((X.shape[0], 2)))
    with pytest.raises(KeyError, match="sample_key='nobody'"):
        fl.fit(a.copy(), sample_key="nobody")
    a.obs["donor"] = a.obs["donor"].where(np.arange(a.n_obs) > 3)
    with pytest.raises(ValueError, match="missing"):
        fl.fit(a)
    assert not calls


@pytest.mark.parametrize("installed", [False, True])
@pytest.mark.parametrize("form", ["csr", "csc", "dense"])
def test_counts_on_disk_or_dense(monkeypatch, tmp_path, form, installed):
    """Counts that stay on disk are handed on as they are, nothing is written to them, and the result is that of the same counts in memory."""
    a, pop = _cohort()
    a.X = {"csr": a.X, "csc": a.X.tocsc(), "dense": a.X.toarray()}[form]
    a.write_h5ad(tmp_path / "a.h5ad")
    if installed:
        Z = np.random.default_rng(1).normal(0, 0.3, (a.n_obs, 4)).astype(np.float32) + 8 * pop[:, None]
        calls = _install(monkeypatch, lambda X: Z)
        _no_pca(monkeypatch)
    else:
        _absent(monkeypatch)
    b = ad.read_h5ad(tmp_path / "a.h5ad", backed="r")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            on_disk, in_memory = fl.fit(b, seed=0), fl.fit(a, seed=0)
        assert not list(b.obsm) and b.isbacked
        if installed:
            assert not isinstance(calls[0][0], (np.ndarray, ad.AnnData)) and not sp.issparse(calls[0][0])
    finally:
        b.file.close()
    np.testing.assert_array_equal(on_disk.da_fdr, in_memory.da_fdr)
    np.testing.assert_array_equal(on_disk.da_lfc, in_memory.da_lfc)


@pytest.mark.parametrize("installed", [False, True])
def test_several_pbx_files_are_embedded_together(monkeypatch, tmp_path, installed):
    """Files of separate studies come with coordinates of their own, turned against each other: these are left out, and one embedding is made of all counts."""
    spec = importlib.util.spec_from_file_location("_test_pbx_helper", Path(__file__).resolve().parent / "test_pbx.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    a, pop = _cohort()
    half, rng, paths = a.n_obs // 2, np.random.default_rng(2), []
    for i, part in enumerate((a[:half], a[half:])):
        turned = (pop[:half, None] * 8 + rng.normal(0, 0.3, (half, 4))) @ np.linalg.qr(rng.normal(size=(4, 4)))[0]
        paths.append(helper.write_synthetic_pbx(tmp_path / f"{i}.pbx", part.X, [f"G{j}" for j in range(a.n_vars)], {c: part.obs[c].to_numpy(str) for c in part.obs}, latent=turned))
    if installed:
        Z = rng.normal(0, 0.3, (a.n_obs, 4)).astype(np.float32) + 8 * pop[:, None].astype(np.float32)
        calls = _install(monkeypatch, lambda X: Z)
        _no_pca(monkeypatch)
    else:
        _absent(monkeypatch)
        Z = fl._pbx.compute_sparse_pca(a.X.astype(np.float32), n_comps=30)
    fit = _taken(monkeypatch)
    with pytest.warns(UserWarning, match="separate studies"):
        np.testing.assert_array_equal(fit(paths), Z)
    if installed:
        (data, _, told), = calls
        assert (sp.csr_matrix(data) != a.X).nnz == 0
        np.testing.assert_array_equal(told["sample_key"], a.obs["donor"].to_numpy(str))
