"""Results go by the names of the cells, a formula that asks for a column that is not there says so, and the public checks run on any install."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import fulcrum as fl
from fulcrum import cli


def study(donors: int = 8, cells: int = 30) -> ad.AnnData:
    rng = np.random.default_rng(7)
    donor, kind = np.repeat(np.arange(donors), cells), np.tile(np.arange(cells) % 3, donors)
    obs = pd.DataFrame({"donor": [f"D{d}" for d in donor], "condition": np.where(donor < donors // 2, "ctrl", "case"), "age": 40.0 + donor ** 2 % 7},
                       index=pd.Index([f"cell-{i}" for i in rng.permutation(len(donor))], name="barcode"))
    return ad.AnnData(X=sp.csr_matrix(rng.poisson(2.0, (len(donor), 20)).astype(np.int32)), obs=obs, obsm={"X_pca": (8 * np.eye(3, 5)[kind] + rng.normal(size=(len(donor), 5))).astype(np.float32)})


def fit(a, design="~ condition", **kw):
    return fl.fit(a, design=design, sample_key="donor", contrast="condition", device="cpu", seed=0, **kw)


@pytest.mark.parametrize("backed", [False, True])
def test_results_go_by_the_names_of_the_cells(backed, tmp_path):
    a = study()
    a.write_h5ad(tmp_path / "a.h5ad")
    given = ad.read_h5ad(tmp_path / "a.h5ad", backed="r" if backed else None)
    r = fit(given)
    table = r.to_obs_df()
    pd.testing.assert_index_equal(table.index, given.obs_names)
    pd.testing.assert_index_equal(r.to_anndata().obs_names, given.obs_names)
    assert r.to_obs_df(index=np.arange(len(table))).index.tolist() == list(range(len(table)))
    r.save(tmp_path / "saved")
    pd.testing.assert_frame_equal(fl.FulcrumResult.load(tmp_path / "saved").to_obs_df(), table)
    if backed:
        given.file.close()


def test_arrays_have_no_names(tmp_path):
    a = study()
    m = a.obs.groupby("donor").first()
    r = fl.fit_arrays(a.obsm["X_pca"], a.obs["donor"].to_numpy(), m, design="~ condition", contrast="condition", device="cpu")
    r.save(tmp_path / "saved")
    for one in (r, fl.FulcrumResult.load(tmp_path / "saved")):
        assert one.obs_names is None
        pd.testing.assert_index_equal(one.to_obs_df().index, pd.RangeIndex(a.n_obs))


@pytest.mark.parametrize("design, names", [("~ nope", "'nope'"), ("~ condition + nope + bs(older, df=3)", "'nope', 'older'"), ("~ condition + type", "'type'"), ("~ condition + Q('my site')", "'my site'"), ("~ condition:np.log(aeg)", "'aeg'")])
def test_a_column_that_is_not_there_is_named(design, names, tmp_path, capsys):
    a = study()
    with pytest.raises(ValueError) as said:
        fit(a, design)
    assert f"asks for {names}, but adata.obs has no such column. It has: donor, condition, age." in str(said.value)
    m = a.obs.groupby("donor").first()
    with pytest.raises(ValueError) as said:
        fl.fit_arrays(a.obsm["X_pca"], a.obs["donor"].to_numpy(), m, design=design, contrast="condition", device="cpu")
    assert f"asks for {names}, but sample_meta has no such column. It has: condition, age." in str(said.value)
    a.write_h5ad(tmp_path / "a.h5ad")
    assert cli.main(["fit", str(tmp_path / "a.h5ad"), "--design", design, "--sample-key", "donor", "-o", str(tmp_path / "out")]) == 2
    assert f"asks for {names}" in capsys.readouterr().err


@pytest.mark.parametrize("design", ["~ condition + bs(age, df=3)", "~ condition + np.log(age)", "~ condition + I(age > abs(-43))", "~ condition + center(age)"])
def test_functions_in_a_formula_are_no_columns(design):
    assert len(fit(study(), design).da_fdr) == 240


def test_the_public_checks_start_without_the_compiled_part(monkeypatch, capsys):
    script = Path(__file__).resolve().parents[1] / "benchmarks" / "reproduce_public.py"
    if not script.is_file():
        pytest.skip("installed without the repository")
    monkeypatch.setattr(fl._stream, "kernel", None)
    names = runpy.run_path(str(script))

    class Started(Exception):
        pass

    def started(*a, **k):
        raise Started
    monkeypatch.setitem(names["main"].__globals__, "make_synthetic_cohort", started)
    monkeypatch.setattr(sys, "argv", ["reproduce_public.py"])
    with pytest.raises(Started):
        names["main"]()
