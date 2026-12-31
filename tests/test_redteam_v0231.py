"""What an outside reader of 0.23.0 found: communities of unrelated populations, genes called against the evidence, inputs that crashed late or were passed over, and the command line."""
from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import fulcrum as fl
from fulcrum import _pbx, api, cli
from fulcrum import expression as ex
from fulcrum._packed import CompactCSR


def cohort(seed: int, kinds: int, state_fold: float = 4.0, donors: int = 12, cells: int = 50, genes: int = 60):
    """Donors with several kinds of cells far from each other; in kind 1 of the cases the first 15 genes rise."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 1.0, size=(kinds, 6))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 8.0
    base = np.exp(rng.normal(-3.8, 0.65, size=(kinds, genes)))
    base /= base.sum(axis=1, keepdims=True)
    Z, X, kind = [], [], []
    for d in range(donors):
        k = rng.choice(kinds, size=cells, p=np.full(kinds, 1.0 / kinds))
        Z.append(centers[k] + rng.normal(0.0, 0.75, size=(cells, 6)))
        rates = base[k].copy()
        if d >= donors // 2:
            rates[k == 1, :15] *= state_fold
            rates /= rates.sum(axis=1, keepdims=True)
        X.append(rng.poisson(rates * 1000.0))
        kind.append(k)
    donor, kind = np.repeat(np.arange(donors), cells), np.concatenate(kind)
    obs = pd.DataFrame({"donor": [f"D{d:02d}" for d in donor], "condition": np.where(donor >= donors // 2, "case", "ctrl"), "cell_type": [f"CT{k}" for k in kind]}, index=[f"c{i}" for i in range(len(donor))])
    a = ad.AnnData(X=sp.csr_matrix(np.vstack(X).astype(np.int32)), obs=obs, var=pd.DataFrame(index=[f"G{g:03d}" for g in range(genes)]), obsm={"X_pca": np.vstack(Z).astype(np.float32)})
    return a, kind


def fit(a, **more):
    return fl.fit(a, **{**dict(design="~ condition", sample_key="donor", contrast="condition", test_intrinsic=True, device="cpu", n_threads=2), **more})


def arrays(n: int = 240, genes: int = 12, seed: int = 0):
    rng = np.random.default_rng(seed)
    meta = pd.DataFrame({"condition": np.repeat(["a", "b"], 4)}, index=[f"D{d}" for d in range(8)])
    return rng.normal(size=(n, 4)).astype(np.float32), np.array([f"D{i % 8}" for i in range(n)]), meta, sp.csr_matrix(rng.poisson(3.0, (n, genes)).astype(np.float32))


# ---- communities and genes

@pytest.mark.parametrize("label_key", ["cell_type", None])
def test_populations_that_have_no_cell_in_common_are_not_one_community(label_key):
    planted = {f"G{g:03d}" for g in range(15)}
    for kinds in (3, 4, 5):
        for seed in (500, 502):
            r = fit(cohort(seed, kinds)[0], label_key=label_key)
            table, genes = r.states.communities, r.gene_table(top_n=60)
            assert (table["evidence"] != 0).all() and (table["n_leaves"] == 1).all(), (kinds, seed, table)
            assert set(genes.loc[genes["fdr"] <= 0.05, "gene"]) == planted, (kinds, seed)
            assert table["n_genes"].max() == 15


def test_a_called_leaf_with_weak_evidence_is_not_named_for_what_it_does_not_belong_to():
    """The evidence for a community that is none is set to 0, which is more than that for a leaf with evidence against a change."""
    a, kind = cohort(1, 3, state_fold=1.0)
    arm, donor = (a.obs["condition"] == "case").to_numpy()[::50].astype(float), np.repeat(np.arange(12), 50)
    apart = SimpleNamespace(donor_codes=donor, cell_leaf_hard=kind, leaf_masses=np.ones(3), tree=SimpleNamespace(merges=np.array([[0, 1], [2, 3]]), overlap=np.eye(3)))
    test = ex.StateTest(a.X, donor, np.column_stack([np.ones(12), arm]), 1)
    look = test.look(a.X, kind, apart)
    assert look.connected.tolist() == [True, True, True, False] and look.lbf[3] == 0
    r = test.result(replace(look, lbf=np.array([-0.3, -0.2, -0.1, 0.0])), apart, np.zeros(len(kind)))
    assert r.community.tolist() == [0, 1, 2] and (r.genes["community"] < 3).all()
    together = SimpleNamespace(**{**vars(apart), "tree": SimpleNamespace(merges=apart.tree.merges, overlap=np.full((3, 3), 0.1) + np.eye(3))})
    assert test.look(a.X, kind, together).connected.all()


def test_no_gene_is_called_against_the_evidence():
    against = 0
    for seed, kinds in ((500, 4), (502, 4), (505, 5), (507, 3)):
        r = fit(cohort(seed, kinds)[0])
        genes, table = r.states.genes, r.states.communities.set_index("community")
        no = genes["evidence"] <= 0
        assert (genes.loc[no, "fdr"] == 1).all()
        called = genes[genes["fdr"] <= 0.05]
        assert (called["evidence"] > 0).all() and table["n_genes"].sum() == len(called)
        against += no.sum()
    assert against > 20


# ---- command line

ARGS = ["--design", "~ condition", "--sample-key", "donor", "--contrast", "condition"]


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_the_command_tells_its_version(flag, capsys):
    with pytest.raises(SystemExit) as end:
        cli.main([flag])
    assert end.value.code == 0 and capsys.readouterr().out.strip() == f"fulcrum {fl.__version__}"


@pytest.mark.parametrize("out", ["-", "out.tsv.gz", "out.tsv", "out.csv", "out.h5ad", "out.pbx", "file", "file/below"])
def test_an_unusable_output_directory_is_refused_before_anything_is_read(out, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    Path("file").write_text("kept")
    Path("in.h5ad").write_text("")
    called = []
    monkeypatch.setattr(fl, "fit", lambda *a, **k: called.append("fit"))
    monkeypatch.setattr(ad, "read_h5ad", lambda *a, **k: called.append("read"))
    assert cli.main(["fit", "in.h5ad", *ARGS, "-o", out]) == 2
    err = capsys.readouterr().err
    assert not called and err.count("\n") == 1 and "-o" in err and Path("file").read_text() == "kept"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["file", "in.h5ad"]


@pytest.mark.parametrize("backed", [False, True])
def test_broken_inputs_give_one_line_and_exit_code_2(backed, tmp_path, capsys):
    a, _ = cohort(3, 3, cells=20)
    good = tmp_path / "good.h5ad"
    a.write_h5ad(good)
    whole = good.read_bytes()
    for name, content in (("empty.h5ad", b""), ("text.h5ad", b"no hdf5 at all" * 90), ("half.h5ad", whole[:len(whole) // 2]), ("empty.pbx", b""), ("bad.pbx", b"PBX1" + bytes(200)), ("missing.h5ad", None), ("missing.pbx", None)):
        if content is not None:
            (tmp_path / name).write_bytes(content)
        assert cli.main(["fit", str(tmp_path / name), *ARGS, "-o", str(tmp_path / "out"), *(["--backed"] if backed else [])]) == 2, name
        err = capsys.readouterr().err
        assert err.count("\n") == 1 and err.startswith("fulcrum fit: error: ") and "Traceback" not in err, (name, err)
    for wrong in (["--design", "~ condition", "--sample-key", "nobody"], ["--design", "~ nothing", "--sample-key", "donor"]):
        assert cli.main(["fit", str(good), *wrong, "-o", str(tmp_path / "out"), *(["--backed"] if backed else [])]) == 2
        assert capsys.readouterr().err.splitlines()[-1].startswith("fulcrum fit: error: ")
    assert not (tmp_path / "out").exists()


def test_the_command_writes_its_tables(tmp_path):
    a, _ = cohort(3, 3, cells=20)
    a.write_h5ad(tmp_path / "in.h5ad")
    assert cli.main(["fit", str(tmp_path / "in.h5ad"), *ARGS, "--test-intrinsic", "--device", "cpu", "-o", str(tmp_path / "new" / "out")]) == 0
    obs = pd.read_csv(tmp_path / "new" / "out" / "obs.tsv", sep="\t", index_col=0)
    assert obs.index.tolist() == a.obs_names.tolist() and {"fulcrum_da_fdr", "fulcrum_state_fdr", "fulcrum_leaf_id"} <= set(obs)
    assert "\t" in (tmp_path / "new" / "out" / "gene_table.tsv").read_text().splitlines()[0]


# ---- inputs

def test_no_cells_are_refused():
    a, _ = cohort(3, 3)
    with pytest.raises(ValueError, match="no cells"):
        fit(a[:0].copy())
    Z, s, m, X = arrays()
    with pytest.raises(ValueError, match="no cells"):
        fl.fit_arrays(Z[:0], s[:0], m)


def test_a_sparse_embedding_is_that_embedding():
    a, _ = cohort(3, 3)
    want = fit(a.copy(), test_intrinsic=False)
    a.obsm["X_pca"] = sp.csr_matrix(a.obsm["X_pca"])
    assert np.array_equal(fit(a, test_intrinsic=False).da_fdr, want.da_fdr)


@pytest.mark.parametrize("change, says", [
    (lambda Z, s, m, X: dict(sample_meta=pd.concat([m, m.iloc[:1]])), "one row for every sample.*D0"),
    (lambda Z, s, m, X: dict(sample_ids=s[:-1]), "239 for 240 cells"),
    (lambda Z, s, m, X: dict(X_expr=X[:-1]), "239 for 240 cells"),
    (lambda Z, s, m, X: dict(X_expr=X, gene_names=["a"] * 11), "11 for 12 genes"),
    (lambda Z, s, m, X: dict(sample_ids=np.where(np.arange(240) == 7, None, s.astype(object))), "1 missing"),
    (lambda Z, s, m, X: dict(sample_ids=[np.nan, *s[1:]]), "1 missing"),
])
@pytest.mark.parametrize("align", ["auto", "none"])
def test_arrays_that_do_not_fit_together_are_refused(change, says, align):
    Z, s, m, X = arrays()
    with pytest.raises(ValueError, match=says):
        fl.fit_arrays(**{**dict(Z=Z, sample_ids=s, sample_meta=m, align=align, device="cpu"), **change(Z, s, m, X)})


@pytest.mark.parametrize("test_intrinsic", [False, True])
@pytest.mark.parametrize("row", [3, 1500])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_values_that_are_no_numbers_are_refused_wherever_they_are(bad, row, test_intrinsic, tmp_path, monkeypatch):
    ingest = CompactCSR.ingest_backed.__func__
    monkeypatch.setattr(CompactCSR, "ingest_backed", classmethod(lambda cls, X, chunk_rows=64: ingest(cls, X, chunk_rows)))
    Z, s, m, X = arrays(n=1600)
    X = X.toarray()
    X[row, 2] = bad
    noncount = np.where(np.isfinite(X), X + 0.5, X)
    noncount[0, 0] = 0.25                                            # no count long before
    for name, M in (("csr", sp.csr_matrix(X)), ("csc", sp.csc_matrix(X)), ("dense", X), ("shares", sp.csr_matrix(noncount)), ("shares_csc", sp.csc_matrix(noncount)), ("shares_dense", noncount)):
        a = ad.AnnData(X=M, obs=pd.DataFrame({"donor": s, "condition": m.loc[s, "condition"].to_numpy()}, index=[f"c{i}" for i in range(len(s))]), obsm={"X_pca": Z})
        a.write_h5ad(tmp_path / f"{name}.h5ad")
        on_disk = ad.read_h5ad(tmp_path / f"{name}.h5ad", backed="r")
        try:
            for X_expr in (M, on_disk.X):
                with pytest.raises(ValueError, match="X_expr contains NaN or infinite values"):
                    fl.fit_arrays(Z, s, m, X_expr=X_expr, test_intrinsic=test_intrinsic, device="cpu")
            if not name.startswith("shares"):
                for given in (a, on_disk):
                    with pytest.raises(ValueError, match="X_expr contains NaN or infinite values"):
                        fit(given, test_intrinsic=test_intrinsic)
        finally:
            on_disk.file.close()


@pytest.mark.parametrize("form", ["csr", "csc", "dense"])
def test_counts_on_disk_are_embedded_piece_by_piece(form, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "meniscus", None)
    monkeypatch.setattr(_pbx, "AT_ONCE", 2 ** 15)
    rng = np.random.default_rng(5)
    n, kind = 20000, rng.integers(3, size=20000)
    X = rng.poisson(np.exp(rng.normal(-1.0, 1.0, (3, 40)))[kind]).astype(np.float32)
    X[17] = 0                                                        # a cell without molecules
    a = ad.AnnData(X={"csr": sp.csr_matrix, "csc": sp.csc_matrix, "dense": np.asarray}[form](X), obs=pd.DataFrame({"donor": [f"D{i % 8}" for i in range(n)], "condition": np.where(np.arange(n) % 8 < 4, "a", "b")}, index=[f"c{i}" for i in range(n)]))
    a.write_h5ad(tmp_path / "counts.h5ad")
    want = _pbx.compute_sparse_pca(sp.csr_matrix(X), n_comps=30)
    on_disk = ad.read_h5ad(tmp_path / "counts.h5ad", backed="r")
    monkeypatch.setattr(api, "compute_sparse_pca", lambda *a, **k: pytest.fail("all counts in memory at once"))
    read = []
    get = type(on_disk.X).__getitem__

    def getitem(self, key):
        out = get(self, key)
        read.append(np.shape(out)[0])
        return out
    monkeypatch.setattr(type(on_disk.X), "__getitem__", getitem) if form != "dense" else None
    try:
        got, name = api._auto_embed_from_counts(on_disk.X, None, device="cpu", seed=0, n_threads=3)
    finally:
        on_disk.file.close()
    assert name == "X_pca" and max(read, default=0) < n
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-6 * np.abs(want).max())
    assert np.array_equal(got, _pbx.compute_streamed_pca(a.X, threads=1))


def test_counts_on_disk_with_a_value_that_is_no_number_are_not_embedded(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "meniscus", None)
    a, _ = cohort(3, 3, donors=24)
    del a.obsm["X_pca"]
    a.X = a.X.astype(np.float32)
    a.X.data[-1] = np.nan                                            # after the cells that are looked at to see what this is
    a.write_h5ad(tmp_path / "in.h5ad")
    on_disk = ad.read_h5ad(tmp_path / "in.h5ad", backed="r")
    for given in (a, on_disk):
        with pytest.raises(ValueError, match="X_expr contains NaN or infinite values"):
            fit(given)
    on_disk.file.close()


# ---- results

@pytest.mark.parametrize("test_intrinsic", [False, True])
def test_results_are_laid_out_alike_wherever_they_are_written(test_intrinsic, tmp_path):
    a, _ = cohort(500, 4)
    plain = a.copy()
    r = fit(a, test_intrinsic=test_intrinsic)
    b = r.to_anndata(plain)
    mine = lambda x: {c for c in x.obs if c.startswith("fulcrum_")}
    assert mine(a) == mine(b) == set(r.to_obs_df()) and {"fulcrum_leaf", "fulcrum_leaf_id"} <= mine(a)
    for c in mine(a):
        assert a.obs[c].dtype == b.obs[c].dtype and np.array_equal(a.obs[c], b.obs[c], equal_nan=a.obs[c].dtype.kind == "f")
    assert np.array_equal(a.obs["fulcrum_leaf"], a.obs["fulcrum_leaf_id"])
    for x in (a, b, r.to_nhood_anndata()):
        assert x.uns["fulcrum"]["input_sha256"] == r.input_sha256 and ("state_genes" in x.uns["fulcrum"]) == test_intrinsic
        if test_intrinsic:
            pd.testing.assert_frame_equal(x.uns["fulcrum"]["state_genes"], r.gene_table(top_n=60))
    a.write_h5ad(tmp_path / "out.h5ad")
    assert ad.read_h5ad(tmp_path / "out.h5ad").uns["fulcrum"]["input_sha256"] == r.input_sha256


def test_the_benchmark_scripts_need_no_other_package():
    scripts = Path(__file__).resolve().parents[1] / "benchmarks"
    if not (scripts / "reproduce.py").is_file():
        pytest.skip("installed without the repository")
    for name in ("reproduce", "reproduce_public"):
        code = f"import sys; sys.modules['sklearn'] = None; sys.path.insert(0, {str(scripts)!r}); import {name} as m; print(getattr(m, 'PUBLIC_DATASETS', {{}}).keys() - {{'wilk_covid', 'perez_lupus'}})"
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert p.returncode == 0 and p.stdout.strip() == "set()", p.stderr[-800:]
