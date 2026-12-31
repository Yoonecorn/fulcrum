"""The two parts of a lineage move together from donor to donor: the evidence for a change of one is weighed beside the other (Abundance.evidence)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp
from scipy.stats import multivariate_t

import fulcrum as fl
from fulcrum import abundance as ab
from fulcrum import forest as fo


def test_bivariate_sibling_evidence_detects_within_lineage_dipole_under_shared_donor_noise():
    """When two sibling poles of one lineage share strong donor-to-donor total-lineage fluctuations
    (sigma_lineage = 0.65) while polarizing in opposite directions (+/- 0.72 natural log, zero net lineage change),
    univariate marginal Bayes factors wash out both poles (TPR == 0 on v0.21.1), whereas exact 2D correlated-sibling
    Student-t marginalization cancels shared parent-lineage variance (TPR > 0.70, FDP < 0.10)."""
    rng = np.random.default_rng(202605)
    D, K = 12, 16
    Zl, dl, ytl = [], [], []
    # 4 background cell types + 1 polarized 2-pole lineage (poles at [-18, -2.2] and [-18, +2.2])
    bg_centres = np.array([[18.0, 0.0], [0.0, 18.0], [0.0, -18.0], [14.0, 14.0]])
    for d in range(D):
        is_case = d >= 6
        # Strong shared lineage multiplier on the polarized lineage (cancels in sibling difference, washes out marginal!)
        lin_mult = float(np.exp(rng.normal(0.0, 0.65)))
        delta = 0.70 if is_case else 0.0
        n_pole_a = max(int(round(120 * lin_mult * np.exp(-delta + rng.normal(0.0, 0.06)))), 10)
        n_pole_b = max(int(round(120 * lin_mult * np.exp(+delta + rng.normal(0.0, 0.06)))), 10)

        za = np.zeros((n_pole_a, K), dtype=np.float32)
        za[:, 0] = -18.0 + rng.normal(0.0, 0.55, n_pole_a)
        za[:, 1] = -2.2 + rng.normal(0.0, 0.55, n_pole_a)
        za[:, 2:] = rng.normal(0.0, 0.35, (n_pole_a, K - 2))

        zb = np.zeros((n_pole_b, K), dtype=np.float32)
        zb[:, 0] = -18.0 + rng.normal(0.0, 0.55, n_pole_b)
        zb[:, 1] = +2.2 + rng.normal(0.0, 0.55, n_pole_b)
        zb[:, 2:] = rng.normal(0.0, 0.35, (n_pole_b, K - 2))

        z_bgs = []
        for bc in bg_centres:
            nb = max(int(round(180 * np.exp(rng.normal(0.0, 0.12)))), 20)
            zbg = rng.normal(0.0, 0.55, (nb, K)).astype(np.float32)
            zbg[:, 0] += bc[0]
            zbg[:, 1] += bc[1]
            z_bgs.append(zbg)

        zd = np.vstack([za, zb, *z_bgs])
        Zl.append(zd)
        dl.append(np.full(len(zd), f"d{d}"))
        ytl.append(np.r_[np.ones(n_pole_a + n_pole_b, dtype=bool), np.zeros(len(zd) - n_pole_a - n_pole_b, dtype=bool)])

    Z = np.vstack(Zl)
    donors = np.concatenate(dl)
    y_true = np.concatenate(ytl)
    meta = pd.DataFrame({"grp": ["ctrl"] * 6 + ["case"] * 6}, index=[f"d{d}" for d in range(D)])

    res = fl.fit_arrays(Z, donors, meta, design="~ grp", contrast="grp[T.ctrl]", test_intrinsic=False, align="none", seed=0)
    tpr = float(res.da_sig[y_true].mean())
    fdp = float(res.da_sig[~y_true].sum() / max(int(res.da_sig.sum()), 1))
    assert tpr > 0.70 and fdp < 0.10, f"Expected dipole TPR > 0.70 & FDP < 0.10, got TPR={tpr:.4f}, FDP={fdp:.4f}"


def _model(q=1, D=12, seed=42, pairs=False, lineage=0.8, turn=None):
    """Two lineages of two populations each; the parts of the first go along from donor to donor. Tested once, so that this is known."""
    rng = np.random.default_rng(seed)
    centre = np.zeros((4, 8))
    centre[:, :2] = [[-12, -2], [-12, 2], [12, -6], [12, 6]]
    Z, donor = [], []
    for d in range(D):
        of_lineage = max(int(100 * np.exp(rng.normal(0, lineage))), 15)
        for c, n in zip(centre, (of_lineage, of_lineage, 150, 150)):
            Z.append(rng.normal(c, 0.5, (n, 8)))
            donor.append(np.full(n, d))
    Z, donor = np.vstack(Z).astype(np.float32), np.concatenate(donor)
    order = rng.permutation(len(Z))
    look = fo.Look.at(Z, donor, D, order, None)
    look.tree = look.plant(threads=1)[0]
    leaf = look.tree.leaf[:, None]
    if pairs:
        X0, Xt = (np.arange(D)[:, None] // 2 == np.arange(D // 2)).astype(float), (np.arange(D) % 2).astype(float)[:, None]
    else:
        X0, Xt = np.ones((D, 1)), np.column_stack([(np.arange(D) % (q + 1) == k + 1).astype(float) for k in range(q)])
    model = ab.Abundance([look.tree], leaf, order, look.n[None, :], X0, Xt if turn is None else Xt @ turn, None, None)
    model.statistic = model.test(leaf, order, 0.05, seed=0, draws=256, threads=1)
    return model


def _effects(model, S=6, seed=0, dtype=np.float64):
    """Any effects, their variances, and what is made of them."""
    rng = np.random.default_rng(seed)
    v = np.exp(rng.normal(-1, 1, (model.V, S)))
    b = rng.normal(0, 1, (model.V, model.q, S)) * np.sqrt(9 * v / model.known[:, None])[:, None]
    t2, nu = (b * (model.info @ b)).sum(axis=1) / v, np.exp(rng.normal(2, 1, S))
    return tuple(a.astype(dtype) for a in (b, t2, v, nu))


@pytest.mark.parametrize("q", [1, 2, 3])
def test_nothing_is_added_as_siblings_stop_going_along(q):
    """No jump where rho goes to 0, though one Student law of both siblings would have one variance in common."""
    model = _model(q)
    b, t2, v, nu = _effects(model)
    i, j, rho = model.siblings
    assert len(rho) and rho.max() > 0.35
    p = np.full((model.V, 1), 0.3)
    alone = model.evidence(t2, v, nu, 1.0)
    shrunk = v / (v + model.known[:, None])
    np.testing.assert_allclose(alone, 0.5 * (q * np.log(shrunk) + (nu + q) * np.log((nu + t2) / (nu + t2 * shrunk))), rtol=1e-12, atol=1e-12)
    along, away = model.along(b, v), {}
    for r in (0.0, 1e-12, 1e-9, 1e-6, 1e-3):
        model.siblings = i, j, np.full(len(i), r)
        away[r] = np.abs(model.evidence(t2, v, nu, 1.0, along, p) - alone).max()
    slope = away[1e-3] / 1e-3
    assert away[0.0] <= 1e-13 and all(away[r] <= 2 * slope * r + 1e-13 for r in (1e-12, 1e-9, 1e-6))
    model.siblings = i, j, np.full(len(i), 1e-12)
    small, nu = 0.25 / np.abs(along).max(), np.full(len(nu), 10.0)   # effects of half the size of their error
    assert np.abs(model.evidence(t2 * small, v, nu, 1.0, along * small, p) - model.evidence(t2 * small, v, nu, 1.0)).max() <= 1e-12


@pytest.mark.parametrize("q", [1, 2, 3])
def test_evidence_beside_a_sibling_is_what_the_laws_say(q):
    """Against densities of scipy, summed over whether the sibling changed, with another probability of a change for every node."""
    model = _model(q)
    b, t2, v, nu = _effects(model)
    i, j, rho = model.siblings
    p = np.random.default_rng(1).uniform(0.01, 0.6, (model.V, 1))
    found, along = model.evidence(t2, v, nu, 0.25, model.along(b, v), p), model.along(b, v)
    t = (model.root @ b) / np.sqrt(v)[:, None]
    np.testing.assert_allclose((t * t).sum(axis=1), t2, rtol=1e-9)
    np.testing.assert_allclose((t[i] * t[j]).sum(axis=1), along, rtol=1e-9, atol=1e-9)
    grow = 1 + 0.25 * model.known[:, None] / v
    law = lambda x, cov, df: multivariate_t(np.zeros(len(cov)), cov, df=df).logpdf(x)
    for k, (a, c, r) in enumerate(zip(i, j, rho)):
        for s in range(t2.shape[1]):
            says = {}
            for one, two in ((0, 0), (1, 0), (0, 1), (1, 1)):
                g, h = grow[a, s] if one else 1.0, grow[c, s] if two else 1.0
                both, x = (lambda m: np.kron([[g, m], [m, h]], np.eye(q))), np.r_[t[a, :, s], t[c, :, s]]
                says[one, two] = law(x, both(r), nu[s]) - law(x, both(0.0), nu[s]) + law(x[:q], g * np.eye(q), nu[s]) + law(x[q:], h * np.eye(q), nu[s])
            pa, pc = p[a, 0], p[c, 0]
            of = lambda *terms: logsumexp([says[w] for w, _ in terms], b=[m for _, m in terms])
            np.testing.assert_allclose(found[a, s], of(((1, 0), 1 - pc), ((1, 1), pc)) - of(((0, 0), 1 - pc), ((0, 1), pc)), rtol=1e-8, atol=1e-8)
            np.testing.assert_allclose(found[c, s], of(((0, 1), 1 - pa), ((1, 1), pa)) - of(((0, 0), 1 - pa), ((1, 0), pa)), rtol=1e-8, atol=1e-8)
    model.siblings = j, i, rho                                       # which of the two is named first does not matter
    np.testing.assert_allclose(model.evidence(t2, v, nu, 0.25, along, p), found, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("q", [1, 2])
@pytest.mark.parametrize("size", [0.0, 1e-38, 1e-25, 1e-10, 1e10])
def test_no_variance_is_too_small_for_single_precision(q, size):
    model = _model(q)
    i, j, rho = model.siblings
    p, rng = np.full((model.V, 1), 0.3, dtype=np.float32), np.random.default_rng(2)
    for r in (rho, np.full(len(i), 1e-6), np.full(len(i), 1 - 1e-3)):
        model.siblings = i, j, r
        for t2 in (0.0, 9.0, 1e6):
            for cosine in (-1.0, 0.0, 1.0):
                for of in ("both", "first", "second"):
                    v = np.exp(rng.normal(-1, 1, (model.V, 3))).astype(np.float32)
                    v[{"both": slice(None), "first": i, "second": j}[of]] = size
                    T2 = np.full(v.shape, t2, dtype=np.float32)
                    e = model.evidence(T2, v, np.full(3, 4.0, dtype=np.float32), 1.0, np.full((len(i), 3), cosine * t2, dtype=np.float32), p)
                    assert e.dtype == np.float32 and np.isfinite(e).all()


def test_effects_that_part_say_more_and_effects_that_go_along_say_less():
    model = _model(2)
    i, _, rho = model.siblings
    k, t2, v, nu, p = int(np.argmax(rho)), np.full((model.V, 1), 9.0), np.ones((model.V, 1)), np.array([10.0]), np.full((model.V, 1), 0.1)
    part, go = (model.evidence(t2, v, nu, 1.0, np.full((len(i), 1), c), p)[i[k], 0] for c in (-9.0, 9.0))
    alone = model.evidence(t2, v, nu, 1.0)[i[k], 0]
    assert part > alone + 1.5 and go < alone


def test_siblings_of_a_few_pairs_of_donors_are_learnt_and_no_number_of_donors_is_a_step():
    """Four pairs leave three degrees of freedom, which is enough; with two nothing can be told, and just above two next to nothing is."""
    model = _model(D=8, pairs=True)
    assert model.df == 3 and len(model.siblings[2]) and model.siblings[2].max() > 0.1
    b, _, v, _ = _effects(model, S=200)
    a, c = model.up[0][1][0], model.up[0][2][0]
    b[c] = b[a] * np.sqrt(v[c] / v[a] * model.known[a] / model.known[c]) * 0.8 + 0.2 * b[c]
    seen = []
    for df in (2.0, 2 + 1e-9, 2 + 1e-6, 2.01, 3.0, 10.0):
        model._levels(model.parent[:model.V] * (model.parent[:model.V] < model.V) - (model.parent[:model.V] >= model.V))
        model.df = df
        model.learn_siblings(b, v)
        i, j, rho = model.siblings
        seen.append(float(rho[(i == a) & (j == c)].sum()))
    assert seen[0] == 0 and seen[1] < 1e-6 and seen[2] < 1e-3 and seen == sorted(seen) and seen[-1] > 0.5


@pytest.mark.parametrize("q", [2, 3])
def test_evidence_does_not_hang_on_how_contrasts_are_written_down(q):
    """Turned, or in any other coding of the same groups."""
    rng, ref = np.random.default_rng(7), _model(q)
    assert len(ref.siblings[2])
    for turn in (np.linalg.qr(rng.normal(size=(q, q)))[0], rng.normal(size=(q, q)), np.diag(10.0 ** np.arange(q)) @ rng.normal(size=(q, q))):
        model = _model(q, turn=turn)
        for a, b in zip(model.siblings, ref.siblings):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
        np.testing.assert_allclose(model.statistic, ref.statistic, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(model.low, ref.low, rtol=1e-3, atol=1e-3)          # reckoned in single precision


@pytest.mark.parametrize("groups", [2, 3, 4])
def test_calls_do_not_hang_on_which_group_is_the_reference(groups):
    rng = np.random.default_rng(7)
    D, centre = 4 * groups, np.array([[-12, -2], [-12, 2], [12, -6], [12, 6]])
    Z, donor, change = [], [], np.linspace(0, 0.8, groups)
    for d in range(D):
        lineage, c = np.exp(rng.normal(0, 0.5)), change[d % groups]
        for at, n in zip(centre, (90 * lineage * np.exp(c), 90 * lineage * np.exp(-c), 120, 120)):
            Z.append(np.column_stack([rng.normal(at, 0.6, (int(n), 2)), rng.normal(0, 0.3, (int(n), 4))]))
            donor.append(np.full(int(n), f"d{d:02d}"))
    Z, donor, names = np.vstack(Z).astype(np.float32), np.concatenate(donor), np.array(list("abcd"))[:groups]
    fits = [fl.fit_arrays(Z, donor, pd.DataFrame({"g": pd.Categorical(names[np.arange(D) % groups], categories=c)}, index=[f"d{d:02d}" for d in range(D)]), design="~ g", contrast="g", align="none", seed=0, device="cpu")
            for c in (list(names), list(names[::-1]))]
    assert fits[0].da_sig.any()
    np.testing.assert_array_equal(fits[0].da_sig, fits[1].da_sig)
    np.testing.assert_allclose(fits[0].da_fdr, fits[1].da_fdr, rtol=0, atol=0 if groups == 2 else 1e-3)
    if groups == 2:
        np.testing.assert_allclose(fits[0].da_lfc, -fits[1].da_lfc, rtol=0, atol=1e-12)
