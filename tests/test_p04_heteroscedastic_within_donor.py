from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.stats import f as f_dist

import fulcrum._stream as _stream
import fulcrum.expression as ex
from fulcrum._packed import CompactCSR, ThinnedView
from fulcrum.intrinsic import _block_contrast_leverage_ortho, _eval_leaf_null_batch, _hc2_stat_from_U_impl


def test_within_donor_counting_variance_eliminates_between_donor_leakage():
    """States.W_within must be invariant to between-donor biological overdispersion and keep public States.W unchanged."""
    rng = np.random.default_rng(9501)
    D, n_per, G = 15, 60, 200
    base_mu = rng.gamma(2.0, 2.0, size=G) + 1.0
    Xl = []
    for d in range(D):
        sd = 0.9 if d < 3 else 0.15
        fac = np.exp(np.clip(rng.normal(0.0, sd, size=G), -3.0, 3.0))
        Xl.append(rng.poisson(base_mu * fac, size=(n_per, G)).astype(np.int32))
    X = sp.csr_matrix(np.vstack(Xl))
    donor = np.repeat(np.arange(D, dtype=np.int64), n_per)
    leaf = np.zeros(D * n_per, dtype=np.int64)
    x = np.array([1.0] * 3 + [0.0] * 12)
    refs = ex.References(x - x.mean(), np.zeros(D), 0.05, np.random.default_rng(0))
    st = ex.States(X, donor, leaf, np.empty((0, 2), dtype=np.int64), np.ones((D, 1)), x, refs)
    list(st.each(np.array([0]), lambda v, C: None))
    # True conditional cell variance is pure Poisson -> E[W_within / P] == 1.0, whereas pooled States.W / P > 1.8!
    ratio_within = float(np.median(st.W_within[0] / np.maximum(st.P[0], 1.0)))
    ratio_pooled = float(np.median(st.W[0] / np.maximum(st.P[0], 1.0)))
    assert ratio_pooled > 1.5
    assert 0.85 <= ratio_within <= 1.15


def test_heteroscedastic_blocked_cr2_satterthwaite_scalar_and_vector_parity():
    """Blocked q=1 & q=2 CR2 leaf Satterthwaite df honors heteroscedastic om_n and keeps <= 1e-12 scalar/vector parity."""
    rg = np.random.default_rng(2026)
    n_blk, n_per = 15, 2
    n_pres = n_blk * n_per
    b_loc = np.repeat(np.arange(n_blk), n_per)
    G_loc = np.zeros((n_blk, n_pres), dtype=np.float64)
    G_loc[b_loc, np.arange(n_pres)] = 1.0
    Q0, _ = np.linalg.qr(np.ones((n_pres, 1), dtype=np.float64))
    h0_d = np.sum(Q0 * Q0, axis=1)
    # 3 noisy blocks (om=25) vs 12 quiet blocks (om=1)
    om_het = np.where(b_loc < 3, 25.0, 1.0)
    A = rg.normal(0.0, 1.0, (n_pres, 30)) * np.sqrt(om_het)[:, None]
    G_sub = A @ A.T
    x_raw = np.where(b_loc < 3, 1.0, 0.0)[:, None]
    x_o = x_raw - Q0 @ (Q0.T @ x_raw)
    U_obs = x_o / np.linalg.norm(x_o)

    _, _, df_hom, _ = _hc2_stat_from_U_impl(U_obs, G_sub, np.diag(G_sub), Q0, h0_d, 1, 1, float(n_pres - 2), float(np.trace(G_sub)), np.ones(n_pres), G_loc, b_loc)
    _, _, df_het, _ = _hc2_stat_from_U_impl(U_obs, G_sub, np.diag(G_sub), Q0, h0_d, 1, 1, float(n_pres - 2), float(np.trace(G_sub)), om_het, G_loc, b_loc)
    assert df_hom > 3.0 and df_het < 2.2

    # Exact scalar == vectorized parity under non-uniform om_het!
    sw = rg.uniform(0.7, 1.3, n_pres)
    B_sw = G_loc * sw[None, :]
    b_n2 = np.sum(B_sw * B_sw, axis=1)
    ctx = {
        "pres_donors": np.arange(n_pres), "Q0": Q0, "sw": sw, "G_sub": G_sub,
        "diag_G": np.diag(G_sub), "h0_d": h0_d, "ss_tot": float(np.trace(G_sub)),
        "df_m": float(n_pres - 2), "d1_m": 1.0, "p_eff_m": 4.0, "U_xp": U_obs,
        "hc2_ok_obs": True, "om_n": om_het, "r0": 1, "G_loc": G_loc, "b_loc": b_loc,
        "target_const_in_blk_m": True, "blk_pres": b_loc, "B_sw": B_sw, "b_n2": b_n2,
        "f_bet": 1.0, "f_wit": 0.0, "scale_bet": 1.0, "scale_wit": 0.0, "df_den_obs": df_het,
    }
    perm_Xp = rg.choice([0.0, 1.0], size=(24, n_pres, 1))
    vec_out = _eval_leaf_null_batch(ctx, perm_Xp, None, None, None, True, True, 1, 24)
    for bi in range(24):
        Z_o = (perm_Xp[bi] * sw[:, None]) - Q0 @ (Q0.T @ (perm_Xp[bi] * sw[:, None]))
        nrm = float(np.linalg.norm(Z_o))
        if nrm > 1e-8:
            u_b = Z_o / nrm
            if abs(float(u_b[:, 0] @ U_obs[:, 0])) >= 1.0 - 1e-10:
                continue
            F_bi, _, df_bi, _ = _hc2_stat_from_U_impl(u_b, G_sub, np.diag(G_sub), Q0, h0_d, 1, 1, float(n_pres - 2), float(np.trace(G_sub)), om_het, G_loc, b_loc)
            ref_val = float(-f_dist.logsf(max(F_bi, 0.0), 1.0, df_bi * 4.0))
            assert abs(float(vec_out[bi]) - ref_val) <= 1e-12


def _states(X, donor, leaf, D, stays=slice(None), threads=1):
    """States of these leaves for two arms, after all of them were read."""
    M, x = int(leaf.max()) + 1, (np.arange(D) % 2).astype(float)
    merges = np.array([[0, 1]] + [[M + t - 1, t + 1] for t in range(1, M - 1)], dtype=np.int64).reshape(-1, 2)
    st = ex.States(X, donor, leaf, merges, np.empty((D, 0)), x, ex.References(x, np.zeros(D), 0.05, np.random.default_rng(0)), threads, stays)
    list(st.each(np.arange(max(2 * len(merges), 1)), lambda v, C: None))
    return st


def _thinned(base, share, names, stays):
    make = lambda totals: ThinnedView(base, share, names, np.arange(base.shape[1], dtype=np.uint64) + np.uint64(99), 1, stays, totals)
    return make(np.asarray(make(np.zeros(base.shape[0])).gather_csr(np.arange(base.shape[0])).sum(axis=1)).ravel())


def _exact(X, donor, D):
    """The definition, in rational numbers: sum over donors with two cells or more of H / (n - 1) sum (x - L C / H)^2 / L; and the counts of these donors, and of all."""
    X = np.asarray(X.todense()).astype(int)
    v, counts = [Fraction(0)] * X.shape[1], np.zeros(X.shape[1], dtype=int)
    for d in range(D):
        rows = X[(donor == d) & (X.sum(axis=1) > 0)]
        if len(rows) < 2:
            continue
        depth, C = rows.sum(axis=1), rows.sum(axis=0)
        H = int(depth.sum())
        for g in np.flatnonzero(C):
            v[g] += Fraction(H, len(rows) - 1) * sum((int(a) - Fraction(int(L) * int(C[g]), H)) ** 2 / int(L) for a, L in zip(rows[:, g], depth))
        counts += C
    return np.array([float(a) for a in v]), counts, X.sum(axis=0)


def test_within_donor_variance_is_the_definition_with_empty_cells_and_one_cell_donors():
    """Unequal depths, cells without molecules, donors with one cell and with none; and a leaf in which no donor has two cells, where nothing but the pooled variance is known."""
    rng = np.random.default_rng(7)
    D, G = 9, 25
    donor = np.r_[np.repeat(np.arange(7), [1, 2, 3, 8, 30, 1, 12]), np.arange(8)]
    leaf = np.r_[np.zeros(57, dtype=np.int64), np.ones(8, dtype=np.int64)]
    dense = rng.poisson(np.exp(rng.normal(0.0, 1.5, (65, 1))) * rng.gamma(1.0, 3.0, (D, G))[donor])
    dense[[4, 20, 21]] = 0
    st = _states(sp.csr_matrix(dense.astype(np.int32)), donor, leaf, D)
    v, counts, total = _exact(sp.csr_matrix(dense[:57]), donor[:57], D)
    want = np.where(counts > 0, v * total / np.maximum(counts, 1), st.W[st.first[0]])
    np.testing.assert_allclose(st.W_within[st.first[0]], want, rtol=1e-11, atol=1e-11)
    np.testing.assert_array_equal(st.W_within[st.first[1]], st.W[st.first[1]])


def test_genes_that_only_one_cell_donors_have_stay_in_the_table():
    """A gene is not lost, nor is its variance 0, because the donors that have it have one cell each in the leaf; and a gene that these do not have is not spread out for them."""
    rng = np.random.default_rng(11)
    D, G = 15, 60
    donor = np.r_[0, 0, np.arange(1, D)]
    lam = np.full((D + 1, G), 5.0)
    lam[:2, :20] = 0.0                                               # only donors with one cell have these
    lam[2:, 20:40] = 0.0                                             # only the donor with two cells has these
    dense = rng.poisson(lam)
    dense[:2, 40:45] = 1                                             # the same in both cells of that donor
    X = sp.csr_matrix(dense.astype(np.int32))
    st = _states(X, donor, np.zeros(len(donor), dtype=np.int64), D)
    v, counts, total = _exact(X, donor, D)
    assert (st.W_within[0] > 0)[total > 0].all()
    np.testing.assert_array_equal(st.W_within[0][:20], st.W[0][:20])
    np.testing.assert_allclose(st.W_within[0][20:40], v[20:40], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(st.W_within[0][40:], (v * total / np.maximum(counts, 1))[40:], rtol=1e-11, atol=1e-11)
    table = st.table(0, dense_counts(dense, donor, D))
    assert table.sets and set(range(20)) <= set(table.genes.tolist())


def dense_counts(dense, donor, D):
    C = np.zeros((D, dense.shape[1]), dtype=np.float32)
    np.add.at(C, donor, dense)
    return C


def test_large_counts_are_squared_in_double_precision():
    """Leaf counts are held in single precision, which has no room for the squares of counts above 4096."""
    X = sp.csr_matrix(np.array([[2500, 7, 20000], [2501, 9, 20003], [2499, 8, 30001], [2502, 8, 29998]], dtype=np.int32))
    donor = np.array([0, 0, 1, 1])
    st = _states(X, donor, np.zeros(4, dtype=np.int64), 2)
    assert st._c_dtype == np.float32
    np.testing.assert_allclose(st.W_within[0], _exact(X, donor, 2)[0], rtol=1e-6)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("thinned", [False, True])
def test_within_donor_variance_is_the_same_to_the_last_bit_in_every_way_it_is_read(monkeypatch, packed, thinned):
    """Compiled or not, in one piece or in many, with counts above 64 that are thinned after all others, on one thread or on four, whatever the order of the cells."""
    rng = np.random.default_rng(13)
    N, D, G = 1500, 12, 80
    donor, leaf = rng.integers(0, D, N), rng.integers(0, 3, N)
    lam = np.exp(rng.normal(0.0, 0.7, (N, 1))) * rng.gamma(0.5, 6.0, G)
    lam[:, :6] *= 40.0
    X = sp.csr_matrix(rng.poisson(lam).astype(np.int32))
    share, stays = rng.uniform(0.3, 1.0, N), rng.random(N) < 0.9
    share[::7] = 1.0

    def read(order, threads=1):
        base = X[order]
        base.sort_indices()
        view = CompactCSR.ingest_backed(base, chunk_rows=400)[0] if packed else base
        if thinned:
            names = (np.arange(N, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15))[order]
            view = _thinned(view, share[order], names, stays[order])
        return _states(view, donor[order], leaf[order], D, stays[order] if thinned else slice(None), threads)

    first, out = np.arange(N), []
    out.append(read(first))
    assert out[0]._fast_leaf == (_stream.kernel is not None)
    out += [read(first, 4), read(rng.permutation(N))]
    monkeypatch.setattr(_stream, "kernel", None)
    out.append(read(first))
    assert not out[-1]._fast_leaf
    monkeypatch.setattr(ex, "TOGETHER", 700)
    out.append(read(rng.permutation(N)))
    assert (out[0].W_within[out[0].P > 0] > 0).all()
    for st in out[1:]:
        for name in ("P", "W", "W_within", "held"):
            np.testing.assert_array_equal(getattr(st, name), getattr(out[0], name), err_msg=name)


def test_weights_are_checked_before_they_are_read():
    """Buffers for the weighted squares that are too short, or missing, are refused by the stream and by the kernels."""
    X = sp.csr_matrix(np.array([[1, 2], [3, 4]], dtype=np.int32))
    if _stream.kernel is None:
        pytest.skip("no compiled kernels")
    rows, donors, depths = np.arange(2), np.array([0, 1]), np.array([3.0, 7.0])
    room = lambda: (np.zeros((2, 2), dtype=np.float32), np.zeros(2), np.zeros(2), np.zeros(2))
    with pytest.raises(ValueError, match="weights must match"):
        _stream.accumulate_leaf(X, rows, donors, depths, *room(), np.ones(1), np.zeros((2, 2)))
    for within in (np.zeros((1, 2)), np.zeros((2, 1))):
        with pytest.raises(ValueError, match="weight buffer"):
            _stream.accumulate_leaf(X, rows, donors, depths, *room(), np.ones(2), within)
    one, tail = np.array([1], dtype=np.int64), _stream.kernel.accumulate_tail
    with pytest.raises(ValueError, match="weight buffer"):
        tail(one, one, np.ones(1), donors, depths, *room(), None, np.zeros((2, 2)))
    with pytest.raises(IndexError, match="Row index"):
        tail(one, one, np.ones(1), donors, depths, *room(), np.ones(1), np.zeros((2, 2)))
    with pytest.raises(IndexError, match="Column index"):
        tail(one, one, np.ones(1), donors, depths, *room(), np.ones(2), np.zeros((1, 2)))


@pytest.mark.parametrize("q", [1, 2, 3])
@pytest.mark.parametrize("r0", [0, 1, 3])
def test_blocked_satterthwaite_df_is_that_of_the_whole_matrix(q, r0):
    """tr(K)^2 / tr(K^2) of K = (M L)' diag(om) (M L), written out, for blocks of 1 to 5 samples; the same for any coding of a contrast between blocks; equal variances if none is known."""
    rng = np.random.default_rng(100 * q + r0)
    b = np.repeat(np.arange(14), rng.integers(1, 6, 14))
    n, om = len(b), np.exp(rng.normal(0.0, 1.0, len(b)))
    G_loc = (np.arange(14)[:, None] == b).astype(float)
    Q0 = np.linalg.qr(np.column_stack([np.ones(n), rng.normal(size=(n, 2))])[:, :r0])[0] if r0 else np.zeros((n, 0))
    Xp, A, df_m = rng.normal(size=(14, q))[b], rng.normal(size=(n, 40)), float(n - r0 - q)

    def both(Xp, om):
        U = np.linalg.qr(Xp - Q0 @ (Q0.T @ Xp))[0]
        F, _, df, _ = _hc2_stat_from_U_impl(U, A @ A.T, np.square(A).sum(axis=1), Q0, np.square(Q0).sum(axis=1), r0, q, df_m, float(np.square(A).sum()), om, G_loc, b)
        return U, F, df

    U, F, df = both(Xp, om)
    L = np.zeros((n, 14, q))
    for k in range(q):
        at, _, h = _block_contrast_leverage_ortho(G_loc, Q0, U, j_col=k)
        root = np.zeros(14)
        root[at] = 1.0 / np.sqrt(1.0 - np.minimum(h, 0.90))
        L[np.arange(n), b, k] = U[:, k] * root[b]
    H = np.hstack([Q0, U])
    half = (np.eye(n) - H @ H.T) @ L.reshape(n, -1)
    K = half.T @ (om[:, None] * half)
    np.testing.assert_allclose(df, np.clip(np.trace(K) ** 2 / np.square(K).sum(), 1.0, df_m), rtol=1e-10)
    np.testing.assert_allclose(both(Xp, np.zeros(n))[2], both(Xp, np.ones(n))[2], rtol=1e-12)
    if r0 < 2:                                                       # the contrast is constant in every block
        np.testing.assert_allclose(both(Xp @ rng.normal(size=(q, q)), om)[1:], (F, df), rtol=1e-9)


@pytest.mark.parametrize("design", ["one mean", "pairs", "pairs and three alone", "triples", "covariate"])
def test_donor_variances_are_the_solution_nearest_to_equal_ones(design):
    """Not drawn towards each other, so that quiet donors are not taken to be louder than they are; and even between donors that the design cannot tell apart, as the two of a pair."""
    rng = np.random.default_rng(3)
    X0 = {"one mean": np.ones((15, 1)), "pairs": np.repeat(np.eye(6), 2, axis=0), "pairs and three alone": np.column_stack([np.ones(15), np.vstack([np.repeat(np.eye(6), 2, axis=0), np.zeros((3, 6))])]),
          "triples": np.repeat(np.eye(5), 3, axis=0), "covariate": np.column_stack([np.ones(15), rng.normal(size=15)])}[design]
    U0, D, G = np.linalg.qr(X0)[0], len(X0), 4000
    true = np.where(np.arange(D) < 4, 0.64, 0.0225)
    off = np.eye(D) - U0 @ U0.T
    left, own = np.square(off @ (rng.normal(size=(D, G)) * np.sqrt(true)[:, None])).sum(axis=1), np.diag(off)
    got = ex.Table._variances_u0(left, U0, 0.0, 2.0 / G)
    level = left.sum() / own.sum()
    want = 1.0 + np.linalg.pinv(np.square(off), rcond=1e-9, hermitian=True) @ (left - level * own) / level
    assert (want > 2.0 / G).all()
    np.testing.assert_allclose(got, want * own.sum() / (want @ own), rtol=1e-6)
    if design.startswith("pairs"):
        np.testing.assert_allclose(got[0:12:2], got[1:12:2], rtol=1e-6)

