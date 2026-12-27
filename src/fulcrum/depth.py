"""Both sides of a contrast at the same sequencing depth, in the counts and in the embedding that was made from them, and with the same numbers of cells.

A cell that is sequenced more deeply lies elsewhere in an embedding. If the donors on one side of a contrast are sequenced more deeply than those on the other, cells of one and the same
state lie in different places, and in one place lie cells of different states: that looks like a change of abundance and like a change of expression, and is neither. So both questions
are asked at equal depth. The deeper side leaves molecules out at random, and its cells are put where they would lie had they been sequenced like that. How the embedding answers to
the counts is learnt from the cells themselves: by the linear map from log counts to coordinates that predicts left-out cells best. The axes of an embedding are fitted to the noise of
the cells that they were learnt from, but not to the noise that leaving molecules out makes; that is made up for, or these cells would lie closer together than the others.

In the same way both sides get the same numbers of cells per donor: populations are made from the cells there are, so they fit donors with many cells better than those with few.
"""
from __future__ import annotations

from contextvars import ContextVar
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.special import ndtri

from .glmm import nuisance_basis
from ._packed import CompactCSR, _ChunkBuilder, _delta_dtype, pack_csr_arrays
from .quantize import bounded_map, worker_pool

PIECES, LEAST = 2 ** 6, 2 ** 20   # pieces of work, and entries in one at least: run time and memory only
ENOUGH = 2 ** 16                 # cells from which the map is learnt, several times as many as there are genes: run time only
FEW = 2 ** 13                    # cells by which the scale of the logarithm is found: run time only
FINE = 2 ** 8                    # points of the curve from which it is read how much axes are fitted to noise: accuracy only
MANY = 2 ** 6                    # molecules from which on a binomial law is read from an expansion: accuracy only
TOGETHER = 2 ** 12               # cells at a time: run time and memory only
ROUNDS = 30                      # at most, to find how much is left out, or how depth enters the embedding: accuracy only
SHALLOW = 1.0                    # percentile of the depths of the cells at which it is asked of what kind they are
_COMPACT_LOOKS: ContextVar[bool] = ContextVar("_COMPACT_LOOKS", default=False)


def _row_chunks(X, max_nnz: int = 2 ** 20):
    """Yield (i, j) row slices whose nonzeros stay within max_nnz (always advancing >= 1 row)."""
    N = int(X.shape[0])
    indptr = X.indptr
    i = 0
    while i < N:
        target = int(indptr[i]) + max_nnz
        j = int(np.searchsorted(indptr, target, side="right")) - 1
        if j <= i:
            j = i + 1
        yield i, min(j, N)
        i = j


def totals(X, of=None) -> np.ndarray:
    """Counts per cell (chunked to avoid full-matrix float64 reduceat spikes), or sums of of(x)."""
    if isinstance(X, CompactCSR) and of is None:
        return X.row_totals.copy()
    out = np.zeros(X.shape[0], dtype=np.float64)
    if X.nnz == 0:
        return out
    fn = (lambda x: x) if of is None else of
    for i, j in _row_chunks(X):
        if isinstance(X, CompactCSR):
            sub = X.slice_csr(i, j)
            loc_ind, dat = sub.indptr, sub.data
        else:
            a, b = int(X.indptr[i]), int(X.indptr[j])
            loc_ind = X.indptr[i : j + 1] - a
            dat = X.data[a:b]
        if len(dat) == 0:
            continue
        some = np.diff(loc_ind) > 0
        if some.any():
            out[i:j][some] = np.add.reduceat(fn(dat), loc_ind[:-1][some], dtype=np.float64)
    return out


def wealth(X) -> np.ndarray:
    """Counts and positive-gene counts of every cell, computed in bounded chunks (zero full-matrix copy)."""
    if isinstance(X, CompactCSR):
        return np.stack([X.row_totals.copy(), X.row_pos.astype(np.float64)])
    N = int(X.shape[0])
    out = np.zeros((2, N), dtype=np.float64)
    if X.nnz == 0:
        return out
    for i, j in _row_chunks(X):
        a, b = int(X.indptr[i]), int(X.indptr[j])
        if b == a:
            continue
        loc_ind = X.indptr[i : j + 1] - a
        dat = X.data[a:b]
        some = np.diff(loc_ind) > 0
        if some.any():
            starts = loc_ind[:-1][some]
            out[0, i:j][some] = np.add.reduceat(dat, starts, dtype=np.float64)
            out[1, i:j][some] = np.add.reduceat((dat > 0).astype(np.int32), starts, dtype=np.float64)
    return out


def mixed(z: np.ndarray) -> np.ndarray:
    """A 64-bit number for every 64-bit number, such that neighbours have nothing in common (the last step of splitmix64, Steele et al. 2014)."""
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def lots(X, threads: int) -> tuple[np.ndarray, np.ndarray]:
    """A number for every cell and every gene, made from the counts alone (modulo 2^64, order-invariant)."""
    edge = np.unique(np.linspace(0, X.shape[0], X.shape[0] // TOGETHER + 2).astype(np.int64))
    if isinstance(X, CompactCSR):
        genes = mixed(X.raw_gene_sum)

        def part_cells(k):
            i, j = int(edge[k]), int(edge[k + 1])
            sub = X.slice_csr(i, j)
            if sub.nnz == 0:
                return np.zeros(j - i, dtype=np.uint64)
            u = sp.csr_matrix((sub.data.astype(np.uint64), sub.indices, sub.indptr), shape=sub.shape)
            return mixed(u @ genes)

        with worker_pool(threads) as pool:
            return np.concatenate(list(pool.map(part_cells, range(len(edge) - 1)))), genes

    def part(k, of=lambda x: x):
        i, j = edge[k], edge[k + 1]
        a, b = X.indptr[i], X.indptr[j]
        return sp.csr_matrix((of(X.data[a:b].astype(np.uint64)), X.indices[a:b], X.indptr[i:j + 1] - a), shape=(j - i, X.shape[1]))
    with worker_pool(threads) as pool:
        every_part = lambda f: list(pool.map(f, range(len(edge) - 1)))
        cells = every_part(lambda k: mixed(part(k, mixed) @ np.ones(X.shape[1], dtype=np.uint64)))
        genes = mixed(sum(every_part(lambda k: part(k).T @ cells[k])))
        return np.concatenate(every_part(lambda k: mixed(part(k) @ genes))), genes


def anew(cells: np.ndarray, seed: int, draw: int = 0) -> np.ndarray:
    """Other numbers for the cells for every seed and every draw."""
    return mixed(mixed(cells + np.uint64(int(seed) % 2 ** 64)) + np.uint64(draw))


def uniform(cell: np.ndarray, gene: np.ndarray) -> np.ndarray:
    """A number between 0 and 1 from that of a cell and that of a gene."""
    return (mixed(cell + gene) >> np.uint64(11)) * 2.0 ** -53 + 2.0 ** -54


def kept(x: np.ndarray, p: np.ndarray, u: np.ndarray) -> np.ndarray:
    """How many of x molecules are kept if every one is with probability p: the quantile of the binomial law at u."""
    if len(x) == 0:
        return x.copy()
    # Exact IEEE-754 bit-identical fast-path for singleton counts (x == 1)
    one = x == 1
    if one.all():
        most = p > 0.5
        r = np.where(most, 1.0 - p, p)
        u1 = np.where(most, 1.0 - u, u)
        o1 = (u1 > (1.0 - r)).astype(np.float64)
        return np.where(most, 1.0 - o1, o1).astype(x.dtype)
    res = np.empty(len(x), dtype=x.dtype)
    if one.any():
        p1, u1_in = p[one], u[one]
        most1 = p1 > 0.5
        r1 = np.where(most1, 1.0 - p1, p1)
        u1 = np.where(most1, 1.0 - u1_in, u1_in)
        o1 = (u1 > (1.0 - r1)).astype(np.float64)
        res[one] = np.where(most1, 1.0 - o1, o1).astype(x.dtype)
    rest = ~one
    xr, pr, ur = x[rest], p[rest], u[rest]
    n, most = xr.astype(np.float64), pr > 0.5
    r, u_e = np.where(most, 1 - pr, pr), np.where(most, 1 - ur, ur)        # of the rarer kind, kept or left out, there are so many:
    out, many = np.zeros(len(n)), n * r > MANY / 2
    a, b, z = n[many], r[many], ndtri(u_e[many])
    out[many] = np.clip(np.rint(a * b + z * np.sqrt(a * b * (1 - b)) + (1 - 2 * b) * (z * z - 1) / 6), 0, a)       # Cornish and Fisher
    at = np.flatnonzero(~many)
    n, r, u_e, k = n[at], r[at], u_e[at], 0
    term = (1 - r) ** n
    while len(go := np.flatnonzero((u_e > term) & (k < n))):
        k += 1
        at, n, r, u_e, term = at[go], n[go], r[go], u_e[go] - term[go], term[go]
        term = term * (n - k + 1) / k * r / (1 - r)
        out[at] = k
    res[rest] = np.where(most, xr - out, out).astype(x.dtype)
    return res

def alike(size: np.ndarray, x: np.ndarray, X0: np.ndarray) -> np.ndarray:
    """The sizes (cells, depth) of the donors after all arms/axes of the contrast x (1-DOF or multi-DOF q >= 1) have been brought to the same distribution, as far as they differ by more than chance.

    For q = 1, couples the two sides quantile by quantile with James-Stein shrinkage 1 - 1/F. For q >= 2, projects log-size onto the GL(q)-invariant orthogonal contrast subspace Q_t and applies
    the identical quantile coupling along the leading depth-contrast axis (up to q_eff passes until F <= 1), reducing identically to the 1-DOF formula when q = 1."""
    cur = np.asarray(size, dtype=np.float64).copy()
    if len(cur) < 2:
        return cur
    U, _ = nuisance_basis(X0, rtol=1e-10)
    Xa = np.asarray(x, dtype=np.float64)
    if Xa.ndim == 1:
        Xt_p = (Xa - U @ (U.T @ Xa))[:, None]
        q_in = 1
    else:
        Xt_p = Xa - U @ (U.T @ Xa)
        q_in = Xt_p.shape[1]
    if q_in == 1:
        side = Xt_p[:, 0]
        y = np.log(cur)
        y = y - U @ (U.T @ y)
        order = np.argsort(cur, kind="stable")
        up, down = (order[a * side[order] > 1e-12 * max(float(np.abs(Xa).max()), 1e-300)] for a in (1.0, -1.0))
        along, df = float(side @ y) ** 2 / max(float(side @ side), 1e-300), len(cur) - U.shape[1] - 1
        beyond = 1.0 - max(float(y @ y) - along, 0.0) / max(df * along, 1e-300) if df > 0 else 0.0
        if beyond <= 0 or len(up) == 0 or len(down) == 0:
            return cur
        a, b = (np.cumsum(np.abs(side[i])) for i in (up, down))
        a, b = np.round(a / a[-1], 12), np.round(b / b[-1], 12)
        q = np.union1d(a, b)
        length = np.diff(np.r_[0.0, q])
        i, j = (np.minimum(np.searchsorted(c, q - length / 2), len(c) - 1) for c in (a, b))
        inverse, out = length / np.minimum(cur[up[i]], cur[down[j]]), cur.copy()
        for donors, at in ((up, i), (down, j)):
            out[donors] = np.bincount(at, length, len(donors)) / np.maximum(np.bincount(at, inverse, len(donors)), 1e-300)
        return cur * np.round(out / cur, 12) ** beyond

    col_scale = np.maximum(np.max(np.abs(Xa), axis=0), 1e-300)
    Xa_s = Xa / col_scale[None, :]
    Xt_ps = Xa_s - U @ (U.T @ Xa_s)
    if float(np.max(np.abs(Xt_ps))) <= 1e-12:
        return cur
    Qt, _ = nuisance_basis(Xt_ps, rtol=1e-10)
    q_eff = Qt.shape[1]
    df = len(cur) - U.shape[1] - q_eff
    if q_eff == 0 or df <= 0:
        return cur
    for _ in range(q_eff):
        y = np.log(cur)
        y = y - U @ (U.T @ y)
        side = Qt @ (Qt.T @ y)
        along = float(side @ side)
        beyond = 1.0 - (q_eff * max(float(y @ y) - along, 0.0)) / max(df * along, 1e-300)
        if beyond <= 0:
            break
        scale_s = max(float(np.abs(side).max()), 1e-300)
        order = np.argsort(cur, kind="stable")
        up, down = (order[a * side[order] > 1e-12 * scale_s] for a in (1.0, -1.0))
        if len(up) == 0 or len(down) == 0:
            break
        a, b = (np.cumsum(np.abs(side[i])) for i in (up, down))
        a, b = np.round(a / a[-1], 12), np.round(b / b[-1], 12)
        q = np.union1d(a, b)
        length = np.diff(np.r_[0.0, q])
        i, j = (np.minimum(np.searchsorted(c, q - length / 2), len(c) - 1) for c in (a, b))
        inverse, out = length / np.minimum(cur[up[i]], cur[down[j]]), cur.copy()
        for donors, at in ((up, i), (down, j)):
            out[donors] = np.bincount(at, length, len(donors)) / np.maximum(np.bincount(at, inverse, len(donors)), 1e-300)
        nxt = cur * np.round(out / cur, 12) ** beyond
        if float(np.max(np.abs(nxt - cur) / np.maximum(cur, 1e-300))) < 1e-6:
            cur = nxt
            break
        cur = nxt
    return cur


def within_blocks(x: np.ndarray, X0: np.ndarray, blocks: np.ndarray | None) -> np.ndarray:
    """The nuisance design of a contrast between samples of which some belong together: if a block has samples of both sides, what its samples have in common is nuisance, too, or sides that
    differ in every block would not seem to differ beside blocks that differ more."""
    if blocks is None:
        return X0
    Xa = np.asarray(x, dtype=np.float64)
    if Xa.ndim == 1:
        Xa = Xa[:, None]
    member = (np.asarray(blocks)[:, None] == np.unique(blocks)).astype(np.float64)
    return X0 if all(np.all(np.ptp(Xa[m > 0], axis=0) == 0) for m in member.T) else np.column_stack([X0, member])


def donor_effect(y: np.ndarray, donor: np.ndarray, kind: np.ndarray, D: int, M: int) -> np.ndarray:
    """a of y = a[donor] + b[kind] over the cells, least squares, mean 0."""
    n = np.bincount(donor.astype(np.int64) * M + kind, minlength=D * M).reshape(D, M).astype(np.float64)
    share = n / np.maximum(n.sum(axis=0), 1.0)
    a = np.linalg.lstsq(np.diag(n.sum(axis=1)) - share @ n.T, np.bincount(donor, y, D) - share @ np.bincount(kind, y, M), rcond=1e-10)[0]
    return a - a.mean()


def means(A: np.ndarray, group: np.ndarray, groups: int, weight: np.ndarray | None = None) -> np.ndarray:
    """Mean of the rows of A in every group."""
    weight = np.ones(len(group), dtype=A.dtype) if weight is None else weight.astype(A.dtype)
    return np.asarray(sp.csr_matrix((weight, (group, np.arange(len(group)))), shape=(groups, len(group))) @ A) / np.maximum(np.bincount(group, weight, groups), 1)[:, None].astype(A.dtype)


class Logs:
    """H = log(1 + scale x / depth) of counts X, cells x genes, CSR or CompactCSR: products with it, without storing it."""

    def __init__(self, X, scale: float, threads: int, keep: bool = False, power: float = 0.0, centre: np.ndarray | None = None):
        self.X, self.depth, self.scale, self.threads, self.kept = X, np.maximum(totals(X), 1.0), scale, threads, {} if keep else None
        n_pieces = max(int(X.indptr[-1] // LEAST), 1)
        edge = np.searchsorted(X.indptr, np.linspace(0, X.indptr[-1], n_pieces + 1))
        edge[0], edge[-1] = 0, X.shape[0]
        self.pieces = [(int(i), int(j)) for i, j in zip(edge[:-1], edge[1:]) if j > i]
        self.power, self.lift = power, self.depth ** power
        if power:
            self.centre = np.sum(self.over(lambda k: np.asarray(self.piece(k).sum(axis=0)).ravel()), axis=0) / self.lift.sum() if centre is None else centre

    def _raw_slice(self, i: int, j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (data, indices, 0-based indptr) for rows [i, j) from either CSR or CompactCSR."""
        if isinstance(self.X, CompactCSR):
            sub = self.X.slice_csr(i, j)
            return sub.data, sub.indices, sub.indptr
        a, b = int(self.X.indptr[i]), int(self.X.indptr[j])
        return self.X.data[a:b], self.X.indices[a:b], self.X.indptr[i : j + 1] - a

    def rows(self, i: int, j: int, data: np.ndarray | None = None, depth: np.ndarray | None = None, indices: np.ndarray | None = None, indptr: np.ndarray | None = None):
        """H of cells i to j, or of the same cells with other counts; the genes not centred."""
        if indices is None or indptr is None or data is None:
            r_dat, r_idx, r_ind = self._raw_slice(i, j)
            if data is None:
                data = r_dat
            if indices is None:
                indices = r_idx
            if indptr is None:
                indptr = r_ind
        n = np.diff(indptr)
        depth = self.depth[i:j] if depth is None else depth
        h = np.repeat((self.scale / depth).astype(np.float32), n)
        h *= data
        np.log1p(h, out=h)
        if self.power:
            h *= np.repeat((depth ** self.power).astype(np.float32), n)
        return sp.csr_matrix((h, indices, indptr), shape=(j - i, self.X.shape[1]))

    def over(self, work) -> list:
        with worker_pool(self.threads) as pool:
            return list(bounded_map(pool, self.threads, work, range(len(self.pieces))))

    def piece(self, k: int):
        """H of piece k: made anew every time, or once and kept (few cells, many products)."""
        if self.kept is None:
            return self.rows(*self.pieces[k])
        if k not in self.kept:
            self.kept[k] = self.rows(*self.pieces[k])
        return self.kept[k]

    def times(self, B: np.ndarray) -> np.ndarray:
        """H B"""
        out = np.empty((self.X.shape[0], B.shape[1]), dtype=B.dtype)

        def one(k):
            i, j = self.pieces[k]
            out[i:j] = self.piece(k) @ B
        self.over(one)
        return out - np.outer(self.lift, self.centre @ B).astype(out.dtype) if self.power else out

    def back(self, R: np.ndarray) -> np.ndarray:
        """H'R"""
        out = np.zeros((self.X.shape[1], R.shape[1]), dtype=R.dtype)
        with worker_pool(self.threads) as pool:
            for part in bounded_map(pool, self.threads, lambda k: self.piece(k).T @ R[slice(*self.pieces[k])], range(len(self.pieces))):
                out += part
        return out - np.outer(self.centre, self.lift @ R).astype(out.dtype) if self.power else out

    def with_fewer(
        self,
        share: np.ndarray,
        cells: np.ndarray,
        genes: np.ndarray,
        B: np.ndarray | None = None,
        weight: np.ndarray | None = None,
        mode: str = "counts",
    ):
        """Thin molecules by share[c] per cell.

        mode:
          - "counts": legacy flat X.data-shaped array (for backward-compatible direct callers on CSR)
          - "none":   compute only (None, step, noise) with zero full-matrix copy
          - "wealth": compute only (wealth_2xN, step, noise) with zero full-matrix copy
          - "packed": stream zero-stripped thinned chunks into a CompactCSR (~1.2 B/nnz) with zero CSR copy!
        """
        N, G = int(self.X.shape[0]), int(self.X.shape[1])
        step = None if B is None else np.zeros((N, B.shape[1]), dtype=np.float64)
        noise = np.zeros((N, 2), dtype=np.float64)

        if mode == "counts":
            if isinstance(self.X, CompactCSR):
                # Materialize into CompactCSR when X is already CompactCSR
                mode = "packed"
            else:
                counts = self.X.data.copy()
                def one_c(k):
                    i, j = self.pieces[k]
                    a, b = int(self.X.indptr[i]), int(self.X.indptr[j])
                    loc_ind = self.X.indptr[i : j + 1] - a
                    cell = np.repeat(np.arange(i, j), np.diff(loc_ind))
                    cut = np.flatnonzero(share[cell] < 1)
                    if len(cut) == 0:
                        return
                    data, at, gene = counts[a:b], cell[cut], self.X.indices[a:b][cut]
                    data[cut] = kept(data[cut], share[at], uniform(cells[at], genes[gene]))
                    if B is None:
                        return
                    depth = np.maximum(np.bincount(cell - i, data, j - i), 1.0)
                    change = self.rows(i, j, data, depth, self.X.indices[a:b], loc_ind)
                    change.data -= self.rows(i, j, self.X.data[a:b], None, self.X.indices[a:b], loc_ind).data
                    step[i:j], lift = change @ B, depth ** self.power
                    if self.power:
                        step[i:j] -= np.outer(lift - self.lift[i:j], self.centre @ B)
                    last = lambda x, add: np.log1p(add / (1 + add * (x - 1)))
                    new = np.where(data[cut] > 0, last(np.maximum(data[cut], 1), (self.scale / depth)[at - i]), 0.0) * lift[at - i]
                    orig = self.X.data[a:b][cut]
                    old_step = np.where(orig > 0, last(np.maximum(orig, 1), (self.scale / self.depth)[at]), 0.0) * self.lift[at]
                    for q, old in enumerate((old_step, new)):
                        noise[i:j, q] = np.bincount(at - i, weight[gene] * data[cut] * old * new, j - i)
                self.over(one_c)
                return counts, step, noise

        w_out = np.zeros((2, N), dtype=np.float64) if mode == "wealth" else None
        ones_g = np.ones(G, dtype=np.uint64) if mode == "packed" else None

        def one_stream(k):
            i, j = self.pieces[k]
            m = j - i
            orig_data, loc_idx, loc_ind = self._raw_slice(i, j)
            lens = np.diff(loc_ind)
            cell = np.repeat(np.arange(i, j), lens)
            cut = np.flatnonzero(share[cell] < 1)
            if len(cut) == 0:
                thinned = orig_data
            else:
                thinned = orig_data.copy()
                at, gene = cell[cut], loc_idx[cut]
                thinned[cut] = kept(thinned[cut], share[at], uniform(cells[at], genes[gene]))
                if B is not None:
                    depth = np.maximum(np.bincount(cell - i, thinned, m), 1.0)
                    change = self.rows(i, j, thinned, depth, loc_idx, loc_ind)
                    change.data -= self.rows(i, j, orig_data, None, loc_idx, loc_ind).data
                    step[i:j], lift = change @ B, depth ** self.power
                    if self.power:
                        step[i:j] -= np.outer(lift - self.lift[i:j], self.centre @ B)
                    last = lambda x, add: np.log1p(add / (1 + add * (x - 1)))
                    new = np.where(thinned[cut] > 0, last(np.maximum(thinned[cut], 1), (self.scale / depth)[at - i]), 0.0) * lift[at - i]
                    orig_cut = orig_data[cut]
                    old_step = np.where(orig_cut > 0, last(np.maximum(orig_cut, 1), (self.scale / self.depth)[at]), 0.0) * self.lift[at]
                    for q_i, old in enumerate((old_step, new)):
                        noise[i:j, q_i] = np.bincount(at - i, weight[gene] * thinned[cut] * old * new, m)

            if mode == "none":
                return None
            if mode == "wealth":
                some = lens > 0
                if some.any():
                    starts = loc_ind[:-1][some]
                    w_out[0, i:j][some] = np.add.reduceat(thinned, starts, dtype=np.float64)
                    w_out[1, i:j][some] = np.add.reduceat((thinned > 0).astype(np.int32), starts, dtype=np.float64)
                return None

            # mode == "packed": strip zeros & pack piece k into compact (q_c, dc_c, dx_c) right inside worker thread!
            nz = thinned != 0
            if nz.all():
                c_dat, c_idx, c_ind = thinned, loc_idx.astype(np.int32, copy=False), loc_ind.astype(np.int64, copy=False)
            else:
                c_dat = thinned[nz]
                c_idx = loc_idx[nz].astype(np.int32, copy=False)
                c_ind = np.empty(m + 1, dtype=np.int64)
                c_ind[0] = 0
                c_lens_nz = np.zeros(m, dtype=np.int64)
                some = lens > 0
                if some.any():
                    c_lens_nz[some] = np.add.reduceat(nz.astype(np.int64), loc_ind[:-1][some])
                np.cumsum(c_lens_nz, out=c_ind[1:])
            c_lens = np.diff(c_ind)
            rt = np.zeros(m, dtype=np.float64)
            rp = np.zeros(m, dtype=np.int32)
            h0 = np.zeros(m, dtype=np.uint64)
            gsum = np.zeros(G, dtype=np.uint64)
            if len(c_dat) > 0:
                some = c_lens > 0
                if some.any():
                    starts = c_ind[:-1][some]
                    rt[some] = np.add.reduceat(c_dat, starts, dtype=np.float64)
                    rp[some] = np.add.reduceat((c_dat > 0).astype(np.int32), starts, dtype=np.int32)
                u_dat = c_dat.astype(np.uint64)
                h0 = mixed(sp.csr_matrix((mixed(u_dat), c_idx, c_ind), shape=(m, G)) @ ones_g)
                gsum = (sp.csr_matrix((u_dat, c_idx, c_ind), shape=(m, G)).T @ h0).astype(np.uint64, copy=False)
            e_cnt = np.zeros(m, dtype=np.int64)
            if len(c_dat) > 0:
                q_c, dc_c, dx_c = pack_csr_arrays(c_idx, c_dat, c_ind, G)
                some = c_lens > 0
                if some.any():
                    e_cnt[some] = np.add.reduceat((q_c == 0).astype(np.int64), c_ind[:-1][some])
            else:
                q_c = np.empty(0, dtype=np.uint8)
                dc_c = np.empty(0, dtype=_delta_dtype(G))
                dx_c = np.empty(0, dtype=self.X.dtype)
            return (i, j, c_ind, e_cnt, q_c, dc_c, dx_c, rt, rp, h0, gsum)

        if mode in ("none", "wealth"):
            self.over(one_stream)
            return (None if mode == "none" else w_out), step, noise

        # Stream into pre-allocated flat q (nnz <= X.nnz -> ZERO q concatenation copy & O(1)-dispatch gather_csr!)
        q_pre = np.empty(int(self.X.nnz), dtype=np.uint8)
        dc_b = _ChunkBuilder(_delta_dtype(G))
        dx_b = _ChunkBuilder(self.X.dtype)
        indptr = np.empty(N + 1, dtype=np.int64)
        esc_ptr = np.empty(N + 1, dtype=np.int64)
        indptr[0] = 0
        esc_ptr[0] = 0
        row_totals = np.zeros(N, dtype=np.float64)
        row_pos = np.zeros(N, dtype=np.int32)
        cell_h0 = np.zeros(N, dtype=np.uint64)
        raw_gene_sum = np.zeros(G, dtype=np.uint64)
        nnz_acc = 0
        esc_acc = 0
        with worker_pool(self.threads) as pool:
            for i, j, c_ind, e_cnt, q_c, dc_c, dx_c, rt, rp, h0, gsum in bounded_map(pool, self.threads, one_stream, range(len(self.pieces))):
                c_nnz = int(c_ind[-1])
                indptr[i + 1 : j + 1] = nnz_acc + c_ind[1:]
                if c_nnz > 0:
                    q_pre[nnz_acc : nnz_acc + c_nnz] = q_c
                nnz_acc += c_nnz
                np.cumsum(e_cnt, out=esc_ptr[i + 1 : j + 1])
                esc_ptr[i + 1 : j + 1] += esc_acc
                esc_acc = int(esc_ptr[j])
                row_totals[i:j] = rt
                row_pos[i:j] = rp
                cell_h0[i:j] = h0
                raw_gene_sum = (raw_gene_sum + gsum).astype(np.uint64, copy=False)
                dc_b.append(dc_c)
                dx_b.append(dx_c)
        packed = CompactCSR(
            shape=(N, G), dtype=self.X.dtype, indptr=indptr, esc_ptr=esc_ptr,
            q=q_pre[:nnz_acc], dc=dc_b.finish(), dx=dx_b.finish(),
            row_totals=row_totals, row_pos=row_pos, cell_h0=cell_h0,
            raw_gene_sum=raw_gene_sum, has_sorted_indices=True,
        )
        return packed, step, noise

    def noise(self, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The noise of H, summed over the genes with these weights for every cell, and over the cells for every gene."""
        out = np.zeros(self.X.shape[0])

        def one(k):
            i, j = self.pieces[k]
            orig_data, loc_idx, loc_ind = self._raw_slice(i, j)
            part = self.rows(i, j, orig_data, None, loc_idx, loc_ind)
            x = orig_data.astype(np.float64)
            add = np.repeat(self.scale / self.depth[i:j], np.diff(part.indptr))
            part.data = np.where(x > 0, x * np.square(np.log1p(add / (1 + add * (np.maximum(x, 1.0) - 1.0))) * np.repeat(self.lift[i:j], np.diff(part.indptr))), 0.0)
            out[i:j] = part @ weight
            return np.asarray(part.sum(axis=0)).ravel()
        g_acc = np.zeros(self.X.shape[1], dtype=np.float64)
        with worker_pool(self.threads) as pool:
            for g_part in bounded_map(pool, self.threads, one, range(len(self.pieces))):
                g_acc += g_part
        return out, g_acc

def fitted(H: Logs, B: np.ndarray):
    """How much the axes of the embedding H B are fitted to the noise of the very cells that they were learnt from.

    Let S be the sum of h'h over all cells but one, h the row of that cell, and v an axis with eigenvalue s: (S + h'h) v = s v, so v = (s - S)^-1 h' (h v), and the place h v of the
    cell is 1 / (1 - w T) times what it would be on an axis learnt without it, w the noise of the cell, T the diagonal of (s - S)^-1, averaged over the genes with their shares p in the
    noise. For many cells and genes it follows from the noise alone (Silverstein and Bai 1995): T = sum over genes of p / (s - p W), W = sum over cells of w / (1 - w T). The smallest s
    with a solution is the edge of the noise; axes that are noise only have the T of the edge. White noise: 1 / (1 - w T) = 1 + sqrt(genes / cells) there (Marchenko and Pastur 1967).

    B may be any map from the counts. Which weights the genes had in the embedding is told by the covariance of counts and places: for principal components it is B itself, 0 for genes that
    were not used. T counts as far as B is explained like this. Returned: centre and axes of the places, T of every axis, noise of every cell, weights of the genes."""
    Y = H.times(B)
    centre = Y.mean(axis=0)
    Y -= centre
    size, turn = np.linalg.eigh(Y.T @ Y)
    A = H.back(Y) @ np.linalg.pinv(Y.T @ Y, rcond=1e-12, hermitian=True)
    weight = np.maximum((A * B).sum(axis=1), 0.0) / np.maximum(np.square(A).sum(axis=1), 1e-300)
    like = 1 - np.square(B - weight[:, None] * A).sum() / max(np.square(B).sum(), 1e-300)
    w, gene = H.noise(weight)
    p = (gene * weight)[gene * weight > 0]
    if len(p) == 0:                                                  # the counts say nothing about the places
        return centre, turn, np.zeros(len(size)), w, weight
    p /= p.sum()
    T = np.geomspace(1e-4, 1 - 1e-6, FINE) / w.max()
    W = np.array([(w / (1 - w * t)).sum() for t in T])
    low = np.full(FINE, p.max())
    high = low + 1 / (T * W)
    for _ in range(50):
        middle = (low + high) / 2
        above = np.array([(p / (m - p)).sum() for m in middle]) > T * W
        low, high = np.where(above, middle, low), np.where(above, high, middle)
    s = high * W
    edge = int(np.argmin(s)) + 1
    return centre, turn, max(like, 0.0) * np.interp(-size, -s[:edge], T[:edge]), w, weight


def encoder(H: Logs, Z: np.ndarray, donor: np.ndarray, D: int, test: np.ndarray, exact: float, enough: float = 0.95) -> tuple[np.ndarray, float]:
    """B, genes x coordinates, of Z = own mean of the donor + H B, and the share of the left-out cells' places that it explains. Least squares by block conjugate gradients, all
    coordinates at once (O'Leary 1980), until a step takes away less than a twentieth of what is left unexplained in the cells left out (test), or a share is left that does not count
    (exact). In double precision: leaves are made from what comes of it, and they are to be the same whatever the order of the cells under any row permutation."""
    learn = (~test).astype(np.float64)[:, None]
    own = lambda A: A - means(A, donor, D, learn[:, 0])[donor]       # without the mean of the donor
    product = lambda A, C: (A * learn).T @ C
    R, B, left = own(Z.astype(np.float64)), np.zeros((H.X.shape[1], Z.shape[1])), 1.0
    total = float(np.square(R[test]).sum())
    P = H.back(R * learn)
    Q = own(H.times(P))
    while total > 0:
        inverse = np.linalg.pinv(product(Q, Q), rcond=1e-7, hermitian=True)
        step = inverse @ product(Q, R)
        R -= Q @ step
        now = float(np.square(R[test]).sum()) / total
        if now < left:
            B += P @ step
        before, left = left, min(left, now)
        if now > enough * before or now < exact:
            break
        S = H.back(R * learn)
        HS = own(H.times(S))
        turn = inverse @ product(Q, HS)
        P, Q = S - P @ turn, HS - Q @ turn
        size = np.sqrt(np.square(Q).sum(axis=0)).clip(1e-30)
        P /= size
        Q /= size
    return B, 1 - left


def downhill(left, at: float, wide: float, exact: float) -> float:
    """Where left is lowest: downhill in steps of this width; then to the lowest point of the parabola through three points, each time a quarter as far apart, until they differ by less than a
    tenth, or what is left does not count (exact)."""
    known = {}

    def of(k):
        if k not in known:
            known[k] = left(k)
        return known[k]
    while of(at) > exact and of(best := min((at - wide, at + wide), key=of)) < 0.9 * of(at):
        at = best
    while of(at) > exact and max(a := of(at - wide), c := of(at + wide)) > of(at) / 0.9:
        of(at + wide * float(np.clip((a - c) / 2 / max(a - 2 * of(at) + c, 1e-300), -1.0, 1.0)))
        at, wide = min(known, key=known.get), wide / 4
    return at


def best_scale(X, Z: np.ndarray, donor: np.ndarray, D: int, test: np.ndarray, exact: float, threads: int) -> tuple[float, float]:
    """How the counts were transformed when the embedding was made: the scale of the logarithm (10,000 counts per cell, their median, a million, ...), and the power of depth with which places
    spread. With them the counts leave least of the places of left-out cells unexplained. The scale, in steps of a factor of four from the mean depth, is found for three powers: 0 (counts were
    brought to one total), 1/2 (to one level of noise, as Pearson's residuals are) and 1 (they were not changed). From the best of them on power and scale are found in turn, the power to a
    sixteenth, so that it is 0 where there is none. The scale has to be exact: a wrong one puts all cells that leave molecules out a little to one side."""
    A = (Z - means(Z, donor, D)[donor]).astype(np.float64)
    Z = Z @ np.linalg.eigh(A.T @ A)[1][:, -8:]                    # the widest axes tell it as well as all
    start = float(totals(X).sum()) / X.shape[0]
    left = lru_cache(maxsize=None)(lambda k, power: 1 - encoder(Logs(X, start * 4.0 ** k, threads, True, power), Z, donor, D, test, exact, 0.9)[1])
    k, power = min(((downhill(lambda k: left(k, power), 0.0, 1.0, exact), power) for power in (0.0, 0.5, 1.0)), key=lambda at: left(*at))
    for _ in range(ROUNDS):
        before, power = power, round(16 * downhill(lambda p: left(k, p), power, 0.5, exact)) / 16
        if power == before:
            break
        k = downhill(lambda k: left(k, power), k, 1.0, exact)
    return start * 4.0 ** k, power


def nearest(Z: np.ndarray, centre: np.ndarray, together: int = 2 ** 26) -> np.ndarray:
    """The centre next to every row of Z."""
    half, step = np.square(centre).sum(axis=1) / 2, together // len(centre) + 1
    return np.concatenate([np.argmax(Z[i:i + step] @ centre.T - half, axis=1) for i in range(0, len(Z), step)])


def stand_in(Z: np.ndarray, donor: np.ndarray, stays: np.ndarray) -> np.ndarray:
    """For every cell its number among those that stay; for one that goes, that of the nearest of its donor."""
    number, Z = np.cumsum(stays) - 1, Z.astype(np.float64)           # exact: places are whole multiples of a power of two
    for d in np.unique(donor[~stays]):
        here = donor == d
        goes, there = np.flatnonzero(here & ~stays), np.flatnonzero(here & stays)
        number[goes] = number[there[nearest(Z[goes], Z[there])]]
    return number


def at_equal_depth(Z: np.ndarray, X, donor: np.ndarray, leaf: np.ndarray, x: np.ndarray, X0: np.ndarray, seed: int, threads: int):
    """Both sides of the contrast x between donors (nuisance design X0) brought to the same distribution of depth per cell, in the embedding Z and in the counts X (cells x genes, CSR):
    molecules are left out at random, and cells lie where they would lie without them. leaf: population of every cell in Z. A function that gives, for look number 0, 1, ... at the study, each
    time with other molecules left out, all as the seed says: the places of the cells, their counts, and which ones have enough left (the others get none). None if nothing has to be done."""
    N, D, M = len(donor), len(x), int(leaf.max()) + 1
    H = Logs(X, 1.0, threads)
    level = np.log(H.depth)
    order = np.lexsort((np.bincount(donor, H.depth, D), np.bincount(donor, minlength=D)))                  # nothing depends on what the donors are called, not even the last digit
    donor, x, X0 = np.argsort(order)[donor], x[order], X0[order]
    differ = lambda kind: alike(depth := np.exp(donor_effect(level, donor, kind, D, M)), x, X0) / depth      # the share of its molecules that every donor keeps
    if min(differ(leaf).min(), differ(np.zeros_like(leaf)).min()) == 1:              # neither in the same places nor on the whole do the sides differ by more than chance
        return None
    cells, genes = lots(X, threads)
    order, columns = np.lexsort((cells, H.depth)), np.argsort(genes, kind="stable")

    def some(most):
        """Cells of every depth, not more than most, and the tenth of them that is left out to judge by. Cells and genes in an order of their own: whatever their order in the table, all
        sums are the same to the last digit."""
        at = order[np.linspace(0, N - 1, min(N, most)).astype(np.int64)]
        Y = X[at][:, columns]
        Y.sort_indices()
        return Y, Z[at], donor[at], D, np.arange(len(at)) % 10 == 5, 1 / N
    scale, power = best_scale(*some(FEW), threads)
    Y, *of_cells = some(ENOUGH)
    Y = Logs(Y, scale, threads, True, power)
    B, centre = np.empty((X.shape[1], Z.shape[1])), np.zeros(X.shape[1])
    B[columns] = encoder(Y, *of_cells)[0]
    if power:
        centre[columns] = Y.centre
    del Y, of_cells
    H = Logs(X, scale, threads, power=power, centre=centre)
    mean, turn, T, w, weight = fitted(H, B)
    B = B @ turn
    old = H.times(B)
    code = donor.astype(np.int64) * M + leaf
    n = np.bincount(code, minlength=D * M).reshape(D, M, 1).astype(np.float64)
    of_donors = lambda A: means(A.astype(np.float64), code, D * M).reshape(D, M, -1)
    apart = lambda A, n=n: A - (n * A).sum(axis=0) / np.maximum(n.sum(axis=0), 1)
    left = Z @ turn - old                                            # of the places by the map
    rest, free = apart(of_donors(left)), np.maximum(n - 1, 0.0)
    left -= means(left, code, D * M)[code]
    old = old - mean @ turn
    grid = 2.0 ** (np.floor(np.log2(Z.std() or 1.0)) - 16)           # places to five digits: later ones hang on the order in which sums are taken and on the machine, and leaves on any
    w_max = float(w.max())
    n_safe = np.maximum(n.ravel(), 1.0)
    free_scale = (n / np.maximum(free, 1.0)).reshape(D, M, 1)

    def with_fewer(share, draw, mode: str = "packed"):
        """Where the cells lie once every molecule of a cell has been kept with this probability, and (optionally) the compact counts."""
        counts, step, noise = H.with_fewer(share, anew(cells, seed, draw), genes, B, weight, mode=mode)
        slope = lambda x, y, w_v: float(np.clip((w_v * x * y).sum() / max((w_v * x * x).sum(), 1e-300), 0.0, 1.0))
        by_donor = of_donors(step)
        by_flat = by_donor.reshape(D * M, -1)
        effect = apart(by_donor)
        # Tile within(old + step, step - usual) & within(old + step, left) in 8,192-row blocks (zero full N x K temporaries!)
        sum_ws = np.zeros(D * M, dtype=np.float64)
        sum_wl = np.zeros(D * M, dtype=np.float64)
        for s0 in range(0, N, 8192):
            s1 = min(s0 + 8192, N)
            c_b = code[s0:s1]
            there_b = old[s0:s1] + step[s0:s1]
            diff_b = step[s0:s1] - by_flat[c_b]
            sum_ws += np.bincount(c_b, weights=(there_b * diff_b).sum(axis=1), minlength=D * M)
            sum_wl += np.bincount(c_b, weights=(there_b * left[s0:s1]).sum(axis=1), minlength=D * M)
        ws_mat = (sum_ws / n_safe).reshape(D, M, 1) * free_scale
        wl_mat = (sum_wl / n_safe).reshape(D, M, 1) * free_scale
        gone = slope(effect, rest, n)
        hidden = round(slope(apart(ws_mat, free), wl_mat, free), 2)
        fit = (1.0 - hidden) * T
        # Tile in-place displacement and projection back to Z coordinates (saves ~1.5 GB on 1.26M!)
        out_Z = np.empty_like(Z, dtype=np.float32)
        turn_T = turn.T
        for s0 in range(0, N, 8192):
            s1 = min(s0 + 8192, N)
            u_b = by_flat[code[s0:s1]]
            st_b = step[s0:s1]
            st_b -= hidden * (st_b - u_b)
            o_b = old[s0:s1]
            mv_b = (o_b + st_b - noise[s0:s1, :1] * fit * o_b) / (1.0 - np.minimum(noise[s0:s1, 1:], w_max) * fit) - o_b - gone * u_b
            out_Z[s0:s1] = (np.rint((Z[s0:s1] + mv_b @ turn_T) / grid) * grid).astype(np.float32)
        del step, noise
        return out_Z, counts

    # depth of a donor: calibration draw 0 needs NO materialized counts (mode="none" saves 5.11 GiB!)
    lie, _ = with_fewer(np.minimum(np.percentile(H.depth, SHALLOW) / H.depth, 1.0), 0, mode="none")
    kind = nearest(lie, means(lie, leaf, M))
    del lie
    share = differ(kind)
    if share.min() == 1:
        return None

    # Fade calibration draw needs ONLY (2, N) wealth (mode="wealth" saves 5.11 GiB + 15.33 GiB!)
    keeps, log = share == 1, np.log(share)
    rich = wealth(X)
    some = H.with_fewer(share[donor], anew(cells, seed), genes, mode="wealth")[0]
    w_keep = rich[:, keeps[donor]]
    q_lo, q_hi = np.percentile(np.log(np.maximum(w_keep, 1.0)), [SHALLOW, 10.0 * SHALLOW], axis=1)
    z_lo, z_hi = float(-ndtri(SHALLOW / 100.0)), float(-ndtri(10.0 * SHALLOW / 100.0))
    z_mode = float(np.sqrt(2.0 * np.log(max(w_keep.shape[1], 2))))
    z_ext = z_mode + 2.0 / z_mode
    fence = np.exp(q_lo - max(z_ext - z_lo, 0.0) / (z_lo - z_hi) * (q_hi - q_lo))
    least = np.maximum(w_keep.min(axis=1), fence)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        fade = np.where(keeps[donor], 0.0, np.log(some / rich) / log[donor])
    effect = lambda log, stays: donor_effect((level + log[donor])[stays], donor[stays], kind[stays], D, M)
    aim = effect(log, np.ones(N, dtype=bool))
    aim -= aim[keeps].mean()
    for _ in range(ROUNDS):
        stays = (rich * np.exp(fade * np.minimum(log, -1e-12)[donor]) > least * (1 - 1e-9)).all(axis=0)
        now = effect(log, stays)
        step = np.where(keeps | (np.bincount(donor[stays], minlength=D) == 0), 0.0, aim - now + now[keeps].mean())
        log = np.minimum(log + step, 0.0)
        if np.abs(step).max() < 1e-3:
            break
    share = np.round(np.exp(log), 9)

    use_compact = bool(_COMPACT_LOOKS.get() or isinstance(X, CompactCSR))

    def look(number):
        places, counts = with_fewer(share[donor], number + 1, mode="packed" if use_compact else "counts")
        if not use_compact:
            counts = sp.csr_matrix((counts, X.indices, X.indptr), shape=X.shape)
        stays = (wealth(counts) >= least).all(axis=0)
        stays |= np.bincount(donor[stays], minlength=D)[donor] == 0  # no donor goes altogether
        if not stays.all():
            if use_compact:
                counts = counts.mask_rows(stays)
            else:
                counts.data[np.repeat(~stays, np.diff(counts.indptr))] = 0
        return places, counts, stays
    return look


def both_sides_alike(Z: np.ndarray, X, donor: np.ndarray, leaf: np.ndarray, x: np.ndarray, X0: np.ndarray, seed: int, threads: int):
    """Both sides of the contrast brought to the same distributions of depth per cell (at_equal_depth) and of cells per donor. Populations are made from the cells there are, and a donor is
    brought to the others the better, the more cells it has: if one side has fewer, populations fit the donors of the other side better than theirs, and that looks like a change. So cells
    are left out at random, too. A function that gives, for look number 0, 1, ...: the places of the cells that stay, the counts of all, which ones stay, and for every cell the number of the
    one that stands for it, the nearest of its donor. None if nothing has to be done."""
    fewer, D = at_equal_depth(Z, X, donor, leaf, x, X0, seed, threads), len(x)
    order = np.lexsort((np.bincount(donor, totals(X), D), np.bincount(donor, minlength=D)))
    donor, x, X0 = np.argsort(order)[donor], x[order], X0[order]     # what the donors are called does not matter
    crowd = lambda n: np.clip(np.rint(alike(n, x, X0)), 1, n).astype(np.int64)
    n = np.bincount(donor, minlength=D)
    if fewer is None and np.array_equal(crowd(n), n):
        return None
    cells = lots(X, threads)[0]

    def look(number):
        places, counts, stays = (Z, X, np.ones(len(donor), dtype=bool)) if fewer is None else fewer(number)
        at = np.flatnonzero(stays)
        at = at[np.lexsort((mixed(anew(cells[at], seed, number + 1)), donor[at]))]                  # the cells of every donor in a random order
        n = np.bincount(donor[at], minlength=D)
        stays[at[np.arange(len(at)) - np.repeat(np.cumsum(n) - n, n) >= np.repeat(crowd(n), n)]] = False
        return (places, counts, slice(None), slice(None)) if stays.all() else (places[stays], counts, stays, stand_in(places, donor, stays))
    return look
