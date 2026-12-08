"""Per-candidate clue columns for the judges. Every function returns an array (questions, 500 candidates, columns).

base (16)   : stage-1 scores, path counts, profile similarity to known answers, degrees, reverse-question scores
jaccard (4) : neighbourhood Jaccard between the candidate and the query's known answers, both directions
rules (4)   : association rules "has b <- has a" (confidence = co-occurrence / (deg a + k)), score and rank, both sides
same_top (4): agreement with the current top 5 of the previous judge (profile cosine mean / max, Jaccard mean)
"""
import time

import numpy as np
import scipy.sparse as sp
import torch

from .metrics import rank_true, zscore
from .profiles import unit_rows

BASE_NAMES = ["stage-1 score", "profile score", "vote score", "path count", "bridge count", "cos mean to known", "cos max to known",
              "cos top-3 to known", "n similar known", "candidate degree", "query degree", "query-to-candidate-side mean",
              "query-to-candidate-side max", "cos query-candidate", "reverse profile score", "reverse vote score"]
BRIDGE_KNOBS = (0.75, 0.65, 1, 0.65)


@torch.no_grad()
def base_features(ds, votes, profile, q, top, log=print):
    from .stage1 import SIM_POWER
    g, I, N = votes.g, top["I"], ds.n
    M, n_rel = g.M, profile.R.weight.shape[0] // 2
    En = unit_rows(profile, torch.float32)
    Pd, Wb = (M @ M).tocsr(), (g.bridge_weights(*BRIDGE_KNOBS) > 0).astype(np.float32)
    F = np.zeros(I.shape + (16,), np.float32)
    F[..., 0], F[..., 1], F[..., 2] = top["base"], top["cp"], top["lv"]
    F[..., 9] = np.log1p(g.deg[I])
    F[..., 10] = np.log1p(g.deg[q[:, 0]])[:, None]
    v, t0 = np.zeros(M.shape[1], np.float32), time.time()
    for i in range(0, len(q), 500):
        h, ii = q[i:i + 500, 0], I[i:i + 500]
        F[i:i + 500, :, 3] = np.log1p(np.take_along_axis((M[h] @ Pd)[:, :N].toarray(), ii, 1))
        F[i:i + 500, :, 4] = np.log1p(np.take_along_axis((M[h] @ Wb)[:, :N].toarray(), ii, 1))
        for j, a in enumerate(h):
            c, Fj, Ec = ii[j], F[i + j], En[ii[j]]
            nb = M.indices[M.indptr[a]:M.indptr[a + 1]]
            nb = nb[nb < N]
            if len(nb):  # query side: which known answers does the candidate look like
                S = Ec @ En[nb].T
                Fj[:, 5], Fj[:, 6] = S.mean(1), S.max(1)
                Fj[:, 7] = np.sort(S, 1)[:, -3:].mean(1)
                Fj[:, 8] = np.log1p((S > 0.5).sum(1))
            v[:len(En)] = En @ En[a]
            Mc = M[c]
            has = np.diff(Mc.indptr) > 0  # candidate side: does the query look like the candidate's neighbours
            x = v[Mc.indices]
            Fj[has, 11] = np.add.reduceat(x, Mc.indptr[:-1][has]) / np.diff(Mc.indptr)[has]
            Fj[has, 12] = np.maximum.reduceat(x, Mc.indptr[:-1][has])
            Fj[:, 13] = v[c]
        if i % 10000 == 0:
            log(f"base features: {i + len(h)}/{len(q)} questions, {time.time() - t0:.0f} s")
    # reverse question (candidate asks back in the other direction); each (candidate, direction) is computed once
    h, d = q[:, 0], q[:, 2]
    uk, inv = np.unique((I.astype(np.int64) * 2 + (1 - d)[:, None]).ravel(), return_inverse=True)
    hq = np.repeat(h, I.shape[1]).astype(np.int32)
    order = np.argsort(inv, kind="stable")
    start = np.searchsorted(inv[order], np.arange(len(uk) + 1))
    En2 = En.astype(np.float64)
    for b in range(0, len(uk), 200):
        e = min(b + 200, len(uk))
        c, dr = uk[b:e] // 2, uk[b:e] % 2
        sc = torch.log_softmax(profile(torch.as_tensor(c), torch.as_tensor(dr * n_rel))[0].double(), 1).numpy()
        x = np.stack([votes(a, SIM_POWER, En2) for a in c])
        lb = np.log(x / (x.sum(1, keepdims=True) + 1e-12) + 1e-6)
        pos = order[start[b]:start[e]]
        row, col = np.unravel_index(pos, I.shape)
        F[row, col, 14], F[row, col, 15] = sc[inv[pos] - b, hq[pos]], lb[inv[pos] - b, hq[pos]]
        if b % 20000 == 0:
            log(f"reverse questions: {e}/{len(uk)}, {time.time() - t0:.0f} s")
    assert np.isfinite(F).all()
    return F


def _jaccard(Mb, deg, a, b):  # (len a, len b)
    x = (Mb[a] @ Mb[b].T).toarray()
    return x / np.maximum(deg[a][:, None] + deg[b][None, :] - x, 1)


def _binary(g):
    Mb = (g.M > 0).astype(np.float32).tocsr()
    return Mb, np.asarray(Mb.sum(1)).ravel()


def jaccard_features(g, q, I):
    Mb, deg = _binary(g)
    F = np.zeros(I.shape + (4,), np.float32)
    for j, (h, c) in enumerate(zip(q[:, 0], I)):
        nb = Mb.indices[Mb.indptr[h]:Mb.indptr[h + 1]]
        if len(nb):
            S = _jaccard(Mb, deg, c, nb)
            F[j, :, 0], F[j, :, 1] = S.max(1), S.mean(1)
        x2 = np.asarray((Mb[h] @ Mb).todense()).ravel()
        jh = x2 / np.maximum(deg[h] + deg - x2, 1)
        Mc = Mb[c]
        has = np.diff(Mc.indptr) > 0
        x = jh[Mc.indices]
        F[j, has, 2] = np.maximum.reduceat(x, Mc.indptr[:-1][has])
        F[j, has, 3] = np.add.reduceat(x, Mc.indptr[:-1][has]) / np.diff(Mc.indptr)[has]
    assert np.isfinite(F).all() and F.max() <= 1
    return F


def same_top_features(stage1_score, judge_score, g, profile, I, mu0, k_top=5):
    """Previous-judge score (z) and similarity of every candidate to the current top k (itself excluded)."""
    Mb, deg = _binary(g)
    En = unit_rows(profile, torch.float32)
    s1 = zscore(judge_score) + mu0 * zscore(stage1_score)
    T = np.argsort(-s1, 1)[:, :k_top]
    F = np.zeros(I.shape + (4,), np.float32)
    F[..., 0] = zscore(s1)
    for j, c in enumerate(I):
        Ec, top = En[c], T[j]
        itself = np.arange(I.shape[1])[:, None] == top[None, :]
        S = np.ma.array(Ec @ Ec[top].T, mask=itself)
        F[j, :, 1], F[j, :, 2] = S.mean(1).filled(0), S.max(1).filled(0)
        F[j, :, 3] = np.ma.array(_jaccard(Mb, deg, c, c[top]), mask=itself).mean(1).filled(0)
    assert np.isfinite(F).all()
    return F


# ---------------- association rules ----------------

class Rules:
    """Rule tables over the two-sided train graph X (heads x tails); k = confidence smoothing for (tail side, head side)."""

    def __init__(self, ds, k):
        tr, N = ds.train, ds.n
        allp = [p for p in ds.parts.values() if len(p)]
        heads, tails = np.unique(np.concatenate([p[:, 0] for p in allp])), np.unique(np.concatenate([p[:, 1] for p in allp]))
        self.id_h, self.id_t = np.full(N, -1), np.full(N, -1)
        self.id_h[heads], self.id_t[tails] = np.arange(len(heads)), np.arange(len(tails))
        X = sp.csr_matrix((np.ones(len(tr), np.float32), (self.id_h[tr[:, 0]], self.id_t[tr[:, 1]])), shape=(len(heads), len(tails)))
        X.sum_duplicates()
        X.data[:] = 1
        self.deg_h, self.deg_t = np.asarray(X.sum(1)).ravel(), np.asarray(X.sum(0)).ravel()
        self.tables = [self._cold(self._rules(X, k[0])), self._cold(np.ascontiguousarray(self._rules(X.T.tocsr(), k[1]).T))]

    def _cold(self, S):  # nodes without train edges get the lowest score
        lo = S.min() - 1
        S[self.deg_h == 0, :] = lo
        S[:, self.deg_t == 0] = lo
        return S

    @staticmethod
    def _rules(Xs, k):  # rows = "users", columns = recommended items
        C = (Xs.T @ Xs).toarray()
        C /= np.diag(C)[:, None] + k  # conf[a, b] = rows with a and b / (rows with a + k)
        np.fill_diagonal(C, 0)
        S = np.zeros(Xs.shape, np.float32)
        for i in range(Xs.shape[0]):
            nb = Xs.indices[Xs.indptr[i]:Xs.indptr[i + 1]]
            if len(nb):
                S[i] = C[nb].max(0)
        np.negative(C, out=C)
        np.log1p(C, out=C)  # log(1 - conf)
        L = np.asarray(Xs @ C)
        del C
        np.expm1(L, out=L)
        L *= 1e-3
        S -= L  # strongest rule, ties broken by + 0.001 x noisy-or
        return S


def _rank_in_row(row_sorted, v):
    lo, hi = np.searchsorted(row_sorted, v, "left"), np.searchsorted(row_sorted, v, "right")
    return 1 + (len(row_sorted) - hi) + 0.5 * (hi - lo - 1)


def rule_features(ds, rules, q, I):
    F = np.zeros(I.shape + (4,), np.float32)
    for j, S in enumerate(rules.tables):
        ST, lo = np.ascontiguousarray(S.T), S.min()
        for d, M_, ih, it in ((0, S, rules.id_h, rules.id_t), (1, ST, rules.id_t, rules.id_h)):
            kk = np.flatnonzero(q[:, 2] == d)
            for b in range(0, len(kk), 1000):
                k = kk[b:b + 1000]
                h, t, c = q[k, 0], q[k, 1], it[I[k]]
                rows = M_[ih[h]].copy()
                ok = c >= 0
                v = np.where(ok, np.take_along_axis(rows, np.maximum(c, 0), 1), lo)
                for i, (a, tt) in enumerate(zip(h, t)):
                    rows[i, it[list(ds.known[(a, d)] - {tt})]] = -np.inf
                rows.sort(1)
                rk = np.stack([_rank_in_row(rows[i], v[i]) for i in range(len(k))])
                F[k, :, 2 * j], F[k, :, 2 * j + 1] = v, np.log1p(np.where(ok, rk, rows.shape[1]))
    assert np.isfinite(F).all()
    return F


def _self_check():
    row = np.array([0.5, 0.2, 0.5, 0.9, 0.5, -np.inf])
    for i in range(5):
        assert _rank_in_row(np.sort(row), row[[i]])[0] == rank_true(torch.tensor(row[None, :5]), torch.tensor([i]), [[]]).item()


_self_check()
