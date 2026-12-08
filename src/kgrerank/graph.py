"""Training graph and similarity-weighted votes (stage-1 signal that needs no learning).

Votes for a candidate t of query h: walk h -> a (known answer of h) -> b -> t. A three-step bridge counts more when it is
"surprising" (observed common neighbours of a and t against what their degrees predict), when the middle node b has few
edges (gamma), and when b looks like h in the profile space (exp(p * cos)).
"""
import numpy as np
import scipy.sparse as sp


class Graph:
    def __init__(self, ds):
        tr, n = ds.train, ds.n
        M = sp.coo_matrix((np.ones(len(tr)), (tr[:, 0], tr[:, 1])), shape=(n, n)).tocsr()
        self.M = ((M + M.T) > 0).astype(np.float64).tocsr()  # undirected, no duplicate edges
        self.deg = np.asarray(self.M.sum(1)).ravel()
        self.n = n
        self.side = np.zeros(n, int)
        self.side[tr[:, 1]] = 1  # 0: head side (disease / protein), 1: tail side
        self.n_side = np.bincount(self.side[self.deg[:n] > 0], minlength=2)
        C = (self.M @ self.M).tocsr()  # common neighbours of two nodes on the same side
        C.sort_indices()
        self._idx, C = C.indices.copy(), C.tocoo()
        self._r, self._c, self.common = C.row, C.col, C.data
        self._shape = C.shape
        self._cache = {}

    def bridge_weights(self, alpha, beta, offset, gamma=0):
        """W[a, t] = observed bridges / (expected bridges + offset); bridges through b weigh deg(b)^-gamma."""
        if gamma not in self._cache:
            Cg = (self.M @ sp.diags(np.maximum(self.deg, 1.0) ** -gamma) @ self.M).tocsr()
            Cg.sort_indices()
            assert np.array_equal(Cg.indices, self._idx)
            self._cache[gamma] = Cg.data * self.common.sum() / Cg.data.sum()
        r, c, d = self._r, self._c, self.deg
        n = self.n_side[1 - self.side[r]]  # the middle node b lies on the side opposite to a
        E = n * ((d[r] - 1) / n) ** alpha * (d[c] / n) ** beta
        return sp.csr_matrix((self._cache[gamma] / np.maximum(E + offset, 1e-9), (r, c)), shape=self._shape)


class Votes:
    """Similarity-weighted votes; knobs alpha, beta, offset, gamma come from the stage-1 knob search."""

    def __init__(self, g, alpha, beta, offset, gamma):
        self.g, self.alpha, self.beta, self.offset = g, alpha, beta, offset
        self.dg = np.maximum(g.deg, 1.0) ** -gamma
        self.norm = g.common.sum() / (g.M @ sp.diags(self.dg) @ g.M).sum()

    def __call__(self, h, p, En):
        """Vote of every node for query node h; p = similarity sharpness, En = unit-length profile vectors."""
        g = self.g
        Mh = g.M[h]
        s = np.ones(len(self.dg))
        if p:
            s[:len(En)] = np.exp(p * (En @ En[h]))
            s /= s[np.unique(g.M[Mh.indices].indices)].mean()  # keep the vote scale of plain counting
            s[h] = 1  # b = h only reaches known answers, which are filtered anyway
        A = (g.M[Mh.indices] @ sp.diags(self.dg * s) @ g.M).tocoo()
        a, t = Mh.indices[A.row], A.col
        n = g.n_side[1 - g.side[a]]
        E = n * ((g.deg[a] - 1) / n) ** self.alpha * (g.deg[t] / n) ** self.beta
        return np.bincount(t, Mh.data[A.row] * self.norm * A.data / np.maximum(E + self.offset, 1e-9), g.M.shape[1])[:g.n]
