"""ComplEx node profiles trained jointly with the votes (the only GPU step).

Score(h, r, t) = Re(<h * r, conj(t)>). During training the logit of every candidate is profile score + w * log(vote share);
the votes are fixed, so the profile only learns what the votes get wrong. To keep answers from leaking into their own
votes, train edges are split in 10 hash folds and a question from fold k votes on the graph without fold k.
"""
import time

import numpy as np
import scipy.sparse as sp
import torch

from .data import N_FOLDS, fold_of, queries, relation_triples
from .graph import Graph
from .metrics import rank_true, summary

PROFILE_VOTE_KNOBS = (0.75, 0.65, 1, 0.65)  # alpha, beta, offset, gamma of the plain votes used while training profiles


class ComplEx(torch.nn.Module):
    def __init__(self, n_nodes, n_rel, dim):  # dim complex numbers = 2 * dim reals; n_rel counts both directions
        super().__init__()
        self.E, self.R = torch.nn.Embedding(n_nodes, 2 * dim), torch.nn.Embedding(n_rel, 2 * dim)
        for e in (self.E, self.R):
            torch.nn.init.normal_(e.weight, std=1e-3)

    def forward(self, h, r):
        (hr, hi), (rr, ri) = self.E(h).chunk(2, -1), self.R(r).chunk(2, -1)
        q = torch.cat([hr * rr - hi * ri, hr * ri + hi * rr], -1)  # complex product h * r
        return q @ self.E.weight.T, q

    def n3(self, q, t):
        mod = lambda x: x.chunk(2, -1)[0] ** 2 + x.chunk(2, -1)[1] ** 2
        return (mod(q) ** 1.5).sum() + (mod(self.E(t)) ** 1.5).sum()


def load_profile(path):
    obj = torch.load(path, map_location="cpu")
    assert obj["kind"] == "complex"
    n_nodes, n_rel = obj["state"]["E.weight"].shape[0], obj["state"]["R.weight"].shape[0]
    m = ComplEx(n_nodes, n_rel, obj["dim"])
    m.load_state_dict(obj["state"])
    return m.eval()


def unit_rows(m, dtype=torch.float32):
    return torch.nn.functional.normalize(m.E.weight.to(dtype), dim=1).detach().numpy()


def save_profile(m, dim, path):
    torch.save({"kind": "complex", "dim": dim, "state": {k: v.cpu() for k, v in m.state_dict().items()}}, path)


# ---------------- training (GPU recommended: ~105 min per world on DisGeNET with a T4) ----------------

def _undirected(e, n):
    M = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    return ((M + M.T) > 0).astype(np.float64).tocsr()


def _weights_on(g, M, alpha, beta, offset, gamma):
    """Graph.bridge_weights on another graph M (a fold graph); node sides come from the full training graph g."""
    n_nodes = g.n
    deg = np.asarray(M.sum(1)).ravel()
    n_side = np.bincount(g.side[deg[:n_nodes] > 0], minlength=2)
    C = (M @ M).tocsr(); C.sort_indices()
    Cg = (M @ sp.diags(np.maximum(deg, 1.0) ** -gamma) @ M).tocsr(); Cg.sort_indices()
    assert np.array_equal(C.indices, Cg.indices)
    C = C.tocoo()
    r, c = C.row, C.col
    n = n_side[1 - g.side[r]]
    E = n * ((deg[r] - 1) / n) ** alpha * (deg[c] / n) ** beta
    return sp.csr_matrix((Cg.data * C.data.sum() / Cg.data.sum() / np.maximum(E + offset, 1e-9), (r, c)), shape=C.shape)


def _to_torch(W, device):  # W.T as a torch CSR tensor: sparse products on the GPU
    t = W.T.tocsr().astype(np.float32)
    return torch.sparse_csr_tensor(torch.as_tensor(t.indptr, dtype=torch.int64), torch.as_tensor(t.indices, dtype=torch.int64),
                                   torch.as_tensor(t.data), size=t.shape, device=device)


def _log_votes(M, WT, h, n, device):
    x = torch.as_tensor(M[h].toarray(), dtype=torch.float32, device=device)
    v = torch.sparse.mm(WT, x.T).T[:, :n]
    return torch.log(v / (v.sum(1, keepdim=True) + 1e-12) + 1e-6)


def train_profile(ds, dim=256, reg=0.2, vote_weight=1.0, epochs=40, seed=0, batch=1000, log=print):
    """Joint ComplEx + votes training on one world (ds). Returns the model with the best epoch on 1000 valid edges."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g, n = Graph(ds), ds.n
    tri, n_rel = relation_triples(ds.data_dir, ds.node_id, ds.keep)
    tri = torch.as_tensor(np.concatenate([tri, np.c_[tri[:, 2], tri[:, 1] + n_rel, tri[:, 0]]]), device=device)  # add reverse direction
    tr = ds.train
    tf = fold_of(tr[:, 0], tr[:, 1])
    folds = [_undirected(tr[tf != k], n) for k in range(N_FOLDS)]
    W_folds = [_to_torch(_weights_on(g, M, *PROFILE_VOTE_KNOBS), device) for M in folds]
    W_full = _to_torch(g.bridge_weights(*PROFILE_VOTE_KNOBS), device)

    def extra_train(h, r, t):  # votes on the fold graph that does not contain the question's own edge
        h, r, t = h.cpu().numpy(), r.cpu().numpy(), t.cpu().numpy()
        out = torch.zeros(len(h), n, device=device)
        main = (r == 0) | (r == n_rel)
        d, gg = np.where(r == 0, h, t), np.where(r == 0, t, h)
        f = fold_of(d, gg)
        for k in np.unique(f[main]):
            rows = np.flatnonzero(main & (f == k))
            out[rows] = vote_weight * _log_votes(folds[k], W_folds[k], h[rows], n, device)
        return out

    def extra_eval(h):
        return vote_weight * _log_votes(g.M, W_full, h.cpu().numpy(), n, device)

    vsub = ds.parts["valid"][np.random.default_rng(0).permutation(len(ds.parts["valid"]))[:1000]]

    @torch.no_grad()
    def valid_mrr(m):
        q, out = queries(vsub), []
        for i in range(0, len(q), 1000):
            h, t, d = q[i:i + 1000].T
            hh = torch.as_tensor(h, device=device)
            s = m(hh, torch.as_tensor(d * n_rel, device=device))[0] + extra_eval(hh)
            out.append(rank_true(s.cpu(), torch.as_tensor(t), ds.filters(q[i:i + 1000])).numpy())
        return summary(np.concatenate(out))["MRR"]

    torch.manual_seed(seed)
    m = ComplEx(n, 2 * n_rel, dim).to(device)
    opt = torch.optim.Adagrad(m.parameters(), lr=0.1)
    best, state, best_ep = -1, None, 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        for b in tri[torch.randperm(len(tri)).to(device)].split(batch):
            h, r, t = b.T
            s, q = m(h, r)
            loss = torch.nn.functional.cross_entropy(s + extra_train(h, r, t), t) + reg * m.n3(q, t) / len(b)
            opt.zero_grad(); loss.backward(); opt.step()
        mrr = valid_mrr(m)
        log(f"epoch {ep}: loss {loss.item():.3f} valid-subset MRR {mrr:.4f} ({time.time() - t0:.0f} s)")
        if mrr > best:
            best, state, best_ep = mrr, {k: v.clone() for k, v in m.state_dict().items()}, ep
    m.load_state_dict(state)
    return m.eval(), best_ep
