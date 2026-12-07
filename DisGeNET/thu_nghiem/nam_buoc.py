"""
Them cau 5 buoc vao phieu cau bat ngo (bat_ngo.py, bo num tu do_num.py), roi tron voi CP nhu tron_bat_ngo.py.
  cau 3 buoc: h -> a -> b -> t               q3 = M[h] @ W
  cau 5 buoc: h -> a -> b -> a' -> b' -> t   q5 = M[h] @ W0 @ W0   (W0 = W bo duong cheo: khong quay lai a)
  q3, q5 chia cho tong cua tung cau; phieu = (q3 + b5 * q5) / (1 + b5)   (b5 = 0: nhu cu)
  diem = log softmax(CP) + w * log(phieu + 1e-6)
Chon (b5, w) tren du valid, cham test 1 lan.

Chay:  PYTHONPATH=Code python DisGeNET/thu_nghiem/nam_buoc.py   (CPU)
"""

import os

import numpy as np
import scipy.sparse as sp
import torch

from bat_ngo import M, weights
from dem_duong import N, known, metrics, part, rank_true
from ho_so import CP, NR, queries
from truy_vet import HERE

CFG = (0.75, 0.65, 1, 0.65)  # alpha beta dem gamma (do_num.py)
B5 = [0, 0.03, 0.1, 0.3, 1]
WS = [None, 2, 3, 5, 8]  # None = phieu mot minh, khong CP
W = weights(*CFG)
W0 = (W - sp.diags(W.diagonal())).tocsr()
_t = W0.T.tocsr()  # torch nhan thua x day nhanh (nhieu luong) hon scipy day x thua
W0t = torch.sparse_csr_tensor(torch.as_tensor(_t.indptr, dtype=torch.int64), torch.as_tensor(_t.indices, dtype=torch.int64),
                              torch.as_tensor(_t.data), size=_t.shape)
m = CP()
m.load_state_dict(torch.load(os.path.join(HERE, "ket_qua", "ho_so_cp.pt")))
m.eval()
norm = lambda x: x / (x.sum(1, keepdim=True) + 1e-12)


@torch.no_grad()
def ranks_all(pairs, batch=500):
    q = queries(pairs)
    out = {(b, w): [] for b in B5 for w in WS}
    for i in range(0, len(q), batch):
        h, t, d = q[i:i + batch].T
        cp = torch.log_softmax(m(torch.as_tensor(h), torch.as_tensor(d * NR))[0].double(), 1)
        q3 = norm(torch.as_tensor((M[h] @ W)[:, :N].toarray()))
        y = torch.as_tensor((M[h] @ W0).toarray())
        q5 = norm(torch.sparse.mm(W0t, y.T).T[:, :N])
        filt = [known[(a, c)] - {b} for a, b, c in zip(h, t, d)]
        for b in B5:
            ph = (q3 + b * q5) / (1 + b)
            for w in WS:
                s = ph if w is None else cp + w * torch.log(ph + 1e-6)
                out[(b, w)].append(rank_true(s, torch.as_tensor(t), filt).numpy())
    return {k: np.concatenate(r) for k, r in out.items()}


if __name__ == "__main__":
    fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
    v = ranks_all(part["valid"])
    for b in B5:
        print(f"b5 {b}: " + " ".join(f"{'phieu' if w is None else 'log' + str(w)}:{metrics(v[(b, w)])['MRR']:.4f}" for w in WS), flush=True)
    assert abs(metrics(v[(0, None)])["MRR"] - 0.2809) < 5e-4, "b5 = 0 phai khop do_num.py"
    best = max((k for k in v if k[1] is not None), key=lambda k: metrics(v[k])["MRR"])
    best_p = max((k for k in v if k[1] is None), key=lambda k: metrics(v[k])["MRR"])
    t = ranks_all(part["test"])
    for name, k in [("chi 3 buoc + CP log5", (0, 5)), (f"CHON phieu mot minh {best_p}", best_p), (f"CHON tron {best}", best)]:
        print(f"{name:32s} valid {fmt(v[k])} | test {fmt(t[k])}")
    np.savez(os.path.join(HERE, "ket_qua", "hang_nam_buoc.npz"), valid=v[best], test=t[best])
    print("tron 3 buoc (do_num + CP log5) test 0.2950 | BioGraphFusion test: MRR 0.429  H@1 0.377  H@10 0.529")
