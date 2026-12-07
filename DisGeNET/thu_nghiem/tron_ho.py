"""
Tron diem: di ngau 3 buoc (benh-gen) + w * diem duong qua ho gen, chon w tren valid roi cham test 1 lan.
  duong qua ho:  benh -> gen -> ho -> gen   (hoi benh->gen)
                 gen -> ho -> gen -> benh   (hoi gen->benh)
  moi buoc chia deu nuoc nhu di ngau; nut ho khong lam dap an.
Ban ho: that / sach / xao (xem ho_gen.py).

Chay:  PYTHONPATH=Code python DisGeNET/thu_nghiem/tron_ho.py
"""

import numpy as np
import scipy.sparse as sp
import torch

from dem_duong import N, eid, known, metrics, part, rank_true, tr
from ho_gen import ho_gen

W = [0, 0.03, 0.1, 0.3, 1, 3, 10]


def norm(e, n):
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64).tocsr()
    return sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A


def mats(ho):
    fid = {k: N + i for i, k in enumerate(sorted({k for _, k in ho}))}
    n = N + len(fid)
    return norm(tr, n), norm(np.array([(eid[g], fid[k]) for g, k in ho]), n)


def eval_all(PD, PF, pairs, batch=512):
    q = np.concatenate([np.c_[pairs[:, 0], pairs[:, 1], np.zeros(len(pairs), int)],
                        np.c_[pairs[:, 1], pairs[:, 0], np.ones(len(pairs), int)]])
    ranks = {w: [] for w in W}
    for i in range(0, len(q), batch):
        h, t, d = q[i:i + batch].T
        base = torch.as_tensor((PD[h] @ PD @ PD)[:, :N].toarray())
        fam = torch.as_tensor((PD[h] @ PF @ PF + PF[h] @ PF @ PD)[:, :N].toarray())
        filt = [known[(a, c)] - {b} for a, b, c in zip(h, t, d)]
        for w in W:
            ranks[w].append(rank_true(base + w * fam, torch.as_tensor(t), filt))
    return {w: metrics(torch.cat(r).numpy()) for w, r in ranks.items()}


fmt = lambda m: f"MRR {m['MRR']:.4f} H@1 {m['Hit@1']:.4f} H@10 {m['Hit@10']:.4f}"
for ban in ["that", "sach", "xao"]:
    PD, PF = mats(ho_gen(ban))
    v = eval_all(PD, PF, part["valid"])
    print(f"== ho {ban}: valid theo w: " + " ".join(f"{w}:{v[w]['MRR']:.4f}" for w in W), flush=True)
    best = max(W, key=lambda w: v[w]["MRR"])
    t = eval_all(PD, PF, part["test"])
    print(f"   chon w {best}: valid {fmt(v[best])} | test {fmt(t[best])} | test w 0: {fmt(t[0])}", flush=True)
print("BioGraphFusion test: MRR 0.429  H@1 0.377  H@10 0.529")
