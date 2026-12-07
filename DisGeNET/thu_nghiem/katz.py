"""
Kieu Katz (y tuong mafia Sicily): cong duong DAI hon 3 buoc, duong cang dai trong so cang nho.
  diem = P^3 + b5 * P^5 + b7 * P^7      (P: di ngau, moi buoc chia deu nuoc; chi duong le: benh <-> gen)
  b5, b7 chon tren valid, cham test 1 lan.
Hai do thi (y tuong Saddam - canh phu):
  benh-gen      : chi canh disease_gene cua train (nhu dem_duong.py)
  + canh phu    : them chemical_gene va disease_drug_associations cua facts
Luu hang tung cau (valid/test) cua ban 3 buoc va ban tot nhat -> ket_qua/hang_katz.npz (de do bo sung).

Chay:  PYTHONPATH=Code python DisGeNET/thu_nghiem/katz.py
"""

import itertools
import os

import numpy as np
import scipy.sparse as sp
import torch

from dem_duong import D, N, eid, known, metrics, part, rank_true, tr
from truy_vet import HERE

B5, B7 = [0, 0.1, 0.3, 1], [0, 0.1, 0.3]
facts = np.array([(eid[h], eid[t]) for h, _, t in (l.split() for l in open(os.path.join(D, "facts.txt")))])


def walk(e):
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(N, N)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64).tocsr()
    return (sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A).T.tocsr()  # P^T: X @ P = (P^T @ X^T)^T


def ranks_all(PT, pairs, batch=256):
    q = np.concatenate([np.c_[pairs[:, 0], pairs[:, 1], np.zeros(len(pairs), int)],
                        np.c_[pairs[:, 1], pairs[:, 0], np.ones(len(pairs), int)]])
    out = {c: [] for c in itertools.product(B5, B7)}
    for i in range(0, len(q), batch):
        h, t, d = q[i:i + batch].T
        X = np.zeros((N, len(h)))
        X[h, np.arange(len(h))] = 1
        step = {}
        for k in range(1, 8):
            X = PT @ X
            if k in (3, 5, 7):  # chi giu buoc le can dung (moi buoc ~70 MB)
                step[k] = X
        filt = [known[(a, c)] - {b} for a, b, c in zip(h, t, d)]
        for b5, b7 in out:
            s = torch.as_tensor((step[3] + b5 * step[5] + b7 * step[7]).T)
            out[(b5, b7)].append(rank_true(s, torch.as_tensor(t), filt).numpy())
    return {c: np.concatenate(r) for c, r in out.items()}


fmt = lambda m: f"MRR {m['MRR']:.4f} H@1 {m['Hit@1']:.4f} H@10 {m['Hit@10']:.4f}"
save = {}
for name, e in [("benh-gen", tr), ("+ canh phu", np.concatenate([tr, facts]))]:
    PT = walk(e)
    v = ranks_all(PT, part["valid"])
    print(f"== {name}: valid MRR theo (b5, b7): " + " ".join(f"{c}:{metrics(r)['MRR']:.4f}" for c, r in v.items()), flush=True)
    best = max(v, key=lambda c: metrics(v[c])["MRR"])
    t = ranks_all(PT, part["test"])
    print(f"   3 buoc     : valid {fmt(metrics(v[(0, 0)]))} | test {fmt(metrics(t[(0, 0)]))}")
    print(f"   chon {best}: valid {fmt(metrics(v[best]))} | test {fmt(metrics(t[best]))}", flush=True)
    key = name.replace(" ", "").replace("+", "phu_")
    save.update({f"{key}_3_valid": v[(0, 0)], f"{key}_3_test": t[(0, 0)],
                 f"{key}_best_valid": v[best], f"{key}_best_test": t[best]})
np.savez(os.path.join(HERE, "ket_qua", "hang_katz.npz"), **save)
print("BioGraphFusion test: MRR 0.429  H@1 0.377  H@10 0.529")
