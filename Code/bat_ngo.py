"""
Dem cau co tinh "bat ngo" (cach 2 trong vi du cai dep). Khong hoc gi, chi dung canh benh-gen cua train.
  Cau: nut hoi h -> a (dap an da biet cua h) -> b -> dich t.   O(a,t) = so b chung cua a va t.
  Mong doi neu tinh co: E(a,t) = (bac a - 1) * bac t / n   (n = so nut phia b).
  Diem(t) = tong_a O(a,t) / (E(a,t) + dem).   dem = 0: bat ngo thuan (de thuong qua tay gen hiem),
  dem = vo cung: tuong duong dem cau thuong (cach 1).
Ban mem: E = n * ((bac a - 1) / n)^alpha * (bac t / n)^beta   (alpha = beta = 1: nhu tren, = 0: dem cau thuong)
  alpha = phat cau qua nut trung gian dong, beta = phat dich noi tieng.
  gamma = phat cau qua nut giua b dong: moi cau dem 1 / bac(b)^gamma (nhan lai cho tong O khong doi, giu thang do cua dem).
Chon (alpha, beta, dem, gamma): luoi tren 2000 canh valid -> 3 bo tot nhat chay du valid -> chon 1, cham test 1 lan.
Luu hang tung cau (thu tu nhu dem_duong / ho_so) -> ket_qua/hang_bat_ngo.npz.

Chay:  python Code/bat_ngo.py   (CPU)
"""

import os

import numpy as np
import scipy.sparse as sp
import torch

from dem_duong import N, build, known, metrics, part, rank_true
from truy_vet import HERE

GRID = [(1, b, k, g) for b in [0.25, 0.5, 0.75] for k in [0.1, 0.3, 1, 3] for g in [0, 0.25, 0.5, 0.75, 1]]
M, _, deg = build([])
side = np.zeros(N, int)
side[part["train"][:, 1]] = 1  # 0 benh, 1 gen
n_side = np.bincount(side[deg[:N] > 0], minlength=2)
C = (M @ M).tocsr()  # C[a,t] = so hang xom chung; a, t cung phia
C.sort_indices()
C_idx, C = C.indices.copy(), C.tocoo()
r, c, v = C.row, C.col, C.data
n = n_side[1 - side[r]]  # b nam o phia doi dien a (phia cua nut hoi)
_cg = {}


def weights(alpha, beta, dem, gamma=0):
    if gamma not in _cg:  # O_gamma[a,t] = tong_b M[a,b] M[b,t] / bac(b)^gamma, cung khung (r, c) voi C
        Cg = (M @ sp.diags(np.maximum(deg, 1.0) ** -gamma) @ M).tocsr()
        Cg.sort_indices()
        assert np.array_equal(Cg.indices, C_idx)  # cung o khac 0 voi C -> data thang hang voi (r, c)
        og = Cg.data
        _cg[gamma] = og * v.sum() / og.sum()
    E = n * ((deg[r] - 1) / n) ** alpha * (deg[c] / n) ** beta
    return sp.csr_matrix((_cg[gamma] / np.maximum(E + dem, 1e-9), (r, c)), shape=C.shape)


def ranks(pairs, cfg, batch=512):
    q = np.concatenate([np.c_[pairs[:, 0], pairs[:, 1], np.zeros(len(pairs), int)],
                        np.c_[pairs[:, 1], pairs[:, 0], np.ones(len(pairs), int)]])
    W = weights(*cfg)
    out = []
    for i in range(0, len(q), batch):
        h, t, d = q[i:i + batch].T
        s = torch.as_tensor((M[h] @ W)[:, :N].toarray())
        out.append(rank_true(s, torch.as_tensor(t), [known[(a, e)] - {b} for a, b, e in zip(h, t, d)]).numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    # tu kiem tra: alpha = beta = 1 dung cong thuc bat ngo goc
    assert np.allclose(n * ((deg[r] - 1) / n) * (deg[c] / n), (deg[r] - 1) * deg[c] / n)
    weights(1, 0.5, 0.3, 0)
    assert np.allclose(_cg[0], v)  # gamma 0 = ban mem cu
    fmt = lambda x: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(x))
    vsub = part["valid"][np.random.default_rng(0).permutation(len(part["valid"]))[:2000]]
    sub = {cfg: metrics(ranks(vsub, cfg))["MRR"] for cfg in GRID}
    for cfg in sorted(sub, key=sub.get, reverse=True)[:10]:
        print(f"alpha {cfg[0]} beta {cfg[1]} dem {cfg[2]} gamma {cfg[3]}: valid con MRR {sub[cfg]:.4f}", flush=True)
    top = sorted(sub, key=sub.get, reverse=True)[:3]
    vr = {cfg: ranks(part["valid"], cfg) for cfg in top + [(1, 0.5, 0.3, 0)]}  # khong dat ten v: trung v = C.data
    for cfg, x in vr.items():
        print(f"alpha {cfg[0]} beta {cfg[1]} dem {cfg[2]} gamma {cfg[3]}: du valid {fmt(x)}", flush=True)
    best = max(top, key=lambda k: metrics(vr[k])["MRR"])
    t = ranks(part["test"], best)
    print(f"CHON alpha {best[0]} beta {best[1]} dem {best[2]} gamma {best[3]}: valid {fmt(vr[best])} | test {fmt(t)}")
    np.savez(os.path.join(HERE, "ket_qua", "hang_bat_ngo_gamma.npz"), valid=vr[best], test=t)
    print("ban mem cu (alpha 1 beta 0.5 dem 0.3 gamma 0) valid 0.2301 test 0.2254 | BioGraphFusion test: MRR 0.429  H@1 0.377  H@10 0.529")
