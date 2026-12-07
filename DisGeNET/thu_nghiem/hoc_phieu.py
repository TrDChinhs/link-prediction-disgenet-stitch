"""
May tu suy ra trong luong cua phieu thay cho alpha, gamma, p: cay nhin cap (nut hoi h, nguoi giong b) va doan moi goi y cua b dung bao nhieu phan tram.
Cham theo cap (h, b), khong theo tung duong h -> a -> b -> t: DisGeNET co khoang 8,6 ti duong tren nua B valid, chi 37 trieu cap. shortcut: khong nhin duoc cap (a, t), neu co ich thi lay mau duong.
Phieu(t) = tong theo b cua T(h, b) x M[b, t] / bac(t)^beta. Diem = ho so + w x log phan phieu - c x log(bac + 1).
Cay hoc tren canh giau (GIAU=0, ho so _giau0), tu lieu la ti le lang gieng cua b la dap an giau cua h. beta, w, c chon tren 2000 cau nua A valid, bao cao nua B. Khong cham test.

Chay (tu link_prediction, BO chon bo du lieu; PYTHONPATH=Code;DisGeNET/thu_nghiem):
  GIAU=0 python DisGeNET/thu_nghiem/hoc_phieu.py hoc
  python DisGeNET/thu_nghiem/hoc_phieu.py cham
"""

import json
import os
import pickle
import sys
import time
from itertools import product

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

import bat_ngo as B
from dem_duong import N, TAG, known, metrics, part
from ho_so import load, queries
from num_hoc import Bo, fmt, logdeg, nua_A, tep
from truy_vet import HERE, rank_true

TEP_CAY = os.path.join(HERE, "ket_qua", "hoc_phieu_cay.pkl")
TEN = ("cos", "cos hang", "log bac h", "log bac b", "so chung", "jaccard", "tong 1/log bac a", "tong 1/bac a", "phia", "log so b")
SO_CAU_HOC = 3000
deg = np.maximum(np.asarray(B.deg, float), 1.0)
Mc = B.M.tocsr()


def dac_trung(h, En):
    """Moi b di duoc tu h qua mot buoc a: tra ve cac b khac h va bang dac trung, mot dong cho mot b."""
    a = Mc[h].indices
    A = Mc[a].tocoo()
    b_all, r = np.unique(A.col, return_inverse=True)
    n = len(b_all)
    chung = np.bincount(r, minlength=n).astype(float)
    aa = np.bincount(r, 1 / np.log(deg[a[A.row]] + 1), minlength=n)
    ra = np.bincount(r, 1 / deg[a[A.row]], minlength=n)
    giu = (b_all != h) & (b_all < len(En))
    b, chung, aa, ra = b_all[giu], chung[giu], aa[giu], ra[giu]
    c = En[b] @ En[h]
    X = np.column_stack((c, c.argsort().argsort() / max(len(b), 1), np.full(len(b), np.log(deg[h])), np.log(deg[b]), chung, chung / (deg[h] + deg[b] - chung),
                         aa, ra, np.full(len(b), B.side[h]), np.full(len(b), np.log(max(len(b), 1)))))
    return b, X


def hoc():
    assert TAG == "_giau0", "chay voi GIAU=0"
    t0 = time.time()
    En = torch.nn.functional.normalize(load(f"../ket_qua_gon/ho_so_chung256_reg0.2_w1.0_s0{TAG}.pt").E.weight.double(), dim=1).detach().numpy()
    q = queries(part["giau"])
    giau = {}
    for h, t, _ in q:
        giau.setdefault(int(h), set()).add(int(t))
    hs = np.array(sorted(giau))
    hs = hs[np.random.default_rng(0).permutation(len(hs))[:SO_CAU_HOC]]
    Xs, ys, ws, nhom = [], [], [], []
    for j, h in enumerate(hs):
        if h >= len(En) or Mc[h].nnz == 0:
            continue
        b, X = dac_trung(h, En)
        if not len(b):
            continue
        y = sp.csr_matrix((np.ones(len(giau[h])), (np.zeros(len(giau[h]), int), sorted(giau[h]))), shape=(1, Mc.shape[1]))
        Xs.append(X); ys.append(np.asarray((Mc[b] @ y.T).todense()).ravel() / deg[b]); ws.append(deg[b]); nhom.append(np.full(len(b), j))
    X, y, w, nhom = map(np.concatenate, (Xs, ys, ws, nhom))
    print(f"{len(hs)} nut hoi, {len(y)} cap (h, b), ti le trung binh {np.average(y, weights=w):.5f} | {time.time() - t0:.0f} s", flush=True)
    kt = nhom % 5 == 0  # giu 1/5 nut hoi de xem cay co hon doan theo trung binh khong
    cay = HistGradientBoostingRegressor(loss="poisson", max_leaf_nodes=31, learning_rate=0.05, max_iter=300, min_samples_leaf=200, random_state=0)
    cay.fit(X[~kt], y[~kt], sample_weight=w[~kt])
    p = cay.predict(X[kt])
    dev = lambda m: float(np.average(2 * (y[kt] * np.log(np.maximum(y[kt], 1e-12) / m) - y[kt] + m), weights=w[kt]))
    print(f"deviance nhom kiem tra: doan trung binh {dev(np.average(y[~kt], weights=w[~kt])):.6f} | cay {dev(p):.6f} | tuong quan {np.corrcoef(p, y[kt])[0, 1]:.3f} | {time.time() - t0:.0f} s", flush=True)
    for j, ten in enumerate(TEN):
        doi = X[kt][:200000].copy()
        doi[:, j] = np.random.default_rng(0).permutation(doi[:, j])
        print(f"  xao {ten}: tuong quan con {np.corrcoef(cay.predict(doi), y[kt][:200000])[0, 1]:.3f}", flush=True)
    with open(TEP_CAY, "wb") as f:
        pickle.dump(cay, f)


def phieu_lo(hs, cay, En):
    """Phieu chua chia bac(t) cho mot lo cau hoi."""
    bs, Xs, dong = [], [], []
    for j, h in enumerate(hs):
        b, X = dac_trung(h, En)
        bs.append(b); Xs.append(X); dong.append(np.full(len(b), j))
    b, X, dong = map(np.concatenate, (bs, Xs, dong))
    T = sp.csr_matrix((cay.predict(X), (dong, b)), shape=(len(hs), Mc.shape[0]))
    return (T @ Mc).toarray()[:, :N]


def hang(bo, bn, beta, w, c):
    out = []
    for j, i in enumerate(range(0, len(bo.q), 500)):
        h, t, d = bo.q[i:i + 500].T
        x = torch.as_tensor(bn[j]) * torch.as_tensor(deg[:N]) ** -beta
        s = bo.cp[j] + w * torch.log(x / (x.sum(1, keepdim=True) + 1e-12) + 1e-6) - c * logdeg
        out.append(rank_true(s, torch.as_tensor(t), [known[(a, e)] - {b} for a, b, e in zip(h, t, d)]).numpy())
    return np.concatenate(out)


def cham():
    assert not TAG, "cham o the gioi that"
    cay = pickle.load(open(TEP_CAY, "rb"))
    q = queries(part["valid"])
    A = nua_A(q)
    t0 = time.time()
    bo = Bo(q[A][np.random.default_rng(0).permutation(A.sum())[:2000]])
    En = torch.nn.functional.normalize(bo.m.E.weight.double(), dim=1).detach().numpy()
    bn = [phieu_lo(bo.q[i:i + 500, 0], cay, En) for i in range(0, len(bo.q), 500)]
    print(f"phieu 2000 cau: {time.time() - t0:.0f} s", flush=True)
    ket = {k: metrics(hang(bo, bn, *k))["MRR"] for k in product((0, 0.3, 0.6, 1), (0.5, 1, 1.5, 2, 3), (0, 0.1, 0.2, 0.4, 0.6))}
    chon = max(ket, key=ket.get)
    print(f"chon tren A: beta w c = {chon} | A {ket[chon]:.4f}", flush=True)
    bo = Bo(q[~A])
    r = hang(bo, [phieu_lo(bo.q[i:i + 500, 0], cay, En) for i in range(0, len(bo.q), 500)], *chon)
    goc = bo.hang(json.load(open(tep("giau")))["trung lap"]["x"])
    diff = 1 / r - 1 / goc
    lo, hi = np.percentile([np.random.default_rng(i).choice(diff, len(diff)).mean() for i in range(1000)], [2.5, 97.5])
    print(f"nua B ({len(r)} cau): phieu hoc {fmt(r)} | phieu num may {fmt(goc)} | hieu {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | {time.time() - t0:.0f} s", flush=True)
    np.save(os.path.join(HERE, "ket_qua", "hoc_phieu_hang_B.npy"), r)


if __name__ == "__main__":
    {"hoc": hoc, "cham": cham}[sys.argv[1]]()
