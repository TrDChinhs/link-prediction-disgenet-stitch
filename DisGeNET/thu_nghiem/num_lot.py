"""
Do lai 7 num cua vong 1 (cong thuc cua dem.py: ho so + w x log phieu giong(p) - c x log bac) theo TI LE LOT TOP 500, khong theo MRR.
Num cu (num_hoc_giau.json "trung lap", w x1.5, p 2) duoc do theo MRR. Tim tren 2000 cau nua A valid, bao cao ca nua B valid. Khong cham test.

Chay (tu link_prediction):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/num_lot.py tim | cham
"""

import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch
from scipy.optimize import minimize

import bat_ngo as B
import giong as Gi
from dem_duong import N, known, part
from ho_so import queries
from num_hoc import Bo, nua_A, logdeg
from truy_vet import HERE, rank_true

TEN = ("alpha", "beta", "dem", "gamma", "c", "w", "p")
CHAN = [(0, 1.5), (0, 1.5), (0.01, 10), (0, 1.5), (0, 1), (0, 4), (0, 10)]
CU = (Gi.alpha, Gi.beta, Gi.dem, Gi.gamma, Gi.c, Gi.w0 * 1.5, 2.0)  # = dem.py
KS = (10, 50, 100, 200, 500)
TEP = os.path.join(HERE, "ket_qua", "num_lot.json")
deg_out, deg_in = np.asarray(B.M.sum(1)).ravel(), np.asarray(B.M.sum(0)).ravel()


def phieu(h, x, En):  # = Gi.phieu nhung num la tham so
    alpha, beta, dem, gamma, _, _, p = x
    dg = np.maximum(B.deg, 1.0) ** -gamma
    K = B.v.sum() / (dg * deg_in * deg_out).sum()  # = tong(M diag(dg) M), khong can lap ma tran
    Mh = B.M[h]
    s = np.ones(len(dg))
    if p:
        s[:len(En)] = np.exp(p * (En @ En[h]))
        s /= s[np.unique(B.M[Mh.indices].indices)].mean()
        s[h] = 1
    A = (B.M[Mh.indices] @ sp.diags(dg * s) @ B.M).tocoo()
    a, t = Mh.indices[A.row], A.col
    n = B.n_side[1 - B.side[a]]
    E = n * ((B.deg[a] - 1) / n) ** alpha * (B.deg[t] / n) ** beta
    return np.bincount(t, Mh.data[A.row] * K * A.data / np.maximum(E + dem, 1e-9), B.M.shape[1])[:N]


def hang(bo, x, En):
    c, w = x[4], x[5]
    out = []
    for j, i in enumerate(range(0, len(bo.q), 500)):
        h, t, d = bo.q[i:i + 500].T
        bn = torch.as_tensor(np.stack([phieu(a, x, En) for a in h]))
        s = bo.cp[j] + w * torch.log(bn / (bn.sum(1, keepdim=True) + 1e-12) + 1e-6) - c * logdeg
        out.append(rank_true(s, torch.as_tensor(t), [known[(a, e)] - {b} for a, b, e in zip(h, t, d)]).numpy())
    return np.concatenate(out)


def bao(r):
    return f"MRR {np.mean(1 / r):.4f} | " + " ".join(f"@{k} {(r <= k).mean() * 100:.2f}" for k in KS)


def en(bo):
    return torch.nn.functional.normalize(bo.m.E.weight.double(), dim=1).detach().numpy()


def tim():
    q = queries(part["valid"])
    q = q[nua_A(q)]
    bo = Bo(q[np.random.default_rng(0).permutation(len(q))[:2000]])
    E, t0 = en(bo), time.time()
    assert np.isclose((deg_in * deg_out * np.maximum(B.deg, 1.0) ** -Gi.gamma).sum(), B.v.sum() / Gi.K), "K sai"
    # tron: lot top 500 la bac thang (1 cau = 0,05%), them lot top 200 nho de Powell co huong
    muc = lambda r: (r <= 500).mean() + 0.1 * (r <= 200).mean()
    r0 = hang(bo, CU, E)
    print(f"num cu: {bao(r0)} ({time.time() - t0:.0f} s/lan)", flush=True)
    ket = {"cu": dict(x=list(CU), muc=float(muc(r0)))}
    nfev = [0]

    def f(x):
        nfev[0] += 1
        r = hang(bo, x, E)
        if nfev[0] % 10 == 0:
            print(f"  lan {nfev[0]}: {bao(r)} | " + " ".join(f"{k} {v:.2f}" for k, v in zip(TEN, x)) + f" | {time.time() - t0:.0f} s", flush=True)
        return -muc(r)

    r = minimize(f, CU, method="Powell", bounds=CHAN, options=dict(maxfev=150, xtol=0.01, ftol=1e-4))
    ket["lot"] = dict(x=list(map(float, r.x)), muc=float(-r.fun), nfev=int(r.nfev))
    print(f"tim xong: {bao(hang(bo, r.x, E))} | " + " ".join(f"{k} {v:.3f}" for k, v in zip(TEN, r.x)) + f" | {time.time() - t0:.0f} s", flush=True)
    json.dump(ket, open(TEP, "w"))


def cham():
    q = queries(part["valid"])
    A = nua_A(q)
    qb, ket, cu, moi = q[~A], json.load(open(TEP)), [], []
    for i in range(0, len(qb), 4000):  # Bo giu diem ho so ca hang (~1 GB / 4000 cau): chia khuc cho vua RAM
        bo = Bo(qb[i:i + 4000])
        E = en(bo)
        cu.append(hang(bo, ket["cu"]["x"], E)); moi.append(hang(bo, ket["lot"]["x"], E))
        print(f"  nua B {i + len(bo.q)}/{len(qb)}", flush=True)
    cu, moi = np.concatenate(cu), np.concatenate(moi)
    v = np.load(os.path.join(HERE, "ket_qua", "dem_top_valid.npz"))["r1"][~A]
    # 1000 cau dau nua B trung 100%; vai cau le co the lech do diem hoa sat nut (lo hoi khac nhau)
    assert np.mean(np.isclose(cu, v)) > 0.99, "num cu phai trung hang vong 1 da luu (dem_top_valid)"
    print(f"nua B {len(q[~A])} cau\n  num cu (MRR):   {bao(cu)}\n  num moi (lot):  {bao(moi)}", flush=True)
    d = (moi <= 500).astype(float) - (cu <= 500)
    lo, hi = np.percentile([np.random.default_rng(i).choice(d, len(d)).mean() for i in range(1000)], [2.5, 97.5])
    print(f"  hieu lot top 500: {d.mean() * 100:+.2f} diem [{lo * 100:+.2f}, {hi * 100:+.2f}]", flush=True)
    np.save(os.path.join(HERE, "ket_qua", "num_lot_nuaB_hang.npy"), np.stack([cu, moi]))


if __name__ == "__main__":
    {"tim": tim, "cham": cham}[sys.argv[1]]()
