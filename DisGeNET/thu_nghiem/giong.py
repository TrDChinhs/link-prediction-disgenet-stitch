"""
Phieu theo do giong: duong hoi -> a -> b -> ung vien, b cung phia voi nut hoi; b cang giong nut hoi (cos ho so) thi phieu cang nang, nhan exp(p x cos).
p = 0 la phieu cu. Ho so va num (num_hoc: canh giau, tu trung lap) giu nguyen, khong hoc them. Chon p, w tren 2000 cau nua A valid, bao cao nua B. Khong cham test.

Chay (tu link_prediction, BO chon bo du lieu):  PYTHONPATH=Code python DisGeNET/thu_nghiem/giong.py
"""

import json
import time

import numpy as np
import scipy.sparse as sp
import torch

import bat_ngo as B
from dem_duong import N, known, metrics, part
from ho_so import queries
from num_hoc import Bo, fmt, logdeg, nua_A, tep
from truy_vet import rank_true

PS = (0, 2, 5, 10, 20, 40)
WS = (1, 1.5)  # nhan voi w cua num: phieu da loc co the dang tin hon
alpha, beta, dem, gamma, c, w0 = json.load(open(tep("giau")))["trung lap"]["x"]
dg = np.maximum(B.deg, 1.0) ** -gamma
K = B.v.sum() / (B.M @ sp.diags(dg) @ B.M).sum()  # = chuan hoa trong B.weights


def phieu(h, p, En):
    Mh = B.M[h]
    s = np.ones(len(dg))
    if p:
        s[:len(En)] = np.exp(p * (En @ En[h]))
        s /= s[np.unique(B.M[Mh.indices].indices)].mean()  # giu co cua phieu so voi dem
        s[h] = 1  # b = nut hoi chi cham dap an da biet, deu bi loc; khong de no nuot phan chia
    A = (B.M[Mh.indices] @ sp.diags(dg * s) @ B.M).tocoo()
    a, t = Mh.indices[A.row], A.col
    n = B.n_side[1 - B.side[a]]
    E = n * ((B.deg[a] - 1) / n) ** alpha * (B.deg[t] / n) ** beta
    return np.bincount(t, Mh.data[A.row] * K * A.data / np.maximum(E + dem, 1e-9), B.M.shape[1])[:N]


def bo_phieu(bo, p, En):
    t0 = time.time()
    return np.stack([phieu(h, p, En) for h in bo.q[:, 0]]), time.time() - t0


def hang(bo, bn, w):
    out = []
    for j, i in enumerate(range(0, len(bo.q), 500)):
        h, t, d = bo.q[i:i + 500].T
        x = torch.as_tensor(bn[i:i + 500])
        s = bo.cp[j] + w * torch.log(x / (x.sum(1, keepdim=True) + 1e-12) + 1e-6) - c * logdeg
        out.append(rank_true(s, torch.as_tensor(t), [known[(a, e)] - {b} for a, b, e in zip(h, t, d)]).numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    q = queries(part["valid"])
    A = nua_A(q)
    qa, qb = q[A], q[~A]
    bo = Bo(qa[np.random.default_rng(0).permutation(len(qa))[:2000]])
    En = torch.nn.functional.normalize(bo.m.E.weight.double(), dim=1).detach().numpy()
    print(f"num: alpha {alpha:.2f} beta {beta:.2f} dem {dem:.2f} gamma {gamma:.2f} c {c:.2f} w {w0:.2f} | ho so {En.shape}", flush=True)

    ket = {}
    for p in PS:
        bn, giay = bo_phieu(bo, p, En)
        for k in WS:
            ket[p, k] = metrics(hang(bo, bn, w0 * k))["MRR"]
        print(f"p {p}: A " + " ".join(f"w x{k} {ket[p, k]:.4f}" for k in WS) + f" ({giay:.0f} s)", flush=True)
        if p == 0:
            assert np.allclose(hang(bo, bn, w0), bo.hang((alpha, beta, dem, gamma, c, w0))), "p = 0 phai trung phieu cu"
    pc, kc = max(ket, key=ket.get)

    bo = Bo(qb)
    goc = hang(bo, bo_phieu(bo, 0, En)[0], w0)
    moi = hang(bo, bo_phieu(bo, pc, En)[0], w0 * kc)
    diff = 1 / moi - 1 / goc
    lo, hi = np.percentile([np.random.default_rng(i).choice(diff, len(diff)).mean() for i in range(1000)], [2.5, 97.5])
    print(f"nua B: phieu cu {fmt(goc)} | p {pc} w x{kc} {fmt(moi)} | hieu {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
