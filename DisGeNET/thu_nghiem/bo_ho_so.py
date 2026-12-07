"""
Bo ho so thi diem con bao nhieu. So 4 ban tren nua B valid: chi ho so; chi phieu (khong ho so, khong cos); ho so + phieu; ho so + phieu theo do giong.
Num cua ban chi phieu chon tren 2000 cau nua A trong luoi nho, vi num cu duoc tim khi co ho so. Khong cham test.

Chay (tu link_prediction, BO chon bo du lieu):  PYTHONPATH=Code python DisGeNET/thu_nghiem/bo_ho_so.py
"""

import json
from itertools import product

import numpy as np
import torch

from dem_duong import known, metrics, part
from ho_so import queries
from num_hoc import Bo, fmt, logdeg, nua_A, tep
from truy_vet import rank_true
import bat_ngo as B


def chi_phieu(bo, x):
    alpha, beta, dem, gamma, c = x
    Wt = B.weights(alpha, beta, dem, gamma)
    B._cg.clear()
    out = []
    for i in range(0, len(bo.q), 500):
        h, t, d = bo.q[i:i + 500].T
        bn = torch.as_tensor((B.M[h] @ Wt)[:, :logdeg.shape[0]].toarray())
        s = torch.log(bn + 1e-12) - c * logdeg
        out.append(rank_true(s, torch.as_tensor(t), [known[(a, e)] - {b} for a, b, e in zip(h, t, d)]).numpy())
    return np.concatenate(out)


def chi_ho_so(bo):
    out = []
    for j, i in enumerate(range(0, len(bo.q), 500)):
        h, t, d = bo.q[i:i + 500].T
        out.append(rank_true(bo.cp[j], torch.as_tensor(t), [known[(a, e)] - {b} for a, b, e in zip(h, t, d)]).numpy())
    return np.concatenate(out)


q = queries(part["valid"])
A = nua_A(q)
bo = Bo(q[A][np.random.default_rng(0).permutation(A.sum())[:2000]])
ket = {x: metrics(chi_phieu(bo, x))["MRR"] for x in product((0, 0.5, 1), (0, 0.5, 1), (0.1, 1), (0, 0.65), (0, 0.2, 0.6))}
x = max(ket, key=ket.get)
print(f"chi phieu, num chon tren A: alpha beta dem gamma c = {x} | A {ket[x]:.4f}", flush=True)

bo = Bo(q[~A])
x_may = json.load(open(tep("giau")))["trung lap"]["x"]
r_hs, r_p, r_ca = chi_ho_so(bo), chi_phieu(bo, x), bo.hang(x_may)
print(f"nua B ({len(bo.q)} cau):", flush=True)
print(f"  chi ho so: {fmt(r_hs)}", flush=True)
print(f"  chi phieu: {fmt(r_p)}", flush=True)
print(f"  ho so + phieu: {fmt(r_ca)}", flush=True)
for ten, a in (("ca hai - chi phieu", r_p), ("ca hai - chi ho so", r_hs)):
    diff = 1 / r_ca - 1 / a
    lo, hi = np.percentile([np.random.default_rng(i).choice(diff, len(diff)).mean() for i in range(1000)], [2.5, 97.5])
    print(f"  {ten}: {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
for ten, r in (("chi ho so", r_hs), ("chi phieu", r_p)):
    print(f"  {ten} dat hang 1: {(r == 1).mean():.3f} | khong thay trong top 100: {(r > 100).mean():.3f}", flush=True)
print(f"  ti le cau chi ho so dung hon chi phieu: {(r_hs < r_p).mean():.3f}, chi phieu dung hon: {(r_p < r_hs).mean():.3f}", flush=True)
