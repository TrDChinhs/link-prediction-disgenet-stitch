"""
Loc cong tac thuan: diem(ung vien) = tong tren moi b cung phia, b != nut hoi, cua exp(p x cos(hoi, b)) / bac(b)^gamma x M[b, ung vien]. Khong can chung hang xom, khong con alpha, beta, dem.
K: chi lay K nguoi giong nhat. Do rieng (khong ho so) va cong ho so. Ho so giu nguyen. Chon tren 2000 cau nua A valid, bao cao nua B. Khong cham test.

Chay (tu link_prediction, BO chon bo du lieu):  PYTHONPATH=Code python DisGeNET/thu_nghiem/cong_tac.py
"""

import json
from itertools import product

import numpy as np
import torch

import bat_ngo as B
from dem_duong import N, known, metrics, part
from ho_so import queries
from num_hoc import Bo, fmt, logdeg, nua_A, tep
from truy_vet import rank_true

PS, KS, GS, CS, WS = (2, 5, 10, 20, 40), (20, 50, 200, None), (0, 0.5, 1), (0, 0.2, 0.5), (0.5, 1, 2, 3)
BAN = {"1 tong tat ca": lambda K, g, c: K is None and g == 0 and c == 0, "2 K nguoi giong nhat": lambda K, g, c: g == 0 and c == 0,
       "3 K + tru ung vien": lambda K, g, c: g == 0, "4 K + chia so canh nguoi": lambda K, g, c: c == 0, "5 ca ba": lambda K, g, c: True}
x_num = json.load(open(tep("giau")))["trung lap"]["x"]
Mt = B.M.T.tocsr()


def phieu(h, p, K, g, En):
    S = np.zeros((len(h), B.M.shape[0]))
    S[:, :len(En)] = np.exp(p * (En[h] @ En.T)) * (B.side[None, :] == B.side[h, None])  # cung phia voi nut hoi
    S[np.arange(len(h)), h] = 0
    if K:
        S[S < -np.partition(-S, K - 1, axis=1)[:, K - 1:K]] = 0
    return (Mt @ (S * np.maximum(B.deg, 1.0) ** -g).T).T[:, :N]


def hang(bo, bn, co_ho_so, w, c):
    out = []
    for j, i in enumerate(range(0, len(bo.q), 500)):
        h, t, d = bo.q[i:i + 500].T
        x = torch.as_tensor(bn[j])
        s = w * torch.log(x / (x.sum(1, keepdim=True) + 1e-12) + 1e-6) - c * logdeg
        if co_ho_so:
            s = s + bo.cp[j]
        out.append(rank_true(s, torch.as_tensor(t), [known[(a, e)] - {b} for a, b, e in zip(h, t, d)]).numpy())
    return np.concatenate(out)


def bo_phieu(bo, p, K, g, En):
    return [phieu(bo.q[i:i + 500, 0], p, K, g, En) for i in range(0, len(bo.q), 500)]


q = queries(part["valid"])
A = nua_A(q)
bo = Bo(q[A][np.random.default_rng(0).permutation(A.sum())[:2000]])
En = torch.nn.functional.normalize(bo.m.E.weight.double(), dim=1).detach().numpy()
ket = {}  # (co ho so, p, K, gamma, c, w) -> MRR tren nua A
for p, K, g in product(PS, KS, GS):
    bn = bo_phieu(bo, p, K, g, En)
    for co, c in product((False, True), CS):
        for w in WS if co else (1,):
            ket[co, p, K, g, c, w] = metrics(hang(bo, bn, co, w, c))["MRR"]
    print(f"p {p} K {K} gamma {g}: tot nhat rieng {max(v for k, v in ket.items() if k[1:4] == (p, K, g) and not k[0]):.4f} | cong ho so {max(v for k, v in ket.items() if k[1:4] == (p, K, g) and k[0]):.4f}", flush=True)

bo = Bo(q[~A])
goc = bo.hang(x_num)
print(f"\nnua B, vong 1 num may: {fmt(goc)}", flush=True)
for ten, dk in BAN.items():
    for co in (False, True):
        k = max((k for k in ket if k[0] == co and dk(k[2], k[3], k[4])), key=ket.get)
        r = hang(bo, bo_phieu(bo, *k[1:4], En), co, k[5], k[4])
        diff = 1 / r - 1 / goc
        lo, hi = np.percentile([np.random.default_rng(i).choice(diff, len(diff)).mean() for i in range(1000)], [2.5, 97.5])
        print(f"{ten}, {'cong ho so' if co else 'rieng'}: p {k[1]} K {k[2]} gamma {k[3]} c {k[4]} w {k[5]} | A {ket[k]:.4f} | B {fmt(r)} | hieu {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
