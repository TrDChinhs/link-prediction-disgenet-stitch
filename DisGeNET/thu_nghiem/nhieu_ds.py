"""
Nhieu danh sach ung vien cho vong 2: thay vi 100 cho theo 1 diem chung, danh sach chung lay 100 - k cho, danh sach phu lay k cho (chi tinh ung vien chua co).
Chi can dap an CO MAT trong 100 cho, vong 2 xep lai sau. Chi dung do thi. Chon tren nua A valid, bao cao nua B. Khong cham test.

Chay (tu link_prediction):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/nhieu_ds.py A          (thu cac danh sach, nua A)
                            ... nhieu_ds.py B ten k [ten k ...]   (cham 1 cau hinh da chon, nua B)
"""

import json
import os
import sys

import numpy as np
import torch

import bat_ngo as B
from dem_duong import N, known, part
from ho_so import queries
from num_hoc import Bo, logdeg, nua_A, tep
from truy_vet import HERE

alpha, beta, dem, gamma, c, w = json.load(open(tep("giau")))["trung lap"]["x"]
Wt = B.weights(alpha, beta, dem, gamma)
SAU, MAX_K = 1000, 50  # giu 1000 ung vien dau moi danh sach (du de lap 100 cho sau khi bo trung)
deg = B.deg[:N]
log_d = np.log(np.maximum(deg, 1.0))


def diem(q):  # ten danh sach -> ham (lo cau) -> diem B x N, cao la tot
    bo = Bo(q)
    for j, i in enumerate(range(0, len(q), 500)):
        h = q[i:i + 500, 0]
        V = np.asarray((B.M[h] @ Wt)[:, :N].todense())
        lv = np.log(V / (V.sum(1, keepdims=True) + 1e-12) + 1e-6)
        cp = bo.cp[j].numpy()
        x = B.M[h].toarray().astype(np.float64)
        for _ in range(4):  # di ngau nhien: moi buoc chia deu theo so canh, de nut dong khong lan at
            x = np.asarray(B.M.T @ (x / np.maximum(B.deg, 1.0)).T).T
        dai = np.log(x[:, :N] + 1e-12) - beta * log_d
        hiem = lambda hi: np.where((deg >= 1) & (deg <= hi), lv, -np.inf)
        yield h, {
            "chung": cp + w * lv - c * logdeg.numpy(),
            "phieu": lv,
            "phieu_hiem20": hiem(20),
            "phieu_hiem5": hiem(5),
            "ti_le": np.where(V > 0, lv - log_d, -np.inf),  # goc nhin ung vien: phieu tinh tren so canh cua no
            "ho_so": cp,
            "dai_5_buoc": dai,
        }


def top(q):
    T = {}
    d = 0
    for h, D in diem(q):
        for ten, s in D.items():
            s = np.where(np.isfinite(s), s, -1e18)
            s[:, deg == 0] = -1e18  # nut khong co canh: khong co gi de dua vao
            s[np.arange(len(h))[:, None].repeat(1, 1), h[:, None]] = -1e18
            for i, x in enumerate(h):
                a, e, tt = x, q[d + i, 2], q[d + i, 1]
                s[i, list(known[(a, e)] - {tt})] = -1e18
            cung = np.where(q[d:d + len(h), 2][:, None] == B.side[None, :N], -1e18, 0.0)  # chieu 0 hoi gen (phia 1), chieu 1 hoi benh (phia 0); khong dung B.side[h]: nut hoi 0 canh khong biet phia
            T.setdefault(ten, []).append(np.argsort(-(s + cung), 1)[:, :SAU])
        d += len(h)
        print(f"{d}/{len(q)}", end="\r", flush=True)
    return {k: np.concatenate(v) for k, v in T.items()}


def trung(T, q, cfg):  # cfg: [(ten, k), ...]; tra ve mang True neu dap an co mat
    k_chung = 100 - sum(k for _, k in cfg)
    out = np.zeros(len(q), bool)
    for i, t in enumerate(q[:, 1]):
        chon = set(T["chung"][i, :k_chung].tolist())
        for ten, k in cfg:
            them = 0
            for x in T[ten][i].tolist():
                if x not in chon:
                    chon.add(x)
                    them += 1
                    if them == k:
                        break
        out[i] = t in chon
    return out


def ci(a, b):
    d = a.astype(float) - b
    lo, hi = np.percentile([np.random.default_rng(i).choice(d, len(d)).mean() for i in range(1000)], [2.5, 97.5])
    return f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"


NHOM = ((1, 5), (6, 20), (21, 100), (101, 10**9))


def theo_nhom(r, q):
    dt = B.deg[q[:, 1]]
    return " ".join(f"{a}-{b if b < 10**9 else ''}: {r[(dt >= a) & (dt <= b)].mean():.3f}" for a, b in NHOM)


def lay(nua):
    q = queries(part["valid"])
    A = nua_A(q)
    return q[A][np.random.default_rng(0).permutation(A.sum())[:4000]] if nua == "A" else q[~A]


if __name__ == "__main__":
    nua = sys.argv[1]
    q = lay(nua)
    T = top(q)
    goc = trung(T, q, [])
    # tu kiem tra: bo phu = danh sach chung lay du 100 cho, va khong co dap an da biet nao trong danh sach
    h0, t0, d0 = q[0]
    assert not (set(T["chung"][0, :100].tolist()) & (known[(h0, d0)] - {t0}))
    print(f"\n{nua} {len(q)} cau | chi danh sach chung: top100 {goc.mean():.4f} | {theo_nhom(goc, q)}", flush=True)
    if nua == "A":
        for ten in T:
            if ten != "chung":
                for k in (5, 10, 20, 30, 50):
                    r = trung(T, q, [(ten, k)])
                    print(f"{ten:14s} k {k:2d}: top100 {r.mean():.4f} | hieu {ci(r, goc)} | {theo_nhom(r, q)}", flush=True)
    else:
        a = sys.argv[2:]
        cfg = [(a[i], int(a[i + 1])) for i in range(0, len(a), 2)]
        r = trung(T, q, cfg)
        print(f"{cfg}: top100 {r.mean():.4f} | hieu {ci(r, goc)} | {theo_nhom(r, q)}", flush=True)
