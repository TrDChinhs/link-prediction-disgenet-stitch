"""
Bac 1: de may tu tim cac num cua vong 1 thay vi chinh tay, ho so 256 giu nguyen (ban gon, gon.py).
Diem = ho so + w x log phieu(alpha, beta, dem, gamma) - c x log(bac + 1). Do thang MRR (khong qua CE), Powell co chan.
Tim tren 2 nguon: canh giau (the gioi giau, dung luat "chi hoc train") va nua A valid (the gioi that). Bao cao tren nua B valid. Khong cham test.
Moi nguon tim tu 2 diem dau: trung lap (khong chinh tay) va num hien tai.

Chay (tu link_prediction, BO chon bo du lieu):
  GIAU=0 PYTHONPATH=Code python DisGeNET/thu_nghiem/num_hoc.py tim   (tim tren canh giau)
  PYTHONPATH=Code python DisGeNET/thu_nghiem/num_hoc.py tim          (tim tren nua A valid)
  PYTHONPATH=Code python DisGeNET/thu_nghiem/num_hoc.py cham         (so tren nua B valid)
"""

import json
import os
import sys
import time

import numpy as np
import torch
from scipy.optimize import minimize

import bat_ngo as B
from dem_duong import N, TAG, known, metrics, part
from ho_so import NR, load, queries
from truy_vet import HERE, rank_true

SO_CAU, SO_LAN = 2000, 200
TEN = ("alpha", "beta", "dem", "gamma", "c", "w")
CHAN = [(0, 1.5), (0, 1.5), (0.01, 10), (0, 1.5), (0, 1), (0, 3)]
TAY, TRUNG_LAP = (0.75, 0.65, 1, 0.65, 0.2, 1), (0, 0, 1, 0, 0, 1)
logdeg = torch.log(torch.as_tensor(B.deg[:N]).double() + 1)
fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
tep = lambda nguon: os.path.join(HERE, "ket_qua", f"num_hoc_{nguon}.json")


class Bo:  # cac cau hoi co dinh, diem ho so tinh san de moi lan thu chi tinh lai phieu
    def __init__(self, q, ten=f"../ket_qua_gon/ho_so_chung256_reg0.2_w1.0_s0{TAG}.pt"):
        m = load(ten)
        self.q, self.m = q, m
        with torch.no_grad():
            self.cp = [torch.log_softmax(m(torch.as_tensor(q[i:i + 500, 0]), torch.as_tensor(q[i:i + 500, 2] * NR))[0].double(), 1) for i in range(0, len(q), 500)]

    def hang(self, x):
        alpha, beta, dem, gamma, c, w = x
        Wt = B.weights(alpha, beta, dem, gamma)
        B._cg.clear()  # moi gamma mot ma tran: khong xoa thi het RAM
        out = []
        for j, i in enumerate(range(0, len(self.q), 500)):
            h, t, d = self.q[i:i + 500].T
            bn = torch.as_tensor((B.M[h] @ Wt)[:, :N].toarray())
            s = self.cp[j] + w * torch.log(bn / (bn.sum(1, keepdim=True) + 1e-12) + 1e-6) - c * logdeg
            out.append(rank_true(s, torch.as_tensor(t), [known[(a, e)] - {b} for a, b, e in zip(h, t, d)]).numpy())
        return np.concatenate(out)


def nua_A(q):
    return np.random.default_rng(0).random(len(q)) < 0.5  # = our_xep_hang: nua B = ~A


def tim():
    if TAG:
        assert TAG == "_giau0", "chay voi GIAU=0"
        nguon, q = "giau", queries(part["giau"])
    else:
        nguon, q = "valid_A", queries(part["valid"])
        q = q[nua_A(q)]
    q = q[np.random.default_rng(0).permutation(len(q))[:SO_CAU]]
    bo, t0, ket = Bo(q), time.time(), {}
    so = lambda x: metrics(bo.hang(x))["MRR"]
    print(f"{nguon}: {len(q)} cau | num tay {so(TAY):.4f} | trung lap {so(TRUNG_LAP):.4f} ({time.time() - t0:.0f} s/2 lan)", flush=True)
    for ten, dau in (("trung lap", TRUNG_LAP), ("num tay", TAY)):
        r = minimize(lambda x: -so(x), dau, method="Powell", bounds=CHAN, options=dict(maxfev=SO_LAN, xtol=0.01, ftol=1e-4))
        ket[ten] = dict(x=list(map(float, r.x)), mrr=float(-r.fun), nfev=int(r.nfev))
        print(f"  tu {ten}: MRR {-r.fun:.4f} sau {r.nfev} lan | " + " ".join(f"{k} {v:.3f}" for k, v in zip(TEN, r.x)) + f" | {time.time() - t0:.0f} s", flush=True)
    with open(tep(nguon), "w") as f:
        json.dump(ket, f)


def cham():
    assert not TAG, "cham o the gioi that"
    q = queries(part["valid"])
    A = nua_A(q)
    bo = Bo(q)
    tay = bo.hang(TAY)
    print(f"num tay: A {metrics(tay[A])['MRR']:.4f} | B {fmt(tay[~A])} | hang <= 100: {(tay[~A] <= 100).mean():.3f}", flush=True)
    for nguon in ("giau", "valid_A"):
        if not os.path.exists(tep(nguon)):
            continue
        for ten, k in json.load(open(tep(nguon))).items():
            r = bo.hang(k["x"])
            diff = 1 / r[~A] - 1 / tay[~A]
            lo, hi = np.percentile([np.random.default_rng(i).choice(diff, len(diff)).mean() for i in range(1000)], [2.5, 97.5])
            print(f"{nguon} tu {ten}: " + " ".join(f"{a} {v:.2f}" for a, v in zip(TEN, k["x"])) + f"\n  A {metrics(r[A])['MRR']:.4f} | B {fmt(r[~A])} | hang <= 100: {(r[~A] <= 100).mean():.3f} | hieu B {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)


if __name__ == "__main__":
    {"tim": tim, "cham": cham}[sys.argv[1]]()
