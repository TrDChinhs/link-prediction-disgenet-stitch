"""
Nut chinh do tin ho so cho dong "Our": diem cuoi = diem giam khao + mu x cot ho so (ca hai chuan hoa trong tung cau).
Giam khao da luu (our_xep_hang.py test) chi hoc canh giau; chon (cot, mu) tren nua A valid, bao cao nua B. Khong cham test.
Qua: nua B tang >= +0.003 MRR va khoang tin cay 95% cua hieu khong chua 0.

Chay (tu link_prediction):  GIAU=0 PYTHONPATH=Code python DisGeNET/thu_nghiem/nut_tin.py   (CPU, can ket_qua/giam_khao_our_giau0_s*.txt)
"""

import os

import lightgbm as lgb
import numpy as np

import dem_duong as D
assert D.TAG == "_giau0", "chay voi GIAU=0"
import giam_khao2 as G
G.K = 100
import giam_khao_cay2 as C
from dem_duong import metrics
from truy_vet import HERE

COT = {"o nho 3 seed": 0, "phieu": 1, "diem cu": 12, "complex256": 13, "cp128": 14, "distmult128": 15}  # thu tu nhu do_lech.TEN
MU = (-0.5, -0.2, 0, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2)
fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def ranks(S, lab, r1):
    r, ok = r1.astype(float).copy(), lab >= 0
    st = S[ok][np.arange(ok.sum()), lab[ok]][:, None]
    r[ok] = 1 + (S[ok] > st).sum(1) + 0.5 * ((S[ok] == st).sum(1) - 1)
    return r


_, Zv, lv, rv = C.features("valid", giong=True)
A = np.random.default_rng(0).random(len(lv)) < 0.5  # = our_xep_hang: nua B = ~A
B = ~A
S = sum(lgb.Booster(model_str=open(os.path.join(HERE, "ket_qua", f"giam_khao_our{D.TAG}_s{s}.txt")).read()).predict(Zv.reshape(-1, Zv.shape[2])).reshape(Zv.shape[:2]) for s in range(3))
goc = ranks(S, lv, rv)
assert abs(metrics(goc)["MRR"] - 0.3903) < 2e-3, "giam khao da luu khac ket qua da bao"
Sz = z(S)
print(f"khong nut (mu 0): A {metrics(goc[A])['MRR']:.4f} | B {fmt(goc[B])}")
print(f"{'cot':14s} " + " ".join(f"{m:>7}" for m in MU) + "   (MRR nua A)", flush=True)
res = {}
for t, j in COT.items():
    zc = z(Zv[:, :, j])
    for m in MU:
        res[t, m] = ranks(Sz + m * zc, lv, rv)
    print(f"{t:14s} " + " ".join(f"{metrics(res[t, m][A])['MRR']:.4f} " for m in MU), flush=True)
best = max(res, key=lambda k: metrics(res[k][A])["MRR"])
print(f"\nchon tren A: {best[0]}, mu {best[1]} | A {metrics(res[best][A])['MRR']:.4f} | B {fmt(res[best][B])}")
diff = 1 / res[best][B] - 1 / goc[B]
boot = [np.random.default_rng(i).choice(diff, len(diff)).mean() for i in range(1000)]
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"hieu nua B: {diff.mean():+.4f} KTC 95% [{lo:+.4f}, {hi:+.4f}] -> {'QUA' if diff.mean() >= 0.003 and lo > 0 else 'KHONG QUA'}")
