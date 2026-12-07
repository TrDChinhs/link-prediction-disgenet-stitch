"""Tiep rong_top2.py: thu hep danh sach cho cay - top 10 / 20 / 30 / 40 (so voi 50, 100). Cay da do + kien nhan 50 (rong_top2).
Dap an ngoai top K giu hang vong 1. Chi valid, nua B, 2 cach chia (= do_cay.py). Khong dung test.

Chay (tu link_prediction):  PYTHONPATH=Code python DisGeNET/thu_nghiem/rong_top3.py   (can cache top 200 cua rong_top.py)
"""
import sys

import numpy as np

import giam_khao2 as G
G.K = 200
import giam_khao_cay2 as C
from dem_duong import metrics, part
from ho_so import queries

fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
_, Z, lab, r1 = C.features("valid", giong=True)
o = len(C.KEEP)


def cut(k):  # = rong_top.py
    z = Z[:, :k].copy()
    z[:, :, o + 3:o + 6] = np.log1p((-z[:, :, o:o + 3]).argsort(1, kind="stable").argsort(1))
    return z, np.where(lab < k, lab, -1)


q = queries(part["valid"])
nodes = np.unique(q[:, 1]); pick = set(nodes[np.random.default_rng(0).random(len(nodes)) < 0.5])  # = do_cay.py
print(f"vong 1 (khong cay): {fmt(r1)}")
for sname, A in {"theo nut dap an": np.array([t in pick for t in q[:, 1]]),
                 "theo cau": np.random.default_rng(0).random(len(q)) < 0.5}.items():
    print(f"[{sname}] vong 1 nua B: {fmt(r1[~A])}")
    for k in [int(x) for x in sys.argv[1:]] or (10, 20, 30, 40, 50, 100):  # python rong_top3.py 100 110
        z, l = cut(k)
        r, n = C.tree(z, l, r1, A, ~A, max_iter=3000, max_leaf_nodes=255, n_iter_no_change=50)
        print(f"[{sname}] top {k:3d} (dap an trong top {(l[~A] >= 0).mean():.3f}) nua B: {fmt(r)} ({n} cay)", flush=True)
