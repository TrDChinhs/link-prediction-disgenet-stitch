"""Tiep rong_top.py: top 200 tut vi cay hoc kem (1 dap an / 199 nhieu, dung som)? Thu: bot ung vien nhieu khi hoc (head/neg cua
giam_khao_cay2.tree) + kien nhan hon (n_iter_no_change). Chi valid, nua B, chia theo nut dap an; bo tot nhat kiem lai theo cau.

Chay (tu link_prediction):  PYTHONPATH=Code python DisGeNET/thu_nghiem/rong_top2.py   (can cache top 200 cua rong_top.py)
"""
import time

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
A_nut = np.array([t in pick for t in q[:, 1]])
A_cau = np.random.default_rng(0).random(len(q)) < 0.5
KW = dict(max_iter=3000, max_leaf_nodes=255)
GRID = [(50, dict(n_iter_no_change=50)),  # top 50 cu: nut B 0.4276
        (100, dict(head=50, neg=50)),  # top 100 cu: nut B 0.4311
        (100, dict(head=50, neg=50, n_iter_no_change=50)),
        (200, dict(head=50, neg=50)),  # top 200 cu: nut B 0.4029
        (200, dict(head=50, neg=50, n_iter_no_change=50)),
        (200, dict(head=0, neg=49, n_iter_no_change=50)),
        (200, dict(head=50, neg=20, n_iter_no_change=50))]
data, best = {k: cut(k) if k < 200 else (Z, lab) for k in (50, 100, 200)}, (-1, None)
for k, kw in GRID:
    t0 = time.time()
    r, n = C.tree(data[k][0], data[k][1], r1, A_nut, ~A_nut, **KW, **kw)
    best = max(best, (metrics(r)["MRR"], GRID.index((k, kw))))
    print(f"top {k:3d} {str(kw):55s} nut dap an B: {fmt(r)} ({n} cay, {time.time() - t0:.0f} s)", flush=True)
k, kw = GRID[best[1]]
r, n = C.tree(data[k][0], data[k][1], r1, A_cau, ~A_cau, **KW, **kw)
print(f"CHON top {k} {kw}: theo cau B {fmt(r)} ({n} cay) | top 50 cu theo cau B 0.4312, top 100 cu 0.4373")
