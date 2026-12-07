"""Noi danh sach cho giam khao cay: top 50 / 100 / 200 (cung tieu chi giam_khao_cay2 + giong dap an da biet, cay da do).
Trich 1 lan o top 200 roi cat dau (top K la phan dau cua top 200); log hang trong top K cua ho so doc lap tinh lai sau khi cat.
Chi valid: hoc nua A, cham nua B, chia theo nut dap an (= do_cay.py) va theo cau. Khong dung test.

Chay (tu link_prediction):  PYTHONPATH=Code python DisGeNET/thu_nghiem/rong_top.py
"""
import numpy as np

import giam_khao2 as G
G.K = 200
import giam_khao_cay2 as C
from dem_duong import metrics, part
from ho_so import queries

fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
_, Z, lab, r1 = C.features("valid", giong=True)
o = len(C.KEEP)  # cot: cu | 3 diem doc lap, 3 log hang, cau | 5 giong


def cut(k):
    z = Z[:, :k].copy()
    sd = z[:, :, o:o + 3]
    z[:, :, o + 3:o + 6] = np.log1p((-sd).argsort(1, kind="stable").argsort(1))
    return z, np.where(lab < k, lab, -1)


z50, l50 = cut(50)
G.K = 50
ref = C.features("valid", giong=True)[1]
assert (l50 == G.extract("valid")[1]).all() and (np.abs(z50 - ref) > 1e-4).mean() < 1e-4, "cat top 200 -> 50 khac tieu chi top 50 da luu"  # le: diem bang nhau doi cho hang
del ref
print(f"\nvalid {len(lab)} cau; dap an trong top 50 / 100 / 200: " + " / ".join(f"{((lab >= 0) & (lab < k)).mean():.3f}" for k in (50, 100, 200)))

q = queries(part["valid"])
nodes = np.unique(q[:, 1]); pick = set(nodes[np.random.default_rng(0).random(len(nodes)) < 0.5])  # = do_cay.py
for sname, A in {"theo nut dap an": np.array([t in pick for t in q[:, 1]]),
                 "theo cau": np.random.default_rng(0).random(len(q)) < 0.5}.items():
    for k in (50, 100, 200):
        z, l = {50: (z50, l50), 200: (Z, lab)}.get(k) or cut(k)  # top 200: log hang da luu dung la hang trong top 200
        r, n = C.tree(z, l, r1, A, ~A, max_iter=3000, max_leaf_nodes=255)
        print(f"[{sname}] top {k:3d} nua B: {fmt(r)} ({n} cay)", flush=True)
