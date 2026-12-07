"""Do tham so giam khao cay (giam_khao_cay2: tieu chi cu + moi). Chi valid: hoc nua A, bao cao nua B, chia theo NUT DAP AN.
Bo tot nhat kiem lai tren chia theo cau. Khong dung test."""
import time

import numpy as np

import giam_khao_cay2 as C
from dem_duong import metrics, part
from ho_so import queries

_, Z, lab, r1 = C.features("valid")
q = queries(part["valid"])
rng = np.random.default_rng(0)
nodes = np.unique(q[:, 1]); pick = set(nodes[rng.random(len(nodes)) < 0.5])
A_nut = np.array([t in pick for t in q[:, 1]])
A_cau = np.random.default_rng(0).random(len(q)) < 0.5  # cung cach chia voi giam_khao_cay2
GRID = [dict(),  # = giam_khao_cay2 (nua B theo nut dap an 0.3669)
        dict(max_iter=2000),
        dict(max_iter=2000, learning_rate=0.1),
        dict(max_iter=2000, max_leaf_nodes=63),
        dict(max_iter=2000, learning_rate=0.1, max_leaf_nodes=63),
        dict(max_iter=2000, l2_regularization=1.0),
        dict(max_iter=2000, learning_rate=0.1, max_leaf_nodes=127, min_samples_leaf=100),
        # vong 2: nhieu la + hoc cham tot nhat o vong 1 -> di tiep huong do
        dict(max_iter=3000, max_leaf_nodes=127),
        dict(max_iter=3000, max_leaf_nodes=255),
        dict(max_iter=3000, max_leaf_nodes=63, l2_regularization=1.0),
        dict(max_iter=3000, max_leaf_nodes=127, min_samples_leaf=100),
        dict(max_iter=4000, learning_rate=0.03, max_leaf_nodes=127)]
best = (-1, None)
for kw in GRID:
    t0 = time.time()
    r, n = C.tree(Z, lab, r1, A_nut, ~A_nut, **kw)
    m = metrics(r)
    best = max(best, (m["MRR"], GRID.index(kw)))
    print(f"{str(kw):95s} nut dap an B: MRR {m['MRR']:.4f} H@1 {m['Hit@1']:.4f} H@10 {m['Hit@10']:.4f} ({n} cay, {time.time() - t0:.0f} s)", flush=True)
kw = GRID[best[1]]
r, n = C.tree(Z, lab, r1, A_cau, ~A_cau, **kw)
print(f"CHON {kw}: theo cau B MRR {metrics(r)['MRR']:.4f} ({n} cay) | mac dinh theo cau B 0.3623")
