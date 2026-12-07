"""
Tron phieu cau + ho so CO TINH DO NOI TIENG cua ung vien (phan_tich_bac.py: ho so thien vi nut nhieu canh,
lam chim dap an it canh ma phieu tim ra).
  diem = log softmax(ho so) + (w + wr * [bac ung vien <= 20]) * log(phieu + 1e-6) - c * log(bac ung vien + 1)
w: trong so phieu chung; wr: tin phieu them cho ung vien it canh; c: tru diem nut noi tieng.
Bac = so canh benh-gen trong train cua UNG VIEN (khong nhin dap an). Chon (w, wr, c) tren VALID, cham test 1 lan.
(w 1, wr 0, c 0) = tron log 1 cu (hoc chung 1024: valid 0.3283 test 0.3193).

Chay:  PYTHONPATH=Code python DisGeNET/thu_nghiem/tron_bac.py [file_ho_so.pt ...]   (mac dinh ../ket_qua_kaggle_chung/ho_so_chung1024_reg0.3_w1.0.pt)
"""

import itertools
import sys

import numpy as np
import torch

from bat_ngo import M, deg, weights
from dem_duong import N, known, metrics, part, rank_true
from ho_so import NR, load, queries

W = weights(0.75, 0.65, 1, 0.65)
ms = [load(f) for f in sys.argv[1:] or ["../ket_qua_kaggle_chung/ho_so_chung1024_reg0.3_w1.0.pt"]]
GRID = list(itertools.product([0.5, 1, 1.5, 2], [0, 0.5, 1, 2, 3], [0, 0.1, 0.2, 0.3, 0.5]))  # (w, wr, c)
BASE = (1, 0, 0)
d_c = torch.as_tensor(deg[:N])
rare, logdeg = (d_c <= 20).double(), torch.log(d_c + 1)


@torch.no_grad()
def ranks_all(pairs, grid, batch=500):
    q = queries(pairs)
    out = {g: [] for g in grid}
    for i in range(0, len(q), batch):
        h, t, d = q[i:i + batch].T
        cp = torch.log_softmax(sum(torch.log_softmax(m(torch.as_tensor(h), torch.as_tensor(d * NR))[0].double(), 1) for m in ms) / len(ms), 1)
        bn = torch.as_tensor((M[h] @ W)[:, :N].toarray())
        lb = torch.log(bn / (bn.sum(1, keepdim=True) + 1e-12) + 1e-6)
        filt = [known[(a, c)] - {b} for a, b, c in zip(h, t, d)]
        for w, wr, c in grid:
            out[(w, wr, c)].append(rank_true(cp + (w + wr * rare) * lb - c * logdeg, torch.as_tensor(t), filt).numpy())
    return {g: np.concatenate(r) for g, r in out.items()}


if __name__ == "__main__":
    fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
    v = ranks_all(part["valid"], GRID)
    for g in sorted(v, key=lambda g: -metrics(v[g])["MRR"])[:10]:
        print(f"valid (w, wr, c) {g}: {fmt(v[g])}", flush=True)
    best = max(v, key=lambda g: metrics(v[g])["MRR"])
    t = ranks_all(part["test"], [BASE, best])
    tq = queries(part["test"])
    rare_ans = deg[tq[:, 1]] <= 20
    for name, g in [("cu (log 1)", BASE), (f"CHON {best}", best)]:
        print(f"{name:24s} valid {fmt(v[g])} | test {fmt(t[g])} | test dap an bac<=20 MRR {metrics(t[g][rare_ans])['MRR']:.4f}")
    if len(ms) == 1 and sys.argv[1:] == []:
        assert abs(metrics(v[BASE])["MRR"] - 0.3283) < 5e-4 and abs(metrics(t[BASE])["MRR"] - 0.3193) < 5e-4  # khop so cu
    print("BioGraphFusion test: MRR 0.429  H@1 0.377  H@10 0.529")
