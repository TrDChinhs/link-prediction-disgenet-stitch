"""
Phan tich loi theo "do noi tieng" (bac = so canh benh-gen trong train) cua nut hoi va cua dap an, tren TEST.
So: phieu cau mot minh (bat_ngo, bo num do_num) va ban tot nhat (hoc chung 1024 + phieu, log 1).
Them cot "khong cau": ti le cau hoi ma dap an khong nhan phieu nao (khong co cau 3 buoc) -> phieu bat luc.
Chi doc thu hang da luu, khong chon gi tren test.

Chay:  PYTHONPATH=Code python DisGeNET/thu_nghiem/phan_tich_bac.py   (CPU, can ket_qua_kaggle_chung/hang_tron_chung1024_w1.npz)
"""

import os

import numpy as np

import bat_ngo as B
from dem_duong import metrics, part
from ho_so import queries
from truy_vet import HERE

CFG = (0.75, 0.65, 1, 0.65)
BINS = [(0, 0), (1, 2), (3, 5), (6, 20), (21, 100), (101, 10**9)]

q = queries(part["test"])
h, t, d = q.T
best = np.load(os.path.join(HERE, "ket_qua_kaggle_chung", "hang_tron_chung1024_w1.npz"))["test"]
vote = B.ranks(part["test"], CFG)
assert len(best) == len(vote) == len(q)
assert abs(metrics(vote)["MRR"] - 0.2743) < 5e-4 and abs(metrics(best)["MRR"] - 0.3193) < 5e-4  # khop so da bao

W = B.weights(*CFG)
no_bridge = np.concatenate([np.asarray((B.M[h[i:i + 512]] @ W)[np.arange(len(h[i:i + 512])), t[i:i + 512]]).ravel() == 0
                            for i in range(0, len(h), 512)])
deg = B.deg[:len(B.side)]


def table(name, node):
    print(f"\n== theo bac cua {name} (test, 2 chieu) ==")
    print(f"{'bac':>9} {'so cau':>7} {'ti le':>6} | {'phieu MRR':>9} {'tot nhat MRR':>12} {'H@10':>6} | {'khong cau':>9}")
    for lo, hi in BINS:
        s = (deg[node] >= lo) & (deg[node] <= hi)
        if s.sum() == 0:
            continue
        mb = metrics(best[s])
        print(f"{lo:>4}-{hi if hi < 10**9 else '':<4} {s.sum():>7} {s.mean():>6.1%} | {metrics(vote[s])['MRR']:>9.4f} "
              f"{mb['MRR']:>12.4f} {mb['Hit@10']:>6.3f} | {no_bridge[s].mean():>9.1%}")


if __name__ == "__main__":
    print(f"tong: phieu MRR {metrics(vote)['MRR']:.4f} | tot nhat MRR {metrics(best)['MRR']:.4f} | khong cau {no_bridge.mean():.1%}")
    for dd, nm in [(0, "benh -> gen"), (1, "gen -> benh")]:
        s = d == dd
        print(f"  chieu {nm}: phieu {metrics(vote[s])['MRR']:.4f} | tot nhat {metrics(best[s])['MRR']:.4f} | khong cau {no_bridge[s].mean():.1%}")
    table("DAP AN", t)
    table("NUT HOI", h)
    for dd, nm in [(0, "gen (chieu benh -> gen)"), (1, "benh (chieu gen -> benh)")]:
        s = d == dd
        print(f"\n-- dap an la {nm} --")
        for lo, hi in BINS:
            x = s & (deg[t] >= lo) & (deg[t] <= hi)
            if x.sum():
                print(f"  bac {lo}-{hi if hi < 10**9 else ''}: {x.sum():>6} cau | phieu {metrics(vote[x])['MRR']:.4f} | tot nhat {metrics(best[x])['MRR']:.4f} | khong cau {no_bridge[x].mean():.1%}")
