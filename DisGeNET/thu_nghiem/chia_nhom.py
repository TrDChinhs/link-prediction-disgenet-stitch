"""
Ban chot tren test chia theo nhom cau hoi: chieu hoi, so canh train cua dap an, so canh train cua nut hoi, dap an co lot 500 cho cua vong 1 khong.
Chi doc hang da luu (dem_test_hang.npy, dem_top_test.npz), khong hoc, khong chon gi: so de bao cao (mo hinh manh/yeu o dau).

Chay (tu link_prediction):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/chia_nhom.py
"""

import numpy as np

from dem_duong import N, TAG, part
from dem_loc import R
from ho_so import queries

assert not TAG, "the gioi that"
q = queries(part["test"])
r = np.load(R + "dem_test_hang.npy")
zt = np.load(R + "dem_top_test.npz")
r1, lab = zt["r1"], zt["lab"]
assert len(r) == len(q) == len(r1) and np.isclose((1 / r).mean(), 0.4414, atol=5e-5)
deg = np.bincount(part["train"].ravel(), minlength=N)
BAC = [(0, 0), (1, 1), (2, 5), (6, 20), (21, 100), (101, 10**9)]
LOG = R + "chia_nhom.txt"
out = []


def dong(ten, m):
    out.append(f"{ten:28s} {m.mean():6.1%} cau | MRR {(1 / r[m]).mean():.4f} (vong 1 {(1 / r1[m]).mean():.4f}, {(1 / r[m]).mean() - (1 / r1[m]).mean():+.4f}) "
               f"| H@1 {(r[m] <= 1).mean():.4f} H@10 {(r[m] <= 10).mean():.4f} | lot 500 {(lab[m] >= 0).mean():.3f}")


dong("tat ca", np.ones(len(q), bool))
for d, ten in ((0, "benh -> gen"), (1, "gen -> benh")):
    dong(ten, q[:, 2] == d)
for nhom, x in (("dap an", deg[q[:, 1]]), ("nut hoi", deg[q[:, 0]])):
    out.append(f"-- theo so canh train cua {nhom}")
    for a, b in BAC:
        dong(f"{nhom} {a}-{b if b < 10**9 else '...'} canh", (x >= a) & (x <= b))
out.append("-- dap an co trong 500 ung vien cua vong 1 khong")
dong("co (giam khao thay duoc)", lab >= 0)
dong("khong (tran cua vong 2)", lab < 0)
print("\n".join(out))
open(LOG, "w", encoding="utf-8").write("\n".join(out) + "\n")
