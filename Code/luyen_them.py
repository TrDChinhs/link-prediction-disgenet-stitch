"""
De luyen them cho giam khao cay (top 100 - rong_top3.py; cay da do: 255 la, toi da 3000 cay, kien nhan 50; tieu chi cu + doc lap + giong dap an da biet): 20% train bi giau (phan 0, 1 - dem_duong.GIAU),
6 ho so hoc lai tren 80% con lai (Colab, giau_colab.ipynb -> ket_qua_colab_giau/). Cau hoi tu canh bi giau = "valid thu 2".
Tieu chi cua de giau tinh trong "the gioi 80%" (do thi, phieu, bac, ho so deu khong thay phan giau);
valid/test dung tieu chi da luu (the gioi day du) - khong tinh lai o day.
Kiem tren valid: cay hoc nua A valid (+/- de giau) hoac CHI de giau (chi nhan train, nhu BGF), cham nua B. Chia theo nut dap an: bo cau giau co dap an la nut dap an cua B.

Chay (tu link_prediction, BO mac dinh DisGeNET):  GIAU=0,1 python Code/luyen_them.py        -> trich (ket_qua/gk2_giau.npz, gk3_giau.npz), so tren valid
                       GIAU=0,1 python Code/luyen_them.py test   -> cay hoc ca valid + de giau, cham test 1 lan
"""

import os
import sys

import numpy as np

import dem_duong as D
assert D.TAG == "_giau01", "chay voi GIAU=0,1 (de giau phai tinh trong the gioi 80%)"
import giam_khao2 as G
G.K = 100  # rong_top3.py: top 100 tot nhat tren valid
import giam_khao_cay2 as C
from dem_duong import metrics, part
from ho_so import queries

for n in ("valid", "test"):  # tinh lai o day se dung the gioi 80% -> sai
    assert all(os.path.exists(os.path.join(C.HERE, "ket_qua", f"{p}_{n}_k{G.K}.npz")) for p in ("gk2", "gk3", "gk4")), f"thieu dac trung {n} da luu"
GD = "../ket_qua_colab_giau/"
G.SEEDS = [GD + f"ho_so_chung1024_reg0.3_w1.0_s{s}_giau01.pt" for s in (0, 1, 2)]
C.DOC_LAP = [GD + f"ho_so_{k}_giau01.pt" for k in ("complex256", "cp128", "distmult128")]
KW = dict(max_iter=3000, max_leaf_nodes=255, n_iter_no_change=50)  # do_cay.py, rong_top2.py

fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
_, Zv, lv, rv = C.features("valid", giong=True)
_, Zg, lg, rg = C.features("giau", giong=True)
print(f"\nde giau {len(lg)} cau (valid {len(lv)}); cong thuc cu: de giau {fmt(rg)} | valid {fmt(rv)} (gan nhau = de giau giong valid)")

qv, qg = queries(part["valid"]), queries(part["giau"])
rng = np.random.default_rng(0)
nodes = np.unique(qv[:, 1]); pick = set(nodes[rng.random(len(nodes)) < 0.5])  # = do_cay.py
Z, L, R = np.concatenate([Zv, Zg]), np.r_[lv, lg], np.r_[rv, rg]
nv = len(lv)
for sname, A in {"theo nut dap an": np.array([t in pick for t in qv[:, 1]]),
                 "theo cau": np.random.default_rng(0).random(len(qv)) < 0.5}.items():
    B = np.r_[~A, np.zeros(len(lg), bool)]
    bad = set(qv[~A, 1]) if sname == "theo nut dap an" else set()
    extra = np.array([t not in bad for t in qg[:, 1]])
    r0, n0 = C.tree(Z, L, R, np.r_[A, np.zeros(len(lg), bool)], B, **KW)
    r1, n1 = C.tree(Z, L, R, np.r_[A, extra], B, **KW)
    r2, n2 = C.tree(Z, L, R, np.r_[np.zeros(nv, bool), extra], B, **KW)  # chi nhan train (nhu BGF): khong dung nhan valid
    print(f"[{sname}] nua B: nua A {fmt(r0)} ({n0} cay) | nua A + {extra.sum()} cau giau {fmt(r1)} ({n1} cay) | chi de giau {fmt(r2)} ({n2} cay)", flush=True)

if "test" in sys.argv:
    _, Zt, lt, rt = C.features("test", giong=True)
    Z, L, R = np.concatenate([Zv, Zg, Zt]), np.r_[lv, lg, lt], np.r_[rv, rg, rt]
    A = np.r_[np.ones(nv + len(lg), bool), np.zeros(len(lt), bool)]
    r, n = C.tree(Z, L, R, A, ~A, **KW)
    r2, n2 = C.tree(Z, L, R, np.r_[np.zeros(nv, bool), np.ones(len(lg), bool), np.zeros(len(lt), bool)], ~A, **KW)
    print(f"TEST cay chi hoc de giau (chi nhan train, so cong bang voi BGF): {fmt(r2)} ({n2} cay)")
    r3, n3 = C.tree(Z, L, R, np.r_[np.ones(nv, bool), np.zeros(len(lg) + len(lt), bool)], ~A, **KW)
    print(f"TEST cay chi hoc valid (dung nhan valid): {fmt(r3)} ({n3} cay) | top 50 truoc day: 0.4495")
    print(f"TEST cay hoc valid + de giau: {fmt(r)} ({n} cay)\nBioGraphFusion test: MRR 0.429  H@1 0.377  H@10 0.529")
