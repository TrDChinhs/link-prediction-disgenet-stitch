"""
Hai benh chung gen (hai gen chung benh) co ho so giong nhau hon khong. So cong bang: moi cap (a, b) dem so voi (a, b') voi b' cung loai, cung so canh voi b, khong chung gi voi a; ket qua la ti le cos(a, b) > cos(a, b'), 50% la khong hon gi.
Chia theo ti le chung (Jaccard) vi chung 1 tren 100 khac chung 1 tren 1. Cap chi chung nho canh valid: mo hinh chua thay canh do, xem no co tu doan ra khong. Khong cham test.

Chay (tu link_prediction):  PYTHONPATH=Code python DisGeNET/thu_nghiem/giong_chung.py
"""

import numpy as np
import scipy.sparse as sp

from bat_ngo import M, deg, side
from dem_duong import N, part
from ho_so import load, queries

rng = np.random.default_rng(0)
giu = np.flatnonzero(deg[:N] > 0)
E = load("../ket_qua_gon/ho_so_chung256_reg0.2_w1.0_s0.pt").E.weight.detach().numpy()[giu].astype(np.float64)
En = E / np.linalg.norm(E, axis=1, keepdims=True)
s = side[giu]
d = deg[giu].astype(int)
mat = M[giu][:, giu].tocsr()
mat.data[:] = 1
vt = -np.ones(M.shape[0], int)
vt[giu] = np.arange(len(giu))
q = queries(part["valid"])
u, v = vt[q[:, 0]], vt[q[:, 1]]
ok = (u >= 0) & (v >= 0)
V = sp.csr_matrix((np.ones(ok.sum()), (u[ok], v[ok])), shape=mat.shape)
V.data[:] = 1
Co = (mat @ mat).tocsr()
Moi = (mat @ V + V @ mat).tocsr()  # chung nho mot canh valid
nhom = np.where(d <= 5, d, 5 + np.floor(np.log2(np.maximum(d, 1))).astype(int))  # node nhieu canh gop theo bac log


def cos(a, b):
    return (En[a] * En[b]).sum(1)


def thang(a, b, nut):
    """Ti le cos(a, b) > cos(a, b'), b' cung nhom so canh voi b, khong chung gi voi a."""
    theo = {g: nut[nhom[nut] == g] for g in np.unique(nhom[nut])}
    b2 = np.array([rng.choice(theo[g]) for g in nhom[b]])
    sach = (np.asarray(Co[a, b2]).ravel() == 0) & (a != b2)
    return float((cos(a[sach], b[sach]) > cos(a[sach], b2[sach])).mean()), float(cos(a[sach], b[sach]).mean()), float(cos(a[sach], b2[sach]).mean()), int(sach.sum())


for ben, ten in ((0, "benh"), (1, "gen")):
    nut = np.flatnonzero(s == ben)
    C = Co[nut][:, nut].tocoo()
    m = C.row != C.col
    r, c, x = nut[C.row[m]], nut[C.col[m]], C.data[m]
    jac = x / (d[r] + d[c] - x)
    print(ten, flush=True)
    for lo, hi in ((0, 0.05), (0.05, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 1.01)):
        k = np.flatnonzero((jac > lo) & (jac <= hi))
        k = rng.choice(k, min(len(k), 30000), replace=False)
        print(f"  chung {lo}-{hi}: {len(k)} cap mau | hon doi chung %.3f | cos %.3f so voi %.3f | giu %d" % thang(r[k], c[k], nut), flush=True)
    W = Moi[nut][:, nut].tocoo()
    m = W.row != W.col
    r, c = nut[W.row[m]], nut[W.col[m]]
    chua = np.asarray(Co[r, c]).ravel() == 0
    r, c = r[chua], c[chua]
    k = rng.choice(len(r), min(len(r), 30000), replace=False)
    print("  chi chung nho canh valid: hon doi chung %.3f | cos %.3f so voi %.3f | giu %d" % thang(r[k], c[k], nut), flush=True)
