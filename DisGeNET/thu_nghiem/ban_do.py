"""
Nen ho so 256 chieu xuong 2D, 3D (t-SNE) de xem co cum khong; ban ngau nhien cung hinh dang qua cung phuong phap de so cong bang.
t-SNE co the ve ra cum gia nen do them ngay trong khong gian goc: silhouette, hang xom gan nhat co chung hang xom tren do thi khong. Ghi ket_qua/ban_do.json cho DisGeNET/demo/ban_do_ho_so.html.

Chay (tu link_prediction):  PYTHONPATH=Code python DisGeNET/thu_nghiem/ban_do.py
"""

import json
import os
import time

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import silhouette_score

from bat_ngo import M, deg, side
from dem_duong import N
from ho_so import load
from truy_vet import HERE

rng = np.random.default_rng(0)
giu = np.flatnonzero(deg[:N] > 0)  # node khong co canh trong train: ho so chi la so khoi tao, khong co gi de ve
E = load("../ket_qua_gon/ho_so_chung256_reg0.2_w1.0_s0.pt").E.weight.detach().numpy()[giu].astype(np.float64)
R = rng.standard_normal(E.shape)
mat = M[giu][:, giu].tocsr()
s = side[giu]
chuan = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
En, Rn = chuan(E), chuan(R)
Co2 = (mat @ mat).tocsr()  # Co2[a, b] > 0: a, b co chung hang xom tren do thi


def hang_xom_chung(X):
    co = tong = 0
    for i in rng.choice(len(X), 3000, replace=False):
        c = X @ X[i] * (s == s[i])
        c[i] = -2
        co += np.isin(np.argpartition(-c, 10)[:10], Co2[i].indices).sum()
        tong += 10
    return co / tong


def nen(X, n):
    t0 = time.time()
    z = TSNE(n, metric="cosine", init="pca", perplexity=30, random_state=0, n_jobs=-1).fit_transform(PCA(50, random_state=0).fit_transform(X))
    print(f"t-SNE {n}D: {time.time() - t0:.0f} s", flush=True)
    return z


idx = rng.choice(len(En), 3000, replace=False)
do = {}
for ten, X in (("ho_so", En), ("ngau_nhien", Rn)):
    nhan = KMeans(12, n_init=3, random_state=0).fit_predict(X)
    do[ten] = dict(silhouette=float(silhouette_score(X[idx], nhan[idx], metric="cosine")), hang_xom_chung=float(hang_xom_chung(X)))
    if ten == "ho_so":
        cum = nhan
    print(ten, do[ten], flush=True)
a, b = mat.nonzero()
chon = rng.choice(len(a), 20000)
do["cos_canh"] = float((En[a[chon]] * En[b[chon]]).sum(1).mean())
u, v = rng.choice(len(En), 20000), rng.choice(len(En), 20000)
do["cos_ngau_nhien"] = float((En[u] * En[v]).sum(1).mean())
ca, cb = Co2.nonzero()
chon = rng.choice(len(ca), 20000)
do["cos_chung_hang_xom"] = float((En[ca[chon]] * En[cb[chon]]).sum(1).mean())

z2, z3, zr = nen(En, 2), nen(En, 3), nen(Rn, 2)
do["trust_2d"] = float(trustworthiness(En[idx], z2[idx], n_neighbors=10, metric="cosine"))
do["trust_3d"] = float(trustworthiness(En[idx], z3[idx], n_neighbors=10, metric="cosine"))
do["so_node"], do["so_benh"], do["so_gen"] = len(giu), int((s == 0).sum()), int((s == 1).sum())
print(do, flush=True)
tron = lambda z: np.round(1000 * (z - z.mean(0)) / np.abs(z - z.mean(0)).max()).astype(int).ravel().tolist()
with open(os.path.join(HERE, "ket_qua", "ban_do.json"), "w") as f:
    json.dump(dict(do=do, r=tron(zr), a=tron(z2), b=tron(z3), side=s.tolist(), cum=cum.tolist(), bac=np.round(np.log10(deg[giu]) * 100).astype(int).tolist()), f, separators=(",", ":"))
