"""
Nen ho so xuong 2D rieng tung phia benh, gen: giua benh va gen khoang cach khong co nghia (ComplEx khop kieu chia voi o), nen khong xep chung mot hinh.
So voi hinh chung trong ban_do.json: 10 node gan nhat tren hinh co cung cum (phan_cum.json) va co giu dung hang xom 256 chieu khong. Ghi ket_qua/ban_do_rieng.json.

Chay (tu link_prediction):  PYTHONPATH=Code python DisGeNET/thu_nghiem/ban_do_rieng.py
"""

import json
import os

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.neighbors import NearestNeighbors

from bat_ngo import deg, side
from dem_duong import N
from ho_so import load
from truy_vet import HERE

rng = np.random.default_rng(0)
giu = np.flatnonzero(deg[:N] > 0)  # cung thu tu node voi ban_do.py
E = load("../ket_qua_gon/ho_so_chung256_reg0.2_w1.0_s0.pt").E.weight.detach().numpy()[giu].astype(np.float64)
En = E / np.linalg.norm(E, axis=1, keepdims=True)
s = side[giu]
cu = json.load(open(os.path.join(HERE, "ket_qua", "ban_do.json")))
assert cu["side"] == s.tolist(), "thu tu node khac ban_do.json"
cum = np.array(json.load(open(os.path.join(HERE, "ket_qua", "phan_cum.json")))["cum"])
chung = np.array(cu["a"], float).reshape(-1, 2)


def cung_cum(z, c):
    ke = NearestNeighbors(n_neighbors=11).fit(z).kneighbors(z, return_distance=False)[:, 1:]
    return float((c[ke] == c[:, None]).mean())


z = np.zeros((len(giu), 2))
for ben, ten in ((0, "benh"), (1, "gen")):
    m = s == ben
    r = TSNE(2, metric="cosine", init="pca", perplexity=30, random_state=0, n_jobs=-1).fit_transform(PCA(50, random_state=0).fit_transform(En[m]))
    z[m] = np.round(1000 * (r - r.mean(0)) / np.abs(r - r.mean(0)).max())
    idx = rng.choice(m.sum(), 3000, replace=False)
    print(ten, dict(cung_cum_hinh_rieng=cung_cum(r, cum[m]), cung_cum_hinh_chung=cung_cum(chung[m], cum[m]),
                    trust_hinh_rieng=float(trustworthiness(En[m][idx], r[idx], n_neighbors=10, metric="cosine")),
                    trust_hinh_chung=float(trustworthiness(En[m][idx], chung[m][idx], n_neighbors=10, metric="cosine"))), flush=True)
with open(os.path.join(HERE, "ket_qua", "ban_do_rieng.json"), "w") as f:
    json.dump(dict(a=z.astype(int).ravel().tolist()), f, separators=(",", ":"))
