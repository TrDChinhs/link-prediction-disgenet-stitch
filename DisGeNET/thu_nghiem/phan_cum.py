"""
Phan cum ho so ngay trong 256 chieu (khong phan cum tren hinh t-SNE, vi t-SNE co the ve ra cum gia), rieng tung phia benh, gen: noi moi node voi 15 node giong nhat roi chia bang Louvain.
Doi chung: vector ngau nhien cung hinh dang. Kiem tra: chia lai voi seed khac co ra giong khong; canh valid (may chua thay) co roi vao cap cum hay noi voi nhau khong; do ro theo so canh cua node. Khong cham test.

Chay (tu link_prediction):  PYTHONPATH=Code python DisGeNET/thu_nghiem/phan_cum.py
"""

import json
import os

import networkx as nx
import numpy as np
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

from bat_ngo import M, deg, side
from dem_duong import N, part
from ho_so import load, queries
from truy_vet import HERE

K = 15
rng = np.random.default_rng(0)
giu = np.flatnonzero(deg[:N] > 0)  # cung thu tu node voi ban_do.py
E = load("../ket_qua_gon/ho_so_chung256_reg0.2_w1.0_s0.pt").E.weight.detach().numpy()[giu].astype(np.float64)
R = rng.standard_normal(E.shape)
s = side[giu]
d = deg[giu]
ban_do = json.load(open(os.path.join(HERE, "ket_qua", "ban_do.json")))
assert ban_do["side"] == s.tolist(), "thu tu node khac ban_do.json"


def lang_gieng(X):
    return NearestNeighbors(n_neighbors=K + 1, metric="cosine", n_jobs=-1).fit(X).kneighbors(X, return_distance=False)[:, 1:]


def chia(ke, seed):
    G = nx.Graph()
    G.add_nodes_from(range(len(ke)))
    G.add_edges_from((i, int(j)) for i, hang in enumerate(ke) for j in hang)
    cum = nx.community.louvain_communities(G, seed=seed)
    nhan = np.zeros(len(ke), int)
    for c, nut in enumerate(sorted(cum, key=len, reverse=True)):
        nhan[list(nut)] = c
    return nhan, nx.community.modularity(G, cum)


nhan = np.zeros(len(giu), int)  # nhan chung: benh va gen danh so rieng, phan biet bang side
do = {}
for ben, ten in ((0, "benh"), (1, "gen")):
    chon = np.flatnonzero(s == ben)
    ke = lang_gieng(E[chon])
    a, mod = chia(ke, 0)
    b, _ = chia(ke, 1)
    ar, mod_r = chia(lang_gieng(R[chon]), 0)
    cung = (a[ke] == a[:, None]).mean(1)  # bao nhieu lang gieng gan nhat nam cung cum voi minh
    nhan[chon] = a
    co = np.bincount(a)
    theo_bac = {}
    for lo, hi in ((1, 2), (2, 3), (3, 6), (6, 21), (21, 10 ** 9)):
        m = (d[chon] >= lo) & (d[chon] < hi)
        theo_bac[f"{lo}-{hi - 1}"] = dict(so=int(m.sum()), cung_cum=float(cung[m].mean()))
    do[ten] = dict(so_cum=len(co), co_cum=co.tolist(), modularity=mod, modularity_ngau_nhien=mod_r, so_cum_ngau_nhien=int(ar.max() + 1), ARI_hai_seed=adjusted_rand_score(a, b), cung_cum=float(cung.mean()), theo_bac=theo_bac)
    print(ten, do[ten], flush=True)

# canh valid: cum cua benh co noi nhieu voi cum cua gen tren train thi canh moi co roi vao dung cap do khong; xao gen de co moc
vi_tri = -np.ones(M.shape[0], int)
vi_tri[giu] = np.arange(len(giu))
mat = M[giu][:, giu].tocoo()
ma = (s[mat.row] == 0)
nb, ng = do["benh"]["so_cum"], do["gen"]["so_cum"]
bang = np.zeros((nb, ng))
np.add.at(bang, (nhan[mat.row[ma]], nhan[mat.col[ma]]), 1)
q = queries(part["valid"])
u, v = vi_tri[q[:, 0]], vi_tri[q[:, 1]]
m = (u >= 0) & (v >= 0) & (s[np.maximum(u, 0)] == 0)
u, v = u[m], v[m]
assert (s[v] == 1).all()
top = np.argsort(-bang, axis=1)[:, :3]  # 3 cum gen noi nhieu nhat voi moi cum benh
trung = lambda g: (top[nhan[u]] == nhan[g][:, None]).any(1).mean()
do["canh_valid"] = dict(so=int(len(u)), vao_top3=float(trung(v)), xao_gen=float(np.mean([trung(rng.permutation(v)) for _ in range(20)])))
print(do["canh_valid"], flush=True)
with open(os.path.join(HERE, "ket_qua", "phan_cum.json"), "w") as f:
    json.dump(dict(do=do, cum=nhan.tolist()), f, separators=(",", ":"))
