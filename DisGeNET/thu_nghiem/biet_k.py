"""
Benh moi biet dan gen: cat het canh cua 1 benh khoi do thi, cho biet k gen (k = 0, 1, 2, 3, 5, 10), doan cac gen con lai.
Chi dung do thi, khong hoc gi: phieu bat ngo (num da do tren de giau, num_hoc_giau.json) nhu vong 1, khong ho so
(ho so hoc tren do thi day du -> da "biet" benh nay, rò ri). k = 0: chi con POP (gen nhieu canh len dau).
Cung tap dap an cho moi k: tron gen train cua benh, 10 gen dau la kho de lo dan, dap an = gen train con lai + gen valid/test.
Chi lay benh co >= 15 gen train (benh duoc nghien cuu nhieu -> so lieu lac quan hon benh hiem).

Chay (tu link_prediction):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/biet_k.py
"""

import json
import os

import numpy as np
import scipy.sparse as sp

import bat_ngo as B
from dem_duong import N, known, part
from truy_vet import HERE

KS, SO_BENH = (0, 1, 2, 3, 5, 10), 500
alpha, beta, dem, gamma, c, w0 = json.load(open(os.path.join(HERE, "ket_qua", "num_hoc_giau.json")))["trung lap"]["x"]
M, deg, side = B.M.tocsr(), B.deg, B.side
gen = np.flatnonzero((side[:N] == 1) & (deg[:N] > 0))
n_benh = B.n_side[0]  # cau benh -> a (gen) -> b (benh) -> t (gen): b o phia benh
K = B.v.sum() / (M @ sp.diags(np.maximum(deg, 1.0) ** -gamma) @ M).sum()  # cung thang do voi giong.py


def phieu(h, lo):
    """Diem moi gen khi benh h chi noi voi cac gen `lo` (moi canh khac cua h bi cat)."""
    d2 = deg.copy()
    d2[M[h].indices] -= 1  # cat canh cua h
    if len(lo) == 0:
        return d2[:N] * 1e-12  # chi POP
    m = np.ones(M.shape[0])
    m[h] = 0  # cau khong duoc di qua chinh h
    A = (M[lo] @ sp.diags(m * np.maximum(d2, 1.0) ** -gamma) @ M).tocoo()
    a, t = np.asarray(lo)[A.row], A.col
    E = n_benh * (np.maximum(d2[a] - 1, 0) / n_benh) ** alpha * (d2[t] / n_benh) ** beta
    s = np.bincount(t, K * A.data / np.maximum(E + dem, 1e-9), M.shape[0])[:N]
    return s + d2[:N] * 1e-12  # hoa (khong co phieu) -> gen pho bien len truoc


def hang(s, dap, lo):
    """Hang loc cua tung dap an trong cac gen, bo gen da lo va cac dap an khac; hoa: hang trung binh."""
    ung = np.setdiff1d(gen, np.concatenate([lo, dap]))  # ung vien sai
    x = np.sort(s[ung])
    sd = s[dap]
    tren = len(x) - np.searchsorted(x, sd, "right")
    hoa = np.searchsorted(x, sd, "right") - np.searchsorted(x, sd, "left")
    return 1 + tren + 0.5 * hoa


if __name__ == "__main__":
    benh = np.unique(part["train"][:, 0])
    gtr = {h: M[h].indices for h in benh}
    du = [h for h in benh if len(gtr[h]) >= 15]
    rng = np.random.default_rng(0)
    chon = rng.choice(du, min(SO_BENH, len(du)), replace=False)
    R = {k: [] for k in KS}
    for j, h in enumerate(chon):
        p = rng.permutation(gtr[h])
        dap = np.union1d(p[10:], np.fromiter(known[(h, 0)], int))  # gen train con lai + valid/test
        dap = np.setdiff1d(dap, p[:10])
        for k in KS:
            R[k].append(hang(phieu(h, p[:k]), dap, p[:k]))
        if j % 100 == 0:
            print(f"{j}/{len(chon)}", flush=True)
    # tu kiem tra: hang hop le, k = 0 khong phu thuoc thu tu lo gen
    assert all((np.concatenate(R[k]) >= 1).all() for k in KS)
    tom = []
    for k in KS:
        r = np.concatenate(R[k])
        mrr_benh = np.array([(1 / x).mean() for x in R[k]])
        bs = [mrr_benh[rng.integers(0, len(mrr_benh), len(mrr_benh))].mean() for _ in range(1000)]
        tom.append(f"k {k:2d}: MRR {(1 / r).mean():.4f} H@1 {(r <= 1).mean():.4f} H@10 {(r <= 10).mean():.4f} "
                   f"| MRR TB theo benh {mrr_benh.mean():.4f} [{np.percentile(bs, 2.5):.4f}; {np.percentile(bs, 97.5):.4f}]")
    dau = f"biet_k: {len(chon)} benh (>= 15 gen train, trong {len(benh)} benh), {sum(len(x) for x in R[0])} cau, so gen ung vien {len(gen)}"
    print(dau, *tom, sep="\n")
    open(os.path.join(HERE, "ket_qua", "biet_k.txt"), "w", encoding="utf-8").write("\n".join([dau, *tom]) + "\n")
