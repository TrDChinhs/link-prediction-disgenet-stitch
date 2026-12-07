"""
Noi vong 1 tu 500 len 1000 co dang khong? Chi dung so da luu (hang vong 1 r1 + hang cuoi), chi nua A valid, khong hoc lai, khong nhin test.
Moi nhom hang vong 1: ti le cau, MRR cuoi cua ban 10 the gioi va ban nhe -> uoc tinh loi neu dap an hang 501-1000 duoc keo len
nhu dap an hang 401-500 hien nay (lac quan, vi cang sau cang kho keo).

Chay (tu link_prediction):  python DisGeNET/thu_nghiem/tran_1000.py > DisGeNET/ket_qua/tran_1000.txt
"""
import os

import numpy as np

GOC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "{}", "ket_qua", "")
DE10 = "_de_" + "+".join(["giau"] + [f"giau{k}" for k in range(1, 10)])
BINS = [(1, 1), (2, 10), (11, 50), (51, 100), (101, 200), (201, 300), (301, 400), (401, 500), (501, 1000), (1001, 10**9)]

for bo in ("DisGeNET", "STITCH"):
    R = GOC.format(bo)
    v = np.load(R + "dem_top_valid.npz")
    r1, lab = v["r1"].astype(float), v["lab"]
    A = np.random.default_rng(0).random(len(lab)) < 0.5
    chinh = np.load(R + "nhieu_de_gk2_B_hang" + DE10 + ".npy")
    nhe = np.load(R + "dem_ban_top_hang.npy")
    assert len(chinh) == len(nhe) == len(lab)
    assert ((lab >= 0) == (r1 <= 500))[A].mean() > 0.999, "lot 500 khong khop hang vong 1"
    n = A.sum()
    print(f"\n=== {bo}: nua A {n} cau | MRR vong 1 {(1 / r1[A]).mean():.4f} | 10 the gioi {(1 / chinh[A]).mean():.4f} | ban nhe {(1 / nhe[A]).mean():.4f}")
    print(f"{'hang vong 1':>12} {'ti le':>7} {'MRR v1':>7} {'MRR 10tg':>9} {'MRR nhe':>8} {'H@10 10tg':>10}")
    for a, b in BINS:
        m = A & (r1 >= a) & (r1 <= b)
        if m.any():
            print(f"{a:>5}-{b if b < 10**9 else 'inf':<6} {m.sum() / n:7.4f} {(1 / r1[m]).mean():7.4f} {(1 / chinh[m]).mean():9.4f} {(1 / nhe[m]).mean():8.4f} {(chinh[m] <= 10).mean():10.4f}")
    m = A & (r1 > 500) & (r1 <= 1000)
    sau = A & (r1 > 400) & (r1 <= 500)
    tran = (1 - 1 / r1[m]).sum() / n  # moi dap an 501-1000 len hang 1
    uoc = m.sum() / n * ((1 / chinh[sau]).mean() - (1 / r1[m]).mean())  # nhu dap an hang 401-500 hien nay
    print(f"them vao danh sach: {m.sum() / n:.4f} so cau | tran (len het hang 1) +{tran:.4f} | uoc tinh (nhu nhom 401-500) +{uoc:.4f}")
    tg = []
    for k in ["giau"] + [f"giau{k}" for k in range(1, 10)]:
        r = np.load(R + f"dem_top_{k}.npz")["r1"]
        tg.append(((r <= 500).mean(), ((r > 500) & (r <= 1000)).mean(), len(r)))
    tg = np.array(tg)
    print(f"de giau (10 the gioi, TB): {tg[:, 2].mean():.0f} cau/the gioi | trong 500 {tg[:, 0].mean():.4f} | 501-1000 {tg[:, 1].mean():.4f}")
