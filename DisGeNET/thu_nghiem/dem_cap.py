"""
Hai tang tren 500 ung vien: cay loc lay 100, giam khao xep 100. De giau qua cay loc bang du doan cheo 3 phan (de cay khong cham chinh cau no da hoc), valid dung cay hoc tren toan de giau (dem_loc_cay).
Chon tren nua A valid, nua B cham 1 lan cho ban lot vao. Khong cham test.

Chay (tu link_prediction):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/dem_cap.py cheo  (du doan cheo)
                            ... dem_cap.py A  |  dem_cap.py B "<ten bo cot>"
"""

import os
import sys
import time

import lightgbm as lgb
import numpy as np

from dem_gk import fmt, hoc, mrr, MU, ranks
from dem_loc import R, ci, ghi, nap, z

K, TRON = 100, 0.5  # 0.5 x diem cu: chon tren nua A (dem_loc.txt)
TEP_CHEO = R + "dem_loc_cay_giau.npy"
BO = {"7 cot cu": [0, 3, 4, 5, 6, 14, 15], "them hai phia": [0, 3, 4, 5, 6, 11, 12, 14, 15], "ca 16 cot": list(range(16)), "16 cot + diem loc": list(range(17))}


def cheo():
    F, lg, _ = nap("giau")
    F, n = np.asarray(F), F.shape[1]
    vt = np.log1p(np.arange(n, dtype=np.float32))
    X = np.concatenate([F.reshape(-1, F.shape[2]), np.tile(vt, len(F))[:, None]], 1)
    phan = np.random.default_rng(2).integers(0, 3, len(F))
    s = np.zeros(F.shape[:2], np.float32)
    co = lg >= 0
    for p in range(3):
        t0 = time.time()
        ig = np.flatnonzero(co & (phan != p))
        y = np.zeros((len(ig), n), np.int32)
        y[np.arange(len(ig)), lg[ig]] = 1
        hang = (ig[:, None] * n + np.arange(n)).ravel()
        m = lgb.LGBMRanker(objective="lambdarank", n_estimators=415, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           lambdarank_truncation_level=100, random_state=0, verbose=-1)
        m.fit(X[hang], y.ravel(), group=[n] * len(ig))
        i = np.flatnonzero(phan == p)
        s[i] = m.predict(X[(i[:, None] * n + np.arange(n)).ravel()]).reshape(-1, n)
        ghi(f"cheo phan {p}: {time.time() - t0:.0f} s")
    np.save(TEP_CHEO, s)


def lay(ten, s):
    F, lab, r1 = nap(ten)
    d = z(s) + TRON * z(np.array(F[:, :, 0]))
    I = np.argsort(-d, 1)[:, :K]
    X = np.take_along_axis(np.array(F), I[:, :, None], 1)
    X = np.concatenate([X, np.take_along_axis(d, I, 1)[:, :, None].astype(np.float32)], 2)
    hit = (I == lab[:, None]) & (lab[:, None] >= 0)
    return X, np.where(hit.any(1), hit.argmax(1), -1), np.maximum(r1, K + 1).astype(float)


if __name__ == "__main__":
    if sys.argv[1] == "cheo":
        cheo()
        raise SystemExit
    Fg, lg, _ = lay("giau", np.load(TEP_CHEO))
    Fv, lv, rv = lay("valid", np.load(R + "dem_loc_cay.npy"))
    A = np.random.default_rng(0).random(len(lv)) < 0.5
    zc = z(Fv[:, :, 16])  # nut chinh dung diem tang loc (da gom diem cu)
    chon = lambda s: max(MU, key=lambda mu: mrr(ranks(s + mu * zc, lv, rv)[A]))
    ghi(f"== hai tang: top 100 chua dap an valid {(lv >= 0).mean():.4f}, de giau {(lg >= 0).mean():.4f}")
    if sys.argv[1] == "A":
        for ten, cot in BO.items():
            s = z(hoc("cap " + ten, cot, Fg, lg, Fv))
            mu = chon(s)
            ghi(f"hai tang {ten:24s} mu {mu}: A {fmt(ranks(s + mu * zc, lv, rv)[A])}")
    else:
        s = z(hoc("cap " + sys.argv[2], BO[sys.argv[2]], Fg, lg, Fv))
        mu = chon(s)
        r = ranks(s + mu * zc, lv, rv)
        ghi(f"NUA B hai tang {sys.argv[2]} mu {mu}: {fmt(r[~A])}")
        np.save(R + "dem_cap_hang_" + sys.argv[2].replace(" ", "_") + ".npy", r)
