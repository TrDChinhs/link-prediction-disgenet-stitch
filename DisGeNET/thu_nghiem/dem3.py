"""
Hai tang voi du cot: 16 cot cua dem.py + 20 cot cua dem2.py. Cay loc 500 -> 100 (de giau du doan cheo 3 phan), giam khao xep 100 co them diem loc.
Chon tren nua A valid, nua B cham 1 lan cho ban lot vao. Khong cham test.

Chay (tu link_prediction):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/dem3.py loc    (cay loc, valid + cheo)
                            ... dem3.py A   |   dem3.py B
"""

import os
import sys
import time

import lightgbm as lgb
import numpy as np

from dem_gk import fmt, hoc, mrr, ranks
from dem_loc import R, ci, ghi, lot, nap, z

K = 100
MU = (0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6)
THAM = dict(objective="lambdarank", learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, lambdarank_truncation_level=100, random_state=0, verbose=-1)
vt = np.log1p(np.arange(500, dtype=np.float32))
Nv = lambda ten: (np.load(R + f"dem_cot_{ten}.npy", mmap_mode="r"), np.load(R + f"dem_cot2_{ten}.npy", mmap_mode="r"))


def X(F1, F2, i):
    return np.concatenate([np.array(F1[i]), np.array(F2[i]), np.broadcast_to(vt[:, None], (len(i), 500, 1)).astype(np.float32)], 2).reshape(-1, F1.shape[2] + F2.shape[2] + 1)


def nhan(i, lab):
    y = np.zeros((len(i), 500), np.int32)
    y[np.arange(len(i)), lab[i]] = 1
    return y.ravel()


def loc():
    F1, F2 = Nv("giau")
    _, lg, _ = nap("giau")
    ig = np.flatnonzero(lg >= 0)
    es = np.random.default_rng(0).random(len(ig)) < 0.1
    t0 = time.time()
    m = lgb.LGBMRanker(n_estimators=3000, **THAM)
    ia, ie = ig[~es], ig[es]
    m.fit(X(F1, F2, ia), nhan(ia, lg), group=[500] * len(ia), eval_set=[(X(F1, F2, ie), nhan(ie, lg))], eval_group=[[500] * len(ie)], eval_at=[100],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    n = m.best_iteration_
    ghi(f"== dem3 cay loc: {n} cay, {time.time() - t0:.0f} s")
    F1v, F2v = Nv("valid")
    _, lv, _ = nap("valid")
    s = np.concatenate([m.predict(X(F1v, F2v, np.arange(i, min(i + 1000, len(lv))))).reshape(-1, 500) for i in range(0, len(lv), 1000)]).astype(np.float32)
    np.save(R + "dem3_loc.npy", s)
    A = np.random.default_rng(0).random(len(lv)) < 0.5
    b = z(np.array(F1v[:, :, 0][A]))
    goc = lot(b, lv[A])
    zs = z(s[A])
    for mu in (0, 0.2, 0.3, 0.5, 0.75, 1):
        r = lot(zs + mu * b, lv[A])
        ghi(f"dem3 cay + {mu} x diem cu: nua A top 100 {r.mean():.4f} | hieu {ci(r, goc)}")
    # du doan cheo tren de giau
    phan = np.random.default_rng(2).integers(0, 3, len(lg))
    sg = np.zeros((len(lg), 500), np.float32)
    for p in range(3):
        t0 = time.time()
        i = np.flatnonzero((lg >= 0) & (phan != p))
        c = lgb.LGBMRanker(n_estimators=n, **THAM).fit(X(F1, F2, i), nhan(i, lg), group=[500] * len(i))
        j = np.flatnonzero(phan == p)
        sg[j] = np.concatenate([c.predict(X(F1, F2, j[u:u + 1000])).reshape(-1, 500) for u in range(0, len(j), 1000)])
        ghi(f"dem3 cheo phan {p}: {time.time() - t0:.0f} s")
    np.save(R + "dem3_loc_giau.npy", sg)


def lay(ten, s, tron):
    F1, F2 = Nv(ten)
    _, lab, r1 = nap(ten)
    d = z(s) + tron * z(np.array(F1[:, :, 0]))
    I = np.argsort(-d, 1)[:, :K]
    X_ = np.concatenate([np.take_along_axis(np.array(F), I[:, :, None], 1) for F in (F1, F2)] + [np.take_along_axis(d, I, 1)[:, :, None].astype(np.float32)], 2)
    hit = (I == lab[:, None]) & (lab[:, None] >= 0)
    return X_, np.where(hit.any(1), hit.argmax(1), -1), np.maximum(r1, K + 1).astype(float)


if __name__ == "__main__":
    if sys.argv[1] == "loc":
        loc()
        raise SystemExit
    TRON = float(sys.argv[2])  # chon tren nua A tu dong "dem3 cay + ..."
    Fg, lg, _ = lay("giau", np.load(R + "dem3_loc_giau.npy"), TRON)
    Fv, lv, rv = lay("valid", np.load(R + "dem3_loc.npy"), TRON)
    A = np.random.default_rng(0).random(len(lv)) < 0.5
    zc = z(Fv[:, :, 36])
    chon = lambda s: max(MU, key=lambda mu: mrr(ranks(s + mu * zc, lv, rv)[A]))
    ghi(f"== dem3 hai tang: top 100 chua dap an valid {(lv >= 0).mean():.4f}, de giau {(lg >= 0).mean():.4f} | chi tang loc A {fmt(ranks(zc, lv, rv)[A])}")
    s = z(hoc("dem3 37 cot", list(range(37)), Fg, lg, Fv))
    mu = chon(s)
    r = ranks(s + mu * zc, lv, rv)
    if sys.argv[1] == "A":
        ghi(f"dem3 37 cot mu {mu}: A {fmt(r[A])}")
    else:
        ghi(f"NUA B dem3 37 cot mu {mu}: {fmt(r[~A])}")
        np.save(R + "dem3_hang.npy", r)
