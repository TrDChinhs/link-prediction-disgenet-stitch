"""
Giam khao tren top 100 cua vong 1 moi (ho so 256 + phieu giong), cot tu dem.py. Hoc tren de giau, xem tren nua A valid; nua B chi cham ban da chon (lenh B). Khong cham test.

Chay (tu link_prediction):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/dem_gk.py A
                            ... dem_gk.py B "<ten bo cot>"
"""

import os
import sys
import time

import lightgbm as lgb
import numpy as np

from dem_loc import R, ci, ghi, nap, z

K = 100
MU = (0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2)
BO = {"7 cot cu": [0, 3, 4, 5, 6, 14, 15],
      "them cos top 3, so nguoi giong": [0, 3, 4, 5, 6, 7, 8, 14, 15],
      "them hai phia": [0, 3, 4, 5, 6, 11, 12, 14, 15],
      "them ho so, phieu, cos truc tiep": [0, 1, 2, 3, 4, 5, 6, 13, 14, 15],
      "them bac": [0, 3, 4, 5, 6, 9, 10, 14, 15],
      "ca 16 cot": list(range(16))}
LAN = (("1/4 de giau", 0.25), ("1/2 de giau", 0.5))
mrr = lambda r: (1 / r).mean()
fmt = lambda r: f"MRR {mrr(r):.4f} H@1 {(r <= 1).mean():.4f} H@10 {(r <= 10).mean():.4f}"


def ranks(s, lab, r1):
    r, ok = r1.astype(float).copy(), lab >= 0
    st = s[ok, lab[ok]][:, None]
    r[ok] = 1 + (s[ok] > st).sum(1) + 0.5 * ((s[ok] == st).sum(1) - 1)
    return r


def hoc(ten, cot, Fg, lg, Fv, ti_le=1.0):
    f = R + "dem_gk_" + ten.replace(" ", "_").replace(",", "").replace("/", "") + ".npy"
    if os.path.exists(f):
        return np.load(f)
    t0 = time.time()
    ig = np.flatnonzero(lg >= 0)
    ig = ig[np.random.default_rng(1).random(len(ig)) < ti_le]
    es = np.random.default_rng(0).random(len(ig)) < 0.1

    def ds(i):
        y = np.zeros((len(i), K), np.int32)
        y[np.arange(len(i)), lg[i]] = 1
        return Fg[i][:, :, cot].reshape(-1, len(cot)), y.ravel(), [K] * len(i)

    (Xa, ya, ga), (Xe, ye, ge) = ds(ig[~es]), ds(ig[es])
    m = lgb.LGBMRanker(objective="lambdarank", n_estimators=6000, learning_rate=0.05, num_leaves=255, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.8, lambdarank_truncation_level=100, random_state=0, verbose=-1)
    m.fit(Xa, ya, group=ga, eval_set=[(Xe, ye)], eval_group=[ge], eval_at=[10], callbacks=[lgb.early_stopping(200, verbose=False)])
    s = m.predict(Fv[:, :, cot].reshape(-1, len(cot))).reshape(Fv.shape[:2]).astype(np.float32)
    with open(f[:-4] + ".txt", "w") as fo:
        fo.write(m.booster_.model_to_string())
    np.save(f, s)
    ghi(f"  ({ten}: {m.best_iteration_} cay, {time.time() - t0:.0f} s)")
    return s


if __name__ == "__main__":
    Fg, lg, _ = nap("giau")
    Fv, lv, rv = nap("valid")
    Fg, Fv = np.array(Fg[:, :K]), np.array(Fv[:, :K])
    lg, lv = np.where(lg < K, lg, -1), np.where(lv < K, lv, -1)
    A = np.random.default_rng(0).random(len(lv)) < 0.5
    zc = z(Fv[:, :, 0])
    chon = lambda s: max(MU, key=lambda mu: mrr(ranks(s + mu * zc, lv, rv)[A]))

    if sys.argv[1] == "A":
        ghi(f"== giam khao tren top 100: vong 1 nua A {fmt(rv[A])}")
        moc = None
        for ten, cot in BO.items():
            s = z(hoc(ten, cot, Fg, lg, Fv))
            mu = chon(s)
            r = ranks(s + mu * zc, lv, rv)
            moc = r if moc is None else moc
            ghi(f"{ten:34s} mu {mu}: A {fmt(r[A])} | hieu A {ci(1 / r[A], 1 / moc[A])}")
        for ten, tl in LAN:  # cong hoc: them nhan co con tang khong
            s = z(hoc("7 cot " + ten, BO["7 cot cu"], Fg, lg, Fv, tl))
            mu = chon(s)
            r = ranks(s + mu * zc, lv, rv)
            ghi(f"7 cot voi {ten:24s} mu {mu}: A {fmt(r[A])}")
    else:
        s = z(hoc(sys.argv[2], BO[sys.argv[2]], Fg, lg, Fv))
        mu = chon(s)
        r = ranks(s + mu * zc, lv, rv)
        ghi(f"NUA B {sys.argv[2]} mu {mu}: {fmt(r[~A])} | vong 1 {fmt(rv[~A])}")
        np.save(R + "dem_gk_hang_" + sys.argv[2].replace(" ", "_").replace(",", "") + ".npy", r)
