"""
Giam khao chi hoc phan sua: cay bat dau tu a x diem tang loc (init_score) thay vi tu so 0. Neu cac cot moi khong co ich tren do thi nao thi cay dung som va ket qua van bang diem cu.
Hai tang nhu dem_cap.py. Chon a tren nua A valid. Khong cham test.

Chay (tu link_prediction, BO chon bo du lieu):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/dem_du.py
                                                ... dem_du.py B <a>
"""

import sys
import time

import lightgbm as lgb
import numpy as np

from dem_cap import BO, K, TEP_CHEO, lay
from dem_gk import fmt, ranks
from dem_loc import R, ci, ghi, z

COT = BO["them hai phia"]
A_S = (1, 2, 4, 8)


def hoc_du(a, Fg, lg, Fv):
    t0 = time.time()
    ig = np.flatnonzero(lg >= 0)
    es = np.random.default_rng(0).random(len(ig)) < 0.1
    zg = z(Fg[:, :, 16])

    def ds(i):
        y = np.zeros((len(i), K), np.int32)
        y[np.arange(len(i)), lg[i]] = 1
        return Fg[i][:, :, COT].reshape(-1, len(COT)), y.ravel(), [K] * len(i), a * zg[i].ravel()

    (Xa, ya, ga, ia), (Xe, ye, ge, ie) = ds(ig[~es]), ds(ig[es])
    m = lgb.LGBMRanker(objective="lambdarank", n_estimators=6000, learning_rate=0.05, num_leaves=255, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                       lambdarank_truncation_level=100, random_state=0, verbose=-1)
    m.fit(Xa, ya, group=ga, init_score=ia, eval_set=[(Xe, ye)], eval_group=[ge], eval_init_score=[ie], eval_at=[10], callbacks=[lgb.early_stopping(200, verbose=False)])
    ghi(f"  (a {a}: {m.best_iteration_} cay, {time.time() - t0:.0f} s)")
    return m.predict(Fv[:, :, COT].reshape(-1, len(COT))).reshape(Fv.shape[:2]) + a * z(Fv[:, :, 16])


if __name__ == "__main__":
    Fg, lg, _ = lay("giau", np.load(TEP_CHEO))
    Fv, lv, rv = lay("valid", np.load(R + "dem_loc_cay.npy"))
    A = np.random.default_rng(0).random(len(lv)) < 0.5
    r0 = np.load(R + "dem_top_valid.npz")["r1"].astype(float)
    if len(sys.argv) > 2:
        r = ranks(hoc_du(float(sys.argv[2]), Fg, lg, Fv), lv, rv)
        ghi(f"NUA B phan sua a {sys.argv[2]}: {fmt(r[~A])} | vong 1 {fmt(r0[~A])} | hieu {ci(1 / r[~A], 1 / r0[~A])}")
        np.save(R + f"dem_du_hang_{sys.argv[2]}.npy", r)
    else:
        ghi(f"== phan sua: vong 1 nua A {fmt(r0[A])} | chi tang loc A {fmt(ranks(z(Fv[:, :, 16]), lv, rv)[A])}")
        for a in A_S:
            r = ranks(hoc_du(a, Fg, lg, Fv), lv, rv)
            ghi(f"a {a}: A {fmt(r[A])} | hieu so voi vong 1 {ci(1 / r[A], 1 / r0[A])}")
