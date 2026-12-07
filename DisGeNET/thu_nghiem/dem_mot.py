"""
Mot giam khao duy nhat tren ca 500 ung vien (khong can tang thu hai): phat hien tu dem_du.py, tang loc mot minh da gan bang hai tang. Thu do sau cat (truncation), so la, chuan hoa theo cau.
Hoc tren de giau, chon tren nua A valid, nua B cham 1 lan cho ban lot vao. Khong cham test.

Chay (tu link_prediction, BO chon bo du lieu):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/dem_mot.py A
                                                ... dem_mot.py B <ten cau hinh>
Them de luyen tu nhieu the gioi giau (moi the gioi giau 1 phan 10% khac cua train, dem.py voi GIAU=1, 2, ...):
  DE=giau,giau1,giau2 ... dem_mot.py A1 cat100 la63 ca   (1 cau hinh, nua A)  |  ... dem_mot.py B cat100 la63 ca   (nua B, 1 lan)
"""

import os
import sys
import time

import lightgbm as lgb
import numpy as np

from dem_gk import fmt, ranks
from dem_loc import R, ci, ghi, nap, z

MU = (0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6)
TAT_CA = list(range(16))
HAI_PHIA = [0, 3, 4, 5, 6, 11, 12, 14, 15]
# ten: (truncation, so la, cot, chuan hoa theo cau)
CH = {"cat100 la63": (100, 63, TAT_CA, False), "cat30 la63": (30, 63, TAT_CA, False), "cat10 la63": (10, 63, TAT_CA, False), "cat30 la255": (30, 255, TAT_CA, False),
      "cat30 la63 9 cot": (30, 63, HAI_PHIA, False), "cat30 la63 z": (30, 63, TAT_CA, True), "cat10 la63 z": (10, 63, TAT_CA, True), "cat30 la63 9 cot z": (30, 63, HAI_PHIA, True),
      "cat100 la63 ca": (100, 63, TAT_CA, "ca"), "cat30 la63 ca": (30, 63, TAT_CA, "ca"), "cat10 la63 ca": (10, 63, TAT_CA, "ca")}  # "ca": ca so tho lan so da chuan hoa
BO_BOT = {"cau": [11, 12], "cos dap an": [5, 6, 7, 8], "hoi nguoc": [14, 15], "dem duong": [3, 4], "ho so, phieu": [1, 2], "bac": [9, 10], "cos truc tiep": [13]}  # bang bo tung nhom cot, de biet cot nao thuc su co ich
for t, c in BO_BOT.items():
    CH["bo " + t] = (100, 63, [j for j in TAT_CA if j not in c], "ca")
vt = np.log1p(np.arange(500, dtype=np.float32))
DE = os.environ.get("DE", "giau").split(",")
SUF = "" if DE == ["giau"] else "_de_" + "+".join(DE)  # ten file rieng: khong ghi de ket qua cua ban chot


class Gop:
    """Nhieu the gioi giau xep noi nhau, doc tu mmap tung the gioi (khong nap het vao RAM)."""

    def __init__(s, Fs):
        s.Fs, s.o = Fs, np.cumsum([0] + [len(f) for f in Fs])

    def __getitem__(s, i):
        assert (np.diff(i) > 0).all()  # giu dung thu tu khi gom theo the gioi
        k = np.searchsorted(s.o, i, "right") - 1
        return np.concatenate([s.Fs[j][i[k == j] - s.o[j]] for j in range(len(s.Fs))])


G = [nap(t) for t in DE]
Fg, lg = (G[0][0] if len(G) == 1 else Gop([g[0] for g in G])), np.concatenate([g[1] for g in G])
Fv, lv, rv = nap("valid")
A = np.random.default_rng(0).random(len(lv)) < 0.5
zc = z(np.array(Fv[:, :, 0]))


def X(F, i, cot, zn, b=2000):
    n = len(cot) * (2 if zn == "ca" else 1) + 1
    out = np.empty((len(i) * 500, n), np.float32)  # dien tung khuc: nhieu the gioi thi mang lon, tranh 3 ban sao
    for j in range(0, len(i), b):
        x = np.array(F[i[j:j + b]])[:, :, cot]
        x = np.concatenate([x, z(x)], 2) if zn == "ca" else z(x) if zn else x
        out[j * 500:(j + len(x)) * 500] = np.concatenate([x, np.broadcast_to(vt[:, None], (len(x), 500, 1)).astype(np.float32)], 2).reshape(-1, n)
    return out


def hoc(ten):
    f = R + "dem_mot_" + ten.replace(" ", "_") + SUF + ".npy"
    if os.path.exists(f):
        return np.load(f)
    cat, la, cot, zn = CH[ten]
    t0 = time.time()
    ig = np.flatnonzero(lg >= 0)
    es = np.random.default_rng(0).random(len(ig)) < 0.1

    def nhan(i):
        y = np.zeros((len(i), 500), np.int32)
        y[np.arange(len(i)), lg[i]] = 1
        return y.ravel()

    ia, ie = ig[~es], ig[es]
    m = lgb.LGBMRanker(objective="lambdarank", n_estimators=3000, learning_rate=0.05, num_leaves=la, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                       lambdarank_truncation_level=cat, random_state=0, verbose=-1)
    m.fit(X(Fg, ia, cot, zn), nhan(ia), group=[500] * len(ia), eval_set=[(X(Fg, ie, cot, zn), nhan(ie))], eval_group=[[500] * len(ie)], eval_at=[10],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    s = np.concatenate([m.predict(X(Fv, np.arange(i, min(i + 1000, len(lv))), cot, zn)).reshape(-1, 500) for i in range(0, len(lv), 1000)]).astype(np.float32)
    with open(f[:-4] + ".txt", "w") as fo:
        fo.write(m.booster_.model_to_string())
    np.save(f, s)
    ghi(f"  ({ten}{SUF}: {len(ia)} cau luyen, {m.best_iteration_} cay, {time.time() - t0:.0f} s)")
    return s


if __name__ == "__main__":
    ghi(f"== mot giam khao 500 cho: vong 1 A {fmt(rv[A])}")
    for ten in (CH if sys.argv[1] == "A" else ["bo " + t for t in BO_BOT] if sys.argv[1] == "bot" else [" ".join(sys.argv[2:])]):
        s = z(hoc(ten))
        mu = max(MU, key=lambda u: (1 / ranks(s + u * zc, lv, rv)[A]).mean())
        r = ranks(s + mu * zc, lv, rv)
        if sys.argv[1] != "B":
            ghi(f"{ten + SUF:22s} mu {mu}: A {fmt(r[A])} | top 100 {(r[A] <= 100).mean():.4f} | so voi vong 1 {ci(1 / r[A], 1 / rv[A])}")
        else:
            ghi(f"NUA B mot giam khao {ten + SUF} mu {mu}: {fmt(r[~A])} | top 100 {(r[~A] <= 100).mean():.4f} | so voi vong 1 {ci(1 / r[~A], 1 / rv[~A])}")
            np.save(R + "dem_mot_hang" + SUF + ".npy", r)
