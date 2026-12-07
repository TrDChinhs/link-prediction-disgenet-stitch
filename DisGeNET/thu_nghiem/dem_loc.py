"""
Buoc loc 500 -> 100 (dem.py da tinh 500 ung vien va cot). Nhan: dap an co lot 100 cho hay khong. Chon tren nua A valid, nua B cham 1 lan cho ban lot vao. Khong cham test.

Chay (tu link_prediction):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/dem_loc.py tay    (khong hoc: diem cu + lam x cot, nua A)
                            ... dem_loc.py cay  (cay hoc tren de giau, nua A)
"""

import os
import sys
import time

import lightgbm as lgb
import numpy as np

from dem import TEN_COT
from truy_vet import HERE

R = os.path.join(HERE, "ket_qua", "")
V1 = os.environ.get("VONG1", "dem")  # tien to file vong 1: "dem" = ho so (ban chinh), "ease" = khong GPU (khong_gpu.py)
nap = lambda ten: (np.load(R + f"{V1}_cot_{ten}.npy", mmap_mode="r"), np.load(R + f"{V1}_top_{ten}.npz")["lab"], np.load(R + f"{V1}_top_{ten}.npz")["r1"])
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)
LOG = R + "dem_loc.txt"


def ghi(s):
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def ci(a, b):
    d = a.astype(float) - b
    lo, hi = np.percentile([np.random.default_rng(i).choice(d, len(d)).mean() for i in range(1000)], [2.5, 97.5])
    return f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"


def lot(s, lab, k=100):  # dap an (co trong 500) co nam trong k cho theo diem s; tinh cho moi cau, hoa tinh nua cho
    ok, o = lab >= 0, np.zeros(len(lab), bool)
    st = s[ok, lab[ok]][:, None]
    o[ok] = (s[ok] > st).sum(1) < k
    return o


def tay():
    F, lab, _ = nap("valid")
    A = np.random.default_rng(0).random(len(lab)) < 0.5
    F, lab = np.asarray(F[A]), lab[A]
    b = z(F[:, :, 0])
    goc = lot(b, lab)
    ghi(f"== tay, nua A {len(lab)} cau: moc top 100 {goc.mean():.4f} | co trong 500 {(lab >= 0).mean():.4f}")
    for j, ten in enumerate(TEN_COT):
        if j == 0:
            continue
        c = z(F[:, :, j])
        ket = [(lot(b + l * c, lab).mean(), l) for l in (-0.5, -0.2, -0.1, 0.1, 0.2, 0.5, 1)]
        m, l = max(ket)
        ghi(f"{ten:16s} lam {l:+.1f}: top 100 {m:.4f} | hieu {ci(lot(b + l * c, lab), goc)}")


def cay():
    Fg, lg, _ = nap("giau")
    ig = np.flatnonzero(lg >= 0)
    es = np.random.default_rng(0).random(len(ig)) < 0.1
    d = Fg.shape[2] + 1
    vt = np.log1p(np.arange(Fg.shape[1], dtype=np.float32))  # thu hang vong 1, de cay khong phai hoc lai diem cu

    def ds(i, F):
        X = np.empty((len(i) * F.shape[1], d), np.float32)
        for k, u in enumerate(i):
            X[k * F.shape[1]:(k + 1) * F.shape[1], :-1] = F[u]
            X[k * F.shape[1]:(k + 1) * F.shape[1], -1] = vt
        return X

    def nhan(i):
        y = np.zeros((len(i), Fg.shape[1]), np.int32)
        y[np.arange(len(i)), lg[i]] = 1
        return y.ravel()

    t0 = time.time()
    Xa, Xe = ds(ig[~es], Fg), ds(ig[es], Fg)
    ghi(f"== cay: {Xa.shape} hang hoc, {Xe.shape[0]} hang dung som")
    m = lgb.LGBMRanker(objective="lambdarank", n_estimators=3000, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                       lambdarank_truncation_level=100, random_state=0, verbose=-1)
    m.fit(Xa, nhan(ig[~es]), group=[Fg.shape[1]] * int((~es).sum()), eval_set=[(Xe, nhan(ig[es]))], eval_group=[[Fg.shape[1]] * int(es.sum())], eval_at=[100],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    with open(R + "dem_loc_cay.txt", "w") as f:
        f.write(m.booster_.model_to_string())
    ghi(f"{m.best_iteration_} cay, {time.time() - t0:.0f} s")
    for ten, gain in sorted(zip(TEN_COT + ["thu hang"], m.booster_.feature_importance("gain")), key=lambda x: -x[1]):
        ghi(f"  {ten:16s} {gain:.0f}")
    del Xa, Xe
    Fv, lv, _ = nap("valid")
    s = np.concatenate([m.predict(ds(np.arange(i, min(i + 500, len(lv))), Fv)).reshape(-1, Fv.shape[1]) for i in range(0, len(lv), 500)]).astype(np.float32)
    np.save(R + "dem_loc_cay.npy", s)
    A = np.random.default_rng(0).random(len(lv)) < 0.5
    b = z(np.asarray(Fv[:, :, 0][A]))
    goc = lot(b, lv[A])
    zs = z(s[A])
    for mu in (0, 0.1, 0.2, 0.3, 0.5, 1, 2):
        r = lot(zs + mu * b, lv[A])
        ghi(f"cay + {mu} x diem cu: nua A top 100 {r.mean():.4f} | hieu {ci(r, goc)}")


if __name__ == "__main__":
    {"tay": tay, "cay": cay}[sys.argv[1]]()
