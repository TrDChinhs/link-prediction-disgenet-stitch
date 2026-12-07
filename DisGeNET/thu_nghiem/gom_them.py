"""
Gom cai tien cho dong "Our" (giau 10%), chi tren VALID, khong cham test:
  - rev: giam khao hoc them 2 cot hoi nguoc (diem ho so + phieu nguoc, tinh trong the gioi tuong ung)
  - bag: 10 giam khao, moi cai hoc 50% canh giau khac nhau
Moi to hop + nut chinh (mu x diem cu), chon tren nua A, bao cao nua B, so voi moc: 3 giam khao + nut mu 0.3 (nua B 0.3939).
Qua: nua B tang >= +0.003 MRR va khoang tin cay 95% cua hieu khong chua 0.
Du doan valid va giam khao luu trong ket_qua/gom_*; chay lai se bo qua phan da xong.

Chay (tu link_prediction):  GIAU=0 PYTHONPATH=Code python DisGeNET/thu_nghiem/gom_them.py   (CPU)
"""

import os
import time

import lightgbm as lgb
import numpy as np

import dem_duong as D
assert D.TAG == "_giau0", "chay voi GIAU=0"
import giam_khao2 as G
G.K = 100
import giam_khao_cay2 as C
import hai_chieu as H
from dem_duong import metrics
from truy_vet import HERE

R = os.path.join(HERE, "ket_qua", "gom_")
GD = "../ket_qua_giau0/"
G.SEEDS = [GD + f"ho_so_chung1024_reg0.3_w1.0_s{s}_giau0.pt" for s in (0, 1, 2)]
C.DOC_LAP = [GD + f"ho_so_{k}_giau0.pt" for k in ("complex256", "cp128", "distmult128")]
MU = (0, 0.1, 0.2, 0.3, 0.5)
fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
ranks, z = H.ranks, lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)

assert os.path.exists(os.path.join(HERE, "ket_qua", "hai_chieu_valid_k100.npz")), "tinh lai o day se dung the gioi da giau -> sai"
_, Zv, lv, rv = C.features("valid", giong=True)
_, Zg, lg, rg = C.features("giau", giong=True)
A = np.random.default_rng(0).random(len(lv)) < 0.5  # = our_xep_hang: nua B = ~A
B = ~A
goi = lambda Z, name: np.concatenate([Z, np.stack(H.extract(name), 2)], 2)
Zv2, Zg2 = goi(Zv, "valid"), goi(Zg, "giau")
assert Zv2.shape[2] == Zg2.shape[2] == 27


def train(ten, seed, Xg, Xv, ti_le=1.0):
    f = R + ten + ".npy"
    if os.path.exists(f):
        return np.load(f)
    t0 = time.time()
    ig = np.flatnonzero(lg >= 0)
    if ti_le < 1:  # giu ca 2 chieu cua canh
        giu = np.random.default_rng(100 + seed).random(len(lg) // 2) < ti_le
        ig = ig[np.r_[giu, giu][ig]]
    es = np.random.default_rng(seed).random(len(ig)) < 0.1

    def ds(i):
        y = np.zeros((len(i), Xg.shape[1]), np.int32)
        y[np.arange(len(i)), lg[i]] = 1
        return Xg[i].reshape(-1, Xg.shape[2]), y.ravel(), [Xg.shape[1]] * len(i)

    (Xa, ya, ga), (Xe, ye, ge) = ds(ig[~es]), ds(ig[es])
    m = lgb.LGBMRanker(objective="lambdarank", n_estimators=6000, learning_rate=0.05, num_leaves=255, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.8, lambdarank_truncation_level=100, random_state=seed, verbose=-1)
    m.fit(Xa, ya, group=ga, eval_set=[(Xe, ye)], eval_group=[ge], eval_at=[10], callbacks=[lgb.early_stopping(200, verbose=False)])
    s = m.predict(Xv.reshape(-1, Xv.shape[2])).reshape(Xv.shape[:2]).astype(np.float32)
    with open(R + ten + ".txt", "w") as fo:  # save_model cua LightGBM khong ghi duoc duong dan co dau
        fo.write(m.booster_.model_to_string())
    np.save(f, s)
    print(f"{ten}: valid {fmt(ranks(s, lv, rv))} ({m.best_iteration_} cay, {time.time() - t0:.0f} s)", flush=True)
    return s


base = sum(lgb.Booster(model_str=open(os.path.join(HERE, "ket_qua", f"giam_khao_our_giau0_s{s}.txt")).read()).predict(Zv.reshape(-1, Zv.shape[2])).reshape(Zv.shape[:2]) for s in range(3))
assert abs(metrics(ranks(base, lv, rv))["MRR"] - 0.3903) < 2e-3
rev = sum(train(f"rev_s{s}", s, Zg2, Zv2) for s in range(3))
bag = [train(f"bag_s{s}", s, Zg, Zv, 0.5) for s in range(10, 20)]

bo = {"3 goc": base, "3 rev": rev, "3 bag": sum(bag[:3]), "5 bag": sum(bag[:5]), "10 bag": sum(bag), "3 goc + 3 rev": base + rev,
      "3 goc + 10 bag": base + sum(bag), "3 rev + 10 bag": rev + sum(bag), "ca 16": base + rev + sum(bag)}
zc = z(Zv[:, :, 12])  # cot diem cu, nhu nut_tin.COT
print(f"\n{'to hop':16s} " + " ".join(f"mu {m:<4}" for m in MU) + "  (MRR nua A)  | nua B o mu tot nhat tren A", flush=True)
res, mA = {}, {}
for t, S in bo.items():
    Sz = z(S)
    for m in MU:
        res[t, m] = ranks(Sz + m * zc, lv, rv)
        mA[t, m] = metrics(res[t, m][A])["MRR"]
    bm = max(MU, key=lambda m: mA[t, m])
    print(f"{t:16s} " + " ".join(f"{mA[t, m]:.4f} " for m in MU) + f" | mu {bm}: {fmt(res[t, bm][B])}", flush=True)
moc = res["3 goc", 0.3]
best = max(res, key=mA.get)
print(f"\nmoc 3 goc + mu 0.3: nua B {fmt(moc[B])}")
print(f"chon tren A: {best[0]}, mu {best[1]} | A {mA[best]:.4f} | B {fmt(res[best][B])}")
diff = 1 / res[best][B] - 1 / moc[B]
boot = [np.random.default_rng(i).choice(diff, len(diff)).mean() for i in range(1000)]
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"hieu nua B so voi moc: {diff.mean():+.4f} KTC 95% [{lo:+.4f}, {hi:+.4f}] -> {'QUA' if diff.mean() >= 0.003 and lo > 0 else 'KHONG QUA'}")
