"""
"Our" (chi nhan train, nhu BGF): giam khao LambdaRank (cau hinh tot nhat cua xep_hang.py: de y ca top 100, kien nhan 200)
CHI hoc de giau (canh train bi giau, tieu chi tinh trong the gioi da giau - luyen_them.py), dung som tren 10% de giau.
Valid khong day gi -> cham tren TOAN BO valid (+ nua B theo cau de so voi cay phan loai "chi de giau" cua luyen_them.py: 0.3496).

Chay (tu link_prediction, BO mac dinh DisGeNET):  GIAU=0,1 python Code/our_xep_hang.py   (GIAU=0: ho so tu Kaggle giai nen vao ../ket_qua_giau0/; TI_LE=0.5: chi hoc 50% canh giau; them "test": cham test 1 lan, luu giam khao)
"""

import os
import sys
import time

import lightgbm as lgb
import numpy as np

import dem_duong as D
assert D.TAG, "chay voi GIAU=... (de giau tinh trong the gioi da giau)"
import giam_khao2 as G
G.K = 100
import giam_khao_cay2 as C
from dem_duong import metrics, part
from ho_so import queries
from truy_vet import HERE

GD = "../ket_qua_colab_giau/" if D.TAG == "_giau01" else f"../ket_qua{D.TAG}/"  # chi can neu cache gk*_giau<TAG>_k100 chua co
if "test" in sys.argv:  # tinh lai o day se dung the gioi da giau -> sai
    for g in "234":
        assert os.path.exists(os.path.join(HERE, "ket_qua", f"gk{g}_test_k100.npz"))
G.SEEDS = [GD + f"ho_so_chung1024_reg0.3_w1.0_s{s}{D.TAG}.pt" for s in (0, 1, 2)]
C.DOC_LAP = [GD + f"ho_so_{k}{D.TAG}.pt" for k in ("complex256", "cp128", "distmult128")]
fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
_, Zv, lv, rv = C.features("valid", giong=True)
_, Zg, lg, rg = C.features("giau", giong=True)


def ranks(S, lab, r1):  # = giam_khao_cay2.tree: dap an ngoai top giu hang vong 1
    r, ok = r1.astype(float), lab >= 0
    st = S[ok][np.arange(ok.sum()), lab[ok]][:, None]
    r[ok] = 1 + (S[ok] > st).sum(1) + 0.5 * ((S[ok] == st).sum(1) - 1)
    return r


def ds(Z, lab, i):
    y = np.zeros((len(i), Z.shape[1]), np.int32)
    y[np.arange(len(i)), lab[i]] = 1
    return Z[i].reshape(-1, Z.shape[2]), y.ravel(), [Z.shape[1]] * len(i)


# buoc 0: de luyen co kho bang valid khong? (giau 20%: top 100 0.598 / 0.675, hang 1 0.288 / 0.413, trung vi 6 / 3)
for nm, l in (("giau", lg), ("valid", lv)):
    p = l[l >= 0]
    print(f"{nm} ({len(l)} cau): dap an trong top 100 {(l >= 0).mean():.3f} | khi trong top: hang 1 {np.mean(p == 0):.3f}, top 10 {np.mean(p < 10):.3f}, trung vi {np.median(p) + 1:.0f}", flush=True)
A = np.random.default_rng(0).random(len(lv)) < 0.5  # = luyen_them.py "theo cau": nua B = ~A
print(f"vong 1 (khong giam khao): valid {fmt(rv)} | nua B {fmt(rv[~A])}")
TI_LE = float(os.environ.get("TI_LE", 1))
S, St = 0, 0
if "test" in sys.argv:
    _, Zt, lt, rt = C.features("test", giong=True)
for seed in range(3):
    t0 = time.time()
    ig = np.flatnonzero(lg >= 0)
    if TI_LE < 1:  # duong cong hoc: giu mot phan CANH giau (2 chieu cua 1 canh cung vao/ra)
        giu = np.random.default_rng(100 + seed).random(len(lg) // 2) < TI_LE
        ig = ig[np.r_[giu, giu][ig]]
    es = np.random.default_rng(seed).random(len(ig)) < 0.1
    (Xa, ya, ga), (Xe, ye, ge) = ds(Zg, lg, ig[~es]), ds(Zg, lg, ig[es])
    m = lgb.LGBMRanker(objective="lambdarank", n_estimators=6000, learning_rate=0.05, num_leaves=255, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.8, lambdarank_truncation_level=100, random_state=seed, verbose=-1)
    m.fit(Xa, ya, group=ga, eval_set=[(Xe, ye)], eval_group=[ge], eval_at=[10], callbacks=[lgb.early_stopping(200, verbose=False)])
    s = m.predict(Zv.reshape(-1, Zv.shape[2])).reshape(Zv.shape[:2])
    S = S + s
    if "test" in sys.argv:
        St = St + m.predict(Zt.reshape(-1, Zt.shape[2])).reshape(Zt.shape[:2])
        with open(os.path.join(HERE, "ket_qua", f"giam_khao_our{D.TAG}_s{seed}.txt"), "w") as f:  # save_model cua LightGBM khong ghi duoc duong dan co dau
            f.write(m.booster_.model_to_string())
    r = ranks(s, lv, rv)
    print(f"LambdaRank chi de giau seed {seed}: valid {fmt(r)} | nua B {fmt(r[~A])} ({m.best_iteration_} cay, {time.time() - t0:.0f} s)", flush=True)
r = ranks(S, lv, rv)
print(f"LambdaRank chi de giau trung binh 3 seed: valid {fmt(r)} | nua B {fmt(r[~A])} | cay phan loai chi de giau nua B 0.3496")
if "test" in sys.argv:  # chi chay 1 lan, cho cau hinh da chot
    print(f"TEST Our: {fmt(ranks(St, lt, rt))} | vong 1 {fmt(rt)} | BioGraphFusion: MRR 0.429 H@1 0.377 H@10 0.529")
