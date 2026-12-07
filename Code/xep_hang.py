"""
Y 4: giam khao XEP HANG (LightGBM LambdaRank: hoc "dap an phai dung tren cac ung vien con lai" trong tung cau) thay cay phan loai
(HistGradientBoosting trong giam_khao_cay2.tree: tung ung vien co/khong la dap an). Top 100, du 25 tieu chi (the gioi day du).
Chi valid: hoc nua A, cham nua B, 2 cach chia (= rong_top3.py). Cay phan loai cung dieu kien: nua B 0.4383 (theo nut) / 0.4390 (theo cau).

Chay (tu link_prediction, BO mac dinh DisGeNET):  python Code/xep_hang.py
"""

import time

import lightgbm as lgb
import numpy as np

import giam_khao2 as G
G.K = 100
import giam_khao_cay2 as C
from dem_duong import metrics, part
from ho_so import queries

fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
_, Z, lab, r1 = C.features("valid", giong=True)


def ranks(S, lab, r1):  # = cuoi giam_khao_cay2.tree: dap an ngoai top giu hang vong 1
    r, ok = r1.astype(float), lab >= 0
    st = S[ok][np.arange(ok.sum()), lab[ok]][:, None]
    r[ok] = 1 + (S[ok] > st).sum(1) + 0.5 * ((S[ok] == st).sum(1) - 1)
    return r


def ranker(A, B, seed=0, pat=50, **kw):  # kw: ghi de tham so LGBMRanker
    ia = np.flatnonzero(A & (lab >= 0))
    es = np.random.default_rng(seed).random(len(ia)) < 0.1  # 10% cau cua A de dung som (= validation_fraction cay cu)

    def ds(i):
        y = np.zeros((len(i), Z.shape[1]), np.int32)
        y[np.arange(len(i)), lab[i]] = 1
        return Z[i].reshape(-1, Z.shape[2]), y.ravel(), [Z.shape[1]] * len(i)

    (Xa, ya, ga), (Xe, ye, ge) = ds(ia[~es]), ds(ia[es])
    m = lgb.LGBMRanker(**{**dict(objective="lambdarank", n_estimators=3000, learning_rate=0.05, num_leaves=255, subsample=0.8,
                                 subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1), **kw})
    m.fit(Xa, ya, group=ga, eval_set=[(Xe, ye)], eval_group=[ge], eval_at=[10], callbacks=[lgb.early_stopping(pat, verbose=False)])
    ib = np.flatnonzero(B)
    return m.predict(Z[ib].reshape(-1, Z.shape[2])).reshape(len(ib), Z.shape[1]), m.best_iteration_


assert abs(metrics(ranks(-np.arange(Z.shape[1], dtype=float)[None].repeat(len(lab), 0), lab, r1))["MRR"] - metrics(r1)["MRR"]) < 1e-3
q = queries(part["valid"])
nodes = np.unique(q[:, 1]); pick = set(nodes[np.random.default_rng(0).random(len(nodes)) < 0.5])  # = rong_top3.py
A_nut = np.array([t in pick for t in q[:, 1]])
# lan 1 (255 la, lr 0.05, kien nhan 50): trung binh 3 seed nua B 0.4295 / 0.4286 < cay phan loai 0.4383 / 0.4390, seed dao dong 0.419-0.432
# -> chinh nhanh: cay nho hon, hoc cham hon, kien nhan hon, de y ca top 100 (lambdarank_truncation_level mac dinh 30). Seed 0, chia theo nut.
# lan 2 (ket_qua/xep_hang2.txt): 63 la luon kem; tot nhat dict(pat=200, lambdarank_truncation_level=100): nut B seed 0 0.4516,
# 3 seed nut 0.4525 / cau 0.4576 (> cay phan loai), nhung dung o 2991/3000 cay -> lan 3: tran 6000 cay, them la, ham muc tieu khac.
T = dict(pat=200, lambdarank_truncation_level=100, n_estimators=6000)
GRID = [T,
        {**T, "learning_rate": 0.02},
        {**T, "num_leaves": 511},
        {**T, "num_leaves": 1023},
        {**T, "objective": "rank_xendcg"}]
best = (-1, None)
for kw in GRID:
    t0 = time.time()
    s, n = ranker(A_nut, ~A_nut, 0, **kw)
    r = ranks(s, lab[~A_nut], r1[~A_nut])
    best = max(best, (metrics(r)["MRR"], GRID.index(kw)))
    print(f"{str(kw):105s} nut B seed 0: {fmt(r)} ({n} cay, {time.time() - t0:.0f} s) | lan 2 tot nhat seed 0 0.4516", flush=True)
kw = GRID[best[1]]
for sname, A, ref in (("theo nut dap an", A_nut, "0.4383 | lan 2: 0.4525"), ("theo cau", np.random.default_rng(0).random(len(q)) < 0.5, "0.4390 | lan 2: 0.4576")):
    S = sum(ranker(A, ~A, seed, **kw)[0] for seed in range(3))
    print(f"CHON {kw} [{sname}] trung binh 3 seed: {fmt(ranks(S, lab[~A], r1[~A]))} | cay phan loai {ref}", flush=True)
