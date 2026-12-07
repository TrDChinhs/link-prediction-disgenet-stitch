"""
Chan doan cho dong "Our": de luyen (canh giau) lech de that (valid) o dau? Chi doc cache, chi tren VALID. Khong cham test.
  1. Giam khao hoc tu nua A valid (bo cau co chieu nguoc nam o nua B, tranh ro ri) -> cham nua B, so voi giam khao hoc canh giau.
     CHI DE SO SANH: hoc tu valid khong duoc tinh vao dong "Our".
  2. Moi cot: phan biet duoc 2 the gioi khong (AUC tren dong ung vien), va mot minh cot do xep dap an tot ra sao o moi the gioi.

Chay (tu link_prediction):  GIAU=0 PYTHONPATH=Code python DisGeNET/thu_nghiem/do_lech.py   (CPU)
"""

import numpy as np
import lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import dem_duong as D
assert D.TAG == "_giau0", "chay voi GIAU=0"
import giam_khao2 as G
G.K = 100
import giam_khao_cay2 as C
from dem_duong import metrics

TEN = ["o nho 3 seed", "log phieu", "seed 0", "seed 1", "seed 2", "3 seed lech", "log so duong", "log vi tri", "phieu x it canh", "o nho x it canh",
       "phieu x bac hoi", "o nho x bac hoi", "diem cu", "complex256", "cp128", "distmult128", "hang complex256", "hang cp128", "hang distmult128",
       "so cau khac nhau", "cos TB complex256", "cos max complex256", "cos TB seed 0", "cos max seed 0", "log so hang xom"]
fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
_, Zv, lv, rv = C.features("valid", giong=True)
_, Zg, lg, rg = C.features("giau", giong=True)
assert Zv.shape[2] == len(TEN) == Zg.shape[2]


def ranks(S, lab, r1):
    r, ok = r1.astype(float).copy(), lab >= 0
    st = S[ok][np.arange(ok.sum()), lab[ok]][:, None]
    r[ok] = 1 + (S[ok] > st).sum(1) + 0.5 * ((S[ok] == st).sum(1) - 1)
    return r


def ds(Z, lab, i):
    y = np.zeros((len(i), Z.shape[1]), np.int32)
    y[np.arange(len(i)), lab[i]] = 1
    return Z[i].reshape(-1, Z.shape[2]), y.ravel(), [Z.shape[1]] * len(i)


A = np.random.default_rng(0).random(len(lv)) < 0.5  # = our_xep_hang: nua B = ~A
B, n = ~A, len(lv) // 2
sach = A & np.r_[A[n:], A[:n]]  # ca 2 chieu cua canh deu o A
assert not (sach & np.r_[B[n:], B[:n]]).any()
print(f"nua B {B.sum()} cau | hoc: valid sach {(sach & (lv >= 0)).sum()} cau co dap an trong top; canh giau {(lg >= 0).sum()}", flush=True)
for nm, Z, lab, ig in (("valid nua A sach", Zv, lv, np.flatnonzero(sach & (lv >= 0))), ("canh giau", Zg, lg, np.flatnonzero(lg >= 0))):
    S = 0
    for seed in range(3):
        es = np.random.default_rng(seed).random(len(ig)) < 0.1
        (Xa, ya, ga), (Xe, ye, ge) = ds(Z, lab, ig[~es]), ds(Z, lab, ig[es])
        m = lgb.LGBMRanker(objective="lambdarank", n_estimators=6000, learning_rate=0.05, num_leaves=255, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, lambdarank_truncation_level=100, random_state=seed, verbose=-1)
        m.fit(Xa, ya, group=ga, eval_set=[(Xe, ye)], eval_group=[ge], eval_at=[10], callbacks=[lgb.early_stopping(200, verbose=False)])
        s = m.predict(Zv[B].reshape(-1, Zv.shape[2])).reshape(B.sum(), -1)
        S = S + s
        print(f"  {nm} seed {seed}: nua B {fmt(ranks(s, lv[B], rv[B]))} ({m.best_iteration_} cay)", flush=True)
    print(f"{nm} trung binh 3 seed: nua B {fmt(ranks(S, lv[B], rv[B]))}", flush=True)

rng = np.random.default_rng(0)
hang = lambda Z, lab, j: (lambda p: 1 + (Z[p, :, j] > Z[p, lab[p], j][:, None]).sum(1))(np.flatnonzero(lab >= 0))  # hang trong top 100 neu chi dung cot j
iv, ig = rng.choice(len(lv), 8000, False), rng.choice(len(lg), 8000, False)
cut = rng.random(16000) < 0.5  # chia theo cau: cung cau khong nam ca 2 ben
X = np.concatenate([Zv[iv], Zg[ig]])
y = np.r_[np.zeros(8000), np.ones(8000)]
Xa, Xe = X[cut].reshape(-1, X.shape[2]), X[~cut].reshape(-1, X.shape[2])
ya, ye = np.repeat(y[cut], X.shape[1]), np.repeat(y[~cut], X.shape[1])
clf = HistGradientBoostingClassifier(max_iter=100, random_state=0).fit(Xa, ya)
print(f"\nAUC phan biet 2 the gioi bang ca 25 cot: {roc_auc_score(ye, clf.predict_proba(Xe)[:, 1]):.3f}  (0.5 = khong lech)")
print(f"\n{'cot':22s} {'AUC lech':>8} {'TB valid':>9} {'TB giau':>9} | {'1/hang valid':>12} {'1/hang giau':>11}")
rows = []
for j, t in enumerate(TEN):
    a = roc_auc_score(ye, Xe[:, j])
    rows.append((abs(a - 0.5), f"{t:22s} {a:8.3f} {Zv[iv, :, j].mean():9.3f} {Zg[ig, :, j].mean():9.3f} | {(1 / hang(Zv, lv, j)).mean():12.4f} {(1 / hang(Zg, lg, j)).mean():11.4f}"))
for _, l in sorted(rows, key=lambda x: -x[0]):
    print(l)
