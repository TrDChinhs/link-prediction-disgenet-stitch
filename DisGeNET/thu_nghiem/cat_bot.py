"""
Bang cat bot cho dong "Our", chi tren VALID, khong cham test: bo tung nhom cot cua giam khao (1 seed, so voi gom_rev_s0), roi bo dan cac nhom it gia tri nhat.
Chon tren nua A, bao cao nua B. Luat: bo duoc nhom nao hay nhom do, dung khi MRR nua A tut qua 0.01 so voi moc ("giam manh").
Du doan valid luu trong ket_qua/cat_*.npy; chay lai se bo qua phan da xong.

Chay (tu link_prediction):  GIAU=0 PYTHONPATH=Code python DisGeNET/thu_nghiem/cat_bot.py   (CPU)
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

R = os.path.join(HERE, "ket_qua", "cat_")
GD = "../ket_qua_giau0/"
G.SEEDS = [GD + f"ho_so_chung1024_reg0.3_w1.0_s{s}_giau0.pt" for s in (0, 1, 2)]
C.DOC_LAP = [GD + f"ho_so_{k}_giau0.pt" for k in ("complex256", "cp128", "distmult128")]
NHOM = {"o nho, phieu rieng": [0, 1], "tung seed, do lech": [2, 3, 4, 5], "so duong, so cau": [6, 19], "vi tri vong 1": [7], "tuong tac bac": [8, 9, 10, 11],
        "3 ho so doc lap": [13, 14, 15, 16, 17, 18, 20, 21], "cos seed 0": [22, 23], "so hang xom": [24], "hoi nguoc": [25, 26]}  # cot 12 (diem cu) luon giu: nut chinh can no
NGUONG = 0.01
fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
ranks, z = H.ranks, lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)

assert os.path.exists(os.path.join(HERE, "ket_qua", "hai_chieu_valid_k100.npz")), "tinh lai o day se dung the gioi da giau -> sai"
_, Zv, lv, rv = C.features("valid", giong=True)
_, Zg, lg, rg = C.features("giau", giong=True)
goi = lambda Z, name: np.concatenate([Z, np.stack(H.extract(name), 2)], 2)
Zv2, Zg2 = goi(Zv, "valid"), goi(Zg, "giau")
assert Zv2.shape[2] == Zg2.shape[2] == 27
A = np.random.default_rng(0).random(len(lv)) < 0.5  # = our_xep_hang: nua B = ~A
B = ~A
zc = z(Zv[:, :, 12])
diem = lambda s, mu=0.3: ranks(z(s) + mu * zc, lv, rv)
mA = lambda r: metrics(r[A])["MRR"]


def train(ten, cot):
    f = R + ten.replace(" ", "_").replace(",", "") + ".npy"
    if os.path.exists(f):
        return np.load(f)
    t0 = time.time()
    ig = np.flatnonzero(lg >= 0)
    es = np.random.default_rng(0).random(len(ig)) < 0.1

    def ds(i):
        y = np.zeros((len(i), Zg2.shape[1]), np.int32)
        y[np.arange(len(i)), lg[i]] = 1
        return Zg2[i][:, :, cot].reshape(-1, len(cot)), y.ravel(), [Zg2.shape[1]] * len(i)

    (Xa, ya, ga), (Xe, ye, ge) = ds(ig[~es]), ds(ig[es])
    m = lgb.LGBMRanker(objective="lambdarank", n_estimators=6000, learning_rate=0.05, num_leaves=255, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.8, lambdarank_truncation_level=100, random_state=0, verbose=-1)
    m.fit(Xa, ya, group=ga, eval_set=[(Xe, ye)], eval_group=[ge], eval_at=[10], callbacks=[lgb.early_stopping(200, verbose=False)])
    s = m.predict(Zv2[:, :, cot].reshape(-1, len(cot))).reshape(Zv2.shape[:2]).astype(np.float32)
    np.save(f, s)
    print(f"  ({ten}: {m.best_iteration_} cay, {time.time() - t0:.0f} s)", flush=True)
    return s


def so(ten, r, moc):
    diff = 1 / r[B] - 1 / moc[B]
    lo, hi = np.percentile([np.random.default_rng(i).choice(diff, len(diff)).mean() for i in range(1000)], [2.5, 97.5])
    print(f"{ten:42s} A {mA(r):.4f} | B {fmt(r[B])} | hieu B {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)


rev = [np.load(os.path.join(HERE, "ket_qua", f"gom_rev_s{s}.npy")) for s in range(3)]
du = diem(sum(rev))
moc = diem(rev[0])
assert abs(metrics(du[B])["MRR"] - 0.3965) < 5e-4, "khac ket qua nua B da bao"
print(f"ban day du (3 giam khao, mu 0.3): A {mA(du):.4f} | B {fmt(du[B])}")
print(f"khong giam khao (vong 1): A {mA(rv):.4f} | B {fmt(rv[B])}")
print("\n== so voi moc 1 giam khao, 27 cot, mu 0.3 ==")
so("moc", moc, moc)
so("bo nut chinh", diem(rev[0], 0), moc)
so("vong 1 (bo ca giam khao)", rv, moc)

tat_ca = list(range(27))
mat = {}
for t, c in NHOM.items():
    r = diem(train("bo " + t, [j for j in tat_ca if j not in c]))
    mat[t] = mA(moc) - mA(r)
    so("bo " + t, r, moc)

print(f"\n== bo dan, nhom mat it nhat tren A truoc; dung khi tut qua {NGUONG} tren A ==")
bo, gon = [], moc
for t in sorted(mat, key=mat.get):
    thu = bo + [t]
    cot = [j for j in tat_ca if not any(j in NHOM[x] for x in thu)]
    r = diem(train("gom " + "+".join(x.split(",")[0] for x in thu), cot))
    so(f"bo {len(thu)} nhom, con {len(cot)} cot (them: {t})", r, moc)
    if mA(moc) - mA(r) > NGUONG:
        print(f"dung: bo them '{t}' tut qua nguong tren A")
        break
    bo, gon = thu, r
print(f"\nban gon 1 giam khao: bo {bo}")
so("ban gon so voi ban day du 3 giam khao", gon, du)
