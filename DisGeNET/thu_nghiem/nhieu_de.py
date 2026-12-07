"""
Giam khao 1 + 2 tren nhieu the gioi giau (DE=giau,giau1,...,giauN). Hoc bang lgb.Sequence: doc cot theo khuc tu mmap,
chi giu ban da chia ngan (bin) trong RAM, vi 7-10 the gioi lam ma tran day du vuot 16 GB.
Chon tren nua A valid, so voi ban chinh (4 the gioi, nua A 0,4593). Khong cham nua B / test o day.
  kiem : hoc lai giam khao 2 cua ban chinh bang Sequence (DE 4 the gioi) -> phai xap xi 0,4593
  j1   : giam khao 1 tren DE, luu diem valid (ten nhu dem_mot.py) -> ban_top prf dung cho valid
  oof  : giam khao 1 cham cheo 3 phan tren DE (nhu ban_top.py oof)
  prf  : cot ban cung top (GIAU=k cho tung the gioi, roi khong GIAU cho valid)
  j2   : giam khao 2 (+ / khong jac), so nua A voi ban chinh

Chay (tu link_prediction):  DE=giau,giau1,...,giau6 PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/nhieu_de.py j1
"""

import sys
import time

import lightgbm as lgb
import numpy as np

CHE_DO = sys.argv[1]  # ban_top ghi de sys.argv khi import
import ban_top as T  # noqa: E402
from dem_gk import fmt, ranks  # noqa: E402
from dem_loc import R, ci, ghi, z  # noqa: E402

D = T.D
COT = T.COT16 + [16, 17, 18, 19]
CHINH = R + "dem_ban_top_" + T.CHON.replace(" ", "_").replace("+", "c") + {"DisGeNET": "_de_giau+giau1+giau2+giau3", "STITCH": ""}[T.BO] + ".npy"  # ban chinh tung bo, z
tot = lambda s: max(D.MU, key=lambda u: (1 / ranks(s + u * D.zc, D.lv, D.rv)[D.A]).mean())


class Khuc(lgb.Sequence):
    """Hang (cau i, ung vien j) = dong i * 500 + j cua D.X(F, i, cot, zn); doc theo khoi cau, nho khoi vua doc."""

    def __init__(s, F, i, cot, B=256):
        s.F, s.i, s.cot, s.B, s.batch_size, s.k, s.x = F, i, cot, B, B * 500, -1, None

    def __len__(s):
        return len(s.i) * 500

    def _khoi(s, k):
        if k != s.k:
            s.k, s.x = k, D.X(s.F, s.i[k * s.B:(k + 1) * s.B], s.cot, T.zn)
        return s.x

    def __getitem__(s, idx):
        if isinstance(idx, slice):
            a, b, _ = idx.indices(len(s))
            rows, r = [], a  # dong a..b co the vat qua ranh khoi
            while r < b:
                k, o = divmod(r, s.batch_size)
                n = min(b - r, s.batch_size - o)
                rows.append(s._khoi(k)[o:o + n])
                r += n
            return (np.concatenate(rows) if rows else np.empty((0, s._khoi(0).shape[1]))).astype(np.float64)  # Sequence can double
        k, o = divmod(int(idx), s.batch_size)
        return s._khoi(k)[o].astype(np.float64)


class GK:  # vo boc giong LGBMRanker cho ban_top.du_doan / oof
    def __init__(s, b):
        s.booster_, s.best_iteration_ = b, b.best_iteration

    def predict(s, X):
        return s.booster_.predict(X, num_iteration=s.best_iteration_)


def nhan(lab, i):
    y = np.zeros((len(i), 500), np.float32)
    y[np.arange(len(i)), lab[i]] = 1
    return y.ravel()


def hoc_gk(F, lab, ia, cot, seed=0, **them):  # them: tham so lgb them (gon.py: don dieu)
    es = np.random.default_rng(seed).random(len(ia)) < 0.1
    a, e = ia[~es], ia[es]
    p = dict(objective="lambdarank", learning_rate=0.05, num_leaves=T.la, bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8,
             lambdarank_truncation_level=T.cat, metric="ndcg", eval_at=[10], seed=seed, verbose=-1, **them)
    dt = lgb.Dataset(Khuc(F, a, cot), label=nhan(lab, a), group=[500] * len(a), free_raw_data=True)
    dv = lgb.Dataset(Khuc(F, e, cot), label=nhan(lab, e), group=[500] * len(e), reference=dt)
    return GK(lgb.train(p, dt, 3000, valid_sets=[dv], callbacks=[lgb.early_stopping(100, verbose=False)]))


T.hoc_gk = hoc_gk  # ban_top.oof dung ban nay


def bao(ten, s):
    import os
    mu = tot(s)
    r, so = ranks(s + mu * D.zc, D.lv, D.rv), ""
    if os.path.exists(CHINH):  # ban cu de so sanh, chi de ghi log
        s0 = np.load(CHINH)
        r0 = ranks(s0 + tot(s0) * D.zc, D.lv, D.rv)
        so = f" | so voi ban chinh {ci(1 / r[D.A], 1 / r0[D.A])}"
    ghi(f"{ten + D.SUF:50s} mu {mu}: A {fmt(r[D.A])}" + so)


def prf_g(jac=False):
    t = [D.Fg, D.Gop([np.load(R + f"dem_prf_{x}{D.SUF}.npy", mmap_mode="r") for x in D.DE])]
    return T.Ghep(*t, D.Gop([np.load(R + f"dem_jac_{x}.npy", mmap_mode="r") for x in D.DE])) if jac else T.Ghep(*t)


def prf_v(jac=False):
    t = [D.Fv, np.load(R + f"dem_prf_valid{D.SUF}.npy", mmap_mode="r")]
    return T.Ghep(*t, np.load(R + "dem_jac_valid.npy", mmap_mode="r")) if jac else T.Ghep(*t)


def j2(jac, luu=None):
    cot, t0 = COT + ([20, 21, 22, 23] if jac else []), time.time()
    m = hoc_gk(prf_g(jac), D.lg, np.flatnonzero(D.lg >= 0), cot)
    s = z(T.du_doan(m, prf_v(jac), np.arange(len(D.lv)), cot))
    ten = "giam khao 2" + (" + jac" if jac else "")
    ghi(f"  {ten}{D.SUF}: {(D.lg >= 0).sum()} cau, {m.best_iteration_} cay, {time.time() - t0:.0f} s")
    if luu:
        np.save(R + luu + D.SUF + ".npy", s)
        open(R + luu + D.SUF + ".txt", "w").write(m.booster_.model_to_string())
    bao(ten + " (Sequence)", s)


def j1():
    t0 = time.time()
    m = hoc_gk(D.Fg, D.lg, np.flatnonzero(D.lg >= 0), T.COT16)
    s = T.du_doan(m, D.Fv, np.arange(len(D.lv)), T.COT16)
    f = R + "dem_mot_" + T.TEN.replace(" ", "_") + D.SUF
    np.save(f + ".npy", s)
    open(f + ".txt", "w").write(m.booster_.model_to_string())
    ghi(f"  giam khao 1{D.SUF}: {m.best_iteration_} cay, {time.time() - t0:.0f} s")
    bao("giam khao 1 (Sequence)", z(s))


CHINH_HANG = {"DisGeNET": "_de_giau+giau1+giau2+giau3", "STITCH": ""}[T.BO]  # hang nua B / test cua ban chinh tung bo
ten_luu = lambda jac: "nhieu_de_gk2" + ("_jac" if jac else "")  # ten da luu boi j2


def nua_b(jac=False):
    LUU = ten_luu(jac)
    import os
    TEP = R + LUU + "_B_hang" + D.SUF + ".npy"
    assert not os.path.exists(TEP), "nua B da cham roi"
    s = np.load(R + LUU + D.SUF + ".npy")
    mu, B = tot(s), ~D.A
    r, so, f0 = ranks(s + mu * D.zc, D.lv, D.rv), "", R + "dem_ban_top_hang" + CHINH_HANG + ".npy"
    if os.path.exists(f0):  # chi de ghi log
        r0 = np.load(f0)
        so = f" | ban chinh B {fmt(r0[B])} | so voi ban chinh {ci(1 / r[B], 1 / r0[B])}"
    ghi(f"NUA B {LUU}{D.SUF} mu {mu}: {fmt(r[B])}" + so)
    np.save(TEP, r)


def test(jac=False):
    """PHAN=test: cham test 1 lan. Nap lai giam khao 1 va 2 da luu, kiem tra ra dung diem valid truoc khi nhin test."""
    import os
    from dem_loc import nap
    LUU, cot = ten_luu(jac), COT + ([20, 21, 22, 23] if jac else [])
    TEP = R + LUU + "_test_hang" + D.SUF + ".npy"
    KIEM = os.environ.get("LUU_DIEM")  # chi tinh lai test da cham (chay_ban_chinh.py kiem): phai ra dung hang da luu, khong ghi gi
    assert KIEM or not os.path.exists(TEP), "test da cham roi"
    assert os.path.exists(R + LUU + "_B_hang" + D.SUF + ".npy"), "cham nua B truoc"
    ten, Mb, deg, En, q, I = T.do_thi()
    assert ten == "test", "chay voi PHAN=test"
    s = np.load(R + LUU + D.SUF + ".npy")
    mu, i0 = tot(s), np.arange(1000)
    m1 = lgb.Booster(model_str=open(R + "dem_mot_" + T.TEN.replace(" ", "_") + D.SUF + ".txt").read())
    m2 = lgb.Booster(model_str=open(R + LUU + D.SUF + ".txt").read())
    assert np.allclose(T.du_doan(m1, D.Fv, i0, T.COT16), np.load(R + "dem_mot_" + T.TEN.replace(" ", "_") + D.SUF + ".npy")[i0], atol=1e-4)
    assert np.allclose(z(T.du_doan(m2, prf_v(jac), i0, cot)), s[i0], atol=1e-3), "giam khao 2 nap lai khong ra dung"
    Ft, lt, rt = nap("test")
    F0 = np.array(Ft[:, :, 0])
    P = T.ban_top_cot(F0, T.du_doan(m1, Ft, np.arange(len(lt)), T.COT16), Mb, deg, En, I, ten)
    r = ranks(z(T.du_doan(m2, (T.Ghep(Ft, P, np.load(R + "dem_jac_test.npy", mmap_mode="r")) if jac else T.Ghep(Ft, P)), np.arange(len(lt)), cot)) + mu * z(F0), lt, rt)
    if KIEM:
        assert np.allclose(r, np.load(TEP)), "khong ra dung hang test da cham"
        return print(f"kiem tra tai lap test {LUU}{D.SUF}: dung hang da cham, {fmt(r)}")
    np.save(TEP, r)
    so, f0 = "", R + "dem_ban_top_test_hang" + CHINH_HANG + ".npy"
    if os.path.exists(f0):  # chi de ghi log
        r0 = np.load(f0)
        so = f" | ban chinh test {fmt(r0)} | so voi ban chinh {ci(1 / r, 1 / r0)}"
    BGF = {"DisGeNET": "0.429/0.377/0.529", "STITCH": "0.702/0.657/0.795"}[T.BO]
    ghi(f"== TEST 1 lan {LUU}{D.SUF} mu {mu}, {len(r)} cau: {fmt(r)}{so} | BGF {BGF}")


if __name__ == "__main__":
    # tu kiem tra Khuc: lat cat vat ranh khoi va hang le khop voi D.X
    ii = np.flatnonzero(D.lg >= 0)[:300]
    k, x = Khuc(D.Fg, ii, T.COT16, B=7), D.X(D.Fg, ii, T.COT16, T.zn)
    assert np.array_equal(k[3000:5000], x[3000:5000]) and np.array_equal(k[4321], x[4321]) and len(k) == len(x)
    if CHE_DO == "kiem":
        assert D.SUF == "_de_giau+giau1+giau2+giau3"
        j2(False)
    elif CHE_DO == "j1":
        j1()
    elif CHE_DO == "oof":
        T.oof()
    elif CHE_DO == "prf":
        T.cot_prf()
    elif CHE_DO == "j2":
        j2(False, "nhieu_de_gk2")
        j2(True, "nhieu_de_gk2_jac")
    elif CHE_DO in ("B", "B_jac"):
        nua_b(CHE_DO == "B_jac")
    elif CHE_DO in ("test", "test_jac"):
        test(CHE_DO == "test_jac")
    elif CHE_DO == "j2_jac":
        j2(True, "nhieu_de_gk2_jac")
