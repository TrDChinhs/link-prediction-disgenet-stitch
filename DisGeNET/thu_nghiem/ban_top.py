"""
Them cot cho giam khao ban chot (cat100 la63 ca), chon tren nua A valid. Khong cham nua B, khong cham test.
  jac : do giong tren do thi (Jaccard hang xom, khong qua ho so): ung vien so voi dap an da biet cua nut hoi (max, TB),
        nut hoi so voi hang xom cua ung vien (max, TB).
  oof : giam khao vong truoc cham CHEO tren de giau (3 phan: hoc 2, cham 1), de diem vong truoc o de giau khong qua khop.
  prf : "ban cung top": top 5 cua vong truoc (z giam khao + mu z diem cu); moi ung vien giong top 5 toi dau
        (cos ho so TB/max, Jaccard TB, bo chinh no) + diem vong truoc. Valid dung giam khao da luu (hoc tren toan bo de giau).
  hoc : giam khao moi voi cac bo cot them, so nua A voi ban chot (0,4430).

Chay (tu link_prediction):  GIAU=0 PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/ban_top.py jac   (roi bo GIAU=0: valid)
                            ... ban_top.py oof  |  GIAU=0 ... prf  (roi valid)  |  ... ban_top.py hoc
"""

import sys
import time

import lightgbm as lgb
import numpy as np

CHE_DO = sys.argv[1]
sys.argv = sys.argv[:1] + ["khong_chay"]
import dem_mot as D  # noqa: E402
from dem_gk import fmt, ranks  # noqa: E402
from dem_loc import R, ci, ghi, z  # noqa: E402
from truy_vet import BO  # noqa: E402

TEN, K_TOP = "cat100 la63 ca", 5
MU0 = {"DisGeNET": 0.2, "STITCH": 6}.get(BO, 0.2)  # mu cua ban chot, chon tren nua A tung bo (dem_mot.py); de khac (Test/): khong_gpu.py tu chon lai
cat, la, COT16, zn = D.CH[TEN]


def do_thi():
    import torch

    import bat_ngo as B
    import dem
    Mb = (B.M > 0).astype(np.float32).tocsr()
    En = torch.nn.functional.normalize(dem.ho_so().E.weight.float(), dim=1).detach().numpy()
    q = dem.queries(dem.part[dem.KHOA])
    return dem.TEN, Mb, np.asarray(Mb.sum(1)).ravel(), En, q, np.load(dem.TEP)["I"]


def jac(Mb, deg, a, b):  # Jaccard hang xom giua tung a va tung b -> (len a, len b)
    x = (Mb[a] @ Mb[b].T).toarray()
    return x / np.maximum(deg[a][:, None] + deg[b][None, :] - x, 1)


def cot_jac():
    ten, Mb, deg, _, q, I = do_thi()
    F, t0 = np.zeros(I.shape + (4,), np.float32), time.time()
    for j, (h, c) in enumerate(zip(q[:, 0], I)):
        nb = Mb.indices[Mb.indptr[h]:Mb.indptr[h + 1]]
        if len(nb):  # phia nut hoi: ung vien giong dap an da biet nao
            S = jac(Mb, deg, c, nb)
            F[j, :, 0], F[j, :, 1] = S.max(1), S.mean(1)
        x2 = np.asarray((Mb[h] @ Mb).todense()).ravel()  # so hang xom chung cua h voi moi nut
        jh = x2 / np.maximum(deg[h] + deg - x2, 1)
        Mc = Mb[c]
        co = np.diff(Mc.indptr) > 0  # phia ung vien: nut hoi giong ai trong hang xom cua ung vien
        x = jh[Mc.indices]
        F[j, co, 2] = np.maximum.reduceat(x, Mc.indptr[:-1][co])
        F[j, co, 3] = np.add.reduceat(x, Mc.indptr[:-1][co]) / np.diff(Mc.indptr)[co]
        if j % 5000 == 0:
            print(f"{ten} jac {j}/{len(q)} {time.time() - t0:.0f}s", flush=True)
    assert np.isfinite(F).all() and F.max() <= 1
    np.save(R + f"dem_jac_{ten}.npy", F)
    ghi(f"ban_top jac {ten}: {F.shape}, TB {F.reshape(-1, 4).mean(0).round(4)}, {time.time() - t0:.0f} s")


def nhan(lab, i):
    y = np.zeros((len(i), 500), np.int32)
    y[np.arange(len(i)), lab[i]] = 1
    return y.ravel()


def hoc_gk(F, lab, ia, cot, seed=0, **them):  # them: tham so lgb them (gon.py: don dieu)
    es = np.random.default_rng(seed).random(len(ia)) < 0.1
    a, e = ia[~es], ia[es]
    m = lgb.LGBMRanker(objective="lambdarank", n_estimators=3000, learning_rate=0.05, num_leaves=la, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                       lambdarank_truncation_level=cat, random_state=seed, verbose=-1, **them)
    m.fit(D.X(F, a, cot, zn), nhan(lab, a), group=[500] * len(a), eval_set=[(D.X(F, e, cot, zn), nhan(lab, e))], eval_group=[[500] * len(e)], eval_at=[10],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def du_doan(m, F, i, cot):
    return np.concatenate([m.predict(D.X(F, i[j:j + 1000], cot, zn)).reshape(-1, 500) for j in range(0, len(i), 1000)]).astype(np.float32)


def oof():
    n, t0 = len(D.lg), time.time()
    phan = np.random.default_rng(7).integers(0, 3, n)
    s = np.zeros((n, 500), np.float32)
    for k in range(3):
        ia = np.flatnonzero((phan != k) & (D.lg >= 0))
        m = hoc_gk(D.Fg, D.lg, ia, COT16)
        s[phan == k] = du_doan(m, D.Fg, np.flatnonzero(phan == k), COT16)
        print(f"oof phan {k}: {len(ia)} cau, {m.best_iteration_} cay, {time.time() - t0:.0f}s", flush=True)
    np.save(R + f"dem_oof_giau{D.SUF}.npy", s)
    F0 = np.concatenate([np.array(g[0][:, :, 0]) for g in D.G])
    r = ranks(z(s) + MU0 * z(F0), D.lg, np.concatenate([g[2] for g in D.G]))
    ghi(f"ban_top oof giau{D.SUF} (cham cheo 3 phan): {fmt(r)}")


def cot_prf():  # DE=giau,giau1,... : chay voi GIAU=k cho tung the gioi trong DE, roi khong GIAU cho valid
    ten, Mb, deg, En, q, I = do_thi()
    F0 = np.array(np.load(R + f"dem_cot_{ten}.npy", mmap_mode="r")[:, :, 0])
    if ten == "valid":  # valid: giam khao 1 hoc tren cung cac the gioi trong DE
        gk = np.load(R + "dem_mot_" + TEN.replace(" ", "_") + D.SUF + ".npy")
    else:
        o, j = np.cumsum([0] + [len(g[1]) for g in D.G]), D.DE.index(ten)
        gk = np.load(R + f"dem_oof_giau{D.SUF}.npy")[o[j]:o[j + 1]]
    assert gk.shape == I.shape
    F = ban_top_cot(F0, gk, Mb, deg, En, I, ten)
    np.save(R + f"dem_prf_{ten}{D.SUF}.npy", F)
    ghi(f"ban_top prf {ten}{D.SUF}: {F.shape}, TB {F.reshape(-1, 4).mean(0).round(4)}")


def ban_top_cot(F0, gk, Mb, deg, En, I, ten):
    s1 = z(gk) + MU0 * z(F0)
    T = np.argsort(-s1, 1)[:, :K_TOP]
    F, t0 = np.zeros(I.shape + (4,), np.float32), time.time()
    F[..., 0] = z(s1)
    for j, c in enumerate(I):
        Ec, top = En[c], T[j]
        tu = np.arange(500)[:, None] == top[None, :]  # bo chinh no
        S = np.ma.array(Ec @ Ec[top].T, mask=tu)
        F[j, :, 1], F[j, :, 2] = S.mean(1).filled(0), S.max(1).filled(0)
        F[j, :, 3] = np.ma.array(jac(Mb, deg, c, c[top]), mask=tu).mean(1).filled(0)
        if j % 10000 == 0:
            print(f"{ten} prf {j}/{len(I)} {time.time() - t0:.0f}s", flush=True)
    assert np.isfinite(F).all()
    return F


class Ghep:  # ghep cot them vao sau 16 cot cu (doc theo khuc, mmap)
    def __init__(s, *Fs):
        s.Fs = Fs

    def __getitem__(s, i):
        return np.concatenate([np.asarray(f[i]) for f in s.Fs], 2)


def hoc():
    if D.SUF:
        return hoc_de()
    nap =lambda ten: [np.load(R + f"dem_{k}_{ten}.npy", mmap_mode="r") for k in ("jac", "prf")]
    Fg, Fv = Ghep(D.Fg, *nap("giau")), Ghep(D.Fv, *nap("valid"))
    JAC, S1, PRF = [16, 17, 18, 19], [20], [21, 22, 23]
    BO = {"+ jac": COT16 + JAC, "+ diem vong truoc": COT16 + S1, "+ diem vong truoc + ban cung top": COT16 + S1 + PRF,
          "+ jac + diem vong truoc + ban cung top": COT16 + JAC + S1 + PRF}
    r0 = ranks(z(np.load(R + "dem_mot_" + TEN.replace(" ", "_") + ".npy")) + MU0 * D.zc, D.lv, D.rv)
    ghi(f"== ban_top hoc: ban chot A {fmt(r0[D.A])}")
    ig = np.flatnonzero(D.lg >= 0)
    for ten, cot in BO.items():
        t0 = time.time()
        m = hoc_gk(Fg, D.lg, ig, cot)
        s = z(du_doan(m, Fv, np.arange(len(D.lv)), cot))
        np.save(R + "dem_ban_top_" + ten.replace(" ", "_").replace("+", "c") + ".npy", s)
        mu = max(D.MU, key=lambda u: (1 / ranks(s + u * D.zc, D.lv, D.rv)[D.A]).mean())
        r = ranks(s + mu * D.zc, D.lv, D.rv)
        ghi(f"{ten:40s} ({m.best_iteration_} cay, {time.time() - t0:.0f} s) mu {mu}: A {fmt(r[D.A])} | so voi ban chot {ci(1 / r[D.A], 1 / r0[D.A])}")


CHON = "+ diem vong truoc + ban cung top"  # chon tren nua A ca hai bo (jac bo vi giam STITCH)


def hoc_de():
    """Giam khao 2 (cau hinh CHON) luyen tren nhieu the gioi giau, nua A. So voi ban chot moi (1 the gioi) va giam khao 1 cung cac the gioi."""
    Fg = Ghep(D.Fg, D.Gop([np.load(R + f"dem_prf_{t}{D.SUF}.npy", mmap_mode="r") for t in D.DE]))
    Fv = Ghep(D.Fv, np.load(R + f"dem_prf_valid{D.SUF}.npy", mmap_mode="r"))
    cot, t0 = COT16 + [16, 17, 18, 19], time.time()
    so = {"ban chot (1 the gioi)": np.load(R + "dem_ban_top_" + CHON.replace(" ", "_").replace("+", "c") + ".npy"),
          "giam khao 1" + D.SUF: z(np.load(R + "dem_mot_" + TEN.replace(" ", "_") + D.SUF + ".npy"))}
    m = hoc_gk(Fg, D.lg, np.flatnonzero(D.lg >= 0), cot)
    s = z(du_doan(m, Fv, np.arange(len(D.lv)), cot))
    np.save(R + "dem_ban_top_" + CHON.replace(" ", "_").replace("+", "c") + D.SUF + ".npy", s)
    open(R + "dem_ban_top_gk2" + D.SUF + ".txt", "w").write(m.booster_.model_to_string())
    tot = lambda x: max(D.MU, key=lambda u: (1 / ranks(x + u * D.zc, D.lv, D.rv)[D.A]).mean())  # mu chon tren A cho moi ban
    mu = tot(s)
    r = ranks(s + mu * D.zc, D.lv, D.rv)
    ghi(f"== ban_top {CHON}{D.SUF} ({(D.lg >= 0).sum()} cau, {m.best_iteration_} cay, {time.time() - t0:.0f} s) mu {mu}: A {fmt(r[D.A])}")
    for ten, x in so.items():
        r0 = ranks(x + tot(x) * D.zc, D.lv, D.rv)
        ghi(f"   so voi {ten}: A {fmt(r0[D.A])} | {ci(1 / r[D.A], 1 / r0[D.A])}")


def nua_b():
    import os
    TEP = R + "dem_ban_top_hang" + D.SUF + ".npy"
    assert not D.SUF or not os.path.exists(TEP), "nua B da cham roi"
    s = np.load(R + "dem_ban_top_" + CHON.replace(" ", "_").replace("+", "c") + D.SUF + ".npy")
    mu = max(D.MU, key=lambda u: (1 / ranks(s + u * D.zc, D.lv, D.rv)[D.A]).mean())  # chon lai tren A, giong hoc()
    r = ranks(s + mu * D.zc, D.lv, D.rv)
    r0 = ranks(z(np.load(R + "dem_mot_" + TEN.replace(" ", "_") + ".npy")) + MU0 * D.zc, D.lv, D.rv)
    B = ~D.A
    ghi(f"NUA B ban_top {CHON}{D.SUF} mu {mu}: {fmt(r[B])} | ban chot B {fmt(r0[B])} | so voi ban chot {ci(1 / r[B], 1 / r0[B])} | so voi vong 1 {ci(1 / r[B], 1 / D.rv[B])}")
    if D.SUF:  # so voi ban chinh hien tai (ban cung top, 1 the gioi)
        r2 = np.load(R + "dem_ban_top_hang.npy")
        ghi(f"   so voi ban cung top 1 the gioi B {fmt(r2[B])}: {ci(1 / r[B], 1 / r2[B])}")
    np.save(TEP, r)


def test():
    """PHAN=test: cham test 1 lan ban moi. Hoc lai giam khao 2 (cung hat) va kiem tra dung so valid da bao truoc khi nhin test."""
    import os
    TEP = R + "dem_ban_top_test_hang" + D.SUF + ".npy"
    assert not os.path.exists(TEP), "test da cham roi"
    MU, NUA_B, BGF = {("DisGeNET", ""): (0.2, 0.4586, "0.429/0.377/0.529"), ("STITCH", ""): (4, 0.7060, "0.702/0.657/0.795"),
                      ("DisGeNET", "_de_giau+giau1+giau2+giau3"): (0.1, 0.4642, "0.429/0.377/0.529")}[BO, D.SUF]
    ten, Mb, deg, En, q, I = do_thi()
    assert ten == "test", "chay voi PHAN=test"
    cot = COT16 + [16, 17, 18, 19]  # = 16 cot + diem vong truoc + 3 cot ban cung top (thu tu nhu luc hoc, khong co jac)
    pg = D.Gop([np.load(R + f"dem_prf_{t}{D.SUF}.npy", mmap_mode="r") for t in D.DE])
    pv = np.load(R + f"dem_prf_valid{D.SUF}.npy", mmap_mode="r")
    m = hoc_gk(Ghep(D.Fg, pg), D.lg, np.flatnonzero(D.lg >= 0), cot)
    s = z(du_doan(m, Ghep(D.Fv, pv), np.arange(len(D.lv)), cot))
    assert np.allclose(s, np.load(R + "dem_ban_top_" + CHON.replace(" ", "_").replace("+", "c") + D.SUF + ".npy"), atol=1e-4), "hoc lai khong ra dung"
    assert max(D.MU, key=lambda u: (1 / ranks(s + u * D.zc, D.lv, D.rv)[D.A]).mean()) == MU
    assert abs((1 / ranks(s + MU * D.zc, D.lv, D.rv)[~D.A]).mean() - NUA_B) < 5e-5
    open(R + "dem_ban_top_gk2" + D.SUF + ".txt", "w").write(m.booster_.model_to_string())
    # diem vong truoc tren test: giam khao 1 da luu (cung cac the gioi trong DE)
    from dem_loc import nap
    Ft, lt, rt = nap("test")
    m1 = lgb.Booster(model_str=open(R + "dem_mot_" + TEN.replace(" ", "_") + D.SUF + ".txt").read())
    i0 = np.arange(1000)  # giam khao 1 nap lai phai ra dung diem valid da luu
    assert np.allclose(du_doan(m1, D.Fv, i0, COT16), np.load(R + "dem_mot_" + TEN.replace(" ", "_") + D.SUF + ".npy")[i0], atol=1e-4)
    F0 = np.array(Ft[:, :, 0])
    gk = du_doan(m1, Ft, np.arange(len(lt)), COT16)
    r_cu = np.load(R + "dem_test_hang.npy")
    if not D.SUF:  # phai ra lai dung hang test cua ban chot
        assert np.allclose(ranks(z(gk) + MU0 * z(F0), lt, rt), r_cu)
    P = ban_top_cot(F0, gk, Mb, deg, En, I, ten)
    r = ranks(z(du_doan(m, Ghep(Ft, P), np.arange(len(lt)), cot)) + MU * z(F0), lt, rt)
    np.save(TEP, r)
    ghi(f"== TEST 1 lan ban_top {CHON}{D.SUF} mu {MU}, {len(r)} cau: {fmt(r)} | ban chot test {fmt(r_cu)} | so voi ban chot {ci(1 / r, 1 / r_cu)} "
        f"| so voi vong 1 {ci(1 / r, 1 / rt)} | BGF {BGF}")
    if D.SUF:
        r2 = np.load(R + "dem_ban_top_test_hang.npy")
        ghi(f"   so voi ban cung top 1 the gioi test {fmt(r2)}: {ci(1 / r, 1 / r2)}")


if __name__ == "__main__":
    {"jac": cot_jac, "oof": oof, "prf": cot_prf, "hoc": hoc, "B": nua_b, "test": test}[CHE_DO]()
