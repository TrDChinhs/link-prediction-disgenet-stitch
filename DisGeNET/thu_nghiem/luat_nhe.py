"""
Ban nhe (1 the gioi giau + ban cung top) co them cot cach moi (canh_moi.py, mac dinh luat ket hop) o ca giam khao 1 va 2.
Cung cach hoc LGBMRanker cua ban_top.py nen so thang voi ban nhe hien tai tren nua A. Nua B cham 1 lan (che do B), test 1 lan (che do test).
  j1  : giam khao 1 (16 cot + cot them) hoc tren de giau -> diem valid; cham cheo 3 phan tren de giau (oof, chia nhu ban_top)
  prf : cot ban cung top tu diem giam khao 1 moi (GIAU=0: de giau, tu oof; khong GIAU: valid)
  j2  : giam khao 2 (16 cot + diem vong truoc + 3 cot ban cung top + cot them) -> so nua A voi ban nhe hien tai
  B   : nua B 1 lan cho bien the thang o nua A (THEM=luat thang luat,ease: -0,0009 o nua A)
  test: PHAN=test, cham test 1 lan (can dem_luat_test.npy: PHAN=test ... canh_moi.py cot luat), nguoi dung dong y 2026-11-20
Nhieu the gioi (2026-11-21): DE=giau,giau1,...,giau9 JAC=1 = ban chinh 10 the gioi + jac (jac chi o giam khao 2) them luat o ca 2 giam khao.
  Can dem_luat_giau<k>.npy (GIAU=k ... canh_moi.py cot luat); giam khao hoc bang lgb.Sequence cua nhieu_de.py; prf voi GIAU=0..9 roi valid;
  file co duoi _de_<...>, so voi ban chinh 10 the gioi + jac (nhieu_de_gk2_jac_*). Nguoi dung dong y cham nua B + test khi xong (2026-11-21).
Chay (tu link_prediction):  THEM=luat PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/luat_nhe.py j1
                            GIAU=0 ... prf  |  ... prf  |  ... j2
"""
import os
import sys
import time

import numpy as np

CHE_DO = sys.argv[1]
sys.argv = sys.argv[:1] + ["khong_chay"]  # ban_top doc sys.argv[1] khi import
import ban_top as T  # noqa: E402
from dem_gk import fmt, ranks  # noqa: E402
from dem_loc import R, ci, ghi, z  # noqa: E402

D = T.D
if D.SUF:
    import nhieu_de  # noqa: F401  gan T.hoc_gk = ban lgb.Sequence (ma tran nhieu the gioi qua lon cho RAM)
JAC = bool(os.environ.get("JAC"))  # 4 cot Jaccard (dem_jac_*) chi o giam khao 2, nhu ban chinh nhieu the gioi
THEM = os.environ.get("THEM", "luat").split(",")
TEN = "+".join(THEM)
T2 = TEN + ("_jac" if JAC else "")  # ten file tu giam khao 2 tro di


def mo(f, ten):  # f.format(the gioi); ben hoc ("giau"): cac the gioi trong DE xep noi nhau nhu D.Fg
    x = [np.load(R + f.format(t), mmap_mode="r") for t in (D.DE if ten == "giau" else [ten])]
    return D.Gop(x) if len(x) > 1 else x[0]


nap = lambda ten: [mo(f"dem_{c}_{{}}.npy", ten) for c in THEM]
prf2 = lambda ten: [mo(f"luat_nhe_prf_{TEN}_{{}}{D.SUF}.npy", ten)] + ([mo("dem_jac_{}.npy", ten)] if JAC else [])
N_THEM = sum(x.shape[2] for x in nap("valid"))
COT1 = T.COT16 + list(range(16, 16 + N_THEM))
COT2 = T.COT16 + list(range(16, 20 + 4 * JAC + N_THEM))  # + 4 cot ban cung top (+ 4 jac) + cot them
tot = lambda x: max(D.MU, key=lambda u: (1 / ranks(x + u * D.zc, D.lv, D.rv)[D.A]).mean())  # mu chon tren nua A
if D.SUF:  # ban so sanh: ten, diem z valid, hang valid day du, hang test
    SO, S0, H0, HT0 = "ban chinh" + D.SUF + " + jac", *(f"nhieu_de_gk2_jac{x}{D.SUF}" for x in ("", "_B_hang", "_test_hang"))
else:
    SO, S0, H0, HT0 = "ban nhe hien tai", "dem_ban_top_" + T.CHON.replace(" ", "_").replace("+", "c"), "dem_ban_top_hang", "dem_ban_top_test_hang"


def j1():
    Fg, Fv, t0 = T.Ghep(D.Fg, *nap("giau")), T.Ghep(D.Fv, *nap("valid")), time.time()
    m = T.hoc_gk(Fg, D.lg, np.flatnonzero(D.lg >= 0), COT1)
    s = T.du_doan(m, Fv, np.arange(len(D.lv)), COT1)
    np.save(R + f"luat_nhe_gk1_{TEN}{D.SUF}.npy", s)
    open(R + f"luat_nhe_gk1_{TEN}{D.SUF}.txt", "w").write(m.booster_.model_to_string())
    mu = tot(z(s))
    r = ranks(z(s) + mu * D.zc, D.lv, D.rv)
    so = ""
    f0 = R + "dem_mot_" + T.TEN.replace(" ", "_") + D.SUF + ".npy"
    if os.path.exists(f0):  # ban cu de so sanh, chi de ghi log; chay lai tu dau thi khong co
        s0 = z(np.load(f0))
        mu0 = tot(s0)
        r0 = ranks(s0 + mu0 * D.zc, D.lv, D.rv)
        so = f" | ban chot (giam khao 1) mu {mu0} A {fmt(r0[D.A])} | {ci(1 / r[D.A], 1 / r0[D.A])}"
    ghi(f"== luat_nhe{D.SUF} giam khao 1 + {TEN} ({m.best_iteration_} cay, {time.time() - t0:.0f} s) mu {mu}: A {fmt(r[D.A])}" + so)
    n = len(D.lg)
    phan = np.random.default_rng(7).integers(0, 3, n)  # nhu ban_top.oof
    o = np.zeros((n, 500), np.float32)
    for k in range(3):
        mk = T.hoc_gk(Fg, D.lg, np.flatnonzero((phan != k) & (D.lg >= 0)), COT1)
        o[phan == k] = T.du_doan(mk, Fg, np.flatnonzero(phan == k), COT1)
        print(f"oof phan {k}: {mk.best_iteration_} cay, {time.time() - t0:.0f} s", flush=True)
    np.save(R + f"luat_nhe_oof_{TEN}{D.SUF}.npy", o)
    ghi(f"   luat_nhe oof {TEN}{D.SUF}: xong, {time.time() - t0:.0f} s")


def prf():
    ten, Mb, deg, En, q, I = T.do_thi()
    F0 = np.array(np.load(R + f"dem_cot_{ten}.npy", mmap_mode="r")[:, :, 0])
    if ten == "valid":
        gk = np.load(R + f"luat_nhe_gk1_{TEN}{D.SUF}.npy")
    else:  # oof xep noi cac the gioi trong DE (nhu ban_top.cot_prf): lay khuc cua the gioi nay
        o, j = np.cumsum([0] + [len(g[1]) for g in D.G]), D.DE.index(ten)
        gk = np.array(np.load(R + f"luat_nhe_oof_{TEN}{D.SUF}.npy", mmap_mode="r")[o[j]:o[j + 1]])
    assert gk.shape == I.shape
    F = T.ban_top_cot(F0, gk, Mb, deg, En, I, ten)
    np.save(R + f"luat_nhe_prf_{TEN}_{ten}{D.SUF}.npy", F)
    ghi(f"   luat_nhe prf {TEN} {ten}{D.SUF}: {F.shape}")


def j2():
    Fg, Fv, t0 = T.Ghep(D.Fg, *prf2("giau"), *nap("giau")), T.Ghep(D.Fv, *prf2("valid"), *nap("valid")), time.time()
    m = T.hoc_gk(Fg, D.lg, np.flatnonzero(D.lg >= 0), COT2)
    s = z(T.du_doan(m, Fv, np.arange(len(D.lv)), COT2))
    np.save(R + f"luat_nhe_gk2_{T2}{D.SUF}.npy", s)
    open(R + f"luat_nhe_gk2_{T2}{D.SUF}.txt", "w").write(m.booster_.model_to_string())
    mu = tot(s)
    r = ranks(s + mu * D.zc, D.lv, D.rv)
    so = ""
    if os.path.exists(R + S0 + ".npy"):  # ban so sanh (z), chi de ghi log
        s0 = np.load(R + S0 + ".npy")
        mu0 = tot(s0)
        r0 = ranks(s0 + mu0 * D.zc, D.lv, D.rv)
        so = f" | {SO} mu {mu0} A {fmt(r0[D.A])} | {ci(1 / r[D.A], 1 / r0[D.A])} | H@10 {ci(r[D.A] <= 10, r0[D.A] <= 10)}"
    ghi(f"== luat_nhe{D.SUF} + {T2} ({m.best_iteration_} cay, {time.time() - t0:.0f} s) mu {mu}: A {fmt(r[D.A])}" + so)


def test():
    """PHAN=test, cham 1 lan (ban da qua nua A + nua B). Giam khao 1, 2 da luu: nap lai phai ra dung diem valid da luu, mu chon tren nua A."""
    import lightgbm as lgb
    from dem_loc import nap as nap_v1
    TEP = R + f"luat_nhe_test_hang_{T2}{D.SUF}.npy"
    LUU = os.environ.get("LUU_DIEM")  # chi tinh lai diem test da cham de tron (tron2.py): phai ra dung hang da luu
    assert LUU or not os.path.exists(TEP), "test da cham roi"
    ten, Mb, deg, En, q, I = T.do_thi()
    assert ten == "test", "chay voi PHAN=test"
    s2 = np.load(R + f"luat_nhe_gk2_{T2}{D.SUF}.npy")
    mu = tot(s2)
    assert np.allclose(ranks(s2 + mu * D.zc, D.lv, D.rv), np.load(R + f"luat_nhe_B_hang_{T2}{D.SUF}.npy"))  # dung hang valid da bao
    m1 = lgb.Booster(model_str=open(R + f"luat_nhe_gk1_{TEN}{D.SUF}.txt").read())
    m2 = lgb.Booster(model_str=open(R + f"luat_nhe_gk2_{T2}{D.SUF}.txt").read())
    i0 = np.arange(1000)
    assert np.allclose(T.du_doan(m1, T.Ghep(D.Fv, *nap("valid")), i0, COT1), np.load(R + f"luat_nhe_gk1_{TEN}{D.SUF}.npy")[i0], atol=1e-4)
    assert np.allclose(z(T.du_doan(m2, T.Ghep(D.Fv, *prf2("valid"), *nap("valid")), i0, COT2)), s2[i0], atol=1e-3)  # nhu nhieu_de.test
    Ft, lt, rt = nap_v1("test")
    F0 = np.array(Ft[:, :, 0])
    gk = T.du_doan(m1, T.Ghep(Ft, *nap("test")), np.arange(len(lt)), COT1)
    P = T.ban_top_cot(F0, gk, Mb, deg, En, I, ten)  # MU0 mac dinh nhu luc tao cot ban cung top cho valid / de giau
    J = [mo("dem_jac_{}.npy", "test")] if JAC else []
    s = z(T.du_doan(m2, T.Ghep(Ft, P, *J, *nap("test")), np.arange(len(lt)), COT2)) + mu * z(F0)
    r = ranks(s, lt, rt)
    if LUU:
        assert np.allclose(r, np.load(TEP)), "khong ra dung hang test da cham"
        np.save(R + f"luat_nhe_test_diem_{T2}{D.SUF}.npy", s.astype(np.float32))
        return
    np.save(TEP, r)
    so = ""
    if os.path.exists(R + HT0 + ".npy"):  # chi de ghi log
        r0 = np.load(R + HT0 + ".npy")
        so = f" | {SO} test {fmt(r0)} | {ci(1 / r, 1 / r0)} | H@10 {ci(r <= 10, r0 <= 10)}"
    ghi(f"== TEST 1 lan luat_nhe{D.SUF} + {T2} mu {mu}, {len(r)} cau: {fmt(r)}{so} | BGF 0.429/0.377/0.529")


def nua_b():  # chi cho bien the thang o nua A, cham 1 lan
    TEP = R + f"luat_nhe_B_hang_{T2}{D.SUF}.npy"
    assert not os.path.exists(TEP), "nua B da cham roi"
    s = np.load(R + f"luat_nhe_gk2_{T2}{D.SUF}.npy")
    mu, B = tot(s), ~D.A
    r, so = ranks(s + mu * D.zc, D.lv, D.rv), ""
    if os.path.exists(R + H0 + ".npy"):  # chi de ghi log
        r0 = np.load(R + H0 + ".npy")
        so = f" | {SO} B {fmt(r0[B])} | {ci(1 / r[B], 1 / r0[B])} | H@10 {ci(r[B] <= 10, r0[B] <= 10)}"
    ghi(f"NUA B luat_nhe{D.SUF} + {T2} mu {mu}: {fmt(r[B])}" + so)
    np.save(TEP, r)


if __name__ == "__main__":
    {"j1": j1, "prf": prf, "j2": j2, "B": nua_b, "test": test}[CHE_DO]()
