"""
Nang cap ban chinh (4 the gioi + ban cung top, nua A 0,4593). Chon tren nua A valid, khong cham nua B / test o day.
  seed : hoc lai giam khao 2 voi hat 1, 2, 3 (hat 0 = ban chinh da luu), gop trung binh z, so nua A voi ban chinh.

Chay (tu link_prediction):  DE=giau,giau1,giau2,giau3 PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/nang_cap.py seed
"""

import os
import sys
import time

import numpy as np

CHE_DO = sys.argv[1]  # ban_top ghi de sys.argv khi import
import ban_top as T  # noqa: E402
from dem_gk import fmt, ranks  # noqa: E402
from dem_loc import R, ci, ghi, z

D = T.D
assert D.SUF == "_de_giau+giau1+giau2+giau3", "chay voi DE=giau,giau1,giau2,giau3"
COT = T.COT16 + [16, 17, 18, 19]
TEP0 = R + "dem_ban_top_" + T.CHON.replace(" ", "_").replace("+", "c") + D.SUF + ".npy"
tot = lambda s: max(D.MU, key=lambda u: (1 / ranks(s + u * D.zc, D.lv, D.rv)[D.A]).mean())


def bao(ten, s, s0):
    mu, mu0 = tot(s), tot(s0)
    r, r0 = ranks(s + mu * D.zc, D.lv, D.rv), ranks(s0 + mu0 * D.zc, D.lv, D.rv)
    ghi(f"{ten:28s} mu {mu}: A {fmt(r[D.A])} | so voi ban chinh {ci(1 / r[D.A], 1 / r0[D.A])}")


def seed():
    Fg = T.Ghep(D.Fg, D.Gop([np.load(R + f"dem_prf_{t}{D.SUF}.npy", mmap_mode="r") for t in D.DE]))
    Fv = T.Ghep(D.Fv, np.load(R + f"dem_prf_valid{D.SUF}.npy", mmap_mode="r"))
    s0 = np.load(TEP0)
    S, ig = [s0], np.flatnonzero(D.lg >= 0)
    ghi(f"== nang_cap seed: ban chinh A {fmt(ranks(s0 + tot(s0) * D.zc, D.lv, D.rv)[D.A])}")
    for k in (1, 2, 3):
        f = R + f"nang_cap_gk2_seed{k}.npy"
        if not os.path.exists(f):
            t0 = time.time()
            m = T.hoc_gk(Fg, D.lg, ig, COT, seed=k)
            np.save(f, z(T.du_doan(m, Fv, np.arange(len(D.lv)), COT)))
            ghi(f"  hat {k}: {m.best_iteration_} cay, {time.time() - t0:.0f} s")
        S.append(np.load(f))
        bao(f"hat {k} mot minh", S[-1], s0)
        bao(f"gop {len(S)} hat", z(np.mean(S, 0)), s0)


MU2 = 0.1  # mu cua ban chinh (chon tren nua A)


def oof2():
    """Giam khao 2 cham CHEO 3 phan tren de giau (khong cham chinh cau no hoc), de vong 3 co diem vong truoc khong qua khop."""
    Fg = T.Ghep(D.Fg, D.Gop([np.load(R + f"dem_prf_{t}{D.SUF}.npy", mmap_mode="r") for t in D.DE]))
    n, t0 = len(D.lg), time.time()
    phan = np.random.default_rng(7).integers(0, 3, n)
    s = np.zeros((n, 500), np.float32)
    for k in range(3):
        ia = np.flatnonzero((phan != k) & (D.lg >= 0))
        m = T.hoc_gk(Fg, D.lg, ia, COT)
        s[phan == k] = T.du_doan(m, Fg, np.flatnonzero(phan == k), COT)
        print(f"oof2 phan {k}: {m.best_iteration_} cay, {time.time() - t0:.0f}s", flush=True)
    np.save(R + f"nang_cap_oof2{D.SUF}.npy", s)
    F0 = np.concatenate([np.array(g[0][:, :, 0]) for g in D.G])
    ghi(f"nang_cap oof2 (giam khao 2 cham cheo): {fmt(ranks(z(s) + MU2 * z(F0), D.lg, np.concatenate([g[2] for g in D.G])))}")


def prf2():  # GIAU=k cho tung the gioi, roi khong GIAU cho valid (nhu ban_top.py prf)
    ten, Mb, deg, En, q, I = T.do_thi()
    F0 = np.array(np.load(R + f"dem_cot_{ten}.npy", mmap_mode="r")[:, :, 0])
    if ten == "valid":
        gk = np.load(TEP0)
    else:
        o, j = np.cumsum([0] + [len(g[1]) for g in D.G]), D.DE.index(ten)
        gk = np.load(R + f"nang_cap_oof2{D.SUF}.npy")[o[j]:o[j + 1]]
    assert gk.shape == I.shape
    T.MU0 = MU2  # ban_top_cot dung MU0 de tron diem vong truoc
    F = T.ban_top_cot(F0, gk, Mb, deg, En, I, ten)
    np.save(R + f"nang_cap_prf2_{ten}.npy", F)
    ghi(f"nang_cap prf2 {ten}: {F.shape}, TB {F.reshape(-1, 4).mean(0).round(4)}")


def hoc3():
    nap2 = lambda t: np.load(R + f"nang_cap_prf2_{t}.npy", mmap_mode="r")
    Fg = T.Ghep(D.Fg, D.Gop([np.load(R + f"dem_prf_{t}{D.SUF}.npy", mmap_mode="r") for t in D.DE]), D.Gop([nap2(t) for t in D.DE]))
    Fv = T.Ghep(D.Fv, np.load(R + f"dem_prf_valid{D.SUF}.npy", mmap_mode="r"), nap2("valid"))
    s0, t0 = np.load(TEP0), time.time()
    for ten, cot in {"vong 3 (24 cot)": COT + [20, 21, 22, 23], "vong 3 chi them diem vong 2": COT + [20]}.items():
        m = T.hoc_gk(Fg, D.lg, np.flatnonzero(D.lg >= 0), cot)
        s = z(T.du_doan(m, Fv, np.arange(len(D.lv)), cot))
        np.save(R + "nang_cap_" + ten.split(" (")[0].replace(" ", "_") + f"_{len(cot)}.npy", s)
        ghi(f"  {ten}: {m.best_iteration_} cay, {time.time() - t0:.0f} s")
        bao(ten, s, s0)


def jac():
    """Giam khao 2 + 4 cot Jaccard (ban_top.py jac, tinh cho tung the gioi), 4 the gioi. DisGeNET 1 the gioi tung +0,0047 nhung STITCH giam."""
    nj = lambda t: np.load(R + f"dem_jac_{t}.npy", mmap_mode="r")
    Fg = T.Ghep(D.Fg, D.Gop([np.load(R + f"dem_prf_{t}{D.SUF}.npy", mmap_mode="r") for t in D.DE]), D.Gop([nj(t) for t in D.DE]))
    Fv = T.Ghep(D.Fv, np.load(R + f"dem_prf_valid{D.SUF}.npy", mmap_mode="r"), nj("valid"))
    cot, t0 = COT + [20, 21, 22, 23], time.time()
    m = T.hoc_gk(Fg, D.lg, np.flatnonzero(D.lg >= 0), cot)
    s = z(T.du_doan(m, Fv, np.arange(len(D.lv)), cot))
    np.save(R + "nang_cap_jac.npy", s)
    open(R + "nang_cap_jac_gk.txt", "w").write(m.booster_.model_to_string())
    ghi(f"  giam khao 2 + jac: {m.best_iteration_} cay, {time.time() - t0:.0f} s")
    bao("giam khao 2 + jac", s, np.load(TEP0))


if __name__ == "__main__":
    {"seed": seed, "oof2": oof2, "prf2": prf2, "hoc3": hoc3, "jac": jac}[CHE_DO]()
