"""
Thu thay ho so (ComplEx, can GPU) bang cach chi tu canh (EASE, luat, Jaccard ...): 1 the gioi, chi nua A valid. Khong cham nua B / test.
  vong1 : vong 1 khong ho so: xep moi nut bang EASE (phia cot, phia dong, tron) + bac ung vien (pha hoa cho nut hoi khong canh).
          So MRR, top 100, top 500 (bao nhieu dap an lot vao danh sach) voi vong 1 hien tai.
  gk    : giam khao 1 khong cot ho so tren 500 ung vien hien tai: 4 cot do thi (so duong, so cau, bac x2) + Jaccard + EASE + luat
          (+ spm, khoi). Bo cot vi tri trong danh sach vong 1 (thu tu do ho so xep), tron cuoi voi diem EASE thay diem vong 1.
          So voi giam khao 1 hien tai (16 cot, co ho so) cung cach hoc.
Chay (tu link_prediction):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/khong_ho_so.py vong1
                            DE=giau ... khong_ho_so.py gk
"""
import os
import sys
import time

import numpy as np

CHE_DO = sys.argv[1]
import canh_moi as C  # noqa: E402

R, ghi, fmt = C.R, C.ghi, C.fmt
DO_THI = [3, 4, 9, 10]  # so duong, so cau, bac ung vien, bac nut hoi: 4 cot duy nhat trong 16 cot cua dem.py khong dung ho so


def vong1():
    from dem_duong import part
    from ho_so import queries
    qv = queries(part["valid"])
    A = np.random.default_rng(0).random(len(qv)) < 0.5
    qa, r1, lam, t0 = qv[A], np.load(R + "dem_top_valid.npz")["r1"][A], C.num_cua("ease"), time.time()
    assert abs((1 / r1).mean() - 0.3483) < 5e-4, "vong 1 nua A phai la 0,3483"
    lanh = np.where(qa[:, 2] == 0, C.deg_d[C.id_d[qa[:, 0]]], C.deg_c[C.id_c[qa[:, 0]]]) == 0  # nut hoi khong co canh train

    def bao(ten, r):
        ghi(f"  khong_ho_so vong1 {ten}: {fmt(r)} | top 100 {(r <= 100).mean():.4f} | top 500 {(r <= 500).mean():.4f} "
            f"(nut hoi co canh {(r[~lanh] <= 500).mean():.4f}, khong canh {(r[lanh] <= 500).mean():.4f}) ({time.time() - t0:.0f} s)")
        return (1 / r).mean()

    ghi(f"== khong_ho_so vong1, nua A {len(qa)} cau ({lanh.sum()} cau nut hoi khong canh train), EASE num {lam}")
    bao("vong 1 hien tai (ho so + phieu - c log bac)", r1)
    Ec, Ed = C.ease_cot(lam[0]), C.ease_dong(lam[1])
    Ec /= Ec.std()
    Ed /= Ed.std()
    pop = (np.log1p(C.deg_d)[:, None] + np.log1p(C.deg_c)[None, :]).astype(np.float32)  # phan cua nut hoi la hang so trong 1 cau
    kq = {a: bao(f"EASE {a:g} cot + {1 - a:g} dong", C.hang(a * Ec + (1 - a) * Ed + 1e-4 * pop, qa)) for a in (1, 0.5, 0)}
    a = max(kq, key=kq.get)
    for e in (-0.1, 0.1, 0.3):
        bao(f"EASE {a:g} cot + {1 - a:g} dong {e:+g} log bac", C.hang(a * Ec + (1 - a) * Ed + e * pop, qa))


def luoi():  # vong1 cho thay EASE dung dau tot hon nhung top 500 it dap an hon (0,776 so voi 0,815): thu lam luoi day hon
    from dem_duong import part
    from ho_so import queries
    qv = queries(part["valid"])
    qa, t0 = qv[np.random.default_rng(0).random(len(qv)) < 0.5], time.time()
    pop = 1e-4 * (np.log1p(C.deg_d)[:, None] + np.log1p(C.deg_c)[None, :]).astype(np.float32)

    def bao(ten, S):
        r = C.hang(S + pop, qa)
        ghi(f"  khong_ho_so luoi {ten}: {fmt(r)} | top 100 {(r <= 100).mean():.4f} | top 500 {(r <= 500).mean():.4f} ({time.time() - t0:.0f} s)")

    ghi("== khong_ho_so luoi (vong 1 khong ho so, nua A; vong 1 hien tai top 500 0,8150)")
    tron = lambda lam: (lambda a, b: a / a.std() + b / b.std())(C.ease_cot(lam), C.ease_dong(lam))
    for lam in (256, 1024):
        bao(f"EASE cot + dong num {lam}", tron(lam))
    E, P = tron(64), C.spm(512)
    E /= E.std()
    P /= P.std()
    for b in (0.5, 1, 2):
        bao(f"EASE num 64 + {b:g} SPM 512", E + b * P)


def gk():
    sys.argv = sys.argv[:1] + ["gk"]  # nhieu_de doc sys.argv[1]
    import nhieu_de as H
    from dem_gk import ranks
    from dem_loc import ci, z
    T, D = H.T, H.D
    assert D.SUF == "", "1 the gioi giau: DE=giau"
    them = ["jac", "ease", "luat", "spm", "khoi"]
    nap = lambda c, ten: np.load(R + f"dem_{c}_{ten}.npy", mmap_mode="r")
    w = {c: nap(c, "valid").shape[2] for c in them}
    o = dict(zip(them, 16 + np.cumsum([0] + [w[c] for c in them])[:-1]))  # cot dau tien cua tung bang sau 16 cot cu
    Fg, Fv = T.Ghep(D.Fg, *[nap(c, "giau") for c in them]), T.Ghep(D.Fv, *[nap(c, "valid") for c in them])
    assert Fv[np.arange(2)].shape[2] == 16 + sum(w.values()) and w["ease"] == 4
    cot_cua = lambda cs: DO_THI + [j for c in cs for j in range(o[c], o[c] + w[c])]
    ev = nap("ease", "valid")
    ze = z(z(np.array(ev[:, :, 0])) + z(np.array(ev[:, :, 2])))  # diem EASE (cot + dong) thay diem vong 1 khi tron cuoi
    tot = lambda s, zc: max(D.MU, key=lambda u: (1 / ranks(s + u * zc, D.lv, D.rv)[D.A]).mean())
    goc = np.load(R + "canh_moi_gk1_goc.npy")  # giam khao 1 hien tai (16 cot co ho so), canh_moi.py gk
    mu0 = tot(goc, D.zc)
    r0 = ranks(goc + mu0 * D.zc, D.lv, D.rv)
    ghi(f"== khong_ho_so gk: giam khao 1 hien tai (16 cot, co ho so) mu {mu0}: A {fmt(r0[D.A])}")
    D.vt[:] = 0  # bo cot vi tri trong danh sach vong 1 (dem_mot.X doc bien nay)
    for ten, cs in (("do thi + jac", ["jac"]), ("do thi + jac + ease + luat", ["jac", "ease", "luat"]), ("tat ca khong ho so", them)):
        f, cot, t0 = R + "khong_ho_so_gk1_" + ten.replace(" ", "_").replace("+", "c") + ".npy", cot_cua(cs), time.time()
        if not os.path.exists(f):
            m = H.hoc_gk(Fg, D.lg, np.flatnonzero(D.lg >= 0), cot)
            np.save(f, z(T.du_doan(m, Fv, np.arange(len(D.lv)), cot)))
            ghi(f"  khong_ho_so gk {ten}: {len(cot)} cot, {m.best_iteration_} cay, {time.time() - t0:.0f} s")
        s = np.load(f)
        mu = tot(s, ze)
        r = ranks(s + mu * ze, D.lv, D.rv)
        ghi(f"== khong_ho_so gk {ten} ({len(cot)} cot) mu {mu} (tron voi EASE): A {fmt(r[D.A])} | so voi hien tai {ci(1 / r[D.A], 1 / r0[D.A])}")


if __name__ == "__main__":
    {"vong1": vong1, "luoi": luoi, "gk": gk}[CHE_DO]()
