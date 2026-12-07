"""
Ban nhe KHONG GPU (1 the gioi giau + ban cung top), chi tu canh train, khong ho so ComplEx. Chon tren nua A valid, khong cham nua B / test.
  top : vong 1 = EASE (phia cot + phia dong, moi phia chia do lech chuan, tron 0,5/0,5) + 1e-4 log bac ung vien (pha hoa cho nut hoi
        khong canh) -> 500 ung vien, hang loc cua dap an (khong_ho_so.py vong1: nua A MRR 0,3820, top 500 0,776)
  cot : 5 cot co ban (diem EASE, so duong, so cau, bac ung vien, bac nut hoi = cot 0/3/4/9/10 cua dem.py khong phan ho so)
        + Jaccard (nhu ban_top.py jac) + EASE + luat (canh_moi.py cot)
  svd : 7 cot "giong dap an da biet" nhu cot 5-8, 11-13 cua dem.py nhung bang vector SVD thay vector ho so (giam khao dung khi SVD=1)
  j1  : giam khao 1 (17 cot, SVD=1: 24) hoc tren de giau -> diem valid; cham cheo 3 phan tren de giau (cho ban cung top)
  prf : ban cung top (ban_top.ban_top_cot) voi vector SVD cua do thi thay vector ho so (GIAU=0: de giau, khong GIAU: valid)
  j2  : giam khao 2 (+ 4 cot ban cung top) -> so nua A voi ban nhe co GPU (0,4523) va ban nhe + luat (0,4586)
  B   : nua B 1 lan | test: PHAN=test (sau top, cot, svd voi PHAN=test), cham test 1 lan (nguoi dung dong y 2026-11-20, ban SVD=1)
Nhieu the gioi (thu 2026-11-20): top, cot, svd voi GIAU=1,2,3; roi DE=giau,giau1,giau2,giau3 cho j1, prf (GIAU=k tung the gioi + valid), j2
  -> file khong_gpu_svd_de_<...>_*, giam khao hoc bang lgb.Sequence cua nhieu_de.py (ma tran day du qua lon cho RAM).
File rieng (tien to ease_ / khong_gpu_, SVD=1: khong_gpu_svd_), khong ghi de ban chinh. Chay (tu link_prediction), luon voi VONG1=ease:
  VONG1=ease PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/khong_gpu.py top   (roi GIAU=0 ... top; tuong tu cot, svd)
  VONG1=ease DE=giau ... khong_gpu.py j1  |  GIAU=0 ... prf  |  ... prf  |  ... j2     (them SVD=1: ban co 7 cot SVD)
"""
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch

CHE_DO = sys.argv[1]
assert os.environ.get("VONG1") == "ease", "chay voi VONG1=ease: dem_loc / canh_moi doc ghi file ease_*, khong dung file cua ban chinh"
import canh_moi as C  # noqa: E402
from dem_duong import N, known, part  # noqa: E402
from ho_so import queries  # noqa: E402
from truy_vet import rank_true  # noqa: E402

R, fmt, TEN, K = C.R, C.fmt, C.TEN, 500
SVD = bool(os.environ.get("SVD"))  # giam khao co them 7 cot SVD; file rieng, khong ghi de ban khong GPU dau tien
DE = os.environ.get("DE", "giau").split(",")
SUF = "" if DE == ["giau"] else "_de_" + "+".join(DE)  # nhu dem_mot.py: nhieu the gioi giau -> file rieng
TG = ("khong_gpu_svd" if SVD else "khong_gpu") + SUF
THEM = ("jac", "ease", "luat") + (("svd",) if SVD else ())
COT1 = list(range(17 + 7 * SVD))  # 5 cot co ban + 4 Jaccard + 4 EASE + 4 luat (+ 7 SVD)
SO10 = [("ban khong GPU 4 the gioi", "khong_gpu_svd_de_giau+giau1+giau2+giau3_hang.npy"),  # hang valid day du (nua A, nua B)
        ("ban chinh 10 the gioi + jac", "nhieu_de_gk2_jac_B_hang_de_giau+giau1+giau2+giau3+giau4+giau5+giau6+giau7+giau8+giau9.npy")]


def ghi(s):
    print(s, flush=True)
    with open(R + "khong_gpu.txt", "a", encoding="utf-8") as f:
        f.write(time.strftime("%m-%d %H:%M ") + f"[{C.BO}{C.TAG}] " + s + "\n")


def bang_ease():
    lam = C.num_cua("ease")
    E = C.ease_cot(lam[0])
    E *= 0.5 / E.std()
    Ed = C.ease_dong(lam[1])
    E += Ed * (0.5 / Ed.std())
    del Ed
    E += 1e-4 * (np.log1p(C.deg_d)[:, None] + np.log1p(C.deg_c)[None, :]).astype(np.float32)
    return E


def top():
    q, t0 = queries(part[C.KHOA]), time.time()
    E = bang_ease()
    I, BA, r1 = np.zeros((len(q), K), np.int32), np.zeros((len(q), K), np.float32), np.zeros(len(q))
    for d, M_, ih, it, goc in ((0, E, C.id_d, C.id_c, C.CUOI), (1, np.ascontiguousarray(E.T), C.id_c, C.id_d, C.DAU)):
        j = np.flatnonzero(q[:, 2] == d)
        for b in range(0, len(j), 1000):
            k = j[b:b + 1000]
            h, t = q[k, 0], q[k, 1]
            s = torch.as_tensor(M_[ih[h]])
            filt = [it[list(known[(a, d)] - {c})] for a, c in zip(h, t)]
            r1[k] = rank_true(s, torch.as_tensor(it[t]), filt).numpy()
            for i, f in enumerate(filt):
                s[i, torch.as_tensor(f, dtype=torch.long)] = -float("inf")
            v, idx = s.topk(min(K, s.shape[1]), 1)
            v, g = v.numpy(), goc[idx.numpy()]
            if v.shape[1] < K or np.isinf(v).any():  # STITCH: phia dau chi 100 nut -> o trong va nut da biet (-inf) lap bang nut phia kia
                v, g = np.pad(v, ((0, 0), (0, K - v.shape[1])), constant_values=-np.inf), np.pad(g, ((0, 0), (0, K - g.shape[1])))
                p = np.arange(K) - np.isfinite(v).sum(1, keepdims=True)  # vi tri trong phan lap (>= 0); -inf o cuoi vi topk xep giam
                lap, khac = p >= 0, (C.DAU if d == 0 else C.CUOI)  # khac loai: khong bao gio la dap an
                assert p.max() < len(khac)
                g[lap] = khac[p[lap]]
                v = np.where(lap, np.where(lap, np.inf, v).min(1, keepdims=True) - 1, v)  # diem thap hon moi ung vien that
            I[k], BA[k] = g, v
    hit = I == q[:, 1:2]
    lab = np.where(hit.any(1), hit.argmax(1), -1)
    lech = ((r1 <= 400) & (lab < 0)).sum()  # chi co the do hoa diem quanh hang 500
    assert lech <= 1e-3 * len(q), f"{lech} dap an hang <= 400 ma khong co trong danh sach"
    np.savez(R + f"ease_top_{TEN}.npz", I=I, base=BA, r1=r1, lab=lab)
    ghi(f"top {TEN}: {I.shape} | MRR {(1 / r1).mean():.4f} | top 100 {(r1 <= 100).mean():.4f} | top 500 {(lab >= 0).mean():.4f} "
        f"| hoa lech {lech} | {time.time() - t0:.0f} s")
    if TEN == "valid" and C.BO == "DisGeNET":
        A = np.random.default_rng(0).random(len(q)) < 0.5
        assert abs((1 / r1[A]).mean() - 0.3820) < 5e-4, "phai ra dung vong 1 khong ho so cua khong_ho_so.py vong1"


def jac(Mb, deg, a, b):  # nhu ban_top.jac (khong import ban_top o day: no nap file vong 1 ngay luc import)
    x = (Mb[a] @ Mb[b].T).toarray()
    return x / np.maximum(deg[a][:, None] + deg[b][None, :] - x, 1)


def cot():
    import bat_ngo as B
    z_, q, t0 = np.load(R + f"ease_top_{TEN}.npz"), queries(part[C.KHOA]), time.time()
    I, M = z_["I"], B.M
    assert len(q) == len(I)
    Pd, Wb = (M @ M).tocsr(), (B.weights(0.75, 0.65, 1, 0.65) > 0).astype(np.float32)
    F = np.zeros(I.shape + (5,), np.float32)
    F[..., 0], F[..., 3], F[..., 4] = z_["base"], np.log1p(B.deg[I]), np.log1p(B.deg[q[:, 0]])[:, None]
    for i in range(0, len(q), 500):  # nhu dem.py cot (cot 3, 4)
        h, ii = q[i:i + 500, 0], I[i:i + 500]
        F[i:i + 500, :, 1] = np.log1p(np.take_along_axis((M[h] @ Pd)[:, :N].toarray(), ii, 1))
        F[i:i + 500, :, 2] = np.log1p(np.take_along_axis((M[h] @ Wb)[:, :N].toarray(), ii, 1))
    assert np.isfinite(F).all()
    np.save(R + f"ease_cot_{TEN}.npy", F)
    ghi(f"cot co ban {TEN}: {F.shape}, {time.time() - t0:.0f} s")
    Mb = (M > 0).astype(np.float32).tocsr()
    deg = np.asarray(Mb.sum(1)).ravel()
    Fj = np.zeros(I.shape + (4,), np.float32)
    for j, (h, c) in enumerate(zip(q[:, 0], I)):  # nhu ban_top.py cot_jac
        nb = Mb.indices[Mb.indptr[h]:Mb.indptr[h + 1]]
        if len(nb):
            S = jac(Mb, deg, c, nb)
            Fj[j, :, 0], Fj[j, :, 1] = S.max(1), S.mean(1)
        x2 = np.asarray((Mb[h] @ Mb).todense()).ravel()
        jh = x2 / np.maximum(deg[h] + deg - x2, 1)
        Mc = Mb[c]
        co = np.diff(Mc.indptr) > 0
        x = jh[Mc.indices]
        Fj[j, co, 2] = np.maximum.reduceat(x, Mc.indptr[:-1][co])
        Fj[j, co, 3] = np.add.reduceat(x, Mc.indptr[:-1][co]) / np.diff(Mc.indptr)[co]
    assert np.isfinite(Fj).all() and Fj.max() <= 1
    np.save(R + f"ease_jac_{TEN}.npy", Fj)
    ghi(f"cot jac {TEN}: {Fj.shape}, {time.time() - t0:.0f} s")
    C.cot(["ease", "luat"])  # VONG1=ease -> ease_ease_<TEN>.npy, ease_luat_<TEN>.npy


def vec_svd(k=128):  # "ho so" chi tu canh: SVD do thi 2 phia da dieu chuan (tau = bac TB, nhu canh_moi.khoi)
    from scipy.sparse.linalg import svds
    ok_d, ok_c = C.deg_d > 0, C.deg_c > 0
    Xn = sp.diags(1 / np.sqrt(C.deg_d + C.deg_d[ok_d].mean())) @ C.X @ sp.diags(1 / np.sqrt(C.deg_c + C.deg_c[ok_c].mean()))
    U, s, Vt = svds(Xn.astype(np.float64), k=min(k, min(Xn.shape) - 1), random_state=0)  # STITCH: phia dau chi 100 nut -> k 99
    En = np.zeros((N, len(s)), np.float32)
    En[C.DAU], En[C.CUOI] = U * s, Vt.T * s
    return En / np.maximum(np.linalg.norm(En, axis=1, keepdims=True), 1e-12)


def svd():  # nhu dem.py cot (cot 5-8, 11-13), vector SVD thay vector ho so
    import bat_ngo as B
    I, q, t0 = np.load(R + f"ease_top_{TEN}.npz")["I"], queries(part[C.KHOA]), time.time()
    M, En = B.M, vec_svd()
    assert len(q) == len(I)
    F, v = np.zeros(I.shape + (7,), np.float32), np.zeros(M.shape[1], np.float32)
    for j, (a, c) in enumerate(zip(q[:, 0], I)):
        Fj, Ec = F[j], En[c]
        nb = M.indices[M.indptr[a]:M.indptr[a + 1]]
        nb = nb[nb < N]
        if len(nb):  # ung vien giong dap an da biet nao cua nut hoi
            S = Ec @ En[nb].T
            Fj[:, 0], Fj[:, 1], Fj[:, 2] = S.mean(1), S.max(1), np.sort(S, 1)[:, -3:].mean(1)
            Fj[:, 3] = np.log1p((S > 0.5).sum(1))
        v[:N] = En @ En[a]
        Mc = M[c]
        co = np.diff(Mc.indptr) > 0  # nut hoi giong ai trong hang xom cua ung vien
        x = v[Mc.indices]
        Fj[co, 4] = np.add.reduceat(x, Mc.indptr[:-1][co]) / np.diff(Mc.indptr)[co]
        Fj[co, 5] = np.maximum.reduceat(x, Mc.indptr[:-1][co])
        Fj[:, 6] = v[c]
    assert np.isfinite(F).all() and np.abs(F[..., [0, 1, 2, 4, 5, 6]]).max() <= 1 + 1e-4  # cac cot cos
    np.save(R + f"ease_svd_{TEN}.npy", F)
    ghi(f"cot svd {TEN}: {F.shape}, TB {F.reshape(-1, 7).mean(0).round(4)}, {time.time() - t0:.0f} s")


# ---------------- giam khao (nap ban_top / dem_mot luc nay: file vong 1 da co) ----------------

def bt():
    sys.argv = sys.argv[:1] + ["khong_chay"]
    import ban_top as T
    assert T.D.SUF == SUF
    if SUF:
        import nhieu_de  # noqa: F401  gan T.hoc_gk = ban lgb.Sequence (doc theo khuc tu mmap)
    return T, T.D


def nap_gk(T, ten, prf=False):
    tens = T.D.DE if ten == "giau" else [ten]  # ben hoc: cac the gioi trong DE xep noi nhau nhu D.Fg
    mo = lambda f: (T.D.Gop([np.load(R + f.format(t), mmap_mode="r") for t in tens]) if len(tens) > 1
                    else np.load(R + f.format(tens[0]), mmap_mode="r"))
    them = [mo(f"ease_{c}_{{}}.npy") for c in THEM] + ([mo(f"{TG}_prf_{{}}.npy")] if prf else [])
    return T.Ghep(T.D.Fg if ten == "giau" else T.D.Fv, *them)


def tot(D, s):
    from dem_gk import ranks
    return max(D.MU, key=lambda u: (1 / ranks(s + u * D.zc, D.lv, D.rv)[D.A]).mean())


def j1():
    from dem_gk import ranks
    from dem_loc import ci, z
    T, D = bt()
    Fg, Fv, t0 = nap_gk(T, "giau"), nap_gk(T, "valid"), time.time()
    assert Fv[np.arange(2)].shape[2] == len(COT1)
    m = T.hoc_gk(Fg, D.lg, np.flatnonzero(D.lg >= 0), COT1)
    s = T.du_doan(m, Fv, np.arange(len(D.lv)), COT1)
    np.save(R + f"{TG}_gk1.npy", s)
    open(R + f"{TG}_gk1.txt", "w").write(m.booster_.model_to_string())
    mu = tot(D, z(s))
    r = ranks(z(s) + mu * D.zc, D.lv, D.rv)
    so = {}
    if os.path.exists(R + "dem_top_valid.npz"):  # giam khao 1 co ho so (ban nhe), cung cau hoi, mu 0,2 nhu ban_top; de moi (Test/) khong co
        zo = np.load(R + "dem_top_valid.npz")
        so["giam khao 1 co GPU"] = ranks(z(np.load(R + "dem_mot_" + T.TEN.replace(" ", "_") + ".npy"))
                                         + T.MU0 * z(np.array(np.load(R + "dem_cot_valid.npy", mmap_mode="r")[:, :, 0])), zo["lab"], zo["r1"])
    f0 = R + ("khong_gpu_svd_gk1.npy" if SUF else "khong_gpu_gk1.npy")
    if SVD and os.path.exists(f0):  # nhieu the gioi: so voi ban SVD 1 the gioi (STITCH: khong co ban chua SVD)
        s0 = z(np.load(f0))
        so["giam khao 1 khong GPU " + ("1 the gioi" if SUF else "chua SVD")] = ranks(s0 + tot(D, s0) * D.zc, D.lv, D.rv)
    ghi(f"== {TG} giam khao 1 ({len(COT1)} cot, {m.best_iteration_} cay, {time.time() - t0:.0f} s) mu {mu}: A {fmt(r[D.A])}")
    for ten, r0 in so.items():
        ghi(f"   so voi {ten}: A {fmt(r0[D.A])} | {ci(1 / r[D.A], 1 / r0[D.A])} | H@10 {ci(r[D.A] <= 10, r0[D.A] <= 10)}")
    n = len(D.lg)
    phan = np.random.default_rng(7).integers(0, 3, n)  # nhu ban_top.oof
    o = np.zeros((n, K), np.float32)
    for k in range(3):
        mk = T.hoc_gk(Fg, D.lg, np.flatnonzero((phan != k) & (D.lg >= 0)), COT1)
        o[phan == k] = T.du_doan(mk, Fg, np.flatnonzero(phan == k), COT1)
        print(f"oof phan {k}: {mk.best_iteration_} cay, {time.time() - t0:.0f} s", flush=True)
    np.save(R + f"{TG}_oof.npy", o)
    ghi(f"   {TG} oof: xong, {time.time() - t0:.0f} s")


def prf():
    import bat_ngo as B
    from dem_loc import z
    T, D = bt()
    I = np.load(R + f"ease_top_{TEN}.npz")["I"]
    F0 = np.array(np.load(R + f"ease_cot_{TEN}.npy", mmap_mode="r")[:, :, 0])
    if TEN == "valid":
        gk = np.load(R + f"{TG}_gk1.npy")
    else:  # oof xep noi cac the gioi trong DE (nhu ban_top.cot_prf): lay khuc cua the gioi nay
        o, j = np.cumsum([0] + [len(g[1]) for g in D.G]), D.DE.index(TEN)
        gk = np.array(np.load(R + f"{TG}_oof.npy", mmap_mode="r")[o[j]:o[j + 1]])
    assert gk.shape == I.shape
    T.MU0 = tot(D, z(np.load(R + f"{TG}_gk1.npy")))  # top 5 theo z(giam khao 1) + mu z(diem EASE), mu cua giam khao 1 khong GPU
    Mb = (B.M > 0).astype(np.float32).tocsr()
    F = T.ban_top_cot(F0, gk, Mb, np.asarray(Mb.sum(1)).ravel(), vec_svd(), I, TEN)
    np.save(R + f"{TG}_prf_{TEN}.npy", F)
    ghi(f"   {TG} prf {TEN} (mu top 5 {T.MU0}): {F.shape}, TB {F.reshape(-1, 4).mean(0).round(4)}")


def j2():
    from dem_gk import ranks
    from dem_loc import ci, z
    T, D = bt()
    cot, t0 = COT1 + list(range(len(COT1), len(COT1) + 4)), time.time()
    Fg, Fv = nap_gk(T, "giau", True), nap_gk(T, "valid", True)
    m = T.hoc_gk(Fg, D.lg, np.flatnonzero(D.lg >= 0), cot)
    s = z(T.du_doan(m, Fv, np.arange(len(D.lv)), cot))
    np.save(R + f"{TG}_gk2.npy", s)
    open(R + f"{TG}_gk2.txt", "w").write(m.booster_.model_to_string())
    mu, A = tot(D, s), D.A
    r = ranks(s + mu * D.zc, D.lv, D.rv)
    np.save(R + f"{TG}_hang.npy", r)
    ghi(f"== {TG} BAN NHE KHONG GPU ({len(cot)} cot, {m.best_iteration_} cay, {time.time() - t0:.0f} s) mu {mu}: A {fmt(r[A])}")
    so = [("ban nhe co GPU", "dem_ban_top_hang.npy"), ("ban nhe co GPU + luat", "luat_nhe_B_hang_luat.npy")]
    if SUF:
        so += [("ban khong GPU 1 the gioi", "khong_gpu_svd_hang.npy"), ("ban co GPU 4 the gioi", "dem_ban_top_hang_de_giau+giau1+giau2+giau3.npy")] + SO10
    elif SVD:
        so += [("ban khong GPU chua SVD", "khong_gpu_hang.npy")]
    for ten, f in so:
        if not os.path.exists(R + f):  # STITCH: khong co ban nhe GPU + luat
            continue
        r0 = np.load(R + f)  # hang cung cau hoi valid, mu chon tren nua A
        ghi(f"   so voi {ten}: A {fmt(r0[A])} | {ci(1 / r[A], 1 / r0[A])} | H@10 {ci(r[A] <= 10, r0[A] <= 10)}")


def nua_b():  # 1 lan cho moi ban: hang da luu o j2 (mu chon tren nua A), chi doc phan nua B
    from dem_loc import ci
    _, D = bt()
    TEP = R + f"{TG}_B_hang.npy"
    assert not os.path.exists(TEP), "nua B da cham roi"
    r, B = np.load(R + f"{TG}_hang.npy"), ~D.A
    ghi(f"NUA B {TG}: {fmt(r[B])}")
    so = [("ban nhe co GPU", "dem_ban_top_hang.npy"), ("ban nhe co GPU + luat", "luat_nhe_B_hang_luat.npy")]
    if SUF:
        so += [("ban khong GPU 1 the gioi", "khong_gpu_svd_B_hang.npy"), ("ban co GPU 4 the gioi", "dem_ban_top_hang_de_giau+giau1+giau2+giau3.npy")] + SO10
    for ten, f in so:
        if not os.path.exists(R + f):
            continue
        r0 = np.load(R + f)
        ghi(f"   so voi {ten}: B {fmt(r0[B])} | {ci(1 / r[B], 1 / r0[B])} | H@10 {ci(r[B] <= 10, r0[B] <= 10)}")
    np.save(TEP, r)


def test():
    """PHAN=test (sau top, cot, svd voi PHAN=test), cham 1 lan. Giam khao 1, 2 da luu: nap lai phai ra dung diem valid da luu, mu chon tren nua A."""
    import lightgbm as lgb

    import bat_ngo as B
    from dem_gk import ranks
    from dem_loc import ci, nap, z
    TEP = R + f"{TG}_test_hang.npy"
    LUU = os.environ.get("LUU_DIEM")  # chi tinh lai diem test da cham de tron (tron2.py): phai ra dung hang da luu
    assert TEN == "test" and (LUU or not os.path.exists(TEP)), "chay voi PHAN=test, 1 lan"
    T, D = bt()
    s2 = np.load(R + f"{TG}_gk2.npy")
    mu = tot(D, s2)
    assert np.allclose(ranks(s2 + mu * D.zc, D.lv, D.rv), np.load(R + f"{TG}_hang.npy"))  # dung hang valid da bao (nua A, nua B)
    m1, m2 = (lgb.Booster(model_str=open(R + f"{TG}_gk{k}.txt").read()) for k in (1, 2))
    cot2, i0 = COT1 + list(range(len(COT1), len(COT1) + 4)), np.arange(1000)
    assert np.allclose(T.du_doan(m1, nap_gk(T, "valid"), i0, COT1), np.load(R + f"{TG}_gk1.npy")[i0], atol=1e-4)
    assert np.allclose(z(T.du_doan(m2, nap_gk(T, "valid", True), i0, cot2)), s2[i0], atol=1e-4)
    Ft, lt, rt = nap("test")
    them = [np.load(R + f"ease_{c}_test.npy", mmap_mode="r") for c in THEM]
    I, F0 = np.load(R + "ease_top_test.npz")["I"], np.array(Ft[:, :, 0])
    gk = T.du_doan(m1, T.Ghep(Ft, *them), np.arange(len(lt)), COT1)
    T.MU0 = tot(D, z(np.load(R + f"{TG}_gk1.npy")))  # nhu prf
    Mb = (B.M > 0).astype(np.float32).tocsr()
    P = T.ban_top_cot(F0, gk, Mb, np.asarray(Mb.sum(1)).ravel(), vec_svd(), I, TEN)
    s = z(T.du_doan(m2, T.Ghep(Ft, *them, P), np.arange(len(lt)), cot2)) + mu * z(F0)
    r = ranks(s, lt, rt)
    if LUU:
        assert np.allclose(r, np.load(TEP)), "khong ra dung hang test da cham"
        np.save(R + f"{TG}_test_diem.npy", s.astype(np.float32))
        return
    np.save(TEP, r)
    ghi(f"== TEST 1 lan {TG} mu {mu} (top 5 mu {T.MU0}), {len(r)} cau: {fmt(r)} | BGF 0.429/0.377/0.529 | vong 1 EASE {fmt(rt)}")
    so = [("ban nhe co GPU", "dem_ban_top_test_hang.npy"), ("ban nhe co GPU + luat", "luat_nhe_test_hang_luat.npy")]
    if SUF:
        so += [("ban khong GPU 1 the gioi", "khong_gpu_svd_test_hang.npy"), ("ban co GPU 4 the gioi", "dem_ban_top_test_hang_de_giau+giau1+giau2+giau3.npy"),
               ("ban chinh 10 the gioi + jac", "nhieu_de_gk2_jac_test_hang_de_giau+giau1+giau2+giau3+giau4+giau5+giau6+giau7+giau8+giau9.npy"),
               ("ban khong GPU 4 the gioi", "khong_gpu_svd_de_giau+giau1+giau2+giau3_test_hang.npy")]
    for ten, f in so:
        if os.path.exists(R + f):
            r0 = np.load(R + f)
            ghi(f"   so voi {ten} test {fmt(r0)}: {ci(1 / r, 1 / r0)} | H@10 {ci(r <= 10, r0 <= 10)}")


if __name__ == "__main__":
    {"top": top, "cot": cot, "svd": svd, "j1": j1, "prf": prf, "j2": j2, "B": nua_b, "test": test}[CHE_DO]()
