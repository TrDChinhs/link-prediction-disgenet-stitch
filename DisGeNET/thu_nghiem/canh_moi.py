"""
Them cach tinh diem chi tu canh (thu 2026-11-20). Moi cach cho 1-2 bang diem day du (nut dau x nut cuoi),
chi tu canh train cua the gioi dang chay (GIAU=k: the gioi giau k).
  ease : hoi quy ridge moi cot tu cac cot khac, duong cheo 0, loi giai dong (Steck 2019). P = (X'X + lam I)^-1, B = I - P/diag(P).
         phia cot: X B_cot (gen keo gen) | phia dong: B_dong' X (benh keo benh)
  luat : luat ket hop co hang so kieu AnyBURL: conf(a -> b) = so dong chung / (bac a + k); diem = conf lon nhat qua cac
         hang xom (+ 0,001 x noisy-or de pha hoa). Phia cot va phia dong.
  khoi : mo hinh khoi kieu SBM 2 phia: SVD do thi chuan hoa -> k-means rieng tung phia (K khoi) -> diem DC-SBM
         bac(d) bac(g) E[khoi d, khoi g] / (tong bac khoi d * tong bac khoi g) va do "ua nhau" cua cap khoi.
  spm  : nhieu loan cau truc (Lu 2015) ban 2 phia, cat hang k: bo 10% canh, SVD phan con lai, sua tri ky di
         bang phan bi bo (u' dX v), dung lai; trung binh T lan.
Che do:
  rieng <cach> : cach do mot minh tren nua A valid, chon num tren nua A -> ket_qua/canh_moi_num.json
  cot <cach..> : moi bang 1 cot diem + 1 cot log hang loc cho 500 ung vien cua dem.py -> ket_qua/dem_<cach>_<TEN>.npy
                 (VONG1=ease: ung vien cua khong_gpu.py -> ket_qua/ease_<cach>_<TEN>.npy)
  gk <cach..>  : giam khao 1 (16 cot + cot moi) hoc tren 1 the gioi giau (DE=giau), so nua A voi giam khao 1 cu cung cach hoc
Chay (tu link_prediction):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/canh_moi.py rieng ease
                            ... cot ease (valid) | GIAU=0 ... cot ease (the gioi giau) | ... gk ease
"""

import json
import os
import sys
import time

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
import torch

from dem_duong import N, TAG, known, part
from ho_so import queries
from truy_vet import BO, HERE, rank_true

R = os.path.join(HERE, "ket_qua", "")
LOG, NUM = R + "canh_moi.txt", R + "canh_moi_num.json"
TEN = os.environ.get("PHAN", {"": "valid", "_giau0": "giau"}.get(TAG, TAG[1:]))  # nhu dem.py
KHOA = "giau" if TAG else TEN
assert TEN != "test" or not TAG

tr = part["train"]
DAU = np.unique(np.concatenate([p[:, 0] for p in part.values() if len(p)]))
CUOI = np.unique(np.concatenate([p[:, 1] for p in part.values() if len(p)]))
id_d, id_c = np.full(N, -1), np.full(N, -1)
id_d[DAU], id_c[CUOI] = np.arange(len(DAU)), np.arange(len(CUOI))
X = sp.csr_matrix((np.ones(len(tr), np.float32), (id_d[tr[:, 0]], id_c[tr[:, 1]])), shape=(len(DAU), len(CUOI)))
X.sum_duplicates()
X.data[:] = 1
deg_d, deg_c = np.asarray(X.sum(1)).ravel(), np.asarray(X.sum(0)).ravel()


def ghi(s):
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%m-%d %H:%M ") + f"[{BO}{TAG}] " + s + "\n")


fmt = lambda r: f"MRR {(1 / r).mean():.4f} H@1 {(r <= 1).mean():.4f} H@10 {(r <= 10).mean():.4f}"


def lap_lanh(S):  # nut khong co canh train (chi xuat hien o valid/test/giau): diem thap nhat, khong co bang chung
    lo = S.min() - 1
    S[deg_d == 0, :] = lo
    S[:, deg_c == 0] = lo
    return S


# ---------------- cac cach tinh diem ----------------

def _B(G, lam):  # EASE: G (n x n, doi xung, float64) bi ghi de
    G[np.diag_indices_from(G)] += lam
    P = sl.inv(G.T, overwrite_a=True, check_finite=False)  # G.T la thu tu Fortran -> LAPACK nghich dao tai cho, khong chep
    P /= -np.diag(P)[None, :]
    np.fill_diagonal(P, 0)
    return P


def _ease(Xs, lam):  # Xs: dong = "nguoi", cot = muc goi y -> Xs B (dong x cot, float32)
    ok = np.asarray(Xs.sum(0)).ravel() > 0  # cot khong canh co B = 0: bo khoi phep nghich dao cho nhe
    Xo = Xs[:, ok].astype(np.float64).tocsr()
    B = _B((Xo.T @ Xo).toarray(), lam)  # float64: lam nho thi float32 sai so lon
    S = np.zeros(Xs.shape, np.float32)
    for b in range(0, Xs.shape[0], 2048):
        S[b:b + 2048, ok] = Xo[b:b + 2048] @ B
    return S


def ease_cot(lam):
    return lap_lanh(_ease(X, lam))


def ease_dong(lam):
    return lap_lanh(np.ascontiguousarray(_ease(X.T.tocsr(), lam).T))


def _luat(Xs, k):  # Xs: dong = nut "nguoi", cot = nut duoc goi y. Tra ve (dong x cot)
    C = (Xs.T @ Xs).toarray()
    C /= np.diag(C)[:, None] + k  # conf[a, b] = so dong co ca a va b / (so dong co a + k): luat "co b <- co a"
    np.fill_diagonal(C, 0)
    S = np.zeros(Xs.shape, np.float32)
    for i in range(Xs.shape[0]):
        nb = Xs.indices[Xs.indptr[i]:Xs.indptr[i + 1]]
        if len(nb):
            S[i] = C[nb].max(0)
    np.negative(C, out=C)
    np.log1p(C, out=C)  # log(1 - conf)
    L = np.asarray(Xs @ C)
    del C
    np.expm1(L, out=L)
    L *= 1e-3
    S -= L  # max luat, pha hoa bang noisy-or: + 0,001 (1 - prod(1 - conf))
    return S


def luat_cot(k):
    return lap_lanh(_luat(X, k))


def luat_dong(k):
    return lap_lanh(np.ascontiguousarray(_luat(X.T.tocsr(), k).T))


def khoi(K, dim=64, seed=0):
    from scipy.sparse.linalg import svds
    from sklearn.cluster import KMeans
    ok_d, ok_c = deg_d > 0, deg_c > 0
    dim = min(dim, min(ok_d.sum(), ok_c.sum()) - 2)
    # dieu chuan tau = bac TB (Qin & Rohe 2013): khong co thi 686 manh nho chiem het tri ky di = 1, manh lon thanh 1 khoi
    Xn = sp.diags(1 / np.sqrt(deg_d + deg_d[ok_d].mean())) @ X @ sp.diags(1 / np.sqrt(deg_c + deg_c[ok_c].mean()))
    U, s, Vt = svds(Xn.astype(np.float64), k=dim, random_state=seed)
    nhan = []
    for Z, ok in ((U * s, ok_d), (Vt.T * s, ok_c)):
        Z = Z[ok] / np.maximum(np.linalg.norm(Z[ok], axis=1, keepdims=True), 1e-12)
        k = min(K, ok.sum() // 2)
        lab = np.full(len(ok), k)  # nut khong canh: khoi rieng
        lab[ok] = KMeans(k, n_init=3, random_state=seed).fit_predict(Z)
        nhan.append(lab)
    ld, lc = nhan
    Rd = sp.csr_matrix((np.ones(len(ld)), (np.arange(len(ld)), ld)))
    Rc = sp.csr_matrix((np.ones(len(lc)), (np.arange(len(lc)), lc)))
    E = (Rd.T @ X @ Rc).toarray()  # so canh giua tung cap khoi
    Kd, Kc, m = Rd.T @ deg_d, Rc.T @ deg_c, deg_d.sum()
    ua = (E * m / np.maximum(Kd[:, None] * Kc[None, :], 1e-12)).astype(np.float32)  # do ua nhau cap khoi (1 = ngau nhien)
    dc = ua[ld][:, lc]  # (dau x cuoi), tinh tai cho cho nhe RAM
    au = np.log(dc + np.float32(1e-3))
    dc *= (deg_d / m).astype(np.float32)[:, None]
    dc *= deg_c.astype(np.float32)[None, :]
    dc += np.float32(1e-9)
    np.log(dc, out=dc)  # DC-SBM: log bac(d) bac(g) ua / m
    return lap_lanh(dc), lap_lanh(au)


def spm(k, T=5, p=0.1, seed=0):
    from sklearn.utils.extmath import randomized_svd
    k = min(k, min(X.shape) - 2)
    rng = np.random.default_rng(seed)
    c = X.tocoo()
    S = np.zeros(X.shape, np.float32)
    for t in range(T):
        bo = rng.random(len(c.row)) < p
        XR = sp.csr_matrix((c.data[~bo], (c.row[~bo], c.col[~bo])), shape=X.shape)
        dX = sp.csr_matrix((c.data[bo], (c.row[bo], c.col[bo])), shape=X.shape)
        U, s, Vt = randomized_svd(XR, k, n_iter=5, random_state=seed + t)
        ds = np.einsum("ik,ik->k", U, np.asarray(dX @ Vt.T))  # u_k' dX v_k: tri ky di sau khi them lai phan bi bo
        S += (U * (s + ds)).astype(np.float32) @ Vt.astype(np.float32)
    return lap_lanh(S / T)


CACH = {  # ten: (num mac dinh, luoi num, ham num -> {ten bang: bang})
    "ease": ([64, 64], None, lambda n: {"ease_cot": ease_cot(n[0]), "ease_dong": ease_dong(n[1])}),
    "luat": ([5, 5], None, lambda n: {"luat_cot": luat_cot(n[0]), "luat_dong": luat_dong(n[1])}),
    "khoi": (64, [256, 1024], lambda n: dict(zip(("khoi_dc", "khoi_ua"), khoi(n)))),
    "spm": (128, [32, 128, 512], lambda n: {"spm": spm(n)}),
}
LUOI2 = {"ease": [1, 4, 16, 64, 256, 1024], "luat": [0.5, 2, 5, 20]}  # num rieng tung phia (cot, dong)


# ---------------- xep hang ----------------

def hang(S, q):
    """Hang loc (hoa: trung binh) cua dap an tung cau, xep tren moi nut cung loai voi dap an."""
    ST, out = np.ascontiguousarray(S.T), np.empty(len(q))
    for d, M_, ih, it in ((0, S, id_d, id_c), (1, ST, id_c, id_d)):
        j = np.flatnonzero(q[:, 2] == d)
        for b in range(0, len(j), 1000):
            k = j[b:b + 1000]
            h, t = q[k, 0], q[k, 1]
            filt = [it[list(known[(a, d)] - {c})] for a, c in zip(h, t)]
            out[k] = rank_true(torch.as_tensor(M_[ih[h]]), torch.as_tensor(it[t]), filt).numpy()
    return out


def hang_ung_vien(row_srt, v):
    """row_srt: dong da xep tang; v: diem cac ung vien (co trong dong). Hang trung binh khi hoa, khong tinh chinh no."""
    lo, hi = np.searchsorted(row_srt, v, "left"), np.searchsorted(row_srt, v, "right")
    return 1 + (len(row_srt) - hi) + 0.5 * (hi - lo - 1)


def doc_num():
    return json.load(open(NUM)) if os.path.exists(NUM) else {}


def num_cua(cach):
    return doc_num().get(BO, {}).get(cach, CACH[cach][0])


def rieng(cach):
    qv = queries(part["valid"])
    A = np.random.default_rng(0).random(len(qv)) < 0.5
    qa, t0 = qv[A], time.time()
    r1 = np.load(R + "dem_top_valid.npz")["r1"][A]
    ghi(f"== {cach} mot minh, nua A {len(qa)} cau | vong 1 {fmt(r1)} | {len(DAU)} x {len(CUOI)} nut, {X.nnz} canh, "
        f"khong canh train: {(deg_d == 0).sum()} dau, {(deg_c == 0).sum()} cuoi")
    if cach in LUOI2:  # moi phia chon rieng
        f = {"ease": (ease_cot, ease_dong), "luat": (luat_cot, luat_dong)}[cach]
        chon = []
        for phia, ham in zip(("cot", "dong"), f):
            kq = {}
            for n in LUOI2[cach]:
                kq[n] = hang(ham(n), qa)
                ghi(f"  {cach} {phia} num {n}: {fmt(kq[n])} ({time.time() - t0:.0f} s)")
            chon.append(max(kq, key=lambda n: (1 / kq[n]).mean()))
        mats = CACH[cach][2](chon)
    else:
        kq = {}
        for n in CACH[cach][1]:
            mats = CACH[cach][2](n)
            kq[n] = hang(next(iter(mats.values())), qa)
            ghi(f"  {cach} num {n}: {fmt(kq[n])} ({time.time() - t0:.0f} s)")
        chon = max(kq, key=lambda n: (1 / kq[n]).mean())
        mats = CACH[cach][2](chon)
    num = doc_num()
    num.setdefault(BO, {})[cach] = chon
    json.dump(num, open(NUM, "w"), indent=1)
    rs = {t: hang(S, qa) for t, S in mats.items()}
    for t, r in rs.items():
        ghi(f"  CHON {t} num {chon}: {fmt(r)} | ngoai 500 cua vong 1 ma bang nay dua vao top 50: "
            f"{((r1 > 500) & (r <= 50)).mean():.4f} | tot hon vong 1 o {(r < r1).mean():.3f} so cau | "
            f"gop tot nhat (oracle) voi vong 1 {(1 / np.minimum(r, r1)).mean():.4f}")


def cot(cachs):
    V1 = os.environ.get("VONG1", "dem")  # "ease": ung vien cua vong 1 khong GPU (khong_gpu.py)
    I = np.load(R + f"{V1}_top_{TEN}.npz")["I"]
    q = queries(part[KHOA])
    assert len(q) == len(I)
    for cach in cachs:
        t0, mats = time.time(), CACH[cach][2](num_cua(cach))
        F = np.lib.format.open_memmap(R + f"{V1}_{cach}_{TEN}.npy", "w+", np.float32, I.shape + (2 * len(mats),))
        for j, S in enumerate(mats.values()):
            ST, lo = np.ascontiguousarray(S.T), S.min()
            for d, M_, ih, it in ((0, S, id_d, id_c), (1, ST, id_c, id_d)):
                kk = np.flatnonzero(q[:, 2] == d)
                for b in range(0, len(kk), 1000):
                    k = kk[b:b + 1000]
                    h, t, c = q[k, 0], q[k, 1], it[I[k]]
                    rows = M_[ih[h]].copy()
                    ok = c >= 0
                    v = np.where(ok, np.take_along_axis(rows, np.maximum(c, 0), 1), lo)
                    for i, (a, tt) in enumerate(zip(h, t)):
                        rows[i, it[list(known[(a, d)] - {tt})]] = -np.inf
                    rows.sort(1)
                    rk = np.stack([hang_ung_vien(rows[i], v[i]) for i in range(len(k))])
                    F[k, :, 2 * j], F[k, :, 2 * j + 1] = v, np.log1p(np.where(ok, rk, rows.shape[1]))
        assert np.isfinite(F).all()
        F.flush()
        ghi(f"cot {cach} {TEN} num {num_cua(cach)}: {F.shape}, {time.time() - t0:.0f} s")
        del F, mats


def gk(cachs):
    sys.argv = sys.argv[:1] + ["gk"]  # nhieu_de doc sys.argv[1]
    import nhieu_de as H
    from dem_gk import ranks
    from dem_loc import ci, z
    T, D = H.T, H.D
    assert D.SUF == "", "1 the gioi giau: DE=giau"
    tot = lambda x: max(D.MU, key=lambda u: (1 / ranks(x + u * D.zc, D.lv, D.rv)[D.A]).mean())

    def hoc(ten, Fg, Fv, cot):
        f = R + f"canh_moi_gk1_{ten}.npy"
        if not os.path.exists(f):
            t0 = time.time()
            m = H.hoc_gk(Fg, D.lg, np.flatnonzero(D.lg >= 0), cot)
            np.save(f, z(T.du_doan(m, Fv, np.arange(len(D.lv)), cot)))
            ghi(f"  giam khao 1 {ten}: {len(cot)} cot, {m.best_iteration_} cay, {time.time() - t0:.0f} s")
        s = np.load(f)
        return ranks(s + tot(s) * D.zc, D.lv, D.rv), tot(s)

    r0, mu0 = hoc("goc", D.Fg, D.Fv, T.COT16)
    if not cachs:  # chi hoc moc so sanh
        return ghi(f"== giam khao 1 goc (16 cot) mu {mu0}: A {fmt(r0[D.A])}")
    ten = "+".join(cachs)
    Fg = T.Ghep(D.Fg, *[np.load(R + f"dem_{c}_giau.npy", mmap_mode="r") for c in cachs])
    Fv = T.Ghep(D.Fv, *[np.load(R + f"dem_{c}_valid.npy", mmap_mode="r") for c in cachs])
    n_moi = Fv[np.arange(2)].shape[2] - 16
    r, mu = hoc(ten, Fg, Fv, T.COT16 + list(range(16, 16 + n_moi)))
    ghi(f"== giam khao 1 + {ten} ({n_moi} cot moi) mu {mu}: A {fmt(r[D.A])} | goc mu {mu0} A {fmt(r0[D.A])} | hieu {ci(1 / r[D.A], 1 / r0[D.A])}")


def tu_kiem():
    rng = np.random.default_rng(1)
    Xt = (rng.random((40, 25)) < 0.3).astype(np.float64)
    Xt[:, 3] = 0  # cot khong canh: _ease bo no ra khoi phep nghich dao, ket qua phai nhu ban day du
    B = _B(Xt.T @ Xt, 2.0)
    for j in (0, 7, 24):  # cot j = nghiem ridge tu cac cot khac (duong cheo 0)
        o = np.arange(25) != j
        b = np.linalg.solve(Xt[:, o].T @ Xt[:, o] + 2.0 * np.eye(24), Xt[:, o].T @ Xt[:, j])
        assert np.allclose(B[o, j], b) and B[j, j] == 0
    assert np.allclose(_ease(sp.csr_matrix(Xt), 2.0), Xt @ B, atol=1e-5)
    row = np.array([0.5, 0.2, 0.5, 0.9, 0.5, -np.inf])  # hang ung vien = rank_true khi khong loc them
    for i in range(5):
        assert hang_ung_vien(np.sort(row), row[[i]])[0] == rank_true(torch.tensor(row[None, :5]), torch.tensor([i]), [[]]).item()


if __name__ == "__main__":
    tu_kiem()
    {"rieng": lambda: rieng(sys.argv[2]), "cot": lambda: cot(sys.argv[2:]), "gk": lambda: gk(sys.argv[2:])}[sys.argv[1]]()
