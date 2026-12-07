"""
4 cot STRING cho giam khao (THEM=luat,str trong luat_nhe.py). Du lieu ngoai: tuong tac protein, KHONG chua benh-gen.
Cap (nut hoi, ung vien) luon gom 1 benh D va 1 gen g (chieu 0: hoi D, chieu 1: hoi g). K = gen da biet cua D o the gioi nay.
  0. log(1 + so gen trong K tuong tac voi g)
  1. diem STRING lon nhat giua g va K
  2. tong diem STRING giua g va K / |K|
  3. log(1 + so tuong tac STRING cua g)   (g it canh benh van co the nhieu tuong tac)
Chay (tu link_prediction):  [GIAU=0] PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/them_string.py <string_noi.npz>
"""
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

import bat_ngo as B
import dem

t0 = time.time()
z_ = np.load(sys.argv[1])
n = B.M.shape[0]
P = sp.coo_matrix((z_["s"], (z_["a"], z_["b"])), shape=(n, n)).tocsr()
P = (P + P.T).tocsr()
Pb = (P > 0).astype(np.float32).tocsr()
bac_p = np.asarray(Pb.sum(1)).ravel()
Mb = (B.M > 0).astype(np.float32).tocsr()
deg = np.asarray(Mb.sum(1)).ravel()
q = dem.queries(dem.part[dem.KHOA])
I = np.load(dem.TEP)["I"]
assert len(q) == len(I)
F = np.zeros(I.shape + (4,), np.float32)
for i in range(0, len(q), 500):
    h, d, ii = q[i:i + 500, 0], q[i:i + 500, 2], I[i:i + 500]
    for j, (a, dj) in enumerate(zip(h, d)):
        c = ii[j]
        if dj == 0:  # hoi benh a, ung vien gen c: K = gen cua a
            K = Mb.indices[Mb.indptr[a]:Mb.indptr[a + 1]]
            if len(K) == 0:
                continue
            sub = P[K][:, c].toarray()  # (|K|, 500)
            F[i + j, :, 0] = np.log1p((sub > 0).sum(0))
            F[i + j, :, 1] = sub.max(0)
            F[i + j, :, 2] = sub.sum(0) / len(K)
            F[i + j, :, 3] = np.log1p(bac_p[c])
        else:  # hoi gen a, ung vien benh c: K = gen cua tung benh c
            pa = P[a].toarray().ravel()
            Mc = Mb[c]
            co = np.diff(Mc.indptr) > 0
            x = pa[Mc.indices]
            if co.any():
                st = Mc.indptr[:-1][co]
                F[i + j, co, 0] = np.log1p(np.add.reduceat((x > 0).astype(np.float32), st))
                F[i + j, co, 1] = np.maximum.reduceat(x, st)
                F[i + j, co, 2] = np.add.reduceat(x, st) / np.diff(Mc.indptr)[co]
            F[i + j, :, 3] = np.log1p(bac_p[a])
    print(f"{dem.TEN} {i + len(h)}/{len(q)} {time.time() - t0:.0f}s", flush=True)
# tu kiem 1 cau moi chieu bang cach tinh thang
for j in (np.flatnonzero(q[:, 2] == 0)[:3].tolist() + np.flatnonzero(q[:, 2] == 1)[:3].tolist()):
    a, dj, c0 = q[j, 0], q[j, 2], I[j, 0]
    D, g = (a, c0) if dj == 0 else (c0, a)
    K = Mb.indices[Mb.indptr[D]:Mb.indptr[D + 1]]
    v = P[g, K].toarray().ravel() if len(K) else np.zeros(1)
    if len(K):
        assert np.isclose(F[j, 0, 0], np.log1p((v > 0).sum())) and np.isclose(F[j, 0, 1], v.max()) and np.isclose(F[j, 0, 2], v.sum() / len(K)), j
assert np.isfinite(F).all()
np.save(os.path.join(dem.HERE, "ket_qua", f"dem_str_{dem.TEN}.npy"), F)
print(f"{dem.TEN}: {F.shape} | ung vien co >= 1 tuong tac voi K: {(F[..., 0] > 0).mean() * 100:.1f}% | {time.time() - t0:.0f} s", flush=True)
