"""
Them cot cho 500 ung vien cua dem.py: moi trong 6 ho so khac (3 ComplEx 1024 hoc chung, ComplEx 256, CP 128, DistMult 128 doc lap) cho diem, cos max va cau max; them 2 cot do giong chi tu do thi (khong ho so).
Cot cua valid tinh o the gioi that, cot cua de giau tinh o the gioi giau. Khong cham test.

Chay (tu link_prediction):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/dem2.py    (GIAU=0 cho de giau)
"""

import os
import time

import numpy as np
import scipy.sparse as sp
import torch

import bat_ngo as B
from dem import KHOA, TEN, TEP
from dem_duong import N, TAG, part
from ho_so import NR, load, queries
from truy_vet import HERE

if TAG:
    HO_SO = [f"../ket_qua_giau0/ho_so_chung1024_reg0.3_w1.0_s{s}_giau0.pt" for s in (0, 1, 2)] + [f"../ket_qua_giau0/ho_so_{k}_giau0.pt" for k in ("complex256", "cp128", "distmult128")]
else:
    HO_SO = ["../ket_qua_kaggle_chung/ho_so_chung1024_reg0.3_w1.0.pt"] + [f"../ket_qua_kaggle_chung/seed12/ho_so_chung1024_reg0.3_w1.0_s{s}.pt" for s in (1, 2)] + \
            [f"../ket_qua_kaggle/ho_so_{k}.pt" for k in ("complex256", "cp128", "distmult128")]
TEP_RA = os.path.join(HERE, "ket_qua", f"dem_cot2_{TEN}.npy")
TEN_COT2 = [f"{k} {c}" for k in ("c1024a", "c1024b", "c1024c", "c256", "cp128", "dm128") for c in ("diem", "cos max", "cau max")] + ["do thi giong dap an", "do thi giong nut hoi"]


@torch.no_grad()
def tinh():
    M = B.M
    I = np.load(TEP)["I"]
    q, t0 = queries(part[KHOA]), time.time()
    F = np.zeros(I.shape + (len(TEN_COT2),), np.float32)
    ms = [load(p) for p in HO_SO]
    Es = [torch.nn.functional.normalize((m.E.weight if hasattr(m, "E") else torch.cat([m.H.weight, m.T.weight], 1)).float(), dim=1).numpy() for m in ms]  # CP co 2 bang vector rieng
    D = sp.diags(1 / np.log(np.maximum(B.deg, 2.0)))  # hang xom chung cang hiem cang dang ke (Adamic-Adar)
    goc = 1 / np.sqrt(np.maximum(B.deg, 1.0))
    v = np.zeros(M.shape[1], np.float32)
    for i in range(0, len(q), 500):
        h, ii, dd = q[i:i + 500, 0], I[i:i + 500], q[i:i + 500, 2]
        for k, m in enumerate(ms):
            F[i:i + 500, :, 3 * k] = np.take_along_axis(torch.log_softmax(m(torch.as_tensor(h), torch.as_tensor(dd * NR))[0], 1).numpy(), ii, 1)
        for j, a in enumerate(h):
            c, Fj = ii[j], F[i + j]
            nb = M.indices[M.indptr[a]:M.indptr[a + 1]]
            nb = nb[nb < N]
            Mc = M[c]
            co = np.diff(Mc.indptr) > 0
            st = Mc.indptr[:-1][co]
            for k, E in enumerate(Es):
                if len(nb):
                    Fj[:, 3 * k + 1] = (E[c] @ E[nb].T).max(1)
                v[:len(E)] = E @ E[a]
                Fj[co, 3 * k + 2] = np.maximum.reduceat(v[Mc.indices], st)
            if len(nb):  # giong dap an da biet: chi nhin hang xom chung, chia can bac de nut dong khong tu nhien giong moi nguoi
                S = sp.diags(goc[c]) @ Mc @ D @ M[nb].T @ sp.diags(goc[nb])
                Fj[:, 18] = S.max(axis=1).toarray().ravel()
                x = np.asarray((M[a] @ D @ M).todense()).ravel() * goc * goc[a]  # nut hoi giong ai trong nhung nut da noi voi ung vien
                Fj[co, 19] = np.maximum.reduceat(x[Mc.indices], st)
        print(f"{TEN} {i + len(h)}/{len(q)} {time.time() - t0:.0f}s", flush=True)
    assert np.isfinite(F).all()
    np.save(TEP_RA, F)
    print(f"{TEN}: {F.shape} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    tinh()
