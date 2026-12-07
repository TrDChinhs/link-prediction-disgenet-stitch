"""
Thu nghiem qua dem 2026-11-02: vong 1 giu 500 ung vien, buoc loc 500 -> 100, roi giam khao 100. Chon tren nua A valid, nua B cham 1 lan. Khong cham test.
Cong thuc vong 1: ho so 256 + phieu theo do giong (giong.py) - c log bac. Cot cua valid tinh o the gioi that, cot cua de giau o the gioi giau.

Chay (tu link_prediction):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/dem.py top     (GIAU=0 cho de giau)
                            ... dem.py cot   (them cot cho 500 ung vien)
"""

import os
import sys
import time

import numpy as np
import torch

import bat_ngo as B
import giong as Gi
from dem_duong import N, TAG, known, metrics, part
from ho_so import NR, load, queries
from truy_vet import HERE, rank_true

K, P, W = 500, 2, Gi.w0 * 1.5
TEN = os.environ.get("PHAN", {"": "valid", "_giau0": "giau"}.get(TAG, TAG[1:]))  # PHAN=test: chi cho ban da chot (dem_test.py); GIAU=1 -> "giau1" (the gioi 0 giu ten cu)
assert TEN != "test" or not TAG, "cot cua test phai tinh o the gioi that"
KHOA = "giau" if TAG else TEN  # khoa trong dem_duong.part: moi the gioi giau deu la part["giau"]
TEP = os.path.join(HERE, "ket_qua", f"dem_top_{TEN}.npz")
TEP_COT = os.path.join(HERE, "ket_qua", f"dem_cot_{TEN}.npz")
logdeg = torch.log(torch.as_tensor(B.deg[:N]).double() + 1)


def ho_so():
    return load(f"../ket_qua_gon/ho_so_chung256_reg0.2_w1.0_s0{TAG}.pt")


@torch.no_grad()
def top():
    m = ho_so()
    En = torch.nn.functional.normalize(m.E.weight.double(), dim=1).numpy()
    q, t0 = queries(part[KHOA]), time.time()
    I, BA, CP, LV, R = [], [], [], [], []
    for i in range(0, len(q), 500):
        h, t, d = q[i:i + 500].T
        cp = torch.log_softmax(m(torch.as_tensor(h), torch.as_tensor(d * NR))[0].double(), 1)
        x = torch.as_tensor(np.stack([Gi.phieu(a, P, En) for a in h]))
        lv = torch.log(x / (x.sum(1, keepdim=True) + 1e-12) + 1e-6)
        s = cp + W * lv - Gi.c * logdeg
        filt = [known[(a, e)] - {b} for a, b, e in zip(h, t, d)]
        R.append(rank_true(s, torch.as_tensor(t), filt).numpy())
        for j, f in enumerate(filt):
            s[j, list(f)] = -float("inf")
        idx = s.topk(K, 1).indices
        I.append(idx.numpy().astype(np.int32))
        BA.append(s.gather(1, idx).float().numpy()); CP.append(cp.gather(1, idx).float().numpy()); LV.append(lv.gather(1, idx).float().numpy())
        print(f"{TEN} {i + len(h)}/{len(q)} {time.time() - t0:.0f}s", flush=True)
    I, R = np.concatenate(I), np.concatenate(R)
    hit = I == q[:, 1:2]
    lab = np.where(hit.any(1), hit.argmax(1), -1)
    assert (lab[R <= 400] >= 0).all()  # dap an hang cao phai co mat trong danh sach
    np.savez(TEP, I=I, base=np.concatenate(BA), cp=np.concatenate(CP), lv=np.concatenate(LV), r1=R, lab=lab)
    print(f"{TEN}: {I.shape} | MRR {(1 / R).mean():.4f} | top 100 {(R <= 100).mean():.4f} | top {K} {(lab >= 0).mean():.4f} | {time.time() - t0:.0f}s", flush=True)


TEN_COT = ["diem cu", "ho so", "phieu", "so duong", "so cau", "cos TB", "cos max", "cos top 3", "so nguoi giong", "bac ung vien", "bac nut hoi",
           "cau TB", "cau max", "cos truc tiep", "nguoc ho so", "nguoc phieu"]


@torch.no_grad()
def cot():
    M = B.M
    z_ = np.load(TEP)
    I, q, t0 = z_["I"], queries(part[KHOA]), time.time()
    m = ho_so()
    En = torch.nn.functional.normalize(m.E.weight.float(), dim=1).numpy()
    Pd, Wb = (M @ M).tocsr(), (B.weights(0.75, 0.65, 1, 0.65) > 0).astype(np.float32)
    F = np.zeros(I.shape + (len(TEN_COT),), np.float32)
    F[..., 0], F[..., 1], F[..., 2] = z_["base"], z_["cp"], z_["lv"]
    F[..., 9] = np.log1p(B.deg[I])
    F[..., 10] = np.log1p(B.deg[q[:, 0]])[:, None]
    v = np.zeros(M.shape[1], np.float32)
    for i in range(0, len(q), 500):
        h, ii = q[i:i + 500, 0], I[i:i + 500]
        F[i:i + 500, :, 3] = np.log1p(np.take_along_axis((M[h] @ Pd)[:, :N].toarray(), ii, 1))
        F[i:i + 500, :, 4] = np.log1p(np.take_along_axis((M[h] @ Wb)[:, :N].toarray(), ii, 1))
        for j, a in enumerate(h):
            c, Fj, Ec = ii[j], F[i + j], En[ii[j]]
            nb = M.indices[M.indptr[a]:M.indptr[a + 1]]
            nb = nb[nb < N]
            if len(nb):  # goc nhin nut hoi: ung vien giong dap an da biet nao
                S = Ec @ En[nb].T
                Fj[:, 5], Fj[:, 6] = S.mean(1), S.max(1)
                Fj[:, 7] = np.sort(S, 1)[:, -3:].mean(1)
                Fj[:, 8] = np.log1p((S > 0.5).sum(1))
            v[:len(En)] = En @ En[a]
            Mc = M[c]
            co = np.diff(Mc.indptr) > 0  # goc nhin ung vien: nut hoi giong ai trong nhung nut da noi voi ung vien
            x = v[Mc.indices]
            Fj[co, 11] = np.add.reduceat(x, Mc.indptr[:-1][co]) / np.diff(Mc.indptr)[co]
            Fj[co, 12] = np.maximum.reduceat(x, Mc.indptr[:-1][co])
            Fj[:, 13] = v[c]
        print(f"{TEN} cot {i + len(h)}/{len(q)} {time.time() - t0:.0f}s", flush=True)
    # hoi nguoc: moi (ung vien, chieu nguoc) chi tinh 1 dong
    h, d = q[:, 0], q[:, 2]
    uk, inv = np.unique((I.astype(np.int64) * 2 + (1 - d)[:, None]).ravel(), return_inverse=True)
    hq = np.repeat(h, K).astype(np.int32)
    order = np.argsort(inv, kind="stable")
    start = np.searchsorted(inv[order], np.arange(len(uk) + 1))
    En2 = En.astype(np.float64)
    for b in range(0, len(uk), 200):
        e = min(b + 200, len(uk))
        c, dr = uk[b:e] // 2, uk[b:e] % 2
        sc = torch.log_softmax(m(torch.as_tensor(c), torch.as_tensor(dr * NR))[0].double(), 1).numpy()
        x = np.stack([Gi.phieu(a, P, En2) for a in c])
        lb = np.log(x / (x.sum(1, keepdims=True) + 1e-12) + 1e-6)
        pos = order[start[b]:start[e]]
        hang_, cot_ = np.unravel_index(pos, I.shape)
        F[hang_, cot_, 14], F[hang_, cot_, 15] = sc[inv[pos] - b, hq[pos]], lb[inv[pos] - b, hq[pos]]
        print(f"{TEN} nguoc {e}/{len(uk)} {time.time() - t0:.0f}s", flush=True)
    assert np.isfinite(F).all()
    np.save(TEP_COT[:-4] + ".npy", F)
    print(f"{TEN}: {F.shape} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    {"top": top, "cot": cot}[sys.argv[1]]()
