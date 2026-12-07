"""
Giam khao 2 = xep hang lai top 50 cua mo hinh hien tai (3 seed hoc chung 1024 + phieu cau - 0.2 log(bac+1)).
Diem moi = tong co trong so cac tieu chi (cong thuc cu la truong hop rieng: cp 1, phieu 1, log bac -0.2).
Trong so hoc bang softmax tren 50 ung vien (giong cach hoc o nho), khoi dau = cong thuc cu.
Hoc tren VALID (o nho chua thay valid; train thi o nho da thuoc long -> dac trung dep gia). Dap an ngoai top 50 giu hang cu.

Chay (tu link_prediction, BO mac dinh DisGeNET):
  python Code/giam_khao2.py        -> trich dac trung (luu ket_qua/gk2_<tap>.npz), hoc nua A valid, so tren nua B
  python Code/giam_khao2.py test   -> hoc tren ca valid, cham test 1 lan
"""

import os
import sys

import numpy as np
import torch

from bat_ngo import M, deg, weights
from dem_duong import N, TAG, known, metrics, part
from ho_so import NR, load, queries
from truy_vet import HERE, rank_true

SEEDS = ["../ket_qua_kaggle_chung/ho_so_chung1024_reg0.3_w1.0.pt",
         "../ket_qua_kaggle_chung/seed12/ho_so_chung1024_reg0.3_w1.0_s1.pt",
         "../ket_qua_kaggle_chung/seed12/ho_so_chung1024_reg0.3_w1.0_s2.pt"]
K = 50
logdeg = torch.log(torch.as_tensor(deg[:N]).double() + 1)
TEN = ["o nho (3 seed)", "log phieu", "log bac ung vien", "seed 0", "seed 1", "seed 2", "3 seed lech nhau", "log so duong 3 buoc",
       "log vi tri vong 1", "phieu x [ung vien <= 20 canh]", "o nho x [ung vien <= 20 canh]", "phieu x log bac nut hoi",
       "o nho x log bac nut hoi", "log bac ung vien x log bac nut hoi"]


@torch.no_grad()
def extract(name):
    f = os.path.join(HERE, "ket_qua", f"gk2_{name}" + (TAG if name == "giau" else "") + (f"_k{K}" if K != 50 else "") + ".npz")  # K doi (G.K = ...) -> file rieng
    if os.path.exists(f):
        z = np.load(f)
        return z["F"], z["lab"], z["r1"]
    ms, W, P = [load(p) for p in SEEDS], weights(0.75, 0.65, 1, 0.65), (M @ M).tocsr()
    q, F, lab, r1 = queries(part[name]), [], [], []
    for i in range(0, len(q), 500):
        h, t, d = q[i:i + 500].T
        sp = torch.stack([torch.log_softmax(m(torch.as_tensor(h), torch.as_tensor(d * NR))[0].double(), 1) for m in ms])
        cp = torch.log_softmax(sp.mean(0), 1)
        bn = torch.as_tensor((M[h] @ W)[:, :N].toarray())
        lb = torch.log(bn / (bn.sum(1, keepdim=True) + 1e-12) + 1e-6)
        base = cp + lb - 0.2 * logdeg  # = tron_bac (1, 0, 0.2)
        filt = [known[(a, c)] - {b} for a, b, c in zip(h, t, d)]
        r1.append(rank_true(base, torch.as_tensor(t), filt).numpy())
        for j, fl in enumerate(filt):
            base[j, list(fl)] = -float("inf")
        idx = base.topk(K, 1).indices
        g = lambda x: x.gather(1, idx)
        s3 = torch.stack([g(s) for s in sp])
        paths = torch.as_tensor((M[h] @ P)[:, :N].toarray()).gather(1, idx)  # so duong 3 buoc (khong trong so)
        F.append(torch.stack([g(cp), g(lb), logdeg[idx], s3[0], s3[1], s3[2], s3.std(0), torch.log1p(paths),
                              torch.log(torch.arange(1, K + 1).double()).expand(len(h), -1),
                              torch.log(torch.as_tensor(deg[h]).double() + 1)[:, None].expand(-1, K)], 2).float().numpy())
        hit = idx.numpy() == t[:, None]
        lab.append(np.where(hit.any(1), hit.argmax(1), -1))
        print(f"{name} {i + len(h)}/{len(q)}", end="\r", flush=True)
    F, lab, r1 = np.concatenate(F), np.concatenate(lab), np.concatenate(r1)
    np.savez(f, F=F, lab=lab, r1=r1)
    return F, lab, r1


def design(F, full):
    cp, lb, ld, s0, s1, s2, lech, lpath, lpos, bq = np.moveaxis(F, 2, 0)
    if not full:
        return np.stack([cp, lb, ld], 2), [1, 1, -0.2]
    rare = (ld <= np.log(21)).astype(np.float32)
    X = np.stack([cp, lb, ld, s0, s1, s2, lech, lpath, lpos, lb * rare, cp * rare, lb * bq, cp * bq, ld * bq], 2)
    return X, [1, 1, -0.2] + [0] * (X.shape[2] - 3)


def fit(X, lab, w0, steps=300, lr=0.01, l2=1e-3):
    ok = lab >= 0  # dap an ngoai top 50 khong day duoc gi
    X, y, w0 = torch.as_tensor(X[ok]), torch.as_tensor(lab[ok]), torch.tensor(w0, dtype=torch.float32)
    w = w0.clone().requires_grad_()
    opt = torch.optim.Adam([w], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(X @ w, y) + l2 * ((w - w0) ** 2).sum()  # keo ve cong thuc cu: chong hoc vet
        loss.backward()
        opt.step()
    return w.detach().numpy()


def ranks(X, lab, r1, w):
    r, ok = r1.astype(float).copy(), lab >= 0
    s = X[ok] @ np.asarray(w, dtype=np.float32)
    st = s[np.arange(len(s)), lab[ok]][:, None]
    r[ok] = 1 + (s > st).sum(1) + 0.5 * ((s == st).sum(1) - 1)
    return r


def margin(X, w0):  # khoang cach diem hang 1 - hang 2 theo cong thuc cu: nho = giam khao 1 dang phan van
    s = np.sort(X @ np.asarray(w0, dtype=np.float32), 1)
    return s[:, -1] - s[:, -2]


def gated(X, lab, r1, w, w0, tau):  # chi cau phan van (margin <= tau) moi dung giam khao 2
    r = ranks(X, lab, r1, w)
    keep = margin(X, w0) > tau
    r[keep] = r1[keep]
    return r


FRACS = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)  # ty le cau phan van nhat duoc phep cham lai; 1.0 = giam khao 2 day du

if __name__ == "__main__":
    fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
    Fv, lv, rv = extract("valid")
    A = np.random.default_rng(0).random(len(lv)) < 0.5
    B = ~A
    print(f"\nvalid {len(lv)} cau, nua A {A.sum()}, nua B {B.sum()}; dap an trong top {K}: {(lv >= 0).mean():.3f}")
    print(f"nua B, cong thuc cu      : {fmt(rv[B])}")
    for full in (False, True):
        X, w0 = design(Fv, full)
        assert abs(metrics(ranks(X[B], lv[B], rv[B], w0))["MRR"] - metrics(rv[B])["MRR"]) < 2e-3  # trong so khoi dau = cong thuc cu
        w = fit(X[A], lv[A], w0)
        print(f"nua B, {'day du tieu chi' if full else 'chi 3 tieu chi cu'}: {fmt(ranks(X[B], lv[B], rv[B], w))}")
        for n, a in zip(TEN, w):
            print(f"    {n:38s} {a:+.3f}")
    print("chi can thiep khi phan van (chon muc tren A, bao cao B):")
    mA, best = margin(X[A], w0), (-1, None)
    for f in FRACS:
        tau = np.quantile(mA, f)
        a = metrics(gated(X[A], lv[A], rv[A], w, w0, tau))["MRR"]
        best = max(best, (a, f))
        print(f"    {f:4.0%} cau phan van nhat: A MRR {a:.4f} | B {fmt(gated(X[B], lv[B], rv[B], w, w0, tau))}")
    print(f"    chon {best[1]:.0%}")
    if "test" in sys.argv:
        X, w0 = design(Fv, True)
        w = fit(X, lv, w0)
        tau = np.quantile(margin(X, w0), best[1])
        Ft, lt, rt = extract("test")
        Xt, _ = design(Ft, True)
        print(f"TEST cong thuc cu : {fmt(rt)}\nTEST giam khao 2  : {fmt(ranks(Xt, lt, rt, w))}")
        print(f"TEST gk2 chi {best[1]:.0%} cau phan van: {fmt(gated(Xt, lt, rt, w, w0, tau))}")
        print("BioGraphFusion test: MRR 0.429  H@1 0.377  H@10 0.529")
