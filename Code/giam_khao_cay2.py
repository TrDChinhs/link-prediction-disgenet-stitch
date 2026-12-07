"""
Giam khao cay + tieu chi moi cho top 50 (cung top 50 voi giam_khao2.py):
  - diem 3 ho so DOC LAP (hoc rieng, khong co phieu): ComplEx 256, CP 128, DistMult 128 -> log_softmax + log hang trong top 50
  - so cau vong 1 khac nhau dan toi ung vien (bao nhieu hang xom cua nut hoi co phieu toi ung vien)
Chon tren valid (chia theo nut dap an + theo cau, nhu cay_ro_ri), cham test 1 lan.

Chay (tu link_prediction, BO mac dinh DisGeNET):
  python Code/giam_khao_cay2.py        -> trich (luu ket_qua/gk3_<tap>.npz), so cay cu / cay moi tren nua B valid
  python Code/giam_khao_cay2.py test   -> hoc tren ca valid, cham test 1 lan
"""

import os
import sys

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

import giam_khao2 as G
from bat_ngo import M, weights
from dem_duong import N, TAG, known, metrics, part
from ho_so import NR, load, queries
from truy_vet import HERE

DOC_LAP = ["../ket_qua_kaggle/ho_so_complex256.pt", "../ket_qua_kaggle/ho_so_cp128.pt", "../ket_qua_kaggle/ho_so_distmult128.pt"]
KEEP = [i for i in range(15) if i not in (2, 13)]  # nhu giam_khao_cay.py: bo bac ung vien (cay nho mat nut)


@torch.no_grad()
def top(ms, W, h, t, d):  # top 50 cua cong thuc cu = giam_khao2.extract
    H, R = torch.as_tensor(h), torch.as_tensor(d * NR)
    cp = torch.log_softmax(torch.stack([torch.log_softmax(m(H, R)[0].double(), 1) for m in ms]).mean(0), 1)
    bn = torch.as_tensor((M[h] @ W)[:, :N].toarray())
    base = cp + torch.log(bn / (bn.sum(1, keepdim=True) + 1e-12) + 1e-6) - 0.2 * G.logdeg
    for j, fl in enumerate([known[(a, c)] - {b} for a, b, c in zip(h, t, d)]):
        base[j, list(fl)] = -float("inf")
    return base.topk(G.K, 1).indices


@torch.no_grad()
def extract4(name):
    """Ung vien giong dap an da biet (hang xom train) cua nut hoi? cos tren vector ComplEx 256 doc lap va seed 0 hoc chung:
    trung binh cos, max cos (0 neu nut hoi khong co hang xom) + log so hang xom."""
    f = os.path.join(HERE, "ket_qua", f"gk4_{name}" + (TAG if name == "giau" else "") + (f"_k{G.K}" if G.K != 50 else "") + ".npz")  # G.K doi -> file rieng
    if os.path.exists(f):
        return np.load(f)["F"]
    _, lab0, _ = G.extract(name)
    ms, W = [load(p) for p in G.SEEDS], weights(0.75, 0.65, 1, 0.65)
    En = [torch.nn.functional.normalize(load(p).E.weight.double(), dim=1) for p in (DOC_LAP[0], G.SEEDS[0])]
    q, F, lab = queries(part[name]), [], []
    for i in range(0, len(q), 500):
        h, t, d = q[i:i + 500].T
        idx = top(ms, W, h, t, d)
        out = np.zeros((len(h), G.K, 2 * len(En) + 1), np.float32)
        for j, a in enumerate(h):
            nb = M.indices[M.indptr[a]:M.indptr[a + 1]]
            nb = nb[nb < N]
            out[j, :, -1] = np.log1p(len(nb))
            if len(nb):
                for e, E in enumerate(En):
                    c = (E[idx[j]] @ E[nb].T).numpy()
                    out[j, :, 2 * e], out[j, :, 2 * e + 1] = c.mean(1), c.max(1)
        F.append(out)
        hit = idx.numpy() == t[:, None]
        lab.append(np.where(hit.any(1), hit.argmax(1), -1))
        print(f"{name} {i + len(h)}/{len(q)}", end="\r", flush=True)
    F, lab = np.concatenate(F), np.concatenate(lab)
    assert (lab == lab0).all(), "top 50 khac giam_khao2 -> tieu chi lech hang"
    np.savez(f, F=F)
    return F


@torch.no_grad()
def extract(name):
    f = os.path.join(HERE, "ket_qua", f"gk3_{name}" + (TAG if name == "giau" else "") + (f"_k{G.K}" if G.K != 50 else "") + ".npz")
    if os.path.exists(f):
        return np.load(f)["F"]
    _, lab0, _ = G.extract(name)
    ms, ds, W = [load(p) for p in G.SEEDS], [load(p) for p in DOC_LAP], weights(0.75, 0.65, 1, 0.65)
    Wb = (W > 0).astype(np.float32)
    q, F, lab = queries(part[name]), [], []
    for i in range(0, len(q), 500):
        h, t, d = q[i:i + 500].T
        H, R = torch.as_tensor(h), torch.as_tensor(d * NR)
        idx = top(ms, W, h, t, d)
        sd = [torch.log_softmax(m(H, R)[0].double(), 1).gather(1, idx) for m in ds]
        rk = [torch.log1p(s.argsort(1, descending=True).argsort(1).double()) for s in sd]  # log hang (0 = cao nhat trong top 50)
        cau = torch.as_tensor((M[h] @ Wb)[:, :N].toarray()).gather(1, idx)
        F.append(torch.stack(sd + rk + [torch.log1p(cau)], 2).float().numpy())
        hit = idx.numpy() == t[:, None]
        lab.append(np.where(hit.any(1), hit.argmax(1), -1))
        print(f"{name} {i + len(h)}/{len(q)}", end="\r", flush=True)
    F, lab = np.concatenate(F), np.concatenate(lab)
    assert (lab == lab0).all(), "top 50 khac giam_khao2 -> tieu chi lech hang"
    np.savez(f, F=F)
    return F


def features(name, giong=False):  # giong: them extract4 (ung vien giong dap an da biet)
    F, lab, r1 = G.extract(name)
    X, w0 = G.design(F, True)
    old = np.concatenate([X, (X @ np.asarray(w0, np.float32))[:, :, None]], 2)[:, :, KEEP]
    return old, np.concatenate([old, extract(name)] + ([extract4(name)] if giong else []), 2), lab, r1


def tree(Z, lab, r1, A, B, head=None, neg=None, **kw):  # kw: ghi de tham so cay (do_cay.py)
    """head/neg (rong_top.py): khi hoc chi giu ung vien nhieu o head vi tri dau + trung binh neg ung vien nhieu ngau nhien phia sau."""
    ia = np.flatnonzero(A & (lab >= 0))
    y = np.zeros((len(ia), Z.shape[1]), bool); y[np.arange(len(ia)), lab[ia]] = True
    keep = np.ones_like(y)
    if head is not None:
        keep = y | (np.arange(Z.shape[1]) < head) | (np.random.default_rng(0).random(y.shape) < neg / max(Z.shape[1] - head, 1))
    clf = HistGradientBoostingClassifier(**{**dict(max_iter=500, learning_rate=0.05, max_leaf_nodes=31, early_stopping=True,
                                            validation_fraction=0.1, n_iter_no_change=20, random_state=0), **kw})
    clf.fit(Z[ia][keep], y[keep])
    ib = np.flatnonzero(B)
    S = clf.decision_function(Z[ib].reshape(-1, Z.shape[2])).reshape(len(ib), Z.shape[1])
    r, ok = r1[ib].astype(float), lab[ib] >= 0
    st = S[ok][np.arange(ok.sum()), lab[ib][ok]][:, None]
    r[ok] = 1 + (S[ok] > st).sum(1) + 0.5 * ((S[ok] == st).sum(1) - 1)
    return r, clf.n_iter_


if __name__ == "__main__":
    fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
    old, new, lab, r1 = features("valid")
    q = queries(part["valid"])
    rng = np.random.default_rng(0)
    nodes = np.unique(q[:, 1]); pick = set(nodes[rng.random(len(nodes)) < 0.5])
    for sname, A in {"theo cau": np.random.default_rng(0).random(len(q)) < 0.5,
                     "theo nut dap an": np.array([t in pick for t in q[:, 1]])}.items():
        B = ~A
        (ro, no), (rn, nn) = tree(old, lab, r1, A, B), tree(new, lab, r1, A, B)
        print(f"[{sname}] nua B: cay cu {fmt(ro)} ({no} cay) | cay + tieu chi moi {fmt(rn)} ({nn} cay)", flush=True)
    if "test" in sys.argv:
        _, nt, lt, rt = features("test")
        Z = np.concatenate([new, nt])
        A = np.r_[np.ones(len(lab), bool), np.zeros(len(lt), bool)]
        r, n = tree(Z, np.r_[lab, lt], np.r_[r1, rt], A, ~A)
        print(f"TEST cay + tieu chi moi: {fmt(r)} ({n} cay) | cay cu test 0.3506\nBioGraphFusion test: MRR 0.429  H@1 0.377  H@10 0.529")
