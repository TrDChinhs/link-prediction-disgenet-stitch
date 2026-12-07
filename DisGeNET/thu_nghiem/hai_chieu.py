"""
Cong 1 - kiem tra hai chieu: bo sung "hoi nguoc" vao buoc 1, chi tren VALID.
Cau hoi (nut hoi h, ung vien c): diem cu = cp + phieu - c.log(bac c); diem nguoc = log P(h | c) cua 3 seed (+ phieu c -> h o bien the B).
Xep lai top 100 cua cong thuc cu, chon (lam, c) tren nua A, bao cao nua B. Dap an ngoai top 100 giu hang cu. Khong cham test.
Qua cong: nua B tang >= +0.003 MRR va khoang tin cay 95% cua hieu khong chua 0.

Chay (tu link_prediction):  PYTHONPATH=Code python DisGeNET/thu_nghiem/hai_chieu.py   (CPU; SO_CAU=500: chay thu, chi do toc do)
"""

import os
import time

import numpy as np
import torch

import giam_khao2 as G
import giam_khao_cay2 as GC
from bat_ngo import M, deg, weights
from dem_duong import N, TAG, metrics, part
from ho_so import NR, load, queries
from truy_vet import HERE

G.K = 100
SO_CAU = int(os.environ.get("SO_CAU", 0))
LAM, CC = (0, 0.25, 0.5, 1), (0, 0.1, 0.2)
BINS = [(0, 0), (1, 5), (6, 20), (21, 100), (101, 10**9)]


@torch.no_grad()
def extract(name="valid"):
    f = os.path.join(HERE, "ket_qua", f"hai_chieu_{name}" + (TAG if name == "giau" else "") + "_k100.npz")
    if os.path.exists(f) and not SO_CAU:
        z = np.load(f)
        return z["rc"], z["rl"]
    ms, W = [load(p) for p in G.SEEDS], weights(0.75, 0.65, 1, 0.65)
    q = queries(part[name])
    _, lab0, _ = G.extract(name)
    pick = np.random.default_rng(0).choice(len(q), SO_CAU, False) if SO_CAU else np.arange(len(q))
    t0, idx = time.time(), []
    for i in range(0, len(pick), 500):
        h, t, d = q[pick[i:i + 500]].T
        top = GC.top(ms, W, h, t, d).numpy()
        idx.append(top)
        hit = top == t[:, None]
        assert (np.where(hit.any(1), hit.argmax(1), -1) == lab0[pick[i:i + 500]]).all(), "top 100 khac cache"
        print(f"xuoi {i + len(h)}/{len(pick)} {time.time() - t0:.0f}s", end="\r", flush=True)
    idx = np.concatenate(idx)
    h, _, d = q[pick].T
    key = (idx * 2 + (1 - d)[:, None]).ravel()  # moi (ung vien, chieu nguoc) chi tinh 1 dong
    hq = np.repeat(h, G.K)
    uk, inv = np.unique(key, return_inverse=True)
    order, start = np.argsort(inv, kind="stable"), np.searchsorted(np.sort(inv), np.arange(len(uk) + 1))
    rc, rl = np.zeros(key.shape, np.float32), np.zeros(key.shape, np.float32)
    t1 = time.time()
    print(f"\nxuoi xong {t1 - t0:.0f}s; {len(uk)} dong nguoc")
    for b in range(0, len(uk), 200):
        e = min(b + 200, len(uk))
        c, dr = uk[b:e] // 2, uk[b:e] % 2
        sc = torch.stack([torch.log_softmax(m(torch.as_tensor(c), torch.as_tensor(dr * NR))[0].double(), 1) for m in ms]).mean(0)
        bn = (M[c] @ W)[:, :N].toarray()
        lb = np.log(bn / (bn.sum(1, keepdims=True) + 1e-12) + 1e-6)
        pos = order[start[b]:start[e]]
        rc[pos] = sc.numpy()[inv[pos] - b, hq[pos]]
        rl[pos] = lb[inv[pos] - b, hq[pos]]
        print(f"nguoc {e}/{len(uk)} {time.time() - t1:.0f}s", end="\r", flush=True)
    print()
    rc, rl = rc.reshape(idx.shape), rl.reshape(idx.shape)
    if not SO_CAU:
        np.savez(f, rc=rc, rl=rl)
    return rc, rl


def ranks(s, lab, r1):
    r, ok = r1.astype(float).copy(), lab >= 0
    st = s[ok, lab[ok]][:, None]
    r[ok] = 1 + (s[ok] > st).sum(1) + 0.5 * ((s[ok] == st).sum(1) - 1)
    return r


fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))

if __name__ == "__main__":
    F, lab, r1 = G.extract("valid")
    cp, lb, ld = F[:, :, 0], F[:, :, 1], F[:, :, 2]
    rc, rl = extract()
    if SO_CAU:
        raise SystemExit("chay thu xong")
    assert abs(metrics(ranks(cp + lb - 0.2 * ld, lab, r1))["MRR"] - metrics(r1)["MRR"]) < 2e-3  # lam 0, c 0.2 = cong thuc cu
    A = np.random.default_rng(0).random(len(lab)) < 0.5
    B = ~A
    print(f"valid {len(lab)} cau, A {A.sum()}, B {B.sum()}, dap an trong top 100: {(lab >= 0).mean():.3f}; cong thuc cu toan valid: {fmt(r1)}")

    # hoi nguoc co noi gi moi? R2 cua diem nguoc theo (cp, log bac) trong tung cau; R2 = 1 -> chi la tru pho bien
    dm = lambda x: x - x.mean(1, keepdims=True)
    X = np.stack([dm(cp).ravel(), dm(ld).ravel()], 1).astype(np.float64)
    y = dm(rc).ravel().astype(np.float64)
    print(f"R2 diem nguoc theo (cp, log bac): {1 - ((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2).sum() / (y ** 2).sum():.3f}")

    res = {}
    for v, rev in [("A nguoc ho so", rc), ("B nguoc ho so + phieu", rc + rl)]:
        for lam in LAM:
            for c in CC:
                res[v, lam, c] = ranks(cp + lb - c * ld + lam * rev, lab, r1)
    mA = {k: metrics(r[A])["MRR"] for k, r in res.items()}
    base = max((k for k in res if k[1] == 0), key=mA.get)
    print(f"khong hoi nguoc, chon tren A: c {base[2]} | A {mA[base]:.4f} | B {fmt(res[base][B])}")
    for v in ("A nguoc ho so", "B nguoc ho so + phieu"):
        print(f"\n== {v}: MRR nua A ==\n  lam\\c " + " ".join(f"{c:>7}" for c in CC))
        for lam in LAM:
            print(f"  {lam:>5} " + " ".join(f"{mA[v, lam, c]:.4f} " for c in CC))
    best = max(res, key=mA.get)
    print(f"\nchon tren A: {best[0]}, lam {best[1]}, c {best[2]} | A {mA[best]:.4f} | B {fmt(res[best][B])}")
    diff = 1 / res[best][B] - 1 / res[base][B]
    boot = [np.random.default_rng(i).choice(diff, len(diff)).mean() for i in range(1000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"hieu nua B: {diff.mean():+.4f} KTC 95% [{lo:+.4f}, {hi:+.4f}] -> {'QUA CONG' if diff.mean() >= 0.003 and lo > 0 else 'KHONG QUA'}")

    q = queries(part["valid"])
    for nm, node in [("dap an", q[:, 1]), ("nut hoi", q[:, 0])]:
        print(f"\n-- nua B theo so canh cua {nm}: so cau | khong nguoc -> co nguoc --")
        for lo_, hi_ in BINS:
            s = B & (deg[node] >= lo_) & (deg[node] <= hi_)
            print(f"  {lo_:>3}-{hi_ if hi_ < 10**9 else '':<4} {s.sum():>6} | {metrics(res[base][s])['MRR']:.4f} -> {metrics(res[best][s])['MRR']:.4f}")
