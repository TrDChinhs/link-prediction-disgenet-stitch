"""
Cuu nut it canh (2026-11-23): thu tren nua A valid, tren diem giam khao da luu (khong hoc lai).
  hau <file diem>: y 4 = mu (ti le EASE) rieng cho tung nhom so canh cua nut hoi;
                   y 1 = cong pho bien "rieng cho nut it canh" (so canh toi nut co <= k canh) cho cau hoi co <= T canh
Chay (tu link_prediction): VONG1=ease PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/it_canh.py hau gon_1_gk_..._.npy
"""
import sys
import time

import numpy as np

from dem_gk import fmt, ranks
from dem_loc import R, ci, nap, z

MU = (0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6)
NHOM = [(0, 0), (1, 2), (3, 5), (6, 20), (21, 100), (101, 10 ** 9)]


def ghi(s):
    print(s, flush=True)
    with open(R + "it_canh.txt", "a", encoding="utf-8") as f:
        f.write(time.strftime("%m-%d %H:%M ") + s + "\n")


def hau(ten):
    Fv, lv, rv = nap("valid")
    A, zc = np.random.default_rng(0).random(len(lv)) < 0.5, z(np.array(Fv[:, :, 0]))
    dq = np.expm1(np.array(Fv[:, 0, 4])).round()  # so canh cua nut hoi (cot 4 = log1p bac)
    s = np.load(R + ten)
    assert s.shape == zc.shape
    mrr = lambda r, m: (1 / r[m]).mean()
    mu0 = max(MU, key=lambda u: mrr(ranks(s + u * zc, lv, rv), A))
    r0 = ranks(s + mu0 * zc, lv, rv)
    ghi(f"== it canh {ten}: mu chung {mu0}, A {fmt(r0[A])}")
    nh = [(dq >= a) & (dq <= b) for a, b in NHOM]
    ghi("   tung nhom (A): " + ", ".join(f"{a}-{min(b, 9999)} {m[A].mean():.1%} MRR {mrr(r0, A & m):.3f}" for (a, b), m in zip(NHOM, nh)))

    # y 4: mu rieng tung nhom (chon tren nua A, moi nhom doc lap vi hang chi phu thuoc cau hoi)
    tong, mus = s + mu0 * zc, []
    for m in nh:
        u = max(MU, key=lambda u: mrr(ranks(s[m] + u * zc[m], lv[m], rv[m]), A[m]))
        tong[m], _ = s[m] + u * zc[m], mus.append(u)
    r4 = ranks(tong, lv, rv)
    ghi(f"   y 4 mu tung nhom {mus}: A {fmt(r4[A])} | {ci(1 / r4[A], 1 / r0[A])}")

    # y 1: pho bien rieng cho nut it canh, chi cong cho cau hoi co <= T canh
    import bat_ngo as B
    Mb = (B.M > 0).astype(np.float32).tocsr()
    deg = np.asarray(Mb.sum(1)).ravel()
    I = np.load(R + "ease_top_valid.npz")["I"]
    assert I.shape == s.shape
    tot = (r0, 0, 0, 0)
    for k in (2, 5, 20):
        p = z(np.log1p(Mb @ (deg <= k).astype(np.float32))[I])
        for T in (0, 2, 5, 20):
            m = dq <= T
            for w in (0.1, 0.25, 0.5, 1, 2):
                t = s + mu0 * zc
                t[m] += w * p[m]
                r = ranks(t, lv, rv)
                if mrr(r, A) > mrr(tot[0], A):
                    tot = (r, k, T, w)
    r1, k, T, w = tot
    ghi(f"   y 1 pho bien rieng (k {k}, T {T}, w {w}): A {fmt(r1[A])} | {ci(1 / r1[A], 1 / r0[A])}"
        + "".join(f" | {a}-{min(b, 9999)} {mrr(r1, A & m) - mrr(r0, A & m):+.3f}" for (a, b), m in zip(NHOM, nh)))


if __name__ == "__main__":
    {"hau": lambda: hau(sys.argv[2])}[sys.argv[1]]()
