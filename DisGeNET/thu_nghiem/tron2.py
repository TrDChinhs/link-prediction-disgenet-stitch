# Tron 2 ban DisGeNET: ban chinh (ho so 10 the gioi + jac + luat) va ban khong GPU 10 the gioi.
# Diem cuoi moi ban = z(gk2) + 0.1 z(vong 1). Ghep 2 danh sach 500 ung vien theo ma nut (hop toi da 1000);
# ung vien ban kia khong co -> diem san = min cua ban do - c. Tron = w ban chinh + (1-w) khong GPU. Chon w, c tren nua A.
# Chay (tu link_prediction): PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/tron2.py [B w c | test w c]
# test: truoc do chay LUU_DIEM=1 PHAN=test cho luat_nhe.py test va khong_gpu.py test (luu diem test), nguoi dung dong y 2026-11-21
import os
import sys

import numpy as np

from dem_gk import fmt, ranks
from dem_loc import R, ci, z

SUF = "_de_" + "+".join(["giau"] + [f"giau{k}" for k in range(1, 10)])
CHE_DO = sys.argv[1] if len(sys.argv) > 1 else "A"
PHAN = "test" if CHE_DO == "test" else "valid"


def ban(v1, f_s, f_hang, mu):  # mu 0: diem test luu tu che do test da cong mu z(vong 1)
    t = np.load(R + f"{v1}_top_{PHAN}.npz")
    S = np.load(R + f_s)
    if mu:
        S = S + mu * z(np.array(np.load(R + f"{v1}_cot_{PHAN}.npy", mmap_mode="r")[:, :, 0]))
    r = np.load(R + f_hang)
    assert np.allclose(ranks(S, t["lab"], t["r1"]), r), v1  # dung diem da bao
    return t["I"], t["lab"], t["r1"], S.astype(np.float32), r


if PHAN == "valid":
    Ip, lp, rp, Sp, r_p = ban("dem", f"luat_nhe_gk2_luat_jac{SUF}.npy", f"luat_nhe_B_hang_luat_jac{SUF}.npy", 0.1)
    Ie, le, re_, Se, r_e = ban("ease", f"khong_gpu_svd{SUF}_gk2.npy", f"khong_gpu_svd{SUF}_hang.npy", 0.1)
else:
    Ip, lp, rp, Sp, r_p = ban("dem", f"luat_nhe_test_diem_luat_jac{SUF}.npy", f"luat_nhe_test_hang_luat_jac{SUF}.npy", 0)
    Ie, le, re_, Se, r_e = ban("ease", f"khong_gpu_svd{SUF}_test_diem.npy", f"khong_gpu_svd{SUF}_test_hang.npy", 0)
n, K = Ip.shape
c2 = (lp >= 0) & (le >= 0)
assert (Ip[c2, lp[c2]] == Ie[c2, le[c2]]).all()  # cung cau hoi, cung dap an

# tim ung vien cua ban nay trong danh sach ban kia: khoa = cau * M + ma nut
M = int(max(Ip.max(), Ie.max())) + 1
row = np.arange(n, dtype=np.int64)[:, None] * M


def tim(Ia, Ib):  # vi tri (phang) cua Ia trong Ib, -1 neu khong co
    kb = (row + Ib).ravel()
    o = np.argsort(kb)
    kbs, ka = kb[o], (row + Ia).ravel()
    p = np.minimum(np.searchsorted(kbs, ka), len(kbs) - 1)
    return np.where(kbs[p] == ka, o[p], -1).reshape(Ia.shape)


pe, ep = tim(Ip, Ie), tim(Ie, Ip)  # pe: ung vien ban chinh -> vi tri trong ban khong GPU
assert ((ep >= 0).sum() == (pe >= 0).sum())
# dap an co trong ban chinh thi ban khong GPU khong co -> khong duoc nam trong Ie (va nguoc lai)
a = (lp >= 0) & (le < 0)
assert (pe[a, lp[a]] < 0).all()
a = (le >= 0) & (lp < 0)
assert (ep[a, le[a]] < 0).all()
print(f"trung binh {(pe >= 0).sum(1).mean():.0f}/500 ung vien chung | dap an: ca 2 {c2.mean():.4f}, chi chinh {((lp >= 0) & (le < 0)).mean():.4f}, "
      f"chi khong GPU {((le >= 0) & (lp < 0)).mean():.4f}, khong ban nao {((lp < 0) & (le < 0)).mean():.4f}", flush=True)

# cot dap an trong hop [500 cua ban chinh | 500 cua ban khong GPU]; khong ban nao co -> hang vong 1 ban chinh (nhu ban chinh)
lab = np.where(lp >= 0, lp, np.where(le >= 0, K + le, -1))
moi = ep < 0  # ung vien khong GPU chua co trong ban chinh


def tron(w, c, chon):
    Sp_, Se_, pe_, moi_ = Sp[chon], Se[chon], pe[chon], moi[chon]
    sanp, sane = Sp_.min(1, keepdims=True) - c, Se_.min(1, keepdims=True) - c
    e_tren_p = np.where(pe_ >= 0, Se.ravel()[np.maximum(pe_, 0)], sane)  # pe_ la vi tri phang trong Se day du
    trai = w * Sp_ + (1 - w) * e_tren_p
    phai = np.where(moi_, w * sanp + (1 - w) * Se_, -np.inf)
    return ranks(np.concatenate([trai, phai], 1), lab[chon], rp[chon])


if CHE_DO == "test":  # cham test 1 lan voi w, c chon tren nua A
    w, c = float(sys.argv[2]), float(sys.argv[3])
    TEP = R + f"tron2_test_hang{SUF}.npy"
    assert not os.path.exists(TEP), "test da cham roi"
    r = tron(w, c, np.arange(n))
    np.save(TEP, r)
    print(f"== TEST 1 lan tron2 w {w} c {c}, {n} cau: {fmt(r)} | ban chinh {fmt(r_p)} | so voi ban chinh {ci(1 / r, 1 / r_p)} "
          f"| H@10 {ci(r <= 10, r_p <= 10)} | khong GPU {fmt(r_e)} | so voi khong GPU {ci(1 / r, 1 / r_e)} | BGF 0.429/0.377/0.529")
    sys.exit()
A = np.random.default_rng(0).random(n) < 0.5
B = ~A
print(f"nua A: ban chinh {fmt(r_p[A])} | khong GPU {fmt(r_e[A])}", flush=True)
if CHE_DO == "A":
    ia = np.flatnonzero(A)
    kq = {}
    for c in (0.0, 0.5, 1.0, 2.0):
        for w in np.round(np.arange(0.3, 1.01, 0.1), 2):
            r = tron(w, c, ia)
            kq[w, c] = (1 / r).mean()
            print(f"w {w:.1f} c {c}: A {fmt(r)} | so voi ban chinh {(1 / r).mean() - (1 / r_p[A]).mean():+.4f}", flush=True)
    w, c = max(kq, key=kq.get)
    r = tron(w, c, ia)
    print(f"== TOT NHAT nua A w {w} c {c}: {fmt(r)} | so voi ban chinh {ci(1 / r, 1 / r_p[A])} | so voi khong GPU {ci(1 / r, 1 / r_e[A])}")
elif CHE_DO == "B":  # cham nua B 1 lan voi w, c da chon tren A
    w, c = float(sys.argv[2]), float(sys.argv[3])
    ib = np.flatnonzero(B)
    r = tron(w, c, ib)
    print(f"== NUA B w {w} c {c}: {fmt(r)} | ban chinh {fmt(r_p[B])} | so voi ban chinh {ci(1 / r, 1 / r_p[B])} | so voi khong GPU {ci(1 / r, 1 / r_e[B])}")
