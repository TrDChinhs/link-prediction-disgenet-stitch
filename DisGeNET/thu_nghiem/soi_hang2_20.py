"""
Soi nhom cau ban chinh xep dap an o hang 2-20 (gan dung ma truot hang 1): ai de len dap an, khac dap an o manh moi nao.
Chi doc diem da luu cua ban chinh (10 the gioi + jac + luat) tren NUA A valid. Khong hoc, khong cham test.

Chay (tu link_prediction):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/soi_hang2_20.py
"""
import numpy as np

import bat_ngo as B
from dem import TEN_COT
from dem_duong import part
from ho_so import queries
from num_hoc import nua_A

R = "DisGeNET/ket_qua/"
SUF = "_de_giau+giau1+giau2+giau3+giau4+giau5+giau6+giau7+giau8+giau9"
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)

q = queries(part["valid"])
v = np.load(R + "dem_top_valid.npz")
I, lab, r1 = v["I"], v["lab"], v["r1"].astype(float)
s = np.load(R + f"luat_nhe_gk2_luat_jac{SUF}.npy") + 0.1 * z(np.load(R + "dem_cot_valid.npy", mmap_mode="r")[:, :, 0])
r_luu = np.load(R + f"luat_nhe_B_hang_luat_jac{SUF}.npy")
ok = lab >= 0
st = s[ok, lab[ok]][:, None]
r = r1.copy()
r[ok] = 1 + (s[ok] > st).sum(1) + 0.5 * ((s[ok] == st).sum(1) - 1)
assert np.allclose(r, r_luu), "diem tinh lai phai ra dung hang ban chinh da luu"
A = nua_A(q)
print(f"nua A: {A.sum()} cau, MRR {np.mean(1 / r[A]):.4f}\n")

# 1. nhom cau va phan MRR bi mat
nhom = {"hang 1": (r == 1), "hang 2-5": (r >= 2) & (r <= 5), "hang 6-20": (r > 5) & (r <= 20),
        "hang 21-500": (r > 20) & ok, "ngoai top 500": ~ok}
mat = (1 - 1 / r)[A].sum()
deg = B.deg
qd, ad = deg[q[:, 0]], deg[q[:, 1]]
print("nhom         | % cau | % MRR mat | bac nut hoi (trung vi) | bac dap an (trung vi) | % chieu benh->gen | hang vong 1 (trung vi)")
for ten, m in nhom.items():
    m = m & A
    print(f"{ten:12} | {m.sum() / A.sum() * 100:5.1f} | {(1 - 1 / r[m]).sum() / mat * 100:9.1f} | {np.median(qd[m]):22.0f} | "
          f"{np.median(ad[m]):21.0f} | {np.mean(q[m, 2] == 0) * 100:17.1f} | {np.median(r1[m]):.0f}")

# 2. nhom gan dung: nguoi dung hang 1 (sai) la ai
G = np.flatnonzero(A & (r >= 2) & (r <= 20))
W = np.flatnonzero(A & (r == 1))
top = s[G].argmax(1)  # vi tri nguoi thang trong 500
nguoi = I[G, top]
dap = I[G, lab[G]]
test_cap = {(a, b) for a, b, _ in queries(part["test"])} | {(b, a) for a, b, _ in queries(part["test"])}
la_test = np.array([(h, c) in test_cap for h, c in zip(q[G, 0], nguoi)])
print(f"\nnhom hang 2-20: {len(G)} cau")
print(f"- nguoi dung hang 1 la canh THAT trong tap test (chi bi tinh sai vi chua loc): {la_test.mean() * 100:.1f}%")
tren = s[G] > s[G, lab[G]][:, None]  # nhung ung vien dung tren dap an
so_test = np.array([sum((h, c) in test_cap for c in I[g][tren[j]]) for j, (g, h) in enumerate(zip(G, q[G, 0]))])
r_loc = r[G] - so_test
print(f"- neu loc ca canh test: hang 1 them {np.mean(r_loc == 1) * 100:.1f}% cau nhom nay; MRR nua A {np.mean(1 / r[A]):.4f} -> "
      f"{(np.sum(1 / r[A]) - np.sum(1 / r[G]) + np.sum(1 / r_loc)) / A.sum():.4f} (chi tinh nhom nay)")
print(f"- bac nguoi thang / bac dap an (trung vi): {np.median(deg[nguoi]):.0f} / {np.median(deg[dap]):.0f}; "
      f"nguoi thang bac lon hon dap an: {np.mean(deg[nguoi] > deg[dap]) * 100:.1f}%")
u, c = np.unique(nguoi, return_counts=True)
print(f"- {len(u)} nguoi thang khac nhau cho {len(G)} cau; 10 nguoi thang nhieu nhat chiem {np.sort(c)[-10:].sum() / len(G) * 100:.1f}% "
      f"(bac: {', '.join(str(int(deg[x])) for x in u[np.argsort(c)[-10:]][::-1])})")

# 3. manh moi: nguoi thang hon dap an o dau (nhom gan dung) vs dap an hon nguoi hang 2 o dau (nhom dung hang 1)
Fc = np.load(R + "dem_cot_valid.npy", mmap_mode="r")
Fj = np.load(R + "dem_jac_valid.npy", mmap_mode="r")
Fl = np.load(R + "dem_luat_valid.npy", mmap_mode="r")
Fp = np.load(R + f"luat_nhe_prf_luat_valid{SUF}.npy", mmap_mode="r")
ten_cot = list(TEN_COT) + ["jac 1", "jac 2", "jac 3", "jac 4", "luat 1", "luat 2", "luat 3", "luat 4",
                           "diem gk1", "cos top5 TB", "cos top5 max", "jac top5 TB"]


def cot(rows, pos):
    return np.concatenate([np.stack([F[i, p] for i, p in zip(rows, pos)]) for F in (Fc, Fj, Fl, Fp)], 1)


hai = np.argsort(-s[W], 1)[:, 1]  # nguoi hang 2 o nhom dung
d_g = cot(G, top) - cot(G, lab[G])  # > 0: nguoi thang (sai) cao hon dap an
d_w = cot(W, lab[W]) - cot(W, hai)  # > 0: dap an cao hon nguoi hang 2
print("\nmanh moi             | nhom 2-20: % cau nguoi SAI cao hon dap an | nhom hang 1: % cau dap an cao hon nguoi hang 2")
for k in np.argsort(-(d_g > 0).mean(0)):
    print(f"{ten_cot[k]:21} | {(d_g[:, k] > 0).mean() * 100:41.1f} | {(d_w[:, k] > 0).mean() * 100:.1f}")
