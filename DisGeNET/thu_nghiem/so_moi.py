"""So ban nhe + luat + 2 cot moi (THEM=luat,moi) voi ban nhe + luat tren NUA A valid, cung cach chon mu. Khong cham nua B, test."""
import numpy as np

from dem_gk import ranks
from dem_loc import ci, z

R = "DisGeNET/ket_qua/"
MU = (0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6)
v = np.load(R + "dem_top_valid.npz")
lab, r1 = v["lab"], v["r1"]
A = np.random.default_rng(0).random(len(lab)) < 0.5
zc = z(np.array(np.load(R + "dem_cot_valid.npy", mmap_mode="r")[:, :, 0]))


def hang(f):
    s = np.load(R + f)
    mu = max(MU, key=lambda u: (1 / ranks(s + u * zc, lab, r1)[A]).mean())
    return ranks(s + mu * zc, lab, r1), mu


r0, m0 = hang("luat_nhe_gk2_luat.npy")
import sys  # noqa: E402

THEM = sys.argv[1] if len(sys.argv) > 1 else "moi"
r, m = hang(f"luat_nhe_gk2_luat+{THEM}.npy")
f = lambda x: f"MRR {np.mean(1 / x):.4f} H@1 {np.mean(x == 1):.4f} H@10 {np.mean(x <= 10):.4f}"
print(f"nua A | ban nhe + luat (mu {m0}): {f(r0[A])}\n      | + {THEM} (mu {m}): {f(r[A])}")
print(f"hieu MRR {ci(1 / r[A], 1 / r0[A])} | H@10 {ci(r[A] <= 10, r0[A] <= 10)}")
# tach theo bac dap an (do thi train): phan loi nam o dap an it canh?
import bat_ngo as B  # noqa: E402
from dem_duong import part  # noqa: E402
from ho_so import queries  # noqa: E402

bac = B.deg[queries(part["valid"])[:, 1]]
for ten, mk in (("dap an 0 canh", bac == 0), ("1-5 canh", (bac >= 1) & (bac <= 5)), ("6-50", (bac > 5) & (bac <= 50)), (">50", bac > 50)):
    mk = mk & A
    print(f"  {ten:14} {mk.sum():6} cau | MRR {np.mean(1 / r0[mk]):.4f} -> {np.mean(1 / r[mk]):.4f} ({np.mean(1 / r[mk]) - np.mean(1 / r0[mk]):+.4f})")
