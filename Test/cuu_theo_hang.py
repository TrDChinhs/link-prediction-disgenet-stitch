# Giam khao cuu duoc dap an den hang nao cua vong 1? Chi doc file hang co san, khong chay mo hinh.
# Chay trong DisGeNET/ket_qua: python ../../Test/cuu_theo_hang.py
import numpy as np

r1 = np.load("dem_top_test.npz")["r1"].astype(float)          # hang dap an o vong 1 (ho so + phieu)
re = np.load("ease_top_test.npz")["r1"].astype(float)          # vong 1 ban khong GPU (EASE)
r = np.load("luat_nhe_test_hang_luat_jac_de_giau+giau1+giau2+giau3+giau4+giau5+giau6+giau7+giau8+giau9.npy")
n = len(r)
assert len(r1) == n == len(re)
# cung thu tu cau hoi: dap an ngoai top 500 vong 1 thi giam khao khong cham, hang cuoi phai > 500
assert (r[r1 > 500] > 500).all(), "thu tu cau hoi khong khop"

print(f"MRR vong 1 {np.mean(1/r1):.4f}  MRR cuoi {np.mean(1/r):.4f}  ({n} cau)\n")
print("hang vong 1 | % cau | % vao top10 sau GK | % hang 1 | MRR nhom | dong gop MRR")
moc = [1, 2, 6, 11, 21, 51, 101, 201, 301, 501, np.inf]
for a, b in zip(moc[:-1], moc[1:]):
    m = (r1 >= a) & (r1 < b)
    ten = f"{a}-{int(b)-1}" if b < np.inf else ">500"
    print(f"{ten:>10} | {m.mean()*100:5.1f} | {(r[m] <= 10).mean()*100:6.1f} | {(r[m] == 1).mean()*100:5.1f} | "
          f"{np.mean(1/r[m]):.4f} | {np.sum(1/r[m])/n:.4f}")

# "MRR du kien": cham mot vong 1 bat ky bang bang tren (gia su giam khao giu nguyen do cuu theo nhom hang)
bang = []
for a, b in zip(moc[:-1], moc[1:]):
    m = (r1 >= a) & (r1 < b)
    bang.append((a, b, np.mean(1/r[m])))
du_kien = lambda x: sum(((x >= a) & (x < b)).mean() * v for a, b, v in bang)
print(f"\nMRR du kien: ho so {du_kien(r1):.4f} (that 0.4709)  EASE {du_kien(re):.4f}")

print("\nTi le dap an lot top K o vong 1 (ho so vs EASE):")
for K in [10, 50, 100, 200, 300, 500]:
    print(f"  top {K:>3}: {(r1 <= K).mean()*100:5.1f}%  vs  {(re <= K).mean()*100:5.1f}%")
