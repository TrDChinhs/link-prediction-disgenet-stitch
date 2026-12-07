"""
Giam khao ban chinh (10 the gioi + jac + luat) dung tung cot nhieu hay it: tong gain trong cay da luu, va cot nao trung thong tin voi cot nao
(tuong quan Spearman tren 300 cau nua A valid). Chi doc file da luu. Khong hoc, khong cham test.
Chay (tu link_prediction):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python -W ignore DisGeNET/thu_nghiem/soi_cot.py
"""
import lightgbm as lgb
import numpy as np
from scipy.stats import spearmanr

from dem import TEN_COT

R = "DisGeNET/ket_qua/"
SUF = "_de_giau+giau1+giau2+giau3+giau4+giau5+giau6+giau7+giau8+giau9"
JAC = ["jac: ung vien ~ dap an da biet (max)", "jac: ung vien ~ dap an da biet (TB)", "jac: nut hoi ~ hang xom ung vien (max)", "jac: nut hoi ~ hang xom ung vien (TB)"]
LUAT = ["luat phia cot: diem", "luat phia cot: log hang", "luat phia dong: diem", "luat phia dong: log hang"]
PRF = ["diem giam khao 1 (z)", "ban cung top: cos TB", "ban cung top: cos max", "ban cung top: jac TB"]
TEN1 = list(TEN_COT) + LUAT          # giam khao 1: 16 cot + luat
TEN2 = list(TEN_COT) + PRF + JAC + LUAT  # giam khao 2 (thu tu Ghep: D.Fv, prf, jac, luat)

for ten_tep, ten in (("gk1_luat", TEN1), ("gk2_luat_jac", TEN2)):
    b = lgb.Booster(model_str=open(R + f"luat_nhe_{ten_tep}{SUF}.txt").read())
    g = b.feature_importance("gain")
    n = len(ten)
    # dem_mot.X voi "ca": [n cot tho, n cot chuan hoa theo cau, log vi tri vong 1] -> gop gain 2 ban cua cung 1 cot
    assert len(g) == 2 * n + 1, (len(g), n)
    g = np.append(g[:n] + g[n:2 * n], g[-1])
    ten = ten + ["vi tri o vong 1 (log)"]
    print(f"\n== {ten_tep}: {b.num_trees()} cay, {len(b.feature_name())} dac trung (= {n} cot x {len(b.feature_name()) // n})")
    for k in np.argsort(-g):
        print(f"  {g[k] / g.sum() * 100:5.1f}%  {ten[k]}")

# trung thong tin: tuong quan hang trong tung cau, trung binh tren 300 cau
F = [np.load(R + f, mmap_mode="r") for f in ("dem_cot_valid.npy", f"luat_nhe_prf_luat_valid{SUF}.npy", "dem_jac_valid.npy", "dem_luat_valid.npy")]
cau = np.flatnonzero(np.random.default_rng(0).random(F[0].shape[0]) < 0.5)[:300]
X = np.stack([np.concatenate([f[i] for f in F], 1) for i in cau])  # (300, 500, 28)
C = np.nanmean([spearmanr(x).statistic for x in X], 0)
print("\ncap cot trung thong tin nhieu (|tuong quan hang| >= 0.8, TB trong cau):")
for i in range(len(TEN2)):
    for j in range(i + 1, len(TEN2)):
        if abs(C[i, j]) >= 0.8:
            print(f"  {C[i, j]:+.2f}  {TEN2[i]}  ~  {TEN2[j]}")
