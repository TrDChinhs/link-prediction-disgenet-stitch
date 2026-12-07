"""
Hai cach co BO SUNG cho nhau khong? (sai o nhung cau khac nhau)
Doc hang tung cau tu ket_qua/hang_katz.npz va hang_ho_so.npz (cung thu tu cau), tren VALID:
  A top10 / B khong : so cau chi A tim ra
  muc tran          : moi cau lay hang tot hon cua 2 cach - tran tren cua bat ky cach gop nao
Muc tran cao hon han tung cach -> dang gop; gan bang -> gop vo ich.

Chay:  PYTHONPATH=Code python DisGeNET/thu_nghiem/bo_sung.py
"""

import os

import numpy as np

from truy_vet import HERE, metrics

K = os.path.join(HERE, "ket_qua")
kz, hs = np.load(os.path.join(K, "hang_katz.npz")), np.load(os.path.join(K, "hang_ho_so.npz"))
cach = {"di ngau 3": kz["benh-gen_3_valid"], "katz tot nhat": kz["benh-gen_best_valid"],
        "katz + canh phu": kz["phu_canhphu_best_valid"], "ho so CP": hs["valid"]}
for a, ra in cach.items():
    print(f"{a:16s} MRR {metrics(ra)['MRR']:.4f} H@10 {metrics(ra)['Hit@10']:.4f}")
names = list(cach)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        ra, rb = cach[a], cach[b]
        only_a, only_b = np.mean((ra <= 10) & (rb > 10)), np.mean((rb <= 10) & (ra > 10))
        tran = metrics(np.minimum(ra, rb))["MRR"]
        print(f"{a} vs {b}: chi {a} top10 {only_a:.1%} | chi {b} top10 {only_b:.1%} | muc tran MRR {tran:.4f}")
