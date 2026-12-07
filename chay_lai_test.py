"""
Cham lai dong "Our" tren test DisGeNET bang mo hinh da luu; khong hoc gi them (CPU, khoang 15 phut).
Can: DisGeNET/data, ket_qua_kaggle_chung, ket_qua_kaggle, ket_qua/gom_rev_s{0,1,2}.txt. Cot trich duoc luu vao DisGeNET/ket_qua.

Chay:  python chay_lai_test.py
"""

import os
import sys

GOC = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(GOC, "Code"), os.path.join(GOC, "DisGeNET", "thu_nghiem")]
assert not os.environ.get("GIAU"), "bo GIAU: cot cua test phai tinh bang mo hinh hoc tren toan bo train"

import lightgbm as lgb
import numpy as np

import giam_khao2 as G
G.K = 100
import giam_khao_cay2 as C
import hai_chieu as H
from dem_duong import metrics
from truy_vet import HERE

z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)
_, Z, lab, r1 = C.features("test", giong=True)
X = np.concatenate([Z, np.stack(H.extract("test"), 2)], 2)
assert X.shape[1:] == (100, 27)
S = 0
for s in range(3):
    with open(os.path.join(HERE, "ket_qua", f"gom_rev_s{s}.txt")) as f:  # save_model/LightGBM khong doc ghi duoc duong dan co dau
        S = S + lgb.Booster(model_str=f.read()).predict(X.reshape(-1, X.shape[2])).reshape(X.shape[:2])
    print(f"giam khao {s} xong", flush=True)
m = metrics(H.ranks(z(S) + 0.3 * z(Z[:, :, 12]), lab, r1))
print("TEST Our: MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f} | BioGraphFusion: MRR 0.429 H@1 0.377 H@10 0.529".format(**m))
assert abs(m["MRR"] - 0.3880) < 5e-4, "khac diem da bao 0.3880"
