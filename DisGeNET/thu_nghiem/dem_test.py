"""
Cham test 1 lan ban da chot: mot giam khao "cat100 la63 ca", mu 0.2 (chon tren nua A valid). Khong hoc lai, nap giam khao da luu.
Da cham roi thi tu choi chay lai.

Chay (tu link_prediction):  PHAN=test PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/dem.py top
                            PHAN=test PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/dem.py cot
                            PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/dem_test.py
"""

import os

import lightgbm as lgb
import numpy as np

import dem_mot as D
from dem_gk import fmt, ranks
from dem_loc import R, ci, ghi, nap, z
from truy_vet import BO

# mu chon tren nua A valid cua tung bo (dem_mot.py), nua B da bao 1 lan; BGF: so test trong bai bao
TEN = "cat100 la63 ca"
MU, NUA_B, BGF = {"DisGeNET": (0.2, 0.4489, "0.429/0.377/0.529"), "STITCH": (6, 0.7023, "0.702/0.657/0.795")}[BO]
TEP = R + "dem_test_hang.npy"
assert not os.path.exists(TEP), "test da cham roi"
_, _, cot, zn = D.CH[TEN]
m = lgb.Booster(model_str=open(R + "dem_mot_" + TEN.replace(" ", "_") + ".txt").read())  # model_file khong mo duoc duong dan co dau


def du_doan(F):
    return np.concatenate([m.predict(D.X(F, np.arange(i, min(i + 1000, len(F))), cot, zn)).reshape(-1, 500) for i in range(0, len(F), 1000)]).astype(np.float32)


# giam khao nap lai phai cho dung diem valid da bao, va mu da chon van la 0.2, truoc khi nhin test
sv = du_doan(D.Fv)
assert np.allclose(sv, np.load(R + "dem_mot_" + TEN.replace(" ", "_") + ".npy"), atol=1e-4)
assert max(D.MU, key=lambda u: (1 / ranks(z(sv) + u * D.zc, D.lv, D.rv)[D.A]).mean()) == MU
assert abs((1 / ranks(z(sv) + MU * D.zc, D.lv, D.rv)[~D.A]).mean() - NUA_B) < 5e-5

Ft, lt, rt = nap("test")
r = ranks(z(du_doan(Ft)) + MU * z(np.array(Ft[:, :, 0])), lt, rt)
np.save(TEP, r)
ghi(f"== TEST 1 lan, {TEN} mu {MU}, {len(r)} cau: {fmt(r)} | top 100 {(r <= 100).mean():.4f} | vong 1 {fmt(rt)} | so voi vong 1 {ci(1 / r, 1 / rt)} | BGF {BGF}")
