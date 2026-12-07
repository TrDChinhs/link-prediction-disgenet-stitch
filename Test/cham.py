"""
Buoc cuoi cua Test/chay.py: hoc giam khao (dem_mot.py, cau hinh da chot), chon mu tren nua A valid, cham nua B valid va test. Moc so sanh: POP, vong 1.
"""

import numpy as np
import torch

import bat_ngo as B
import dem_mot as D
from dem_duong import N, known, part
from dem_gk import fmt, ranks
from dem_loc import ci, ghi, nap, z
from ho_so import queries
from truy_vet import rank_true

TEN = "cat100 la63 ca"


def pop(q):  # chi xep theo do dong cua nut
    s = torch.as_tensor(B.deg[:N]).double().expand(len(q), N)
    return rank_true(s, torch.as_tensor(q[:, 1]), [known[(a, e)] - {b} for a, b, e in q]).numpy().astype(float)


s = z(D.hoc(TEN))
mu = max(D.MU, key=lambda u: (1 / ranks(s + u * D.zc, D.lv, D.rv)[D.A]).mean())
r = ranks(s + mu * D.zc, D.lv, D.rv)
qv = queries(part["valid"])
pv = pop(qv)
ghi(f"== {len(D.lv)} cau valid, mu {mu}, doan bua MRR khoang {np.log(N) / N:.4f}")
ghi(f"nua B valid: POP {fmt(pv[~D.A])} | vong 1 {fmt(D.rv[~D.A])} | giam khao {fmt(r[~D.A])}")

_, _, cot, zn = D.CH[TEN]
Ft, lt, rt = nap("test")
qt = queries(part["test"])
m = D.lgb.Booster(model_str=open(D.R + "dem_mot_" + TEN.replace(" ", "_") + ".txt").read())
st = np.concatenate([m.predict(D.X(Ft, np.arange(i, min(i + 1000, len(Ft))), cot, zn)).reshape(-1, 500) for i in range(0, len(Ft), 1000)]).astype(np.float32)
rg = ranks(z(st) + mu * z(np.array(Ft[:, :, 0])), lt, rt)
pt = pop(qt)
ghi(f"test: POP {fmt(pt)} | vong 1 {fmt(rt)} | giam khao {fmt(rg)}")
ghi(f"test giam khao so voi POP {ci(1 / rg, 1 / pt)} | so voi vong 1 {ci(1 / rg, 1 / rt)}")
