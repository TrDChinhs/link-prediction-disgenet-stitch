# POP trong dung phia doi dien (nguoi hoi CLB chi xep CLB): moc cong bang cho do thi xao tron, vi mo hinh tu biet phia con POP thuong thi khong.
import numpy as np
import torch

import bat_ngo as B
from dem_duong import N, known, part
from dem_gk import fmt
from dem_loc import R, ci
from ho_so import queries
from truy_vet import rank_true

NGUOI = 800
t = np.load(R + "dem_top_test.npz")
q = queries(part["test"])
s = np.tile(B.deg[:N].astype(float), (len(q), 1))
s[q[:, 0] < NGUOI, :NGUOI] = -np.inf  # hoi tu nguoi: bo nguoi
s[q[:, 0] >= NGUOI, NGUOI:] = -np.inf
p = rank_true(torch.as_tensor(s), torch.as_tensor(q[:, 1]), [known[(a, e)] - {b} for a, b, e in q]).numpy().astype(float)
r1 = t["r1"].astype(float)
print("POP dung phia test:", fmt(p))
print("vong 1 test:", fmt(r1), "| so voi POP dung phia", ci(1 / r1, 1 / p))
