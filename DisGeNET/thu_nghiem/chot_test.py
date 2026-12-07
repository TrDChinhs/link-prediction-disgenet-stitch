"""
Cham test 1 lan cau hinh da chot cho dong "Our": 3 giam khao co 2 cot hoi nguoc (gom_rev_s*) + nut chinh mu 0.3 x diem cu.
Hai buoc, vi cot hoi nguoc cua test phai tinh bang mo hinh that (the gioi khong giau):

Chay (tu link_prediction):
  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/chot_test.py         (buoc 1: tinh cot hoi nguoc tren test)
  GIAU=0 PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/chot_test.py  (buoc 2: cham)
"""

import os

import lightgbm as lgb
import numpy as np

import dem_duong as D
import giam_khao2 as G
G.K = 100
import giam_khao_cay2 as C
import hai_chieu as H
from dem_duong import metrics
from truy_vet import HERE

if not D.TAG:
    print("cot hoi nguoc test:", H.extract("test")[0].shape)
    raise SystemExit
assert D.TAG == "_giau0", "chay voi GIAU=0"
assert os.path.exists(os.path.join(HERE, "ket_qua", "hai_chieu_test_k100.npz")), "tinh lai o day se dung the gioi da giau -> sai"
for g in "234":
    assert os.path.exists(os.path.join(HERE, "ket_qua", f"gk{g}_test_k100.npz"))

fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)
judge = lambda ten: lgb.Booster(model_str=open(os.path.join(HERE, "ket_qua", ten + ".txt")).read())
du_doan = lambda ten, X: sum(judge(ten.format(s)).predict(X.reshape(-1, X.shape[2])).reshape(X.shape[:2]) for s in range(3))
them = lambda Z, name: np.concatenate([Z, np.stack(H.extract(name), 2)], 2)
chot = lambda Z, name: H.ranks(z(du_doan("gom_rev_s{}", them(Z, name))) + 0.3 * z(Z[:, :, 12]), *nhan[name])

nhan = {}
_, Zv, *nhan["valid"] = C.features("valid", giong=True)
_, Zt, *nhan["test"] = C.features("test", giong=True)

# dung file giam khao va cot cu phai ra dung cac so da bao, truoc khi xem so moi
rv = chot(Zv, "valid")
B = np.random.default_rng(0).random(len(rv)) >= 0.5
assert abs(metrics(rv[B])["MRR"] - 0.3965) < 5e-4, "khac ket qua nua B da bao"
goc = H.ranks(du_doan("giam_khao_our_giau0_s{}", Zt), *nhan["test"])
assert abs(metrics(goc)["MRR"] - 0.3822) < 5e-4, "khac diem test da bao"
print(f"valid nua B {fmt(rv[B])}")

rt = chot(Zt, "test")
diff = 1 / rt - 1 / goc
boot = [np.random.default_rng(i).choice(diff, len(diff)).mean() for i in range(1000)]
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"TEST Our chot: {fmt(rt)} | ban cu {fmt(goc)} | hieu {diff.mean():+.4f} KTC 95% [{lo:+.4f}, {hi:+.4f}] | BioGraphFusion: MRR 0.429 H@1 0.377 H@10 0.529")
