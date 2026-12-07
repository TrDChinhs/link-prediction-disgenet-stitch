"""
Giam khao cay (2026-10-30): thay giam khao 2 tuyen tinh bang cay quyet dinh (sklearn HistGradientBoosting) tren top 50, cung tieu chi
(bo 2 tieu chi bac ung vien: co chung cay "nho mat" nut - chia valid theo nut dap an thi ban co bac tut 0.3489, ban bo bac giu 0.3562).
Valid nua B (chia theo cau / canh / nut dap an): 0.3560 / 0.3575 / 0.3562 vs tuyen tinh 0.3463 / 0.3458 / 0.3451.
Chay (tu link_prediction): PYTHONPATH=Code python DisGeNET/thu_nghiem/giam_khao_cay.py  -> hoc tren ca valid, cham test 1 lan, in ra (ket qua 30/10 luu o ket_qua/giam_khao_cay_test.txt)
"""
import sys
import numpy as np
import giam_khao2 as G
from dem_duong import metrics
from sklearn.ensemble import HistGradientBoostingClassifier

KEEP = [i for i in range(15) if i not in (2, 13)]
Fv, lv, rv = G.extract("valid")
Ft, lt, rt = G.extract("test")
Xv, w0 = G.design(Fv, True)
Xt, _ = G.design(Ft, True)
Z = lambda X: np.concatenate([X, (X @ np.asarray(w0, np.float32))[:, :, None]], 2)[:, :, KEEP]
Zv, Zt = Z(Xv), Z(Xt)
ia = np.flatnonzero(lv >= 0)
y = np.zeros((len(ia), Zv.shape[1]), bool); y[np.arange(len(ia)), lv[ia]] = True
clf = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, max_leaf_nodes=31, early_stopping=True,
                                     validation_fraction=0.1, n_iter_no_change=20, random_state=0)
clf.fit(Zv[ia].reshape(-1, Zv.shape[2]), y.ravel())
S = clf.decision_function(Zt.reshape(-1, Zt.shape[2])).reshape(Zt.shape[:2])
r, ok = rt.astype(float).copy(), lt >= 0
st = S[ok][np.arange(ok.sum()), lt[ok]][:, None]
r[ok] = 1 + (S[ok] > st).sum(1) + 0.5 * ((S[ok] == st).sum(1) - 1)
lin = G.ranks(Xt, lt, rt, G.fit(Xv, lv, w0))
fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
print(f"TEST cong thuc cu    : {fmt(rt)}\nTEST giam khao 2     : {fmt(lin)}\nTEST giam khao cay   : {fmt(r)} ({clf.n_iter_} cay)")
d = 1 / r - 1 / lin
bs = [d[np.random.default_rng(i).integers(0, len(d), len(d))].mean() for i in range(1000)]
print(f"cay - giam khao 2: {d.mean():+.4f}, 95% bootstrap [{np.quantile(bs, 0.025):+.4f}, {np.quantile(bs, 0.975):+.4f}]; "
      f"cau tot hon {(d > 0).sum()} / te hon {(d < 0).sum()}")
print("BioGraphFusion test: MRR 0.429  H@1 0.377  H@10 0.529")
