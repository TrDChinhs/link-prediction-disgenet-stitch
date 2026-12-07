"""
So tung cau test: ban cua minh vs BGF chay lai (ranks.npz tu Kaggle). Khop cau theo (nut hoi, dap an, chieu).
Chay (tu link_prediction):  python Test/so_bgf_tung_cau.py <ranks.npz BGF> <test.txt> <hang test cua minh .npy>
"""
import sys

import numpy as np

z = np.load(sys.argv[1], allow_pickle=True)
ent, nr = z["ent"], int(z["n_rel"])
cap = [l.split() for l in open(sys.argv[2])]
minh = np.load(sys.argv[3])
assert len(minh) == 2 * len(cap)
# thu tu cua minh (Code/ho_so.queries): chieu 0 h->t cho moi dong, roi chieu 1 t->h
vi_tri = {(h, t, 0): i for i, (h, _, t) in enumerate(cap)} | {(t, h, 1): len(cap) + i for i, (h, _, t) in enumerate(cap)}
idx = np.array([vi_tri[(ent[s], ent[o], int(r >= nr))] for s, r, o in z["test_ids"]])
assert len(set(idx)) == len(idx) == len(minh), "BGF va minh khong cung bo cau hoi"
a = 1 / minh[idx]
rng = np.random.default_rng(0)


def so(ten, b, ta, tb):
    d = ta - tb
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    print(f"{ten}: minh {ta.mean():.4f}  BGF {tb.mean():.4f}  chenh {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")


for ten, k in (("BGF hoa=min", "test_rank"), ("BGF hoa=trung binh", "test_fair")):
    b = z[k]
    print(f"--- so voi {ten}")
    so("MRR", b, a, 1 / b)
    so("H@1", b, (minh[idx] <= 1).astype(float), (b <= 1).astype(float))
    so("H@10", b, (minh[idx] <= 10).astype(float), (b <= 10).astype(float))
