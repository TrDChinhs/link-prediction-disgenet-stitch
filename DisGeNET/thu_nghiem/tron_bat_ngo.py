"""
Tron "dem cau bat ngo ban mem" (bat_ngo.py, alpha 1 beta 0.5 dem 0.3 gamma 0.5) + "ho so" (CP, ho_so.py).
Diem bat ngo chia cho tong -> phan bo tren cac nut, roi tron nhu tron_cp.py:
  tron xac suat : (1 - a) * softmax(CP) + a * bat_ngo
  tron log      : log softmax(CP) + w * log(bat_ngo + 1e-6)
Chon cach + trong so tren VALID, cham test 1 lan. a = 0 la CP mot minh, a = 1 la bat ngo mot minh.

Chay:  PYTHONPATH=Code python DisGeNET/thu_nghiem/tron_bat_ngo.py [alpha beta dem gamma [file_ho_so.pt ...]]   (can ket_qua/ho_so_cp.pt tu ho_so.py)
Nhieu file ho so (vd cac seed): gop = trung binh log softmax cua tung ho so, roi tron voi phieu nhu tren.
"""

import os
import sys

import numpy as np
import torch

from bat_ngo import M, weights
from dem_duong import N, known, metrics, part, rank_true
from ho_so import NR, load, queries
from truy_vet import HERE

CACH = [("xs", a) for a in [0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 1]] + [("log", w) for w in [0.1, 0.3, 0.5, 1, 2, 3, 5, 10]]
CFG = tuple(map(float, sys.argv[1:5])) if len(sys.argv) > 4 else (1, 0.5, 0.3, 0.5)  # alpha beta dem gamma (do_num.py)
W = weights(*CFG)
ms = [load(f) for f in sys.argv[5:] or ["ho_so_cp.pt"]]  # ho so (ho_so.py)


@torch.no_grad()
def ranks_all(pairs, batch=500):
    q = queries(pairs)
    out = {c: [] for c in CACH}
    for i in range(0, len(q), batch):
        h, t, d = q[i:i + batch].T
        cp = torch.log_softmax(sum(torch.log_softmax(m(torch.as_tensor(h), torch.as_tensor(d * NR))[0].double(), 1) for m in ms) / len(ms), 1)
        bn = torch.as_tensor((M[h] @ W)[:, :N].toarray())
        bn = bn / (bn.sum(1, keepdim=True) + 1e-12)  # khong co cau nao -> toan 0 -> chi con CP
        filt = [known[(a, c)] - {b} for a, b, c in zip(h, t, d)]
        for kind, x in CACH:
            s = (1 - x) * cp.exp() + x * bn if kind == "xs" else cp + x * torch.log(bn + 1e-6)
            out[(kind, x)].append(rank_true(s, torch.as_tensor(t), filt).numpy())
    return {c: np.concatenate(r) for c, r in out.items()}


if __name__ == "__main__":
    fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
    v = ranks_all(part["valid"])
    print("valid MRR: " + " ".join(f"{k}{x}:{metrics(r)['MRR']:.4f}" for (k, x), r in v.items()), flush=True)
    best = max(v, key=lambda c: metrics(v[c])["MRR"])
    t = ranks_all(part["test"])
    for name, c in [("CP mot minh", ("xs", 0)), ("bat ngo mem mot minh", ("xs", 1)), (f"CHON {best}", best)]:
        print(f"{name:22s} valid {fmt(v[c])} | test {fmt(t[c])}")
    np.savez(os.path.join(HERE, "ket_qua", "hang_tron_bat_ngo_gamma.npz"), valid=v[best], test=t[best])
    print("tron cu (gamma 0, log 2) test 0.2749 | BioGraphFusion test: MRR 0.429  H@1 0.377  H@10 0.529")
