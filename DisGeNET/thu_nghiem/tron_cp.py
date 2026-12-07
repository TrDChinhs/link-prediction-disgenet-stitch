"""
Tron "tham tu di duong" (di ngau 3 buoc) + "ho so" (CP, ho_so.py). Hai cach cung la phan bo xac suat tren cac nut:
  tron xac suat : (1 - a) * softmax(CP) + a * P^3
  tron log      : log softmax(CP) + w * log(P^3 + 1e-6)
Chon cach + trong so tren VALID, cham test 1 lan. a = 0 la CP mot minh.

Chay:  PYTHONPATH=Code python DisGeNET/thu_nghiem/tron_cp.py   (can ket_qua/ho_so_cp.pt tu ho_so.py)
"""

import os

import numpy as np
import torch

from dem_duong import N, build, known, metrics, part, rank_true
from ho_so import CP, NR, queries
from truy_vet import HERE

CACH = [("xs", a) for a in [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1]] + [("log", w) for w in [0.1, 0.3, 1]]
_, P, _ = build([])
m = CP()
m.load_state_dict(torch.load(os.path.join(HERE, "ket_qua", "ho_so_cp.pt")))
m.eval()


@torch.no_grad()
def ranks_all(pairs, batch=500):
    q = queries(pairs)
    out = {c: [] for c in CACH}
    for i in range(0, len(q), batch):
        h, t, d = q[i:i + batch].T
        cp = torch.log_softmax(m(torch.as_tensor(h), torch.as_tensor(d * NR))[0].double(), 1)
        walk = torch.as_tensor((P[h] @ P @ P)[:, :N].toarray())
        filt = [known[(a, c)] - {b} for a, b, c in zip(h, t, d)]
        for kind, x in CACH:
            s = (1 - x) * cp.exp() + x * walk if kind == "xs" else cp + x * torch.log(walk + 1e-6)
            out[(kind, x)].append(rank_true(s, torch.as_tensor(t), filt).numpy())
    return {c: np.concatenate(r) for c, r in out.items()}


fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
v = ranks_all(part["valid"])
print("valid MRR: " + " ".join(f"{k}{x}:{metrics(r)['MRR']:.4f}" for (k, x), r in v.items()), flush=True)
best = max(v, key=lambda c: metrics(v[c])["MRR"])
t = ranks_all(part["test"])
for name, c in [("CP mot minh", ("xs", 0)), ("di ngau 3 mot minh", ("xs", 1)), (f"CHON {best}", best)]:
    print(f"{name:20s} valid {fmt(v[c])} | test {fmt(t[c])}")
print("BioGraphFusion test: MRR 0.429  H@1 0.377  H@10 0.529")
