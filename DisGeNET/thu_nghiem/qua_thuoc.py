"""
Duong qua thuoc: benh X -> thuoc d (disease-drug) -> gen g (chemical-gene). Moi duong = 1 / (so gen cua d)^0.65, chia cho phieu trung vi
(thuoc tac dong nhieu gen = huong ngoai, phat giong num alpha). Hoi nguoc (gen -> benh) dung cung duong.
So 2 nguon canh: ban BGF (DisGeNet_cv/facts.txt, = cach nap cua BGF) va file day du (data/Disease-Gene/facts/).
Do tren VALID: dap an toi duoc bang duong qua thuoc bao nhieu, va cong lam * log(1 + phieu thuoc) vao diem hien tai
(3 seed hoc chung + phieu cau - 0.2 log bac) co tang MRR khong (chon lam tren nua A, bao cao nua B).

Chay (tu link_prediction):  PYTHONPATH=Code python DisGeNET/thu_nghiem/qua_thuoc.py
"""

import os

import numpy as np
import scipy.sparse as sp
import torch

from bat_ngo import M, weights
from dem_duong import N, eid, known, metrics, part
from giam_khao2 import SEEDS, logdeg
from ho_so import NR, load, queries
from truy_vet import HERE, rank_true

D = os.path.join(HERE, "data", "Disease-Gene")
LAM = [0, 0.1, 0.3, 1, 3]


def drug_votes(files, a=0.65):
    rows = [l.rstrip("\n").split("\t") for f in files for l in open(os.path.join(D, f)) if l.strip()]
    drug = {}  # thuoc khong co trong 32953 nut van duoc dung lam nut giua
    did = lambda x: drug.setdefault(x, len(drug))
    dd = [(eid[h], did(t)) for h, r, t in rows if r == "disease_drug_associations" and h in eid]
    cg = [(did(h), eid[t]) for h, r, t in rows if r == "chemical_gene" and t in eid]
    A = sp.csr_matrix((np.ones(len(dd)), tuple(np.array(dd).T)), shape=(N, len(drug)))
    B = sp.csr_matrix((np.ones(len(cg)), tuple(np.array(cg).T)), shape=(len(drug), N))
    A.data[:], B.data[:] = 1, 1  # canh trung -> 1
    k = np.asarray(B.sum(1)).ravel()
    S = (A @ sp.diags(np.maximum(k, 1) ** -a) @ B).tocsr()  # S[X, g] = tong phieu qua thuoc, X benh, g gen
    return (S + S.T).tocsr()  # benh va gen khong trung id -> 1 ma tran cho ca 2 chieu


SRC = {"ban BGF": drug_votes(["DisGeNet_cv/facts.txt"]),
       "day du": drug_votes(["facts/disease-drug.txt", "facts/chemical-gene.txt"])}
S0 = {s: np.median(S.data) for s, S in SRC.items()}  # 1 phieu "dien hinh" = 1: phieu tho ~0.05 qua nho de cong vao log

if __name__ == "__main__":
    ms, W = [load(p) for p in SEEDS], weights(0.75, 0.65, 1, 0.65)
    q = queries(part["valid"])
    R = {(s, l): [] for s in SRC for l in LAM}
    hit = {s: [] for s in SRC}
    has = {s: [] for s in SRC}
    nreach = {s: [] for s in SRC}
    with torch.no_grad():
        for i in range(0, len(q), 500):
            h, t, d = q[i:i + 500].T
            sp_ = torch.stack([torch.log_softmax(m(torch.as_tensor(h), torch.as_tensor(d * NR))[0].double(), 1) for m in ms])
            bn = torch.as_tensor((M[h] @ W)[:, :N].toarray())
            base = torch.log_softmax(sp_.mean(0), 1) + torch.log(bn / (bn.sum(1, keepdim=True) + 1e-12) + 1e-6) - 0.2 * logdeg
            filt = [known[(a, c)] - {b} for a, b, c in zip(h, t, d)]
            for s, S in SRC.items():
                x = S[h].toarray()
                hit[s].append(x[np.arange(len(h)), t] > 0)
                has[s].append(x.sum(1) > 0)
                lx = torch.as_tensor(np.log1p(x / S0[s]))
                nreach[s].append((x > 0).sum(1))
                for l in LAM:
                    R[(s, l)].append(rank_true(base + l * lx, torch.as_tensor(t), filt).numpy())
            print(f"{i + len(h)}/{len(q)}", end="\r", flush=True)
    A = np.random.default_rng(0).random(len(q)) < 0.5
    r0 = np.concatenate(R[("ban BGF", 0)])
    print()
    for s in SRC:
        hs, ht = np.concatenate(has[s]), np.concatenate(hit[s])
        print(f"[{s}] cau co duong qua thuoc tu nut hoi: {hs.mean():.1%} | dap an toi duoc qua thuoc: {ht.mean():.1%} "
              f"| so ung vien toi duoc (trung binh, cau co duong) {np.concatenate(nreach[s])[hs].mean():.0f} | nhom do hien tai MRR {metrics(r0[ht])['MRR']:.4f} H@1 {metrics(r0[ht])['Hit@1']:.4f}")
        best = max(LAM, key=lambda l: metrics(np.concatenate(R[(s, l)])[A])["MRR"])
        for l in LAM:
            r = np.concatenate(R[(s, l)])
            print(f"    lam {l:4}: A {metrics(r[A])['MRR']:.4f} | B MRR {metrics(r[~A])['MRR']:.4f} H@1 {metrics(r[~A])['Hit@1']:.4f}"
                  f" | nhom co duong thuoc (B) {metrics(r[~A & hs])['MRR']:.4f}" + ("  <- chon tren A" if l == best else ""))
