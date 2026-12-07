"""
Ho gen tu TEN gen co san trong DisGeNET (khong dung du lieu ngoai): bo so o cuoi ten.
  KRT14 -> KRT, COL4A1 -> COL4A. Chi giu ho co >= 2 gen.
Ban:
  that : moi ho that
  sach : bo ho "giong locus benh" (< 50% gen trong ho co canh hoa chat) - vd SCZD2, PSORS4, IBD5:
         ten dat theo benh nen chua san dap an
  xao  : doi chung - giu kich thuoc ho cua ban "that" nhung gan gen ngau nhien
Tra ve danh sach (gen, ten ho).

Chay:  python Code/ho_gen.py   (in thong ke)
"""

import os
import re
from collections import defaultdict

import numpy as np

from truy_vet import HERE

D = os.path.join(HERE, "data", "Disease-Gene", "DisGeNet_cv")


def ten_ho(g):
    return re.sub(r"\d+$", "", g)


def ho_gen(ban, seed=0):
    genes, chem = set(), set()
    for f in ["facts", "train", "valid", "test"]:  # chi lay TEN gen, khong lay canh valid/test
        for l in open(os.path.join(D, f + ".txt")):
            h, r, t = l.split()
            if r in ("disease_gene", "chemical_gene"):
                genes.add(t)
            if r == "chemical_gene" and f == "facts":
                chem.add(t)
    fam = defaultdict(list)
    for g in sorted(genes):
        fam[ten_ho(g)].append(g)
    fam = {k: v for k, v in fam.items() if len(v) >= 2}
    if ban == "sach":
        fam = {k: v for k, v in fam.items() if np.mean([g in chem for g in v]) >= 0.5}
    pairs = [(g, k) for k, v in sorted(fam.items()) for g in v]
    if ban == "xao":
        g = np.random.default_rng(seed).permutation(sorted(genes))[:len(pairs)]
        pairs = [(a, k) for a, (_, k) in zip(g, pairs)]
    return pairs


assert ten_ho("KRT14") == "KRT" and ten_ho("COL4A1") == "COL4A" and ten_ho("ACAN") == "ACAN"

if __name__ == "__main__":
    for ban in ["that", "sach", "xao"]:
        p = ho_gen(ban)
        print(f"{ban}: {len({k for _, k in p})} ho, {len(p)} gen co ho")
