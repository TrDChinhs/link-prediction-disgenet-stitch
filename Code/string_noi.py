"""
Noi ky hieu gen DisGeNET sang protein STRING (nguoi, v12), ghi canh gen-gen theo id nut DisGeNET.
Doc file tai ve (du lieu ngoai, khong tin cay): chay voi python -I, khong import code du an.
Chay:  python -I Code/string_noi.py <thu muc string_v12> <entities.txt> <ra.npz>
Ra: a, b (id nut DisGeNET, a < b), s (diem combined / 1000), chi giu diem >= 400 (muc "medium" cua STRING).
"""
import gzip
import sys

import numpy as np

thu_muc, tep_nut, ra = sys.argv[1:4]
nut = {}
for k, dong in enumerate(open(tep_nut, encoding="utf-8")):  # nut_loader.txt: 1 ten moi dong, id = so dong (nhu Code/truy_vet.py)
    ten = dong.rstrip("\n")
    assert "\t" not in ten and ten not in nut
    nut[ten] = k

# 1. ten uu tien cua protein, roi bi danh (chi nhan bi danh tro ve dung 1 protein)
p2g, ten2p = {}, {}
with gzip.open(f"{thu_muc}/9606.protein.info.v12.0.txt.gz", "rt", encoding="utf-8") as f:
    next(f)
    for dong in f:
        p, ten = dong.split("\t")[:2]
        ten2p.setdefault(ten, set()).add(p)
bi_danh = {}
with gzip.open(f"{thu_muc}/9606.protein.aliases.v12.0.txt.gz", "rt", encoding="utf-8") as f:
    next(f)
    for dong in f:
        p, ten = dong.split("\t")[:2]
        bi_danh.setdefault(ten, set()).add(p)
cach = {"ten chinh": 0, "bi danh": 0}
for ten, i in nut.items():
    if (ten.startswith("C") and ten[1:].isdigit()) or ten.startswith("CID"):  # ma benh UMLS, hoa chat
        continue
    ps = ten2p.get(ten)
    k = "ten chinh"
    if not ps or len(ps) != 1:
        ps, k = bi_danh.get(ten), "bi danh"
    if ps and len(ps) == 1:
        p = next(iter(ps))
        if p not in p2g:  # 2 gen DisGeNET cung 1 protein: giu gen dau
            p2g[p] = i
            cach[k] += 1
so_gen = sum(1 for t in nut if not ((t.startswith("C") and t[1:].isdigit()) or t.startswith("CID")))
print(f"gen DisGeNET: {so_gen} | noi duoc {len(p2g)} ({len(p2g) / so_gen * 100:.1f}%) | {cach}")

# 2. canh STRING giua 2 gen deu noi duoc
A, Bb, S = [], [], []
with gzip.open(f"{thu_muc}/9606.protein.links.v12.0.txt.gz", "rt", encoding="utf-8") as f:
    next(f)
    for dong in f:
        p, q, s = dong.split()
        s = int(s)
        if s < 400:
            continue
        a, b = p2g.get(p), p2g.get(q)
        if a is None or b is None or a >= b:  # file co ca 2 chieu: giu a < b
            continue
        A.append(a); Bb.append(b); S.append(s / 1000)
A, Bb, S = np.array(A, np.int32), np.array(Bb, np.int32), np.array(S, np.float32)
assert len(A) and (A < Bb).all() and (S >= 0.4).all() and (S <= 1).all()
np.savez(ra, a=A, b=Bb, s=S)
print(f"canh STRING (diem >= 400) giua gen noi duoc: {len(A)} | gen co it nhat 1 canh: {len(np.unique(np.r_[A, Bb]))}")
