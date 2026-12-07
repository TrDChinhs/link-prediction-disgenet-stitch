"""
Ve mang THO quanh 1 benh: du lieu goc mo hinh duoc cho luc thi (facts + train), chua xep cot, chua cham diem.
  benh hoi + hang xom 1 buoc + hang xom 2 buoc + dap an test (an) va cac canh cua no vao dam do.
Bo cuc luc keo (d3-force) - nut tu keo day nhau. Kich thuoc nut = tong so canh trong ca do thi.

Chay:  PYTHONPATH=Code python DisGeNET/thu_nghiem/ve_mang_tho.py [benh] [gen_dap_an]   -> DisGeNET/mang_tho.html
"""

import json
import os
import sys

import numpy as np
import torch

import truy_vet as T

H, ANS = (sys.argv[1:3] if len(sys.argv) > 2 else ["C1857953", "ABCC9"])
part, n, n_rel, known, _ = T.load("disgenet")
TOP = 20  # so gen dau danh sach ket qua cua mo hinh dua vao hinh
D = os.path.join(T.HERE, "data", "Disease-Gene", "DisGeNet_cv")
ents = [l.split()[0] for l in open(os.path.join(D, "nut_loader.txt"))]
rels = [l.split()[0] for l in open(os.path.join(D, "relations.txt"))]
h, ans = ents.index(H), ents.index(ANS)
r = rels.index("disease_gene")

# Danh sach ket qua cua mo hinh truy vet (3 buoc, giong minh_hoa.py), loc cac dap an da biet tru ANS
m = T.TruyVet(n, n_rel, 32, 3, 0.0, 100000)
m.load_state_dict(torch.load(os.path.join(T.HERE, "ket_qua_dg", "dg_l3_k100000_lr0.001_seed0.pt"), map_location="cpu"))
m.eval()
with torch.no_grad():
    score = m(torch.tensor([h]), torch.tensor([r]), torch.as_tensor(T.both_ways(np.concatenate([part["facts"], part["train"]]), n_rel)))[0]
score[list(known[(h, r)] - {ans})] = -float("inf")
rank = {int(i): k + 1 for k, i in enumerate(torch.argsort(score, descending=True)[:TOP])}
rank[ans] = int(1 + (score > score[ans]).sum())

g = np.concatenate([part["facts"], part["train"]])
deg = np.bincount(np.r_[g[:, 0], g[:, 2]], minlength=n)
nb = lambda S: set(g[np.isin(g[:, 0], list(S)), 2]) | set(g[np.isin(g[:, 2], list(S)), 0])
n1 = nb({h}) - {h}
n2 = nb(n1) - n1 - {h}
core = {h, ans} | n1 | n2
chem = {i for i in nb(core) - core if ents[i].startswith("CID")}  # thuoc/hoa chat cach 3 buoc (gen cach 3 buoc ~3.4k, qua nhieu)
top = set(rank) - core
pick = core | chem | top
step = {i: 4 for i in top} | {i: 3 for i in chem} | {i: 2 for i in n2} | {i: 1 for i in n1} | {h: 0, ans: 5}
assert ans not in n1, "dap an da noi thang voi benh hoi - khong phai cau test"

kind = lambda e: "benh" if e[0] == "C" and e[1:].isdigit() else "hoa chat" if e.startswith("CID") else "gen"
nodes = [{"id": ents[i], "kind": kind(ents[i]), "deg": int(deg[i]), "step": step[i], "rank": rank.get(i)} for i in sorted(pick)]
keep = np.isin(g[:, 0], list(pick)) & np.isin(g[:, 2], list(pick))
links = [{"source": ents[a], "target": ents[b], "rel": rels[r]} for a, r, b in g[keep].tolist()]
links.append({"source": H, "target": ANS, "rel": "AN (cau hoi test)", "hidden": True})
assert not {(a["source"], a["target"]) for a in links} & {(a["target"], a["source"]) for a in links}, "du lieu goc co canh 2 chieu"
print(len(nodes), "nut", len(links), "canh")

html = open(os.path.join(T.HERE, "mang_tho_mau.html"), encoding="utf-8").read()
data = {"h": H, "ans": ANS, "n": n, "nodes": nodes, "links": links}
open(os.path.join(T.HERE, "mang_tho.html"), "w", encoding="utf-8").write(html.replace("/*DATA*/null", json.dumps(data)))
print("xong: DisGeNET/mang_tho.html")
