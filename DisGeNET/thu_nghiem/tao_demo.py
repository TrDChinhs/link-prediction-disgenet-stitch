"""
Du lieu cho trang demo "do thi chi co so": vai cau hoi test benh -> gen, phieu cau (bat_ngo, bo num do_num)
tinh tren TOAN BO do thi train, roi cat ra mot manh nho de ve. Moi nut doi thanh mot so ngau nhien (xao 0..N-1),
ten that chi giu de lat ra cuoi. Ghi du lieu vao demo/do_thi_so.html (thay cho /*DATA*/ trong demo/khung.html).

Chay:  PYTHONPATH=Code python DisGeNET/thu_nghiem/tao_demo.py   (CPU)
"""

import json
import os

import numpy as np

import bat_ngo as B
from dem_duong import D, N, eid, ents, known, part
from truy_vet import HERE

CFG = (0.75, 0.65, 1, 0.65)
W = B.weights(*CFG).tocsr()
M, deg = B.M, B.deg
num = np.random.default_rng(7).permutation(N) + 1  # so hien thi: khong lo loai nut
ten = {l.split("\t")[0].split("::")[1]: l.split("\t")[1]
       for l in open(os.path.join(HERE, "..", "..", "data", "hetionet-v1.0-nodes.tsv"), encoding="utf-8") if "::C" in l}
facts = [l.split() for l in open(os.path.join(D, "facts.txt"))]
tr_nb = lambda x: set(M[x].indices) - {x}


def example(h, t, top=8, per=3):
    s = np.asarray((M[h] @ W)[:, :N].todense()).ravel()
    other = known[(h, 0)] - {t}
    rank = 1 + (s[[c for c in range(N) if c not in other]] > s[t]).sum()  # hang loc (khong tinh hoa)
    A = tr_nb(h)
    cand = [c for c in np.argsort(-s) if c not in A and s[c] > 0][:top]
    if t not in cand:
        cand.append(t)
    n0 = B.n_side[0]  # a la gen -> phia doi dien (b) la benh
    paths, cands = [], []
    for c in cand:
        ps = [(a, b, deg[b] ** -CFG[3] / (n0 * ((deg[a] - 1) / n0) ** CFG[0] * (deg[c] / n0) ** CFG[1] + CFG[2]))
              for a in A for b in tr_nb(a) & tr_nb(c) if b != h]
        tot = sum(w for *_, w in ps)
        if tot:
            ratio = s[c] / tot  # he so chuan hoa cua weights() - phai nhu nhau moi ung vien
            assert not cands or abs(ratio / cands[0]["ratio"] - 1) < 1e-6
        ps.sort(key=lambda p: -p[2])
        cands.append({"id": int(c), "s": float(s[c]), "ratio": ratio if tot else None, "n": len(ps),
                      "share": sum(w for *_, w in ps[:per]) / tot if tot else 0, "hidden": bool(c in other), "deg": int(deg[c])})
        paths += [[int(a), int(b), int(c), w * ratio] for a, b, w in ps[:per]]
    drugs = [(eid[x], eid[y]) for x, r, y in facts if r == "disease_drug_associations" and eid[x] == h][:3]
    drugs += [(eid[x], eid[y]) for x, r, y in facts if r == "chemical_gene" and eid[y] in cand[:4]][:4]
    nodes = {h, t, *A, *(p[1] for p in paths), *cand, *(x for e in drugs for x in e)}
    return {"h": int(h), "t": int(t), "rank": int(rank), "A": sorted(map(int, A)), "cands": cands, "paths": paths,
            "drugs": [[int(x), int(y)] for x, y in drugs], "nodes": sorted(map(int, nodes))}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    pool = [(h, t) for h, t in part["test"][rng.permutation(len(part["test"]))] if 3 <= deg[h] <= 5 and ents[h] in ten]
    picks, want = [], [(1, 1), (2, 5), (60, 10**9)]  # trung top 1, trung top 5, truot (dap an it canh)
    for lo, hi in want:
        for h, t in pool:
            if h in [p["h"] for p in picks]:
                continue
            e = example(h, t)
            if lo <= e["rank"] <= hi and (lo < 60 or deg[t] <= 5) and len(e["nodes"]) <= 60:
                picks.append(e); break
    assert len(picks) == 3, picks
    ids = {i for e in picks for i in e["nodes"]}
    data = {"ex": picks, "num": {i: int(num[i]) for i in ids}, "deg": {i: int(deg[i]) for i in ids},
            "name": {i: ten.get(ents[i], ents[i]) for i in ids},
            "kind": {i: 2 if ents[i].startswith("CID") else 0 if ents[i][0] == "C" and ents[i][1:].isdigit() else 1 for i in ids},  # 0 benh 1 gen 2 thuoc - chi de to mau khi lat ten
            "stats": {"train": len(part["train"]), "nodes": N}}
    for e in picks:
        print(f"benh {ents[e['h']]} ({ten[ents[e['h']]]}) -> gen {ents[e['t']]}: hang {e['rank']}, {len(e['nodes'])} nut")
    page = open(os.path.join(HERE, "demo", "khung.html"), encoding="utf-8").read().replace("/*DATA*/", json.dumps(data, ensure_ascii=False))
    open(os.path.join(HERE, "demo", "do_thi_so.html"), "w", encoding="utf-8").write(page)
