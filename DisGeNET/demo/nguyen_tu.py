"""
Manh SIZE nut that (mac dinh 50) cho trang "nguyen tu" (nguyen_tu.html): 1 cau hoi test benh h -> gen t, lay h + hang xom
(train) + nut giua + ung vien (co t), giu cac canh train giua chung + canh test h-t. Xep vong theo SO CANH trong manh
(nut nhieu canh nhat o giua = #1, vong ngoai = it canh), nen canh noi duoc moi vong. Danh so 1..SIZE theo vong,
moi vong xep theo goc trung binh cua hang xom da dat (it cat nhau). Trang tu dem phieu cau; ten that khong dua vao trang.

Chay:  python DisGeNET/demo/nguyen_tu.py [SIZE]   -> DisGeNET/demo/nguyen_tu_<SIZE>.html
"""

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Code"))
from dem_duong import N, ents, part  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 50
NB = round(SIZE * 0.24)  # so nut giua
tr = part["train"]
nbr = [set() for _ in range(N)]
for a, b in tr:
    nbr[a].add(b); nbr[b].add(a)


def pick(h, t):
    A = sorted(nbr[h])
    Ball = set().union(*(nbr[a] for a in A)) - {h}
    Bt = sorted(Ball & nbr[t], key=lambda b: -len(nbr[b] & set(A)))
    if len(Bt) < 2:
        return None
    rest = sorted(Ball - set(Bt), key=lambda b: (-len(nbr[b] & set(A)), len(nbr[b])))
    B = Bt[:4] + rest[:NB - min(len(Bt), 4)]
    Call = set().union(*(nbr[b] for b in B)) - set(A) - {t}
    C = sorted(Call, key=lambda c: (-len(nbr[c] & set(B)), c))[:SIZE - 2 - len(A) - len(B)]
    return ([h], A, B, [t] + C) if len(C) + len(A) + len(B) + 2 == SIZE else None


def layout(order, adj):
    """order: nut xep theo so canh giam dan. Vong k (k >= 1) co ban kinh 350k/K, so nut ti le voi k (vong ngoai dai hon)."""
    K = 4 if SIZE <= 60 else 5
    w = list(range(1, K))
    sizes = [1] + [round((SIZE - 1) * x / sum(w)) for x in w]
    sizes[-1] = SIZE - sum(sizes[:-1])
    pos, rings, i = {}, [], 0
    for k, m in enumerate(sizes):
        ring = order[i:i + m]; i += m
        if k:  # goc trung binh cua hang xom da dat -> it cat nhau
            mean = lambda v: math.atan2(sum(math.sin(pos[u][2]) for u in adj[v] if u in pos) + 1e-9,
                                        sum(math.cos(pos[u][2]) for u in adj[v] if u in pos))
            ring = sorted(ring, key=mean)
        r = 350 * k / (K - 1)
        for j, v in enumerate(ring):
            ang = -math.pi / 2 + 2 * math.pi * (j + 0.5) / len(ring) if k else 0
            pos[v] = (r * math.cos(ang), r * math.sin(ang), ang)
        rings.append(ring)
    return pos, rings


def votes(data, cfg=(1.1345, .58, .6532, .076)):
    """Hang cua nut giau tren 50 nut, he so ban chot (ma tran, doc lap voi vong lap JS trong trang).
    shortcut: chua nhan do giong exp(2 cos) vi the hoc trong trang (JS), nen chi dung de chon cau vi du; hang tren trang co the khac."""
    (q, x), (al, be, ga, dem) = data["example"], cfg
    M = np.zeros((SIZE + 1, SIZE + 1))
    for a, b in data["edges"]:
        M[a, b] = M[b, a] = 1
    side, fr = {q: 0}, [q]  # phia tinh tren do thi goc (= loai nut), truoc khi giau
    while fr:
        u = fr.pop()
        for v in np.nonzero(M[u])[0]:
            if v not in side:
                side[v] = 1 - side[u]; fr.append(v)
    M[q, x] = M[x, q] = 0
    deg = M.sum(1)
    n = sum(1 for v in range(1, SIZE + 1) if deg[v] > 0 and side.get(v) == 0)
    k = (deg ** 2).sum() / (np.maximum(deg, 1) ** -ga * deg ** 2).sum()
    A = np.nonzero(M[q])[0]
    E = n * (((deg[A] - 1) / n) ** al)[:, None] * ((deg / n) ** be)[None, :]
    W = M[A] * (np.maximum(deg, 1) ** -ga)[None, :]; W[:, q] = 0
    S = (W[:, :, None] * M[None, :, :] * k / (E[:, None, :] + dem)).sum((0, 1))
    cand = [c for c in range(1, SIZE + 1) if side.get(c) == 1 and M[q, c] == 0]  # cung phia voi q khong the noi
    return 1 + sum(S[c] > S[x] for c in cand), len(cand), S


def build(h, t, r):
    S = set().union(*map(set, r))
    raw = {tuple(sorted((a, b))) for a, b in tr if a in S and b in S} | {tuple(sorted((h, t)))}
    adj = {v: set() for v in S}
    for a, b in raw:
        adj[a].add(b); adj[b].add(a)
    order = sorted(S, key=lambda v: (-len(adj[v]), v))  # nhieu canh nhat o giua
    pos, rings = layout(order, adj)
    order = [v for ring in rings for v in ring]
    num = {v: i + 1 for i, v in enumerate(order)}
    ring_of = {num[v]: k for k, ring in enumerate(rings) for v in ring}
    edges = sorted(tuple(sorted((num[a], num[b]))) for a, b in raw)
    assert len(order) == SIZE and len(edges) == len(raw)
    nodes = [{"id": num[v], "x": round(pos[v][0], 1), "y": round(pos[v][1], 1), "ring": ring_of[num[v]]} for v in order]  # chi so, khong ten
    return {"nodes": nodes, "edges": edges, "example": [num[h], num[t]]}, rings


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    tried = 0
    for h, t in part["test"][rng.permutation(len(part["test"]))]:
        if 3 <= len(nbr[h]) <= 5 and (r := pick(h, t)):
            data, rings = build(h, t, r)
            tried += 1
            rk, nc, S = votes(data)
            if rk <= 3:  # chon cau vi du ma phieu cau tim ra (trang ghi ro la da chon)
                break
    data["tried"] = tried
    ring = {n["id"]: n["ring"] for n in data["nodes"]}
    print("canh theo khoang cach vong:", {d: sum(abs(ring[a] - ring[b]) == d for a, b in data["edges"]) for d in range(5)})
    print(f"h {ents[h]} t {ents[t]} (#{data['example'][1]}), vong {[len(x) for x in rings]}, {len(data['edges'])} canh, "
          f"nut giau hang {rk}/{nc}, thu {tried} cau")
    print("top 5", sorted(((round(S[c], 4), c) for c in range(1, SIZE + 1) if S[c] > 0), reverse=True)[:5])
    page = open(os.path.join(HERE, "nguyen_tu.html"), encoding="utf-8").read().replace("/*DATA*/null", json.dumps(data))
    open(os.path.join(HERE, f"nguyen_tu_{SIZE}.html"), "w", encoding="utf-8").write(page)
