"""
Minh hoa truy vet cho 1 cau hoi test that: chay mo hinh da hoc (3 buoc, khong cat), ghi lai tung buoc
  - nut nao da nhan tin, tin dam bao nhieu (do lon vector), van cua tung mui ten, diem cuoi.
Chon ~100 nut quanh cau hoi, ve vao minh_hoa_truy_vet.html (mo bang trinh duyet).

Chay:  PYTHONPATH=Code python DisGeNET/thu_nghiem/minh_hoa.py [benh] [gen_dap_an]   (mac dinh C1857953 ABCC9 = dong dau test.txt)
"""

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

import truy_vet as T

H, ANS = (sys.argv[1:3] if len(sys.argv) > 2 else ["C1857953", "ABCC9"])
CKPT = os.path.join(T.HERE, "ket_qua_dg", "dg_l3_k100000_lr0.001_seed0.pt")
PER_STEP = {1: 12, 2: 35, 3: 50}  # so nut ve o moi buoc

part, n, n_rel, known, known_train = T.load("disgenet")
D = os.path.join(T.HERE, "data", "Disease-Gene", "DisGeNet_cv")
ents = [l.split()[0] for l in open(os.path.join(D, "nut_loader.txt"))]
rels = [l.split()[0] for l in open(os.path.join(D, "relations.txt"))]
eid = {e: i for i, e in enumerate(ents)}
h, ans, r = eid[H], eid[ANS], rels.index("disease_gene")

m = T.TruyVet(n, n_rel, 32, 3, 0.0, 100000)
m.load_state_dict(torch.load(CKPT, map_location="cpu"))
m.eval()
g = torch.as_tensor(T.both_ways(np.concatenate([part["facts"], part["train"]]), n_rel))
loops = torch.arange(n)
src, rel, dst = torch.cat([g[:, 0], loops]), torch.cat([g[:, 1], torch.full_like(loops, m.self_loop)]), torch.cat([g[:, 2], loops])

# Chay lai forward_pruned cho 1 cau hoi (K > so nut = khong cat) nhung ghi lai tung buoc
with torch.no_grad():
    q = m.query(torch.tensor([r]))[0]
    x = torch.zeros(n, 32)
    x[h] = q
    active = torch.zeros(n, dtype=torch.bool)
    active[h] = True
    steps = []
    for l in range(3):
        e = active[src].nonzero().squeeze(1)
        xs, er = x[src[e]], m.rel[l](rel[e])
        gate = torch.sigmoid(m.w_gate[l](F.relu(m.w_src[l](xs) + m.w_rel[l](er) + m.w_q[l](q)))).squeeze(1)
        agg = torch.zeros(n, 32).index_add_(0, dst[e], gate[:, None] * xs * er)
        agg[h] += q
        got = torch.zeros(n, dtype=torch.bool)
        got[dst[e]] = True
        x = x + got[:, None] * F.relu(m.norm[l](m.update[l](agg)))
        active = got
        steps.append({"edges": e, "gate": gate, "norm": x.norm(dim=1).clone(), "reached": got.clone()})
    score = m.score(torch.cat([x, q.expand(n, 32)], -1)).squeeze(1)
    ref = m(torch.tensor([h]), torch.tensor([r]), g)[0]
assert torch.allclose(score, ref, atol=1e-4), "chay lai khong khop mo hinh"

filt = known[(h, r)] - {ans}
s_f = score.clone()
s_f[list(filt)] = -float("inf")
rank_ans = int(1 + (s_f > s_f[ans]).sum())
top = [int(i) for i in torch.argsort(s_f, descending=True)[:10]]

# Chon nut: buoc dau tien toi duoc nut (khoang cach) + nut quan trong o moi buoc
dist = torch.full((n,), 9)
dist[h] = 0
for l, st in enumerate(steps):
    newly = st["reached"] & (dist == 9)
    dist[newly] = l + 1
pick = {h, ans} | set(top) | (known[(h, r)] & set(range(n)))
for d, k in PER_STEP.items():
    cand = (dist == d).nonzero().squeeze(1)
    key = score[cand] if d == 3 else steps[d - 1]["norm"][cand]
    pick |= set(int(i) for i in cand[torch.argsort(key, descending=True)[:k]])
pick = sorted(pick, key=lambda i: (int(dist[i]), -float(score[i])))
ps = set(pick)

kind = lambda e: "benh" if e[0] == "C" and e[1:].isdigit() else "hoa chat" if e.startswith("CID") else "gen"
deg = torch.bincount(g[:, 0], minlength=n)
nodes = [{"id": ents[i], "kind": kind(ents[i]), "dist": int(dist[i]), "deg": int(deg[i]),
          "norm": [float(st["norm"][i]) for st in steps], "score": float(score[i]),
          "rank": int(1 + (s_f > s_f[i]).sum()) if i not in filt else None,
          "known": "train" if i in known_train[(h, r)] else "valid" if i in filt else None} for i in pick]
edges = []
for l, st in enumerate(steps):
    e = st["edges"]
    a, b = src[e], dst[e]
    keep = [j for j in range(len(e)) if int(a[j]) in ps and int(b[j]) in ps and a[j] != b[j]]
    for j in keep:
        edges.append({"s": ents[int(a[j])], "t": ents[int(b[j])], "step": l + 1, "gate": round(float(st["gate"][j]), 3),
                      "rel": rels[int(rel[e[j]]) % n_rel]})
# Moi duong 3 buoc  h -> a -> b -> dich  (buoc l chi dung mui ten cua buoc l; mui ten ve chinh no = "o lai")
# shortcut: do manh duong = tich 3 van (xap xi, khong tinh phep bien doi giua cac buoc), du de so sanh cac duong
into = []  # into[l][v] = [(nguon, van, loai canh)] o buoc l
for st in steps:
    d = {}
    e = st["edges"]
    for a, b, gt, rr in zip(src[e].tolist(), dst[e].tolist(), st["gate"].tolist(), rel[e].tolist()):
        d.setdefault(b, []).append((a, gt, "o lai" if rr == m.self_loop else rels[rr % n_rel] + (" (nguoc)" if rr >= n_rel else "")))
    into.append(d)
paths = {}
for tgt in [ans] + top[:5]:
    ps_ = [((a, b, tgt), (g1, g2, g3), (r1, r2, r3))
           for b, g3, r3 in into[2].get(tgt, []) for a, g2, r2 in into[1].get(b, []) for x0, g1, r1 in into[0].get(a, []) if x0 == h]
    ps_.sort(key=lambda p: -np.prod(p[1]))
    paths[ents[tgt]] = {"rank": int(1 + (s_f > s_f[tgt]).sum()), "deg": int(deg[tgt]), "n": len(ps_),
                        "sum": round(float(sum(np.prod(p[1]) for p in ps_)), 3),
                        "top": [{"nodes": [H] + [ents[v] for v in p[0]], "gates": [round(x, 3) for x in p[1]], "rels": list(p[2]),
                                 "kinds": [kind(H)] + [kind(ents[v]) for v in p[0]], "prod": round(float(np.prod(p[1])), 4)}
                                for p in ps_[:8]]}
assert paths[ANS]["n"] > 0, "dap an khong toi duoc trong 3 buoc"
# Bang xep hang THO (chua loai gi) + nhan: dap an nao nam o file nao
tag = {i: f for f in ("train", "valid", "test") for a, rr, i in part[f] if a == h and rr == r}
raw = torch.argsort(score, descending=True)
pos = {int(i): k + 1 for k, i in enumerate(raw[:5000])}
truth = [{"id": ents[i], "file": tag[i], "raw": pos.get(i)} for i in sorted(tag, key=lambda i: pos.get(i, 9e9))]
assert ANS in [t["id"] for t in truth]
info = {"h": H, "ans": ANS, "rank_ans": rank_ans, "n": n, "top": [ents[i] for i in top], "paths": paths, "truth": truth,
        "raw": [{"id": ents[i], "file": tag.get(i)} for i in raw[:15].tolist()],
        "reached": [int(st["reached"].sum()) for st in steps], "valid": [ents[i] for i in filt]}
print({k: (v["rank"], v["n"], v["sum"]) for k, v in paths.items()})
print(len(nodes), "nut", len(edges), "mui ten")
html = open(os.path.join(T.HERE, "minh_hoa_mau.html"), encoding="utf-8").read()
out = os.path.join(T.HERE, "minh_hoa_truy_vet.html")
open(out, "w", encoding="utf-8").write(html.replace("/*DATA*/null", json.dumps({"info": info, "nodes": nodes, "edges": edges})))
print("xong: DisGeNET/minh_hoa_truy_vet.html")
