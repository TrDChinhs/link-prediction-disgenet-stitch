"""
Cong cu thuyet trinh: chon nut hoi h + nut giau t -> mo hinh tot nhat (hoc chung ComplEx 1024 + phieu cau) du doan
"h nen noi voi nut nao?", hien bang ung vien, phieu tung cay cau, chi so tung nut. Canh h-t (neu co trong train) bi
bo khoi do thi truoc khi dem cau. Nut hien thi = so thu tu trong nut_loader.txt + 1.
Phieu cau tinh lai cho tung cau hoi (nhu bat_ngo.weights nhung chi 1 dong) -> keo alpha beta dem gamma la thay ngay.

Chay:  python DisGeNET/demo/cong_cu.py   -> mo http://localhost:8770   (CPU, nap mo hinh ~1 phut)
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Code"))
import bat_ngo as B  # noqa: E402
import ho_so as H  # noqa: E402
from dem_duong import D, N, eid, ents, known, part  # noqa: E402

CFG = {"alpha": 0.75, "beta": 0.65, "dem": 1.0, "gamma": 0.65, "w": 1.0}  # chon tren valid (bat_ngo, tron log 1)
M, deg, side, n_side = B.M, B.deg[:N], B.side, B.n_side
model = H.load("../ket_qua_kaggle_chung/ho_so_chung1024_reg0.3_w1.0.pt")
HERE = os.path.dirname(os.path.abspath(__file__))
ten = {l.split("\t")[0].split("::")[1]: l.split("\t")[1]
       for l in open(os.path.join(HERE, "..", "..", "..", "data", "hetionet-v1.0-nodes.tsv"), encoding="utf-8") if "::C" in l}
facts = [l.split() for l in open(os.path.join(D, "facts.txt"))]
n_fact = {r: np.bincount([eid[x] for x, q, y in facts if q == r] + [eid[y] for x, q, y in facts if q == r], minlength=N)
          for r in ["chemical_gene", "disease_drug_associations"]}
where = {}
for p in ["train", "valid", "test"]:
    for a, b in part[p]:
        where[(a, b)] = where[(b, a)] = p
nb = lambda x, G=M: G.indices[G.indptr[x]:G.indptr[x + 1]]
drug_nb = {}  # nut -> [(thuoc, loai canh 5/6)]
for x, q, y in facts:
    drug, other = (eid[x], eid[y]) if x.startswith("CID") else (eid[y], eid[x])
    drug_nb.setdefault(other, []).append((drug, 5 if q == "chemical_gene" else 6))


def kind(i):
    e = ents[i]
    return "thuoc" if e.startswith("CID") else "benh" if e[0] == "C" and e[1:].isdigit() else "gen"


def info(i):
    return {"id": int(i) + 1, "name": ten.get(ents[i], ents[i]), "code": ents[i], "kind": kind(i), "deg": int(deg[i]),
            "n5": int(n_fact["chemical_gene"][i]), "n6": int(n_fact["disease_drug_associations"][i])}


def scale_of(gamma):  # = bat_ngo: tong C / tong C_gamma (giu thang do cua dem cau thuong)
    full = deg.astype(float)
    return (full ** 2).sum() / (np.maximum(full, 1) ** -gamma * full ** 2).sum()


def votes(h, t, alpha, beta, dem, gamma):
    """Phieu cau cho moi nut (dong h cua M @ weights(...)), sau khi bo canh h-t khoi train. Tra ve diem + bac da sua."""
    G = M.copy()
    if G[h, t] > 0:  # giau canh: bo khoi do thi (cau tran khong doi nen khong can sap lai)
        G[h, t] = G[t, h] = 0
        G.eliminate_zeros()
    dg = np.asarray(G.sum(1)).ravel()
    A = G.indices[G.indptr[h]:G.indptr[h + 1]]
    if len(A) == 0:
        return np.zeros(N), dg, A, G
    wb = np.maximum(dg, 1) ** -gamma
    X = G[A].multiply(wb[None, :]).tocsr()  # hang a: cac b (nut giua) kem 1 / bac(b)^gamma
    O = (X @ G).tocoo()  # O[a, c] = tong_b G[a,b] G[b,c] / bac(b)^gamma
    a, c, o = A[O.row], O.col, O.data
    scale = scale_of(gamma)
    n = n_side[side[h]]  # b nam cung phia h
    E = n * ((dg[a] - 1) / n) ** alpha * (dg[c] / n) ** beta
    s = np.bincount(c, weights=scale * o / np.maximum(E + dem, 1e-9), minlength=M.shape[0])[:N]
    return s, dg, A, G


def bridges(h, c, A, dg, G, cfg, top=12):
    n, scale = n_side[side[h]], scale_of(cfg["gamma"])
    nbg = lambda x: G.indices[G.indptr[x]:G.indptr[x + 1]]
    out = []
    for a in A:
        E = n * ((dg[a] - 1) / n) ** cfg["alpha"] * (dg[c] / n) ** cfg["beta"]
        for b in np.intersect1d(nbg(a), nbg(c)):
            out.append({"a": int(a) + 1, "b": int(b) + 1, "na": info(a)["name"], "nb": info(b)["name"], "deg_a": int(dg[a]), "deg_b": int(dg[b]), "E": float(E),
                        "v": float(scale * max(dg[b], 1) ** -cfg["gamma"] / max(E + cfg["dem"], 1e-9))})
    out.sort(key=lambda x: -x["v"])
    return {"n": len(out), "top": out[:top], "sum_top": sum(x["v"] for x in out[:top]), "sum": sum(x["v"] for x in out)}


@torch.no_grad()
def run(h, t, cfg, K=15):
    if kind(h) == "thuoc":
        raise ValueError("Nút hỏi là thuốc: câu hỏi loại 4 chỉ hỏi bệnh → gen hoặc gen → bệnh.")
    d = 0 if kind(h) == "benh" else 1
    s, dg, A, G = votes(h, t, cfg["alpha"], cfg["beta"], cfg["dem"], cfg["gamma"])
    share = s / s.sum() if s.sum() > 0 else s
    cp = torch.log_softmax(model(torch.tensor([h]), torch.tensor([d * H.NR]))[0][0].double(), 0).numpy()
    lv = cfg["w"] * np.log(share + 1e-6)
    final = cp + lv
    off = np.ones(N, bool)  # hang chinh thuc cua t: bo moi dap an dung khac cua h (train/valid/test)
    off[list(known.get((h, d), set()) - {t})] = False
    off[h] = False
    train_nb = set(nb(h)) - {t}
    pool = np.ones(N, bool)  # hang trong bang: chi bo nut da noi san trong train (de doc tu tren xuong)
    pool[list(train_nb) + [h]] = False
    rk = lambda sc, c, p=pool: int(1 + (p & (sc > sc[c])).sum())
    order = [c for c in np.argsort(-final) if c not in train_nb and c != h][:K]
    if t not in order:
        order.append(t)
    rows = []
    for c in order:
        br = bridges(h, c, A, dg, G, cfg)
        rows.append({**info(c), "deg": int(dg[c]), "vote": float(s[c]), "share": float(share[c]), "rank_vote": rk(s, c),
                     "cp": float(cp[c]), "rank_cp": rk(cp, c), "lv": float(lv[c]), "final": float(final[c]),
                     "rank": rk(final, c), "is_t": bool(c == t), "other": where.get((h, c)) if c != t else None,
                     "bridges": br})
    status = where.get((h, t))
    return {"graph": graph(h, t, A, G, order, dg),"q": {**info(h), "deg": int(dg[h])}, "t": {**info(t), "deg": int(dg[t])}, "dir": d, "status": status,
            "A": [{"id": int(a) + 1, "deg": int(dg[a])} for a in A], "rows": rows, "cfg": cfg, "N": N,
            "vote_total": float(s.sum()), "n_cand_vote": int((s > 0).sum()), "n": int(n_side[side[h]]),
            "scale": float(scale_of(cfg["gamma"])),
            "official": {"vote": rk(s, t, off), "cp": rk(cp, t, off), "final": rk(final, t, off)}}


def graph(h, t, A, G, order, dg, max_b=400, max_drug=40):
    """Manh do thi cho hinh vong: 0 nut hoi, 1 hang xom (A), 2 nut giua, 3 ung vien trong bang + nut giau, 4 thuoc."""
    cand = set(order)
    B2 = sorted({b for a in A for b in nb(a, G)} - {h})
    if len(B2) > max_b:  # shortcut: chi ve max_b nut giua, uu tien nut noi toi ung vien; nut hoi rat dong thi hinh thieu cau
        hit = [b for b in B2 if cand & set(nb(b, G))]
        B2 = (hit + [b for b in B2 if b not in set(hit)])[:max_b]
    ring = {h: 0, **{int(a): 1 for a in A}, **{b: 2 for b in B2}, **{c: 3 for c in order}}
    drugs = [(d, x, r) for x in [h, *order] for d, r in drug_nb.get(x, [])][:max_drug]
    for d, _, _ in drugs:
        ring.setdefault(d, 4)
    ids = np.array(sorted(i for i, k in ring.items() if k < 4))
    sub = sp.triu(G[ids][:, ids]).tocoo()  # canh loai 4 giua cac nut da chon (sau khi giau)
    links = [[int(ids[i]) + 1, int(ids[j]) + 1, 4] for i, j in zip(sub.row, sub.col)]
    links += [[int(x) + 1, int(d) + 1, r] for d, x, r in drugs]
    pos = {c: k + 1 for k, c in enumerate(order)}
    nodes = [{"id": int(i) + 1, "ring": k, "kind": kind(i), "deg": int(dg[i]) if i < N else 0, "name": ten.get(ents[i], ents[i]),
              "rank": pos.get(i)} for i, k in ring.items()]
    return {"nodes": nodes, "links": links, "n_b_all": len({b for a in A for b in nb(a, G)} - {h})}


def random_test(seed):
    rng = np.random.default_rng(seed)
    a, b = part["test"][rng.integers(len(part["test"]))]
    return (a, b) if rng.random() < 0.5 else (b, a)


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, ctype="application/json; charset=utf-8"):
        body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self.send(200, open(os.path.join(HERE, "cong_cu.html"), encoding="utf-8").read(), "text/html; charset=utf-8")
            if u.path == "/api/random":
                h, t = random_test(int(q.get("seed", 0)))
                return self.send(200, json.dumps({"h": int(h) + 1, "t": int(t) + 1}))
            if u.path == "/api/run":
                h, t = int(q["h"]) - 1, int(q["t"]) - 1
                if not (0 <= h < N and 0 <= t < N) or h == t:
                    raise ValueError(f"Số nút phải từ 1 đến {N} và hai nút phải khác nhau.")
                cfg = {k: float(q.get(k, v)) for k, v in CFG.items()}
                if not all(0 <= cfg[k] <= 10 for k in cfg):
                    raise ValueError("Các núm phải nằm trong khoảng 0 đến 10.")
                return self.send(200, json.dumps(run(h, t, cfg), ensure_ascii=False))
            self.send(404, json.dumps({"error": "khong co"}))
        except (KeyError, ValueError) as e:
            self.send(400, json.dumps({"error": str(e)}, ensure_ascii=False))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    if "--kiem" in sys.argv:  # tu kiem tra: phieu tinh tung dong = bat_ngo (cau test, khong co canh nao bi giau)
        W = B.weights(*[CFG[k] for k in ["alpha", "beta", "dem", "gamma"]])
        for h, t in part["test"][:20]:
            ref = np.asarray((M[h] @ W)[:, :N].todense()).ravel()
            s, dg, A, G = votes(h, t, *[CFG[k] for k in ["alpha", "beta", "dem", "gamma"]])
            assert np.allclose(s, ref, rtol=1e-9, atol=1e-12)
            c = int(np.argmax(s))
            assert np.isclose(bridges(h, c, A, dg, G, CFG)["sum"], s[c])  # tong phieu tung cau = diem ung vien
        h, t = part["train"][0]  # giau canh train: canh do khong con gop phieu
        s, dg, A, G = votes(h, t, *[CFG[k] for k in ["alpha", "beta", "dem", "gamma"]])
        assert t not in A and dg[h] == deg[h] - 1 and np.isclose(bridges(h, t, A, dg, G, CFG)["sum"], s[t])
        print("phieu tung dong khop bat_ngo; tong cau = diem; giau canh train ok")
        sys.exit()
    port = int(os.environ.get("PORT", 8770))
    print(f"san sang: http://localhost:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
