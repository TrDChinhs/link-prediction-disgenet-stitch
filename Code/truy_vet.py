"""
Mo hinh "truy vet theo tung cau hoi" (kieu NBFNet / RED-GNN) tren UMLS voi DUNG ban chia cua BioGraphFusion.

Y tuong: voi cau hoi (h, r, ?), chi "do nuoc" vao nut h (mang vector cua cau hoi r), roi cho chay L buoc
theo cac mui ten. Moi mui ten co "van" (attention) phu thuoc cau hoi. Nut nao nhan duoc "nuoc" phu hop nhat
thi diem cao nhat. Moi cau hoi chay rieng, khong co ho so co dinh cho tung nut.

Giao thuc giong RED-GNN/AdaProp (ma BioGraphFusion ke thua):
- Moi vong: tron facts+train, lay fact_ratio lam do thi, phan con lai lam cau hoi tap (khong nam trong do thi).
- Valid/test: do thi = facts+train; moi bo ba hoi 2 chieu; xep hang filtered tren moi bo ba da biet;
  hoa diem tinh hang trung binh (nhu rankdata 'average' cua ho).
- Chon vong tot nhat theo valid MRR, chi cham test 1 lan bang mo hinh do.

Do thi lon (DisGeNET 33k nut): --topk K -> chi cho nuoc chay tu nut da nhan nuoc, moi buoc giu K nut moi cau hoi
(kieu AdaProp/BioGraphFusion). Khong co --topk: ban day du nhu cu (ket qua UMLS cu giu nguyen).

Chay:  python Code/truy_vet.py --seeds 0 1 2 3 4
       python Code/truy_vet.py --data disgenet --topk 1000 --fact-ratio 0.92 --valid-sub 2000
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BO = os.environ.get("BO", "DisGeNET")  # thu muc bo du lieu: DisGeNET | STITCH | UMLS
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), BO)
DATASETS = {"umls": ("umls", "entities.txt"),  # (thu muc, file danh sach nut)
            "disgenet": ("Disease-Gene/DisGeNet_cv", "nut_loader.txt")}  # nut_loader: dung tap nut loader bai bao xep hang
OUT = os.path.join(HERE, "ket_qua")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(name):
    sub, ent_file = DATASETS[name]
    DATA = os.path.join(HERE, "data", sub)
    ents = [l.split()[0] for l in open(os.path.join(DATA, ent_file))]
    rels = [l.split()[0] for l in open(os.path.join(DATA, "relations.txt"))]
    e, r = {n: i for i, n in enumerate(ents)}, {n: i for i, n in enumerate(rels)}
    part = {p: np.array([[e[h], r[x], e[t]] for h, x, t in (l.split() for l in open(os.path.join(DATA, f"{p}.txt")))])
            for p in ("facts", "train", "valid", "test")}
    n_ent, n_rel = len(ents), len(rels)
    # known: moi dap an da biet (ca 4 phan) - chi de loc khi CHAM valid/test.
    # known_train: chi facts+train - dung khi HOC, de khong de lo dap an valid/test vao luc hoc.
    known = answers(np.concatenate(list(part.values())), n_rel)
    known_train = answers(np.concatenate([part["facts"], part["train"]]), n_rel)
    return part, n_ent, n_rel, known, known_train


def answers(triples, n_rel):
    """{(h, r): tap dap an t}, ca 2 chieu."""
    out = {}
    for h, x, t in triples.tolist():
        out.setdefault((h, x), set()).add(t)
        out.setdefault((t, x + n_rel), set()).add(h)
    return out


def both_ways(triples, n_rel):
    """(h, r, t) -> them (t, r + n_rel, h): moi bo ba thanh 2 cau hoi / 2 mui ten."""
    return np.concatenate([triples, triples[:, [2, 1, 0]] + [0, n_rel, 0]])


class TruyVet(nn.Module):
    def __init__(self, n_ent, n_rel, dim, layers, dropout=0.0, topk=0):
        super().__init__()
        self.n_ent = n_ent
        self.topk = topk  # 0: ban day du; >0: chi nut song + cat tia
        self.drop = nn.Dropout(dropout)  # luc hoc tat ngau nhien vai o, de khong hoc thuoc long
        n_rel2 = 2 * n_rel + 1  # quan he goc + nguoc + tu nut ve chinh no
        self.self_loop = 2 * n_rel
        self.query = nn.Embedding(2 * n_rel, dim)  # vector cua cau hoi = "nuoc" do vao nut de bai
        self.rel = nn.ModuleList(nn.Embedding(n_rel2, dim) for _ in range(layers))
        # "van": muc mo cua mui ten, tuy theo nut nguon, loai mui ten va cau hoi
        self.w_src = nn.ModuleList(nn.Linear(dim, dim) for _ in range(layers))
        self.w_rel = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(layers))
        self.w_q = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(layers))
        self.w_gate = nn.ModuleList(nn.Linear(dim, 1) for _ in range(layers))
        self.update = nn.ModuleList(nn.Linear(dim, dim) for _ in range(layers))
        self.norm = nn.ModuleList(nn.LayerNorm(dim) for _ in range(layers))
        self.score = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(), nn.Linear(dim, 1))

    def forward(self, h, r, edges):
        """h, r: [B] cau hoi; edges: [E, 3] do thi (da co ca 2 chieu). Tra ve diem [B, n_ent]."""
        if self.topk:
            return self.forward_pruned(h, r, edges)
        loops = torch.arange(self.n_ent, device=edges.device)
        src = torch.cat([edges[:, 0], loops])
        rel = torch.cat([edges[:, 1], torch.full_like(loops, self.self_loop)])
        dst = torch.cat([edges[:, 2], loops])
        q = self.query(r)  # [B, d]
        b = torch.arange(len(h), device=h.device)
        start = torch.zeros(len(h), self.n_ent, q.shape[1], device=h.device)
        start[b, h] = q
        x = start
        for l in range(len(self.rel)):
            xs, er = x[:, src], self.rel[l](rel)  # [B, E, d], [E, d]
            gate = torch.sigmoid(self.w_gate[l](F.relu(self.w_src[l](xs) + self.w_rel[l](er) + self.w_q[l](q)[:, None])))
            agg = torch.zeros_like(x).index_add_(1, dst, gate * xs * er) + start
            x = x + self.drop(F.relu(self.norm[l](self.update[l](agg))))
        return self.score(torch.cat([x, q[:, None].expand_as(x)], -1)).squeeze(-1)

    def forward_pruned(self, h, r, edges):
        """Nhu forward nhung chi xu ly mui ten di ra tu nut "song" (da nhan nuoc); nut chua nhan nuoc giu vector 0.
        Sau moi buoc, moi cau hoi chi giu topk nut diem cao nhat lam nguon cho buoc sau."""
        n, dev = self.n_ent, h.device
        loops = torch.arange(n, device=dev)
        src = torch.cat([edges[:, 0], loops])
        o = torch.argsort(src)  # xep mui ten theo nut nguon: mui ten di ra tu v nam o [ptr[v], ptr[v+1])
        src, rel, dst = src[o], torch.cat([edges[:, 1], torch.full_like(loops, self.self_loop)])[o], torch.cat([edges[:, 2], loops])[o]
        ptr = torch.zeros(n + 1, dtype=torch.long, device=dev)
        ptr[1:] = torch.bincount(src, minlength=n).cumsum(0)
        q = self.query(r)
        ab = torch.arange(len(h), device=dev)  # nut song: (so thu tu cau hoi, nut)
        an = h
        x = torch.zeros(len(h), n, q.shape[1], device=dev)
        x[ab, h] = q
        for l in range(len(self.rel)):
            cnt = ptr[an + 1] - ptr[an]
            eb = ab.repeat_interleave(cnt)
            first = (cnt.cumsum(0) - cnt).repeat_interleave(cnt)
            e = ptr[an].repeat_interleave(cnt) + torch.arange(len(eb), device=dev) - first
            xs, er = x[eb, src[e]], self.rel[l](rel[e])
            gate = torch.sigmoid(self.w_gate[l](F.relu(self.w_src[l](xs) + self.w_rel[l](er) + self.w_q[l](q)[eb])))
            key, inv = torch.unique(eb * n + dst[e], return_inverse=True)
            nb, nn_ = key // n, key % n
            agg = torch.zeros(len(key), q.shape[1], device=dev).index_add_(0, inv, gate * xs * er)
            agg = agg + (nn_ == h[nb])[:, None] * q[nb]  # + start (nuoc do vao nut de bai)
            x = x.index_put((nb, nn_), self.drop(F.relu(self.norm[l](self.update[l](agg)))), accumulate=True)
            # shortcut: chon K nut bang chinh dau cham diem (khong hoc rieng nhu AdaProp), doi neu cat tia lam hong ket qua
            s = self.score(torch.cat([x[nb, nn_], q[nb]], -1)).squeeze(-1).detach()
            o = torch.argsort(s, descending=True, stable=True)
            o = o[torch.argsort(nb[o], stable=True)]  # theo cau hoi, trong moi cau hoi diem giam dan
            rank = torch.arange(len(o), device=dev) - torch.searchsorted(nb[o], nb[o])
            keep = o[rank < self.topk]
            ab, an = nb[keep], nn_[keep]
        return self.score(torch.cat([x, q[:, None].expand_as(x)], -1)).squeeze(-1)


def rank_true(score, true, filt):
    """Hang loc cua dap an `true` trong tung dong. filt[i] = cac dap an dung khac (bi bo qua). Hoa: hang trung binh."""
    s = score.clone()
    t = s[torch.arange(len(s)), true]
    for i, f in enumerate(filt):
        s[i, list(f)] = -float("inf")
    return 1 + (s > t[:, None]).sum(1).float() + 0.5 * ((s == t[:, None]).sum(1).float() - 1)  # -1: bo chinh no


def metrics(rank):
    rank = np.asarray(rank, dtype=float)
    return {"MRR": float((1 / rank).mean()), "Hit@1": float((rank <= 1).mean()), "Hit@10": float((rank <= 10).mean())}


@torch.no_grad()
def evaluate(models, triples, graph, known, n_rel, batch):
    """models: 1 mo hinh hoac danh sach. Nhieu mo hinh -> gop bang trung binh log-xac-suat (1 mo hinh: hang khong doi)."""
    models = models if isinstance(models, list) else [models]
    for m in models:
        m.eval()
    q = torch.as_tensor(both_ways(triples, n_rel), device=DEVICE)
    ranks = []
    for i in range(0, len(q), batch):
        h, r, t = q[i:i + batch].T
        score = torch.stack([m(h, r, graph).log_softmax(-1) for m in models]).mean(0).cpu()
        filt = [known[(a, b)] - {c} for a, b, c in zip(h.tolist(), r.tolist(), t.tolist())]
        ranks.append(rank_true(score, t.cpu(), filt))
    return torch.cat(ranks).numpy()


def run(seed, args, part, n_ent, n_rel, known, known_train, tag):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TruyVet(n_ent, n_rel, args.dim, args.layers, args.dropout, args.topk).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    pool = np.concatenate([part["facts"], part["train"]])
    test_graph = torch.as_tensor(both_ways(pool, n_rel), device=DEVICE)
    best, best_state, best_epoch, log = -1, None, 0, []
    # valid lon (DisGeNET 26k) -> luc chon vong chi cham 1 tap con co dinh; cuoi cung van cham du
    vsub = part["valid"][np.random.default_rng(0).permutation(len(part["valid"]))[:args.valid_sub]] if args.valid_sub else part["valid"]
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        idx = rng.permutation(len(pool))
        bar = int(len(pool) * args.fact_ratio)
        graph = torch.as_tensor(both_ways(pool[idx[:bar]], n_rel), device=DEVICE)  # cau hoi tap KHONG co trong do thi
        q = torch.as_tensor(rng.permutation(both_ways(pool[idx[bar:]], n_rel)), device=DEVICE)
        total = 0.0
        for i in range(0, len(q), args.batch):
            h, r, t = q[i:i + args.batch].T
            score = model(h, r, graph)
            # cac dap an dung khac (chi lay tu facts+train) cua cung cau hoi khong bi tinh la sai
            mask = torch.zeros(score.shape, dtype=torch.bool)
            for j, (a, b, c) in enumerate(zip(h.tolist(), r.tolist(), t.tolist())):
                mask[j, list(known_train[(a, b)] - {c})] = True
            mask = mask.to(DEVICE)
            loss = F.cross_entropy(score.masked_fill(mask, -1e9), t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(h)
        line = f"  seed {seed} vong {epoch:3d}  loss {total / len(q):.4f}  {time.time() - t0:.1f}s"
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            m = metrics(evaluate(model, vsub, test_graph, known, n_rel, args.batch))
            log.append({"epoch": epoch, "loss": total / len(q), **m})
            line += f"  valid MRR {m['MRR']:.4f} H@1 {m['Hit@1']:.4f} H@10 {m['Hit@10']:.4f}"
            if m["MRR"] > best:
                best, best_epoch = m["MRR"], epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(line, flush=True)
    model.load_state_dict(best_state)
    os.makedirs(OUT, exist_ok=True)
    torch.save(best_state, os.path.join(OUT, f"{tag}_seed{seed}.pt"))  # luu de khong phai hoc lai
    out = {"seed": seed, "best_epoch": best_epoch, "valid": metrics(evaluate(model, part["valid"], test_graph, known, n_rel, args.batch)),
           "log": log}
    if not args.no_test:
        out["test"] = metrics(evaluate(model, part["test"], test_graph, known, n_rel, args.batch))
    return out


def self_check():
    # hang loc: dap an 1 diem 0.5; dap an dung khac (2) diem 0.9 bi loc; nut 0 diem 0.7 > 0.5 -> hang 2
    assert rank_true(torch.tensor([[0.7, 0.5, 0.9, 0.1]]), torch.tensor([1]), [{2}]).item() == 2
    # hoa: 2 nut khac cung diem voi dap an -> 1 + 0.5*2 = 2
    assert rank_true(torch.tensor([[0.5, 0.5, 0.5]]), torch.tensor([0]), [set()]).item() == 2
    assert both_ways(np.array([[0, 1, 2]]), 5).tolist() == [[0, 1, 2], [2, 6, 0]]
    # ban cat tia khong cat (K >= so nut) = ban day du, tren do thi ma nut nao cung nhan nuoc ngay buoc 1
    torch.manual_seed(0)
    n, nr = 7, 3
    g = torch.tensor([[a, int(torch.randint(2 * nr, ())), c] for a in range(n) for c in range(n) if a != c] * 2)
    full = TruyVet(n, nr, 8, 3).eval()
    pruned = TruyVet(n, nr, 8, 3, topk=n).eval()
    pruned.load_state_dict(full.state_dict())
    h, r = torch.tensor([0, 3, 6]), torch.tensor([1, 4, 2])
    with torch.no_grad():
        assert torch.allclose(full(h, r, g), pruned(h, r, g), atol=1e-5)
        pruned.topk = 2
        assert pruned(h, r, g).shape == (3, n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", choices=list(DATASETS), default="umls" if BO == "UMLS" else "disgenet")
    p.add_argument("--topk", type=int, default=0, help="0: ban day du; K>0: moi buoc giu K nut moi cau hoi")
    p.add_argument("--valid-sub", type=int, default=0, help="luc chon vong chi cham bao nhieu bo ba valid (0: tat ca)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--layers", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--fact-ratio", type=float, default=0.9)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--no-test", action="store_true", help="chi xem valid, dung khi do cau hinh")
    p.add_argument("--tag", default="")
    p.add_argument("--gop", nargs="+", help="khong hoc: nap cac file .pt da luu (cung dim/layers) va cham mo hinh gop")
    args = p.parse_args()
    self_check()
    part, n_ent, n_rel, known, known_train = load(args.data)
    tag = args.tag or f"{args.data}_d{args.dim}_l{args.layers}_lr{args.lr}"
    if args.gop:
        models = []
        for f in args.gop:
            m = TruyVet(n_ent, n_rel, args.dim, args.layers, topk=args.topk).to(DEVICE)
            m.load_state_dict(torch.load(f, map_location=DEVICE))
            models.append(m)
        graph = torch.as_tensor(both_ways(np.concatenate([part["facts"], part["train"]]), n_rel), device=DEVICE)
        out = {k: metrics(evaluate(models, part[k], graph, known, n_rel, args.batch)) for k in ("valid", "test")}
        print(f"gop {len(models)} mo hinh:", json.dumps(out))
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, f"{tag}.json"), "w") as f:
            json.dump({"args": vars(args), "gop": out}, f, indent=1)
        return
    print(f"{args.data}: {n_ent} nut, {n_rel} quan he | facts {len(part['facts'])} train {len(part['train'])} "
          f"valid {len(part['valid'])} test {len(part['test'])} | {tag} | {DEVICE}", flush=True)
    runs = [run(s, args, part, n_ent, n_rel, known, known_train, tag) for s in args.seeds]
    for k in ["valid"] + ([] if args.no_test else ["test"]):
        for m in ["MRR", "Hit@1", "Hit@10"]:
            v = np.array([x[k][m] for x in runs])
            print(f"{k:5s} {m:6s} {v.mean():.4f} +- {v.std():.4f}")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{tag}.json"), "w") as f:
        json.dump({"args": vars(args), "runs": runs}, f, indent=1)


if __name__ == "__main__":
    main()
