"""
Ho so an don thuan (y tuong Golden State: gom nhieu tin hieu yeu) - CP + N3, giong nhanh ho so cua BioGraphFusion.
  Moi nut co 2 vector (vai dau, vai duoi), moi quan he 1 vector; diem(h, r, t) = sum(H[h] * R[r] * T[t]).
  Hoc tren train (disease_gene) + facts (chemical_gene, disease_drug), co quan he nguoc -> hoi 2 chieu.
  Chon do phat N3 va vong tren 2000 cau valid, cham du valid + test 1 lan.
ComplEx: ho so so phuc, 1 vector/nut dung cho ca 2 vai; diem = phan thuc sum(H[h] * R[r] * lien_hop(H[t])).
DistMult: 1 vector thuc/nut cho ca 2 vai; diem = sum(E[h] * R[r] * E[t]) (doi xung) - doi chung xem ComplEx loi nho so phuc hay nho dung chung ho so.
Luu hang tung cau (valid/test) cua mo hinh tot nhat -> ket_qua/hang_ho_so_<kieu><dim>.npz (cung thu tu cau voi katz.py).

Chay:  python Code/ho_so.py [cp|complex|distmult] [dim] [reg ...]   (CPU ~1 phut/vong o cp 128, GPU nhanh hon nhieu)
       so vong: bien moi truong VONG (mac dinh 30). Moi vong luu ket_qua/ckpt_<kieu><dim>_reg<reg>.pt -> chay lai thi hoc tiep.
Luu mo hinh tot nhat -> ket_qua/ho_so_<kieu><dim>.pt; doc lai bang load() (ban cu ket_qua/ho_so_cp.pt = cp 128).
"""

import os
import sys
import time

import numpy as np
import torch

from dem_duong import D, N, TAG, eid, keep, known, metrics, part, rank_true
from truy_vet import HERE

DIM, EPOCHS, BATCH = 128, int(os.environ.get("VONG", 30)), 1000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ten_qh = lambda f: sorted({l.split()[1] for l in open(os.path.join(D, f + ".txt"))})
assert len(ten_qh("train")) == 1, "chi ho tro 1 quan he can du doan"
REL = {r: i for i, r in enumerate(ten_qh("train") + ten_qh("facts"))}  # quan he can du doan luon la so 0 (ranks: d * NR)
NR = len(REL)


def triples(f):
    return np.array([(eid[h], REL[r], eid[t]) for h, r, t in (l.split() for l in open(os.path.join(D, f + ".txt")))], dtype=int).reshape(-1, 3)  # reshape: de khong co facts


tri = np.concatenate([triples("train")[keep], triples("facts")])  # keep: bo phan giau (dem_duong.GIAU)
tri = torch.as_tensor(np.concatenate([tri, np.c_[tri[:, 2], tri[:, 1] + NR, tri[:, 0]]]), device=DEVICE)  # them chieu nguoc


class CP(torch.nn.Module):
    def __init__(self, dim=DIM):
        super().__init__()
        self.H, self.T = torch.nn.Embedding(N, dim), torch.nn.Embedding(N, dim)
        self.R = torch.nn.Embedding(2 * NR, dim)
        for e in (self.H, self.T, self.R):
            torch.nn.init.normal_(e.weight, std=1e-3)

    def forward(self, h, r):
        q = self.H(h) * self.R(r)
        return q @ self.T.weight.T, q

    def n3(self, q, t):
        return (q.abs() ** 3).sum() + (self.T(t).abs() ** 3).sum()


class ComplEx(torch.nn.Module):
    def __init__(self, dim=DIM):  # dim so phuc = 2 * dim so thuc
        super().__init__()
        self.E, self.R = torch.nn.Embedding(N, 2 * dim), torch.nn.Embedding(2 * NR, 2 * dim)
        for e in (self.E, self.R):
            torch.nn.init.normal_(e.weight, std=1e-3)

    def forward(self, h, r):
        (hr, hi), (rr, ri) = self.E(h).chunk(2, -1), self.R(r).chunk(2, -1)
        q = torch.cat([hr * rr - hi * ri, hr * ri + hi * rr], -1)  # h * r (nhan so phuc)
        return q @ self.E.weight.T, q  # phan thuc cua <q, lien_hop(t)> = qr.tr + qi.ti

    def n3(self, q, t):
        mod = lambda x: x.chunk(2, -1)[0] ** 2 + x.chunk(2, -1)[1] ** 2
        return (mod(q) ** 1.5).sum() + (mod(self.E(t)) ** 1.5).sum()


class DistMult(torch.nn.Module):
    def __init__(self, dim=DIM):
        super().__init__()
        self.E, self.R = torch.nn.Embedding(N, dim), torch.nn.Embedding(2 * NR, dim)
        for e in (self.E, self.R):
            torch.nn.init.normal_(e.weight, std=1e-3)

    def forward(self, h, r):
        q = self.E(h) * self.R(r)
        return q @ self.E.weight.T, q

    def n3(self, q, t):
        return (q.abs() ** 3).sum() + (self.E(t).abs() ** 3).sum()


MODELS = {"cp": CP, "complex": ComplEx, "distmult": DistMult}


def load(name="ho_so_cp.pt"):
    obj = torch.load(os.path.join(HERE, "ket_qua", name), map_location="cpu")
    m = MODELS[obj["kind"]](obj["dim"]) if "state" in obj else CP()
    m.load_state_dict(obj.get("state", obj))
    return m.eval()


def queries(pairs):  # cung thu tu voi dem_duong/katz: chieu 0 benh->gen, chieu 1 gen->benh
    q = np.concatenate([np.c_[pairs[:, 0], pairs[:, 1], np.zeros(len(pairs), int)],
                        np.c_[pairs[:, 1], pairs[:, 0], np.ones(len(pairs), int)]])
    return q


@torch.no_grad()
def ranks(m, pairs, batch=1000, extra=None):  # extra(h, r, t): diem cong them (vd phieu cau, hoc_chung.py)
    q = queries(pairs)
    out = []
    for i in range(0, len(q), batch):
        h, t, d = q[i:i + batch].T
        dev = next(m.parameters()).device
        hh, rr = torch.as_tensor(h, device=dev), torch.as_tensor(d * NR, device=dev)
        s, _ = m(hh, rr)  # chieu 1 = disease_gene nguoc
        if extra:
            s = s + extra(hh, rr, torch.as_tensor(t, device=dev))
        out.append(rank_true(s.cpu(), torch.as_tensor(t), [known[(a, c)] - {b} for a, b, c in zip(h, t, d)]).numpy())
    return np.concatenate(out)


def train(make, reg, vsub, ckpt=None, extra=(None, None), seed=0):  # extra: (luc hoc, luc cham valid con)
    torch.manual_seed(seed)  # seed: khoi tao + thu tu xao
    m = make().to(DEVICE)
    opt = torch.optim.Adagrad(m.parameters(), lr=0.1)
    best, state, best_ep, start = -1, None, 0, 1
    if ckpt and os.path.exists(ckpt):  # hoc tiep: can ca trang thai Adagrad (tong binh phuong gradient), khong chi ho so
        c = torch.load(ckpt, map_location=DEVICE, weights_only=False)
        m.load_state_dict(c["state"]); opt.load_state_dict(c["opt"]); torch.set_rng_state(c["rng"].cpu())
        best, state, best_ep, start = c["best"], c["best_state"], c["best_ep"], c["ep"] + 1
        print(f"   hoc tiep {os.path.basename(ckpt)} tu vong {start} (tot nhat dang la vong {best_ep}: {best:.4f})", flush=True)
    for ep in range(start, EPOCHS + 1):
        t0 = time.time()
        for b in tri[torch.randperm(len(tri)).to(DEVICE)].split(BATCH):
            h, r, t = b.T
            s, q = m(h, r)
            add = extra[0](h, r, t) if extra[0] else 0
            add, phu = add if isinstance(add, tuple) else (add, 0)  # (diem cong, mat mat phu - vd thay 2 cua hoc_tin_cay.py)
            s = s + add
            n3 = m.n3(q, t) / len(b)  # N3 (Lacroix 2018)
            loss = torch.nn.functional.cross_entropy(s, t) + reg * n3 + phu
            opt.zero_grad(); loss.backward(); opt.step()
        mrr = metrics(ranks(m, vsub, extra=extra[1]))["MRR"]
        print(f"   reg {reg} vong {ep}: loss {loss.item():.3f} valid con MRR {mrr:.4f} ({time.time() - t0:.0f} s)", flush=True)
        if mrr > best:
            best, state, best_ep = mrr, {k: v.clone() for k, v in m.state_dict().items()}, ep
        if ckpt:
            torch.save({"ep": ep, "state": m.state_dict(), "opt": opt.state_dict(), "rng": torch.get_rng_state(),
                        "best": best, "best_state": state, "best_ep": best_ep}, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)  # ghi xong moi thay: bi ngat giua chung khong hong file cu
    m.load_state_dict(state)
    return m, best, best_ep


if __name__ == "__main__":
    vsub = part["valid"][np.random.default_rng(0).permutation(len(part["valid"]))[:1000]]  # 1000 canh = 2000 cau
    fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
    args = sys.argv[1:]
    kind = args.pop(0) if args and args[0] in MODELS else "cp"
    dim = int(args.pop(0)) if args and args[0].isdigit() else DIM
    regs = [float(x) for x in args] or [1e-2, 5e-2]
    print(kind, dim, regs, EPOCHS, "vong", DEVICE, flush=True)
    res = {reg: train(lambda: MODELS[kind](dim), reg, vsub, os.path.join(HERE, "ket_qua", f"ckpt_{kind}{dim}_reg{reg}{TAG}.pt")) for reg in regs}
    reg = max(res, key=lambda k: res[k][1])
    m, _, ep = res[reg]
    v, t = ranks(m, part["valid"]), ranks(m, part["test"])
    print(f"CHON {kind} {dim} reg {reg} vong {ep}{' (vong cuoi - con tang?)' if ep == EPOCHS else ''}: valid {fmt(v)} | test {fmt(t)}")
    np.savez(os.path.join(HERE, "ket_qua", f"hang_ho_so_{kind}{dim}{TAG}.npz"), valid=v, test=t)
    torch.save({"kind": kind, "dim": dim, "state": {k: v.cpu() for k, v in m.state_dict().items()}}, os.path.join(HERE, "ket_qua", f"ho_so_{kind}{dim}{TAG}.pt"))
    print("BioGraphFusion test: MRR 0.429  H@1 0.377  H@10 0.529")
