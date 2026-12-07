"""
Hoc ho so CUNG phieu theo do giong (giong.py): luc hoc diem = ho so + w x log(phieu), moi duong hoi -> a -> b -> t nhan exp(p x cos(hoi, b)).
Khac hoc_chung.py: cos tinh tu chinh ho so dang hoc va dao ham chay qua no, nen ho so hoc luon viec "ai giong ai" cho phieu.
Tinh nhanh: 1 / (E(a,t) + dem) chi phu thuoc so canh cua a va t -> xap xi hang thap (SVD) f(a) x g(t), moi lo chi con nhan voi do thi M (it canh)
thay vi ma tran W rat day. Xap xi chi dung luc hoc; cham cuoi dung phieu chinh xac (giong.phieu).
Chong lo dap an nhu hoc_chung.py: canh o phan k chi duoc phieu tu do thi K-1 phan con lai. Num (num_hoc: canh giau, tu trung lap) co dinh. Khong cham test.

Chay (tu link_prediction):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/hoc_giong.py kiem    (kiem tra xap xi, do toc do)
                            ... hoc_giong.py hoc   (VONG = so vong, nen chay GPU) -> ket_qua/ho_so_giong256.pt
                            ... hoc_giong.py cham  (so voi ho so cu tren nua B valid)
"""

import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch

import bat_ngo as B
import ho_so as H
from dem_duong import N, TAG, known, metrics, part
from hoc_chung import DR, GRAPHS, fold, tf, tr
from truy_vet import HERE

DIM, REG, P, BAC = 256, 0.2, 2, int(os.environ.get("BAC", 4))
alpha, beta, dem, gamma, c, w0 = json.load(open(os.path.join(HERE, "ket_qua", "num_hoc_giau.json")))["trung lap"]["x"]
W = w0 * 1.5  # nhu giong.py: phieu da loc dang tin hon
TEP = f"ho_so_giong{DIM}{TAG}.pt"


def thua(G):
    G = G.tocoo()
    return torch.sparse_coo_tensor(np.vstack([G.row, G.col]), G.data, G.shape, dtype=torch.float32, device=H.DEVICE).coalesce()


class Do_thi:  # f, g: 1 / (E + dem) ~ tong_r f_r(a) g_r(t), a va t cung phia
    def __init__(self, G):
        deg = np.asarray(G.sum(1)).ravel()
        n_side = np.bincount(B.side[deg[:N] > 0], minlength=2)
        f, g = np.zeros((N, BAC)), np.zeros((N, BAC))
        for phia in (0, 1):
            nut = np.flatnonzero((B.side == phia) & (deg[:N] > 0))
            u, vi_tri = np.unique(deg[nut], return_inverse=True)
            n = n_side[1 - phia]
            F = 1 / np.maximum(n * ((u[:, None] - 1) / n) ** alpha * (u[None, :] / n) ** beta + dem, 1e-9)
            U, S, Vt = np.linalg.svd(F)
            r = min(BAC, len(S))
            f[nut, :r], g[nut, :r] = (U[:, :r] * S[:r] ** 0.5)[vi_tri], (Vt.T[:, :r] * S[:r] ** 0.5)[vi_tri]
        d = np.maximum(deg[:N], 1.0) ** -gamma
        tong_c, tong_cg = (G @ G).sum(), (G @ sp.diags(np.maximum(deg, 1.0) ** -gamma) @ G).sum()
        self.G, self.M, self.K = G, thua(G), float(tong_c / tong_cg)
        self.d, self.f, self.g = (torch.as_tensor(x, dtype=torch.float32, device=H.DEVICE) for x in (d, f, g))


def phieu_lo(D, h, En):  # h: tensor B cau; tra ve log ti phan phieu, B x N
    X = torch.as_tensor(D.G[h.cpu().numpy()].toarray(), dtype=torch.float32, device=H.DEVICE)
    S = torch.exp(P * En[h] @ En.T)
    with torch.no_grad():
        Y = [torch.sparse.mm(D.M, (X * D.f[:, r]).T).T for r in range(BAC)]  # Y[B, b] = tong_a M[h,a] f(a) M[a,b]
        den = torch.sparse.mm(D.M, X.T).T > 0  # cac b di toi duoc
    so = den.sum(1, keepdim=True)
    S = S / torch.where(so > 0, (S * den).sum(1, keepdim=True) / so.clamp(min=1), torch.ones_like(so, dtype=S.dtype))  # giu co cua phieu so voi dem; nut hoi tach roi khong co b nao
    S = S.clone()
    S[torch.arange(len(h)), h] = 1  # nhu giong.phieu
    v = sum(torch.sparse.mm(D.M, (Y[r] * D.d * S).T).T * D.g[:, r] for r in range(BAC))
    v = (v * D.K).clamp(min=0)  # xap xi co the ra am rat nho
    return torch.log(v / (v.sum(1, keepdim=True) + 1e-12) + 1e-6)


def tao_extra(m):
    Ds = [Do_thi(G) for G in GRAPHS]
    D_full = Do_thi(B.M)
    en = lambda: torch.nn.functional.normalize(m.E.weight, dim=1)

    def on_train(h, r, t):
        hn, rn, tn = h.cpu().numpy(), r.cpu().numpy(), t.cpu().numpy()
        out = torch.zeros(len(hn), N, device=H.DEVICE)
        dg = (rn == DR) | (rn == DR + H.NR)
        f = fold(np.where(rn == DR, hn, tn), np.where(rn == DR, tn, hn))
        En = en()
        for k in np.unique(f[dg]):
            rows = torch.as_tensor(np.flatnonzero(dg & (f == k)), device=H.DEVICE)
            out[rows] = W * phieu_lo(Ds[k], h[rows], En)
        return out

    def on_eval(h, r, t):
        return W * phieu_lo(D_full, h, en())

    return on_train, on_eval, D_full


def kiem():
    import giong as Gi
    m = H.ComplEx(DIM)
    m.load_state_dict(torch.load(os.path.join(HERE, "ket_qua_gon", f"ho_so_chung256_reg0.2_w1.0_s0{TAG}.pt"), map_location="cpu")["state"])
    m = m.to(H.DEVICE)
    on_train, on_eval, D_full = tao_extra(m)
    En = torch.nn.functional.normalize(m.E.weight.double(), dim=1).detach().cpu().numpy()
    h = H.queries(part["valid"])[np.random.default_rng(0).permutation(52328)[:300], 0]
    that = np.stack([Gi.phieu(x, P, En) for x in h])
    that /= that.sum(1, keepdims=True) + 1e-12
    with torch.no_grad():
        gan = phieu_lo(D_full, torch.as_tensor(h, device=H.DEVICE), torch.nn.functional.normalize(m.E.weight, dim=1)).exp().cpu().numpy() - 1e-6
    print(f"bac {BAC}: sai lech tuyet doi tong tren moi cau (0-2) trung vi {np.median(abs(that - gan).sum(1)):.4f}, p95 {np.percentile(abs(that - gan).sum(1), 95):.4f}", flush=True)
    top = lambda a: np.argsort(-a, axis=1)[:, :50]
    print(f"top 50 trung nhau: {np.mean([len(set(a) & set(b)) / 50 for a, b in zip(top(that), top(gan))]):.3f}", flush=True)
    # dao ham chay toi ho so, va khong cau nao thay chinh canh dang hoi
    t0 = time.time()
    so = 0
    for b in H.tri[torch.randperm(len(H.tri)).to(H.DEVICE)].split(H.BATCH)[:3]:
        a, r, t = b.T
        s, q = m(a, r)
        loss = torch.nn.functional.cross_entropy(s + on_train(a, r, t), t) + REG * m.n3(q, t) / len(b)
        m.zero_grad()
        loss.backward()
        so += 1
    print(f"toc do: {(time.time() - t0) / so:.1f} s / lo, {(time.time() - t0) / so * len(H.tri) / H.BATCH / 60:.1f} phut / vong ({H.DEVICE}), dao ham ho so {m.E.weight.grad.norm():.4f}", flush=True)
    g = part["giau"]
    assert all(G[g[:, 0], g[:, 1]].sum() == 0 for G in GRAPHS + [B.M])
    for k in range(len(GRAPHS)):
        e = tr[tf == k][:200]
        assert GRAPHS[k][e[:, 0], e[:, 1]].sum() == 0 and GRAPHS[k][e[:, 1], e[:, 0]].sum() == 0
    print("kiem tra chong lo dap an: dat", flush=True)


def hoc():
    vsub = part["valid"][np.random.default_rng(0).permutation(len(part["valid"]))[:1000]]  # nhu ho_so.py
    ckpt = os.path.join(HERE, "ket_qua", f"ckpt_giong{DIM}{TAG}.pt")
    giu = {}

    def tao():
        giu["m"] = H.ComplEx(DIM)
        return giu["m"]

    # tao extra sau khi co mo hinh: extra doc m.E qua giu de train() tu tao m
    class Tre:
        def __call__(self, *a):
            if "x" not in giu:
                giu["x"] = tao_extra(giu["m"])
            return giu["x"][self.i](*a)

    tr_, ev_ = Tre(), Tre()
    tr_.i, ev_.i = 0, 1
    print(f"hoc giong{TAG}: complex {DIM} reg {REG} p {P} w {W:.2f} bac {BAC}, {H.EPOCHS} vong, {H.DEVICE}", flush=True)
    m, best, ep = H.train(tao, REG, vsub, ckpt, (tr_, ev_), 0)
    print(f"CHON vong {ep}: valid con {best:.4f}", flush=True)
    torch.save({"kind": "complex", "dim": DIM, "state": {k: v.cpu() for k, v in m.state_dict().items()}}, os.path.join(HERE, "ket_qua", TEP))


def cham():  # phieu chinh xac, p va w co dinh nhu giong.py; chi nua B valid
    import giong as Gi
    from num_hoc import Bo, fmt, nua_A
    q = H.queries(part["valid"])
    q = q[~nua_A(q)]

    def chay(ten):
        bo = Bo(q, ten)
        En = torch.nn.functional.normalize(bo.m.E.weight.double(), dim=1).detach().numpy()
        return Gi.hang(bo, Gi.bo_phieu(bo, P, En)[0], W)

    cu = chay(f"../ket_qua_gon/ho_so_chung256_reg0.2_w1.0_s0{TAG}.pt")
    print(f"ho so cu: {fmt(cu)}", flush=True)
    if os.path.exists(os.path.join(HERE, "ket_qua_giong", TEP)):
        moi = chay(f"../ket_qua_giong/{TEP}")
        diff = 1 / moi - 1 / cu
        lo, hi = np.percentile([np.random.default_rng(i).choice(diff, len(diff)).mean() for i in range(1000)], [2.5, 97.5])
        print(f"ho so moi: {fmt(moi)} | hieu {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)


if __name__ == "__main__":
    {"kiem": kiem, "hoc": hoc, "cham": cham}[sys.argv[1]]()
