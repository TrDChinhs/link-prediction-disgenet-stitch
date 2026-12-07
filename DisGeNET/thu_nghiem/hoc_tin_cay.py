"""
Cach B (huong 3): do tin cay cua cau dau tien a (nut hoi h -> a -> b -> ung vien t) tinh tu HO SO va doi theo cau hoi.
  phieu(h, t) = sum_a M[h,a] * exp(phi(h, a)) * W[a,t]        W = phieu cau cu (num 0.75/0.65/1/0.65), giu co dinh
  phi(h, a)   = b_a + Re<E_h * R_tc[chieu], lien_hop(E_a)>      E = ho so ComplEx dang hoc chung
  - b_a: phan rieng tung nut (nhu cach A, tin_cay.py)
  - phan ho so: nut co ho so giong nhau -> tin cay gan nhau (nut it canh muon kinh nghiem nut giong no),
    va doi theo nut hoi h (cung cau a co the tot cho cau hoi nay, kem cho cau hoi khac).
  R_tc = 0, b = 0 luc dau -> tin cay 1 = dung hoc_chung.py.
HAI THAY (ban 1 cho tin cay hoc tu CE tong -> valid con tut 0.282 -> 0.260 qua 17 vong):
  thay 1 = hoc_chung.py: CE(ho so + w * log phieu tin cay) chi day HO SO (tin cay coi la hang so).
  thay 2: CE(SAC * log phieu tin cay) chi day TIN CAY (ho so coi la hang so), bo dap an train khac, keo b ve 0 bang MU.
  SAC 3: tin_cay.py (cach A) sac 1 hai, sac 3 phieu mot minh 0.2680 -> 0.2778, ghep o nho 0.3438 -> 0.3447; sac 10 hai.
Chong lo dap an bang K phan nhu hoc_chung.py.

Chay:  PYTHONPATH=Code python DisGeNET/thu_nghiem/hoc_tin_cay.py [dim] [reg] [w] [seed]   (mac dinh 256 0.2 2 0; VONG = so vong; can GPU)
       -> ket_qua/ho_so_tin_cay2<dim>.pt (doc lai: import hoc_tin_cay; ho_so.load(...))
moc: hoc_chung.py 256 0.2 2 (cung cau hinh, khong tin cay) -> du valid MRR 0.3207 H@1 0.2577 H@10 0.4433
"""

import os
import sys

import numpy as np
import scipy.sparse as sp
import torch

import bat_ngo as B
import ho_so as H
from dem_duong import N, metrics, part
from hoc_chung import CFG, DR, GRAPHS, K, fold, log_phieu, tf, to_torch, tr, weights_for
from truy_vet import HERE

SAC, MU = 3.0, 30.0
NQ = 2 * len(tr)  # so cau train (2 chieu), nhu tin_cay.py: keo MU / NQ moi lo


class TinCay(H.ComplEx):
    def __init__(self, dim):
        super().__init__(dim)
        self.R_tc = torch.nn.Parameter(torch.zeros(2, 2 * dim))  # 1 vector / chieu hoi (0 benh -> gen, 1 gen -> benh)
        self.b = torch.nn.Parameter(torch.zeros(N))

    def phi(self, h, d):  # B x N: log do tin cay cua moi cau a cho tung cau hoi; ho so detach: chi thay 1 day ho so
        E = self.E.weight.detach()
        (hr, hi), (rr, ri) = E[h].chunk(2, -1), self.R_tc[d].chunk(2, -1)
        q = torch.cat([hr * rr - hi * ri, hr * ri + hi * rr], -1)
        return q @ E.T + self.b


H.MODELS["tin_cay"] = TinCay


class Nhan(torch.autograd.Function):  # x @ W: xuoi dung W.T (CSR), nguoc dung W (CSR) -> khong phai chuyen vi ma tran thua moi lo
    @staticmethod
    def forward(ctx, x, WT, Wn):
        ctx.Wn = Wn
        return torch.sparse.mm(WT, x.T).T

    @staticmethod
    def backward(ctx, g):
        return torch.sparse.mm(ctx.Wn, g.T.contiguous()).T, None, None


def log_phieu_tc(m, M, WT, Wn, h, d):
    x = torch.as_tensor(M[h].toarray(), dtype=torch.float32, device=H.DEVICE)
    v = Nhan.apply(x * torch.exp(m.phi(torch.as_tensor(h, device=H.DEVICE), torch.as_tensor(d, device=H.DEVICE))), WT, Wn)
    return torch.log(v / (v.sum(1, keepdim=True) + 1e-12) + 1e-6)


def make_extra(w, box):  # box["m"]: mo hinh dang hoc (H.train tu tao mo hinh, on_train can doc tham so cua no)
    Ws = []
    for M in GRAPHS:
        Wk = weights_for(M, *CFG)
        Ws.append((to_torch(Wk), to_torch(Wk.T)))
    Wf = B.weights(*CFG)
    W_full = (to_torch(Wf), to_torch(Wf.T))

    def on_train(h, r, t):
        h, r, t = h.cpu().numpy(), r.cpu().numpy(), t.cpu().numpy()
        out = torch.zeros(len(h), N, device=H.DEVICE)
        phu = MU / NQ * (box["m"].b ** 2).sum()
        dg = (r == DR) | (r == DR + H.NR)
        d, g = np.where(r == DR, h, t), np.where(r == DR, t, h)
        f = fold(d, g)
        for k in np.unique(f[dg]):
            rows = np.flatnonzero(dg & (f == k))
            lp = log_phieu_tc(box["m"], GRAPHS[k], *Ws[k], h[rows], (r[rows] != DR).astype(int))
            out[rows] = w * lp.detach()  # thay 1
            other = torch.as_tensor(B.M[h[rows]].toarray() > 0, device=H.DEVICE)  # dap an train khac cua nut hoi (B.M = do thi train)
            other[np.arange(len(rows)), t[rows]] = False
            tt = torch.as_tensor(t[rows], device=H.DEVICE)
            phu = phu + torch.nn.functional.cross_entropy((SAC * lp).masked_fill(other, -float("inf")), tt, reduction="sum") / len(h)  # thay 2
        return out, phu

    def on_eval(h, r, t):  # chi goi tu H.ranks: moi cau hoi deu la benh-gen, r = chieu * NR
        return w * log_phieu_tc(box["m"], B.M, *W_full, h.cpu().numpy(), (r.cpu().numpy() >= H.NR).astype(int))

    return on_train, on_eval, W_full


if __name__ == "__main__":
    dim = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    reg = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
    w = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    box = {}
    on_train, on_eval, W_full = make_extra(w, box)
    # tu kiem tra: (1) dao ham cua Nhan dung (so thuc kep, ma tran nho); (2) tin cay 1 luc dau = phieu cau cu; (3) phan k khong chua canh cua phan k
    Ws_ = sp.random(30, 30, 0.2, random_state=0, format="csr")
    as64 = lambda A: torch.sparse_csr_tensor(torch.as_tensor(A.indptr), torch.as_tensor(A.indices), torch.as_tensor(A.data), size=A.shape)
    assert torch.autograd.gradcheck(lambda x: Nhan.apply(x, as64(Ws_.T.tocsr()), as64(Ws_)), torch.randn(4, 30, dtype=torch.float64, requires_grad=True))
    box["m"] = TinCay(dim).to(H.DEVICE)
    h0 = tr[:50, 0]
    with torch.no_grad():
        assert torch.allclose(log_phieu_tc(box["m"], B.M, *W_full, h0, np.zeros(50, int)), log_phieu(B.M, W_full[0], h0), atol=1e-4)
    for k in range(K):
        e = tr[tf == k][:200]
        assert GRAPHS[k][e[:, 0], e[:, 1]].sum() == 0 and GRAPHS[k][e[:, 1], e[:, 0]].sum() == 0
    print(f"hoc tin cay (hai thay, sac {SAC:g}, keo {MU:g}): complex {dim} reg {reg} w {w} seed {seed}, {K} phan, {H.EPOCHS} vong, {H.DEVICE}", flush=True)
    vsub = part["valid"][np.random.default_rng(0).permutation(len(part["valid"]))[:1000]]  # nhu ho_so.py / hoc_chung.py

    def make():
        box["m"] = TinCay(dim)
        return box["m"]

    ckpt = os.path.join(HERE, "ket_qua", f"ckpt_tincay2_{dim}_reg{reg}_w{w}" + (f"_s{seed}" if seed else "") + ".pt")
    m, best, ep = H.train(make, reg, vsub, ckpt, (on_train, on_eval), seed)
    box["m"] = m
    fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
    print(f"CHON hoc tin cay complex {dim} reg {reg} w {w} seed {seed} vong {ep}: ho so + phieu tin cay (w {w}) du valid {fmt(H.ranks(m, part['valid'], extra=on_eval))}")
    with torch.no_grad():  # tin cay hoc duoc lech khoi 1 bao nhieu
        hv = part["valid"][:500, 0]
        ph = m.phi(torch.as_tensor(hv, device=H.DEVICE), torch.zeros(500, dtype=torch.int64, device=H.DEVICE))
        ph = ph[torch.as_tensor(B.M[hv].toarray() > 0, device=H.DEVICE)]  # chi cac cau a that su noi voi nut hoi
        b = m.b.detach()
        print(f"tin cay exp(phi) tren cau that (500 cau valid): 5% {ph.quantile(0.05).exp():.2f} trung vi {ph.median().exp():.2f} "
              f"95% {ph.quantile(0.95).exp():.2f} | phan rieng exp(b): min {b.min().exp():.2f} max {b.max().exp():.2f}")
    torch.save({"kind": "tin_cay", "dim": dim, "state": {k: v.cpu() for k, v in m.state_dict().items()}},
               os.path.join(HERE, "ket_qua", f"ho_so_tin_cay2{dim}.pt"))
    print("moc: hoc_chung 256 reg 0.2 w 2 (khong tin cay) du valid MRR 0.3207 H@1 0.2577 H@10 0.4433")
