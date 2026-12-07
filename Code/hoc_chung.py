"""
Hoc ho so ComplEx CUNG phieu cau (bat_ngo.py, bo num do_num.py): luc hoc diem = ho so + W_PHIEU * log(phieu + 1e-6).
Phieu cau giu co dinh, chi ho so duoc chinh -> ho so don suc vao cho phieu cau doan sai (gen khong co cau, gen noi tieng...).
Tron sau nhu tron_bat_ngo.py thi ho so hoc lai ca phan phieu cau da biet; hoc chung thi khong.

Chong lo dap an: canh benh-gen cua train chia K phan (theo bam cap benh-gen). Cau hoi tu canh o phan k chi duoc
phieu cau dung do thi K-1 phan con lai (khong co chinh canh do). Canh facts (hoa chat-gen, benh-thuoc): khong co phieu.
Luc cham valid/test: phieu cau dung du do thi train (nhu tron_bat_ngo.py).

Chay:  python Code/hoc_chung.py [dim] [reg] [w] [seed]   (mac dinh 256 0.2 1 0; VONG = so vong, nhu ho_so.py; nen chay GPU)
       -> ket_qua/ho_so_chung<dim>.pt; roi: python Code/tron_bat_ngo.py 0.75 0.65 1 0.65 ho_so_chung<dim>.pt
"""

import os
import sys

import numpy as np
import scipy.sparse as sp
import torch

import bat_ngo as B
import ho_so as H
from dem_duong import N, TAG, metrics, part
from truy_vet import HERE

CFG = (0.75, 0.65, 1, 0.65)  # alpha beta dem gamma (do_num.py)
K = 10
DR = 0  # quan he can du doan (ho_so.REL)


def weights_for(M, alpha, beta, dem, gamma):
    """Nhu bat_ngo.weights nhung tren do thi M bat ky (bat_ngo.weights co dinh do thi train day du)."""
    deg = np.asarray(M.sum(1)).ravel()
    n_side = np.bincount(B.side[deg[:N] > 0], minlength=2)
    C = (M @ M).tocsr(); C.sort_indices()
    Cg = (M @ sp.diags(np.maximum(deg, 1.0) ** -gamma) @ M).tocsr(); Cg.sort_indices()
    assert np.array_equal(C.indices, Cg.indices)
    C = C.tocoo()
    r, c = C.row, C.col
    n = n_side[1 - B.side[r]]
    E = n * ((deg[r] - 1) / n) ** alpha * (deg[c] / n) ** beta
    return sp.csr_matrix((Cg.data * C.data.sum() / Cg.data.sum() / np.maximum(E + dem, 1e-9), (r, c)), shape=C.shape)


def fold(d, g):  # phan cua cap benh-gen (ca 2 chieu hoi cung phan)
    return (d * 7919 + g * 104729) % K


def graph(e):
    M = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(N, N)).tocsr()
    return ((M + M.T) > 0).astype(np.float64).tocsr()


tr = part["train"]
tf = fold(tr[:, 0], tr[:, 1])
GRAPHS = [graph(tr[tf != k]) for k in range(K)]


def to_torch(W):  # W.T dang CSR tren DEVICE: nhan thua x day tren GPU nhanh hon scipy tren CPU nhieu
    t = W.T.tocsr().astype(np.float32)
    return torch.sparse_csr_tensor(torch.as_tensor(t.indptr, dtype=torch.int64), torch.as_tensor(t.indices, dtype=torch.int64),
                                   torch.as_tensor(t.data), size=t.shape, device=H.DEVICE)


def log_phieu(M, WT, h):
    x = torch.as_tensor(M[h].toarray(), dtype=torch.float32, device=H.DEVICE)
    v = torch.sparse.mm(WT, x.T).T[:, :N]
    return torch.log(v / (v.sum(1, keepdim=True) + 1e-12) + 1e-6)


def make_extra(w):
    Ws = [to_torch(weights_for(M, *CFG)) for M in GRAPHS]
    W_full = to_torch(B.weights(*CFG))

    def on_train(h, r, t):
        h, r, t = h.cpu().numpy(), r.cpu().numpy(), t.cpu().numpy()
        out = torch.zeros(len(h), N, device=H.DEVICE)
        dg = (r == DR) | (r == DR + H.NR)
        d, g = np.where(r == DR, h, t), np.where(r == DR, t, h)
        f = fold(d, g)
        for k in np.unique(f[dg]):
            rows = np.flatnonzero(dg & (f == k))
            out[rows] = w * log_phieu(GRAPHS[k], Ws[k], h[rows])
        return out

    def on_eval(h, r, t):  # chi goi tu H.ranks: moi cau hoi deu la benh-gen
        return w * log_phieu(B.M, W_full, h.cpu().numpy())

    return on_train, on_eval, Ws, W_full


if __name__ == "__main__":
    dim = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    reg = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
    w = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    on_train, on_eval, Ws, W_full = make_extra(w)
    # tu kiem tra: (1) ham tinh lai = bat_ngo tren do thi day du; (2) phan k khong chua canh cua phan k
    Wf = B.weights(*CFG)
    assert (abs(weights_for(B.M, *CFG) - Wf) > 1e-9 * abs(Wf).max()).nnz == 0
    h0 = tr[:50, 0]  # phieu tren GPU = scipy
    v = np.asarray((B.M[h0] @ Wf)[:, :N].todense())
    assert torch.allclose(log_phieu(B.M, W_full, h0).cpu(), torch.as_tensor(np.log(v / (v.sum(1, keepdims=True) + 1e-12) + 1e-6), dtype=torch.float32), atol=1e-3)
    for k in range(K):
        e = tr[tf == k][:200]
        assert GRAPHS[k][e[:, 0], e[:, 1]].sum() == 0 and GRAPHS[k][e[:, 1], e[:, 0]].sum() == 0
    g = part["giau"]  # phan giau (dem_duong.GIAU) khong co trong do thi phieu nao
    assert all(G[g[:, 0], g[:, 1]].sum() == 0 for G in GRAPHS + [B.M])
    print(f"hoc chung{TAG}: complex {dim} reg {reg} w {w} seed {seed}, {K} phan, {H.EPOCHS} vong, {H.DEVICE}", flush=True)
    vsub = part["valid"][np.random.default_rng(0).permutation(len(part["valid"]))[:1000]]  # nhu ho_so.py
    ckpt = os.path.join(HERE, "ket_qua", f"ckpt_chung{dim}_reg{reg}_w{w}" + (f"_s{seed}" if seed else "") + TAG + ".pt")  # seed khac -> ckpt khac (khong hoc tiep nham)
    m, best, ep = H.train(lambda: H.ComplEx(dim), reg, vsub, ckpt, (on_train, on_eval), seed)
    fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
    print(f"CHON hoc chung complex {dim} reg {reg} w {w} seed {seed} vong {ep}: ho so + phieu (w {w}) du valid {fmt(H.ranks(m, part['valid'], extra=on_eval))}")
    torch.save({"kind": "complex", "dim": dim, "state": {k: v.cpu() for k, v in m.state_dict().items()}},
               os.path.join(HERE, "ket_qua", f"ho_so_chung{dim}{TAG}.pt"))
    print("moc: tron sau (complex 256 + phieu, log 1) valid 0.3157 test 0.3079 | test cham bang tron_bat_ngo.py")
