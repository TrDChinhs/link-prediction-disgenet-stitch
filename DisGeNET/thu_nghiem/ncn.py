"""
NCN 2 phia, ban gon chay CPU (Wang va cs. 2023, "Neural Common Neighbor"). Do thi 2 phia khong co hang xom chung,
nen thay bang cau noi do dai 3. Diem cap (benh d, gen g) = MLP([E_d * E_g, b, c]):
  b = tong qua g' in N(d), g' != g cua log1p(so benh khac d noi g' voi g) * E_g'   / can(1 + |N(d)|)
  c = tong qua d' in N(g), d' != d cua log1p(so gen khac g noi d' voi d) * E_d'   / can(1 + |N(g)|)
Hoc tren canh train cua the gioi dang chay (GIAU=k): softmax 1 duong + K am (lay theo can bac), ca 2 chieu. Canh dich
bi bo khoi do thi khi tinh cau noi (tru 1 so dem, bo nut dich khoi hang xom) nen khong ro ri. Luc hoc lay mau hang xom
(CAP phia nut hoi, CAP2 phia ung vien, bu he so cho khong lech); luc cham dung du hang xom.
Che do:
  rieng : hoc tren train, cham lai 500 ung vien vong 1 cua nua A valid moi 5 vong, chon so vong -> canh_moi_num.json;
          luu cot valid tu ban tot nhat -> ket_qua/dem_ncn_valid.npy
  cot   : hoc dung so vong da chon, luu cot (diem, log hang trong 500) -> ket_qua/dem_ncn_<TEN>.npy (GIAU=0: the gioi giau)
Chay (tu link_prediction): PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/ncn.py rieng
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import rankdata

import canh_moi as C
from dem_duong import part
from dem_gk import ranks
from ho_so import queries

warnings.filterwarnings("ignore", message=".*[Ss]parse")
torch.set_num_threads(int(os.environ.get("LUONG", 4)))  # may dang chay viec khac: it luong de khoi tranh nhau
X, R, ghi, fmt = C.X, C.R, C.ghi, C.fmt
Xt = X.T.tocsr()
nd, nc = X.shape
DIM, CAP, CAP2, K, LO, VONG = 64, 32, 8, 16, 512, 30


def gram(M):  # M (n x m) 0/1 -> so cot chung tung cap dong (n x n), int16 cho nhe RAM
    out = np.empty((M.shape[0], M.shape[0]), np.int16)
    for b in range(0, M.shape[0], 2048):
        k = (M[b:b + 2048] @ M.T).toarray()
        assert k.max() < 32767
        out[b:b + 2048] = k
    return out


Cd_np, Cg_np = gram(X), gram(Xt)  # benh-benh (so gen chung), gen-gen (so benh chung)
Cd, Cg = torch.from_numpy(Cd_np), torch.from_numpy(Cg_np)


def hang_xom(M, rng):  # (n x CAP) hang xom xao tron (bac > CAP: lay mau), -1 la o trong; kem bac
    deg = np.diff(M.indptr)
    out = np.full((M.shape[0], CAP), -1, np.int64)
    for i in np.flatnonzero(deg):
        nb = rng.permutation(M.indices[M.indptr[i]:M.indptr[i + 1]])[:CAP]
        out[i, :len(nb)] = nb
    return torch.from_numpy(out), torch.from_numpy(deg.astype(np.float32))


def cau(nb, deg, Cm, dich, la, E):
    """Tong cau noi -> (B, k2, DIM). nb (B, k1, cap): hang xom (da xao) cua dau mut nay (k1 = 1 hoac k2), deg (B, k1) bac;
    dich (B, k2): dau mut kia; la (B, k2): 1 neu cap la canh train (bo canh dich: moi so dem tru 1)."""
    sc = deg.clamp(min=1) / deg.clamp(1, nb.shape[-1])  # bu khi chi lay cap hang xom dau
    nb = nb.expand(-1, dich.shape[1], -1)
    w = Cm[nb.clamp(min=0), dich.unsqueeze(-1)].float() - la.unsqueeze(-1)
    m = (nb >= 0) & (nb != dich.unsqueeze(-1))
    w = torch.log1p(w.clamp(min=0)) * m
    B, k2, n = nb.shape  # tong co trong so = ma tran thua CSR x E: lan nguoc nhanh hon gom chi so ~8 lan
    W = torch.sparse_csr_tensor(torch.arange(0, B * k2 * n + 1, n), nb.clamp(min=0).reshape(-1), w.reshape(-1), (B * k2, len(E)))
    return (W @ E).view(B, k2, -1) * (sc / torch.sqrt(1 + m.sum(-1) * sc)).unsqueeze(-1)


class NCN(nn.Module):
    def __init__(s):
        super().__init__()
        s.Ed, s.Ec = nn.Parameter(torch.randn(nd, DIM) * 0.1), nn.Parameter(torch.randn(nc, DIM) * 0.1)
        s.mlp = nn.Sequential(nn.Linear(3 * DIM, DIM), nn.ReLU(), nn.Linear(DIM, 1))

    def forward(s, a, b, c):
        return s.mlp(torch.cat([a, b, c], -1)).squeeze(-1)


def hoc(so_vong, moi=None):
    """Hoc so_vong vong; moi `moi` vong (hoac cuoi cung) tra ve (vong, mo hinh)."""
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    mo = NCN()
    opt = torch.optim.Adam(mo.parameters(), lr=2e-3)
    co = X.tocoo()
    ed, ec = torch.from_numpy(co.row.astype(np.int64)), torch.from_numpy(co.col.astype(np.int64))
    canh = torch.zeros(nd, nc, dtype=torch.bool)
    canh[ed, ec] = True
    pd_, pc_ = torch.from_numpy(np.sqrt(C.deg_d)), torch.from_numpy(np.sqrt(C.deg_c))  # am: theo can bac
    ce = nn.CrossEntropyLoss()
    la = torch.zeros(1, K + 1)
    la[0, 0] = 1
    for vong in range(1, so_vong + 1):
        t0, tong = time.time(), 0.0
        NBd, Dd = hang_xom(X, rng)
        NBc, Dc = hang_xom(Xt, rng)
        perm = torch.from_numpy(rng.permutation(len(ed)))
        for b in range(0, len(ed), LO):
            i = perm[b:b + LO]
            d, g, B = ed[i], ec[i], len(i)
            gs = torch.cat([g[:, None], torch.multinomial(pc_, B * K, True).view(B, K)], 1)  # chieu 0: hoi benh
            ds = torch.cat([d[:, None], torch.multinomial(pd_, B * K, True).view(B, K)], 1)  # chieu 1: hoi gen
            dd, gg = d[:, None].expand(B, K + 1), g[:, None].expand(B, K + 1)
            l0 = mo(mo.Ed[d][:, None] * mo.Ec[gs],
                    cau(NBd[d][:, None], Dd[d][:, None], Cg, gs, la, mo.Ec),
                    cau(NBc[gs][..., :CAP2], Dc[gs], Cd, dd, la, mo.Ed))
            l1 = mo(mo.Ed[ds] * mo.Ec[g][:, None],
                    cau(NBd[ds][..., :CAP2], Dd[ds], Cg, gg, la, mo.Ec),
                    cau(NBc[g][:, None], Dc[g][:, None], Cd, ds, la, mo.Ed))
            am0, am1 = canh[d[:, None], gs], canh[ds, g[:, None]]  # am trung canh train
            am0[:, 0] = am1[:, 0] = False
            y = torch.zeros(B, dtype=torch.long)
            loss = ce(l0.masked_fill(am0, -1e9), y) + ce(l1.masked_fill(am1, -1e9), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tong += loss.item() * B
        print(f"vong {vong}: loss {tong / len(ed):.4f}, {time.time() - t0:.0f} s", flush=True)
        if (moi and vong % moi == 0) or vong == so_vong:
            yield vong, mo


@torch.no_grad()
def diem_cap(mo, Ed, Ec, h, huong, W):
    """Diem (nut hoi h, moi ung vien trong W), du hang xom. huong 0: hoi benh, ung vien gen; 1: nguoc lai."""
    out = np.full(len(W), np.nan, np.float32)
    if huong == 0:
        u, v = C.id_d[h], C.id_c[W]
        ok = v >= 0
        v = v[ok]
        nb = X.indices[X.indptr[u]:X.indptr[u + 1]]
        b = np.log1p(Cg_np[np.ix_(nb, v)].astype(np.float32)).T @ Ec[nb] / np.sqrt(1 + len(nb))
        M = Xt[v]
        M.data = np.log1p(Cd_np[M.indices, u].astype(np.float32))
        c = (M @ Ed) / np.sqrt(1 + C.deg_c[v])[:, None]
        a = Ed[u] * Ec[v]
    else:
        u, v = C.id_c[h], C.id_d[W]
        ok = v >= 0
        v = v[ok]
        nb = Xt.indices[Xt.indptr[u]:Xt.indptr[u + 1]]
        c = np.log1p(Cd_np[np.ix_(nb, v)].astype(np.float32)).T @ Ed[nb] / np.sqrt(1 + len(nb))
        M = X[v]
        M.data = np.log1p(Cg_np[M.indices, u].astype(np.float32))
        b = (M @ Ec) / np.sqrt(1 + C.deg_d[v])[:, None]
        a = Ed[v] * Ec[u]
    out[ok] = mo(*(torch.from_numpy(np.ascontiguousarray(x, np.float32)) for x in (a, b, c))).numpy()
    return out


@torch.no_grad()
def cham(mo, q, I):
    """Diem 500 ung vien moi cau. Cac cau cung nut hoi + huong cham chung tren hop ung vien (do lap lai o nut hub)."""
    Ed, Ec = mo.Ed.detach().numpy(), mo.Ec.detach().numpy()
    out = np.empty(I.shape, np.float32)
    key = q[:, 0].astype(np.int64) * 2 + q[:, 2]
    o = np.argsort(key, kind="stable")
    for grp in np.split(o, np.flatnonzero(np.diff(key[o])) + 1):
        W, inv = np.unique(I[grp], return_inverse=True)
        out[grp] = diem_cap(mo, Ed, Ec, q[grp[0], 0], q[grp[0], 2], W)[inv.reshape(len(grp), -1)]
    out[np.isnan(out)] = np.nanmin(out) - 1  # ung vien khac loai
    return out


def luu(s, ten):
    F = np.empty(s.shape + (2,), np.float32)
    F[:, :, 0], F[:, :, 1] = s, np.log1p(rankdata(-s, "average", axis=1))
    np.save(R + f"dem_ncn_{ten}.npy", F)


def rieng():
    v = np.load(R + "dem_top_valid.npz")
    I, lab, r1 = v["I"], v["lab"], v["r1"]
    q = queries(part["valid"])
    A = np.random.default_rng(0).random(len(q)) < 0.5
    ghi(f"== ncn mot minh (cham lai 500 ung vien), nua A {A.sum()} cau | vong 1 {fmt(r1[A])} | {nd} x {nc} nut, {X.nnz} canh")
    tot, t0 = (-1, None, None), time.time()
    for vong, mo in hoc(VONG, 5):
        s = cham(mo, q[A], I[A])
        r = ranks(s, lab[A], r1[A])
        ghi(f"  ncn vong {vong}: {fmt(r)} | tot hon vong 1 o {(r < r1[A]).mean():.3f} so cau | "
            f"gop tot nhat (oracle) voi vong 1 {(1 / np.minimum(r, r1[A])).mean():.4f} ({time.time() - t0:.0f} s)")
        if (1 / r).mean() > tot[0]:
            tot = ((1 / r).mean(), vong, {k: x.clone() for k, x in mo.state_dict().items()})
    num = C.doc_num()
    num.setdefault(C.BO, {})["ncn"] = tot[1]
    json.dump(num, open(C.NUM, "w"), indent=1)
    mo = NCN()
    mo.load_state_dict(tot[2])
    luu(cham(mo, q, I), "valid")
    ghi(f"  CHON ncn {tot[1]} vong, luu cot valid ({time.time() - t0:.0f} s)")


def cot():
    I = np.load(R + f"dem_top_{C.TEN}.npz")["I"]
    q = queries(part[C.KHOA])
    assert len(q) == len(I)
    t0, vong = time.time(), C.doc_num()[C.BO]["ncn"]
    _, mo = next(hoc(vong))
    luu(cham(mo, q, I), C.TEN)
    ghi(f"cot ncn {C.TEN}: {vong} vong, {time.time() - t0:.0f} s")


def tu_kiem():
    E = torch.randn(nc, DIM)
    d = int(np.argmax(C.deg_d))
    nb = X.indices[X.indptr[d]:X.indptr[d + 1]][:CAP]
    nbt = torch.from_numpy(np.pad(nb, (0, CAP - len(nb)), constant_values=-1)).view(1, 1, CAP).long()
    dg = torch.tensor([[float(len(nb))]])  # bac = so hang xom dua vao: khong bu
    # cap khong phai canh: tong tay
    g = int(np.flatnonzero((C.deg_c > 0) & (X[d].toarray().ravel() == 0))[0])
    t = cau(nbt, dg, Cg, torch.tensor([[g]]), torch.zeros(1, 1), E)
    tay = (np.log1p(Cg_np[nb, g].astype(np.float32))[:, None] * E[nb].numpy()).sum(0) / np.sqrt(1 + len(nb))
    assert np.allclose(t[0, 0].numpy(), tay, atol=1e-4), "cau noi sai"
    # canh train (la = 1): so dem giam 1 va nut dich bi bo
    g2 = int(nb[0])
    t2 = cau(nbt, dg, Cg, torch.tensor([[g2]]), torch.ones(1, 1), E)
    o = nb[nb != g2]
    tay2 = (np.log1p(np.maximum(Cg_np[o, g2] - 1, 0).astype(np.float32))[:, None] * E[o].numpy()).sum(0) / np.sqrt(1 + len(o))
    assert np.allclose(t2[0, 0].numpy(), tay2, atol=1e-4), "bo canh dich sai"
    # cham theo nhom = cham tung cau
    mo = NCN()
    v = np.load(R + "dem_top_valid.npz")
    q, I = queries(part["valid"])[:40], v["I"][:40]
    Ed, Ec = mo.Ed.detach().numpy(), mo.Ec.detach().numpy()
    tung = np.stack([diem_cap(mo, Ed, Ec, q[i, 0], q[i, 2], I[i]) for i in range(len(q))])
    assert np.allclose(np.nan_to_num(tung, nan=-99), np.where(np.isnan(tung), -99, cham(mo, q, I)), atol=1e-5), "cham nhom sai"


if __name__ == "__main__":
    tu_kiem()
    {"rieng": rieng, "cot": cot}[sys.argv[1]]()
