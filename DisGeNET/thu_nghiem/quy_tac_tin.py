"""
Do tin tuong cua moi node, tinh bang mot quy tac chung nho: tin(node) = sigmoid(mang nho(log so canh, ho so nen 16 so)), 0 den 1.
Phieu moi: moi duong h -> a -> b -> t nhan them tin(a) x tin(b) x tin(t), tren nen cong thuc so canh (num may). Lop cuoi cua mang bat dau bang 0 nen moi tin = 0,5: phan phieu trung khit phieu cu.
Ho so giu nguyen, chi hoc quy tac. Hoc tren canh giau (GIAU=0), chon luot tot nhat theo MRR tren cau giau de rieng. Bao cao nua B valid. Khong cham test.

Chay (tu link_prediction, BO chon bo du lieu; PYTHONPATH=Code;DisGeNET/thu_nghiem):
  GIAU=0 python DisGeNET/thu_nghiem/quy_tac_tin.py hoc
  python DisGeNET/thu_nghiem/quy_tac_tin.py cham
"""

import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA

import bat_ngo as B
from dem_duong import N, TAG, known, metrics, part
from ho_so import NR, load, queries
from num_hoc import fmt, logdeg, nua_A, tep
from truy_vet import HERE, rank_true

TEP = os.path.join(HERE, "ket_qua", "tin_cay.pt")
SO_NEN, SO_LUOT, CAU_MOI_LUOT, LO, LR, PHAT = 16, 12, 4000, 16, 1e-3, 1e-3
TRAN_DUONG = 1_500_000  # shortcut: bo cau co hon 1,5 trieu duong khi hoc cho vua RAM, neu quy tac co ich thi hoc them bang lay mau
alpha, beta, dem, gamma, c, w = json.load(open(tep("giau")))["trung lap"]["x"]
Mc = B.M.tocsr()
assert (Mc.data == 1).all(), "duong moi tinh trong so 1"
deg = np.asarray(B.deg, float)
dg = np.maximum(deg, 1.0) ** -gamma
K = B.v.sum() / (Mc @ sp.diags(dg) @ Mc).sum()  # = chuan hoa trong B.weights
sn = B.n_side[1 - B.side]
TEN_HS = f"../ket_qua_gon/ho_so_chung256_reg0.2_w1.0_s0"
do = lambda: None


class Quy_tac(torch.nn.Module):
    def __init__(self, vao):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(vao, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, F):
        return self.net(F).squeeze(1)


def dac_trung(m, nen):
    """log so canh va ho so nen, moi cot chuan hoa; node ngoai ho so de 0."""
    E = m.E.weight.detach().numpy().astype(np.float64)
    Z = (E - nen["tb"]) @ nen["truc"].T
    F = np.zeros((Mc.shape[0], SO_NEN + 1))
    F[:len(E), :SO_NEN] = (Z - nen["z_tb"]) / nen["z_lech"]
    F[:, SO_NEN] = (np.log(deg + 1) - nen["d_tb"]) / nen["d_lech"]
    return torch.as_tensor(F, dtype=torch.float32)


def cac_duong(h):
    """Bang moi duong cua mot nut hoi: chi so a, b, t va trong so nen."""
    a0 = Mc[h].indices
    A = Mc[a0].tocoo()
    a, b = a0[A.row], A.col
    lens = np.diff(Mc.indptr)[b]
    a, bb = np.repeat(a, lens), np.repeat(b, lens)
    t = Mc.indices[np.concatenate([np.arange(Mc.indptr[x], Mc.indptr[x + 1]) for x in b])] if len(b) else np.zeros(0, int)
    giu = t < N
    a, bb, t = a[giu], bb[giu], t[giu]
    na = sn[a]
    E = na * ((deg[a] - 1) / na) ** alpha * (deg[t] / na) ** beta
    return a, bb, t, K * dg[bb] / np.maximum(E + dem, 1e-9)


def phieu_vi_phan(h, tin):
    a, b, t, nen = cac_duong(h)
    x = torch.zeros(N, dtype=torch.float64)
    if len(a):
        ta = torch.as_tensor(a), torch.as_tensor(b), torch.as_tensor(t)
        x = x.index_add(0, ta[2], torch.as_tensor(nen) * tin[ta[0]].double() * tin[ta[1]].double())
    return x * tin[:N].double()


def bang_tin(tin):
    """Phieu chinh xac cho moi cau voi tin co dinh, cung khung voi B.weights."""
    t = tin.detach().numpy().astype(np.float64)
    Cg = (Mc @ sp.diags(dg * t) @ Mc).tocsr()
    Cg.sort_indices()
    assert np.array_equal(Cg.indices, B.C_idx)
    E = B.n * ((deg[B.r] - 1) / B.n) ** alpha * (deg[B.c] / B.n) ** beta
    return sp.csr_matrix((K * Cg.data / np.maximum(E + dem, 1e-9), (B.r, B.c)), shape=Cg.shape), t


def diem_ho_so(m, q):
    with torch.no_grad():
        return [torch.log_softmax(m(torch.as_tensor(q[i:i + 500, 0]), torch.as_tensor(q[i:i + 500, 2] * NR))[0].double(), 1) for i in range(0, len(q), 500)]


def hang(q, cp, Wt, t, w_, c_):
    out = []
    Dt = sp.diags(t)
    for j, i in enumerate(range(0, len(q), 500)):
        h, ans, d = q[i:i + 500].T
        x = (Mc[h] @ Dt @ Wt @ Dt)[:, :N].toarray()
        x = torch.as_tensor(x)
        s = cp[j] + w_ * torch.log(x / (x.sum(1, keepdim=True) + 1e-12) + 1e-6) - c_ * logdeg
        out.append(rank_true(s, torch.as_tensor(ans), [known[(a, e)] - {b} for a, b, e in zip(h, ans, d)]).numpy())
    return np.concatenate(out)


def hoc():
    assert TAG == "_giau0", "chay voi GIAU=0"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = load(f"{TEN_HS}{TAG}.pt")
    E = m.E.weight.detach().numpy().astype(np.float64)
    co = deg[:len(E)] > 0
    p = PCA(SO_NEN, random_state=0).fit(E[co])
    Z = p.transform(E[co])
    nen = dict(tb=p.mean_, truc=p.components_, z_tb=Z.mean(0), z_lech=Z.std(0), d_tb=np.log(deg + 1)[co[:len(deg)] if False else np.flatnonzero(deg > 0)].mean(), d_lech=np.log(deg + 1)[np.flatnonzero(deg > 0)].std())
    F = dac_trung(m, nen)
    q = queries(part["giau"])
    q = q[(q[:, 0] < N) & (Mc[q[:, 0]].getnnz(1) > 0)]
    q = q[rng.permutation(len(q))]
    rieng, hoc_q = q[:1500], q[1500:]
    so_duong = np.array([deg[Mc[h].indices].sum() for h in hoc_q[:, 0]])  # chan tren thoi, du de bo cau qua lon
    print(f"cau giau: {len(q)} | de rieng {len(rieng)} | hoc {len(hoc_q)} | ti le nen 16 giu phuong sai {p.explained_variance_ratio_.sum():.3f}", flush=True)

    # tu kiem tra: mang bat dau tin = 0,5 phai cho dung hang phieu cu; duong tung cau phai khop bang thua
    qt = Quy_tac(F.shape[1])
    tin0 = torch.sigmoid(qt(F)).detach()
    assert (tin0 == 0.5).all()
    Wt, t0 = bang_tin(tin0)
    Wg = B.weights(alpha, beta, dem, gamma)
    B._cg.clear()
    for h in rieng[:5, 0]:
        hd = phieu_vi_phan(h, tin0).numpy()
        assert np.allclose(hd, (Mc[[h]] @ sp.diags(t0) @ Wt @ sp.diags(t0))[:, :N].toarray().ravel()), "duong khac bang thua"
        assert np.allclose(hd * 8, (Mc[[h]] @ Wg)[:, :N].toarray().ravel()), "tin 0,5 phai la phieu cu chia 8"
    print("tu kiem tra dat: tin 0,5 = phieu cu", flush=True)

    cpr = diem_ho_so(m, rieng)
    moc = metrics(hang(rieng, cpr, Wt, t0, w, c))["MRR"]
    print(f"moc phieu cu tren cau rieng: {moc:.4f}", flush=True)
    bo = torch.optim.Adam(qt.parameters(), lr=LR)
    tot, luu = moc, None
    t00 = time.time()
    for luot in range(1, SO_LUOT + 1):
        chon = rng.permutation(len(hoc_q))
        chon = chon[so_duong[chon] <= TRAN_DUONG][:CAU_MOI_LUOT]
        tong = 0.0
        for i in range(0, len(chon), LO):
            k = chon[i:i + LO]
            lo = hoc_q[k]
            tin = torch.sigmoid(qt(F))
            with torch.no_grad():
                cp = torch.log_softmax(m(torch.as_tensor(lo[:, 0]), torch.as_tensor(lo[:, 2] * NR))[0].double(), 1)
            loss = 0
            for j, (h, ans, d) in enumerate(lo):
                x = phieu_vi_phan(h, tin)
                s = cp[j] + w * torch.log(x / (x.sum() + 1e-12) + 1e-6) - c * logdeg
                bo_qua = list(known[(h, d)] - {ans})
                if bo_qua:
                    s = s.index_fill(0, torch.as_tensor(bo_qua), -1e9)
                loss = loss - torch.log_softmax(s, 0)[ans] / len(lo)
            do_lech = qt(F)
            (loss + PHAT * (do_lech ** 2).mean()).backward()
            bo.step()
            bo.zero_grad()
            tong += float(loss) * len(lo)
            if i == 10 * LO and luot == 1:
                print(f"toc do: {(time.time() - t00) / 11:.2f} s / lo {LO} cau, du kien {(time.time() - t00) / 11 * len(chon) / LO * SO_LUOT / 60:.0f} phut", flush=True)
        with torch.no_grad():
            tin = torch.sigmoid(qt(F))
        Wt, tt = bang_tin(tin)
        mrr = metrics(hang(rieng, cpr, Wt, tt, w, c))["MRR"]
        print(f"luot {luot}: loss {tong / len(chon):.4f} | cau rieng MRR {mrr:.4f} ({mrr - moc:+.4f}) | tin {tt.min():.3f}-{tt.max():.3f} lech {tt.std():.3f} | tuong quan voi log so canh {np.corrcoef(tt[deg > 0], np.log(deg[deg > 0]))[0, 1]:+.3f} | {(time.time() - t00) / 60:.0f} phut", flush=True)
        if mrr > tot:
            tot, luu = mrr, {k: v.clone() for k, v in qt.state_dict().items()}
    print(f"tot nhat cau rieng {tot:.4f}, moc {moc:.4f}", flush=True)
    torch.save(dict(net=luu, nen=nen), TEP)


def cham():
    assert not TAG, "cham o the gioi that"
    if not os.path.exists(TEP) or torch.load(TEP, weights_only=False)["net"] is None:
        print("khong co luot nao vuot moc, dung", flush=True)
        return
    goi = torch.load(TEP, weights_only=False)
    m = load(f"{TEN_HS}.pt")
    m0 = load(f"{TEN_HS}_giau0.pt")
    E, E0 = m.E.weight.detach().numpy(), m0.E.weight.detach().numpy()
    co = np.flatnonzero(deg[:len(E)] > 0)
    print(f"cos ho so that va ho so giau cung node: {float(((E[co] * E0[co]).sum(1) / np.linalg.norm(E[co], axis=1) / np.linalg.norm(E0[co], axis=1)).mean()):.3f}", flush=True)
    qt = Quy_tac(SO_NEN + 1)
    qt.load_state_dict(goi["net"])
    with torch.no_grad():
        tin = torch.sigmoid(qt(dac_trung(m, goi["nen"])))
    Wt, t = bang_tin(tin)
    Wg, t0 = bang_tin(torch.full_like(tin, 0.5))
    q = queries(part["valid"])
    A = nua_A(q)
    qa = q[A][np.random.default_rng(0).permutation(A.sum())[:2000]]
    cpa = diem_ho_so(m, qa)
    ket = {(a, b): metrics(hang(qa, cpa, Wt, t, a, b))["MRR"] for a in (w, 1.5 * w, 2 * w) for b in (c, 0, 2 * c + 0.1)}
    chon = max(ket, key=ket.get)
    print(f"A: phieu cu {metrics(hang(qa, cpa, Wg, t0, w, c))['MRR']:.4f} | tin, w {chon[0]:.2f} c {chon[1]:.2f}: {ket[chon]:.4f}", flush=True)
    qb = q[~A]
    cpb = diem_ho_so(m, qb)
    r, goc = hang(qb, cpb, Wt, t, *chon), hang(qb, cpb, Wg, t0, w, c)
    diff = 1 / r - 1 / goc
    lo, hi = np.percentile([np.random.default_rng(i).choice(diff, len(diff)).mean() for i in range(1000)], [2.5, 97.5])
    print(f"nua B ({len(qb)} cau): tin {fmt(r)} | phieu cu {fmt(goc)} | hieu {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)


if __name__ == "__main__":
    {"hoc": hoc, "cham": cham}[sys.argv[1]]()
