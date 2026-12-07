"""
Cach A (huong 3 nho): moi nut co 1 "do tin cay" rieng khi lam cau dau tien a (nut hoi h -> a -> b -> ung vien t).
  phieu(t) = sum_a M[h,a] * exp(theta_a) * W[a,t]      W = phieu cau cu (bat_ngo, num 0.75/0.65/1/0.65)
  theta = 0 (tin cay 1) -> dung phieu cau cu. Chi theta duoc hoc; W, num, o nho giu nguyen.
Hoc tren canh TRAIN, chong lo dap an nhu hoc_chung.py: canh o phan k chi duoc phieu tu do thi K-1 phan con lai.
Diem luc hoc = log(phieu chuan hoa + 1e-6), softmax tren moi ung vien, bo cac dap an train khac (loc).
Do sac SAC (bien moi truong, mac dinh 1): CE tren SAC * diem -> chi khen khi dap an vuot nhom dau (SAC 1: CE thuong rai phieu, valid CE tot len ma MRR tut).
Keo ve 1: tong CE + MU * sum(theta^2)  -> nut xuat hien it hon ~MU lan gan nhu giu tin cay 1.
Cham VALID: phieu mot minh, va ghep voi o nho 3 seed - 0.2 log bac (nhu tron_bac) cho theta cu / moi.

Chay (tu link_prediction):  PYTHONPATH=Code python DisGeNET/thu_nghiem/tin_cay.py [MU ...]   (mac dinh 3 30; CPU)  -> ket_qua/tin_cay_mu<MU>.npy, ket_qua/tin_cay.txt
"""

import os
import sys

import numpy as np
import scipy.sparse as sp
import torch

import bat_ngo as B
from dem_duong import N, known, metrics, part
from giam_khao2 import SEEDS, logdeg
from ho_so import NR, load, queries
from hoc_chung import CFG, GRAPHS, K, fold, weights_for
from truy_vet import HERE, rank_true

EPOCHS, BATCH, LR = int(os.environ.get("VONG", 3)), 256, 0.05
SAC = float(os.environ.get("SAC", 1))
MUS = [float(x) for x in sys.argv[1:]] or [3.0, 30.0]
tr = part["train"]
qt = queries(tr)  # (h, t, chieu); chieu 0 benh -> gen
qfold = np.concatenate([fold(tr[:, 0], tr[:, 1])] * 2)
ktrain = {}
for h, t, d in qt:
    ktrain.setdefault((h, d), set()).add(t)


def scores(Mg, W, h, theta):  # phieu (B x N, day) va cac thanh phan de tinh dao ham
    X = Mg[h].tocsr()
    rows, a = np.repeat(np.arange(len(h)), np.diff(X.indptr)), X.indices
    w = np.exp(theta[a])
    R = W[a].tocsr()
    S = sp.csr_matrix((w, (rows, np.arange(len(a)))), shape=(len(h), len(a)))
    return (S @ R).toarray()[:, :N], rows, a, w, R


def step(Mg, W, h, t, d, theta):
    V0, rows, a, w, R = scores(Mg, W, h, theta)
    V = torch.tensor(V0, requires_grad=True)
    s = SAC * torch.log(V / (V.sum(1, keepdim=True) + 1e-12) + 1e-6)
    mask = np.zeros(V0.shape, bool)
    for i, (x, y, z) in enumerate(zip(h, t, d)):
        mask[i, list(ktrain[(x, z)] - {y})] = True
    loss = torch.nn.functional.cross_entropy(s.masked_fill(torch.as_tensor(mask), -float("inf")), torch.as_tensor(t), reduction="sum")
    loss.backward()
    g = V.grad.numpy()
    rr = np.repeat(rows, np.diff(R.indptr))  # cau hoi cua tung o khac 0 trong R
    keep = R.indices < N
    gw = np.bincount(np.repeat(np.arange(len(a)), np.diff(R.indptr))[keep], weights=R.data[keep] * g[rr[keep], R.indices[keep]],
                     minlength=len(a))  # d loss / d w_p
    return loss.item(), np.bincount(a, weights=gw * w, minlength=N)  # d w / d theta = w


def vote_ranks(q, theta, W):
    out = []
    for i in range(0, len(q), 500):
        h, t, d = q[i:i + 500].T
        V = scores(B.M, W, h, theta)[0]
        s = torch.as_tensor(np.log(V / (V.sum(1, keepdims=True) + 1e-12) + 1e-6))
        out.append(rank_true(s, torch.as_tensor(t), [known[(x, z)] - {y} for x, y, z in zip(h, t, d)]).numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    fmt = lambda r: "MRR {MRR:.4f} H@1 {Hit@1:.4f} H@10 {Hit@10:.4f}".format(**metrics(r))
    W_full = B.weights(*CFG).tocsr()
    qv = queries(part["valid"])
    sub = qv[np.random.default_rng(0).permutation(len(qv))[:4000]]
    h0 = sub[:50, 0]
    assert np.allclose(scores(B.M, W_full, h0, np.zeros(N))[0], (B.M[h0] @ W_full)[:, :N].toarray())  # theta 0 = phieu cau cu
    # tu kiem tra dao ham bang sai phan huu han tren 8 cau train cua phan 0
    W0, i0 = weights_for(GRAPHS[0], *CFG).tocsr(), np.where(qfold == 0)[0][:8]
    th0 = np.random.default_rng(2).normal(0, 0.3, N)
    l0, g0 = step(GRAPHS[0], W0, *qt[i0].T, th0)
    j = np.argmax(abs(g0)); e = np.zeros(N); e[j] = 1e-5
    fd = (step(GRAPHS[0], W0, *qt[i0].T, th0 + e)[0] - step(GRAPHS[0], W0, *qt[i0].T, th0 - e)[0]) / 2e-5
    assert abs(fd - g0[j]) < 1e-3 * max(1, abs(fd)), (fd, g0[j])
    del W0
    r0 = vote_ranks(sub, np.zeros(N), W_full)
    log = open(os.path.join(HERE, "ket_qua", "tin_cay.txt"), "a", encoding="utf-8")
    say = lambda m: (print(m, flush=True), log.write(m + "\n"), log.flush())
    say(f"phieu cau cu (theta 0), 4000 cau valid: {fmt(r0)}")
    thetas = {}
    for mu in MUS:
        theta = torch.zeros(N, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adagrad([theta], lr=LR)  # Adam co da -> nut hiem van troi khi vang mat (vong 1: tin cay toi 17699, valid tut)
        rng = np.random.default_rng(1)
        for ep in range(EPOCHS):
            tot = 0.0
            for k in rng.permutation(K):
                Mg, W = GRAPHS[k], weights_for(GRAPHS[k], *CFG).tocsr()
                idx = np.where(qfold == k)[0]
                idx = idx[rng.permutation(len(idx))]
                for j in range(0, len(idx), BATCH):
                    h, t, d = qt[idx[j:j + BATCH]].T
                    assert not Mg[h, t].any()  # canh dang hoi khong co trong do thi dung de tinh phieu
                    l, gt = step(Mg, W, h, t, d, theta.detach().numpy())
                    opt.zero_grad()
                    theta.grad = torch.as_tensor(gt / len(h)) + 2 * mu / len(qt) * theta.detach()
                    opt.step()
                    tot += l
                print(f"mu {mu} vong {ep + 1} phan {k} xong", end="\r", flush=True)
            th = theta.detach().numpy()
            say(f"mu {mu} sac {SAC:g} vong {ep + 1}: CE trung binh {tot / len(qt):.4f} | tin cay exp(theta): "
                f"min {np.exp(th.min()):.2f} max {np.exp(th.max()):.2f}, {(abs(th) > 0.1).mean():.1%} nut lech > 10% "
                f"| phieu mot minh 4000 cau valid {fmt(vote_ranks(sub, th, W_full))}")
        thetas[mu] = theta.detach().numpy()
        np.save(os.path.join(HERE, "ket_qua", f"tin_cay_mu{mu:g}" + (f"_sac{SAC:g}" if SAC != 1 else "") + ".npy"), thetas[mu])

    # ghep voi o nho 3 seed - 0.2 log bac (nhu tron_bac (1, 0, 0.2)), du valid
    ms = [load(p) for p in SEEDS]
    TH = {"cu": np.zeros(N), **{f"mu {mu:g} sac {SAC:g}": th for mu, th in thetas.items()}}
    R = {n: [] for n in TH}
    with torch.no_grad():
        for i in range(0, len(qv), 500):
            h, t, d = qv[i:i + 500].T
            cp = torch.log_softmax(torch.stack([torch.log_softmax(m(torch.as_tensor(h), torch.as_tensor(d * NR))[0].double(), 1)
                                                for m in ms]).mean(0), 1)
            filt = [known[(x, z)] - {y} for x, y, z in zip(h, t, d)]
            for n, th in TH.items():
                V = scores(B.M, W_full, h, th)[0]
                lb = torch.as_tensor(np.log(V / (V.sum(1, keepdims=True) + 1e-12) + 1e-6))
                R[n].append(rank_true(cp + lb - 0.2 * logdeg, torch.as_tensor(t), filt).numpy())
    A = np.random.default_rng(0).random(len(qv)) < 0.5
    for n in TH:
        r = np.concatenate(R[n])
        say(f"ghep o nho, theta {n:14s}: du valid {fmt(r)} | nua A MRR {metrics(r[A])['MRR']:.4f} | nua B MRR {metrics(r[~A])['MRR']:.4f}")
