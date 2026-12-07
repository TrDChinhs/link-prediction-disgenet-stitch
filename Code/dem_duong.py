"""
Muc san cho DisGeNET: KHONG hoc gi, chi dem duong tren cac canh disease_gene cua train (giong demo thi tran - CLB).
  POP      : gen/benh co nhieu canh nhat len dau
  dem 3    : so con duong 3 buoc  benh -> gen -> benh khac -> gen   (M^3, M = do thi benh-gen 2 chieu)
  di ngau 3: nhu tren nhung moi buoc chia deu nuoc cho hang xom (P^3) -> bot thien vi nut dong
Cham giong truy_vet.py: hoi 2 chieu, loc dap an da biet, hang trung binh khi hoa, xep tren TOAN BO nut cua loader.

Them ho gen (ho_gen.py): moi ho la 1 nut moi noi voi cac gen trong ho -> benh -> KRT14 -> ho:KRT -> KRT16.
Nut ho KHONG duoc lam dap an (chi xep 32953 nut cu).

Chay:  python Code/dem_duong.py
"""

import os

import numpy as np
import scipy.sparse as sp
import torch

from ho_gen import ho_gen
from truy_vet import BO, HERE, metrics, rank_true

D = os.path.join(HERE, "data", *{"DisGeNET": ("Disease-Gene", "DisGeNet_cv"), "STITCH": ("Protein-Chemical", "STITCH")}.get(BO, ("graph",)))  # de moi: <BO>/data/graph
ents = [l.strip() for l in open(os.path.join(D, "nut_loader.txt"))]
eid = {e: i for i, e in enumerate(ents)}
N = len(ents)


def read(part):
    return np.array([(eid[h], eid[t]) for h, _, t in (l.split() for l in open(os.path.join(D, part + ".txt")))])


part = {p: read(p) for p in ["train", "valid", "test"]}
# GIAU=0,1: giau cac phan (cung bam voi hoc_chung.fold, K 10) cua train -> part["giau"] = de luyen them cho giam khao.
# Moi thu xay tu part["train"] (do thi, phieu, ho so) nhu the phan giau chua tung co. Ten file ket qua them TAG.
GIAU = [int(x) for x in os.environ.get("GIAU", "").split(",") if x]
keep = ~np.isin((part["train"][:, 0] * 7919 + part["train"][:, 1] * 104729) % 10, GIAU)  # theo thu tu dong cua train.txt
part["giau"], part["train"] = part["train"][~keep], part["train"][keep]
TAG = "_giau" + "".join(map(str, GIAU)) if GIAU else ""
known = {}  # (nut hoi, chieu) -> dap an dung o moi tap; chieu 0: benh->gen, 1: gen->benh
for h, t in np.concatenate(list(part.values())):
    known.setdefault((h, 0), set()).add(t)
    known.setdefault((t, 1), set()).add(h)

tr = part["train"]
# tu kiem tra: do thi 2 phia nen 3 buoc tu benh chi toi gen (khong quay ve benh)
assert set(tr[:, 0]).isdisjoint(tr[:, 1])


def build(ho):
    """Do thi benh-gen (train) + canh gen-ho; nut ho dung chi so N, N+1, ..."""
    names = sorted({k for _, k in ho})
    fid = {k: N + i for i, k in enumerate(names)}
    e = np.concatenate([tr, np.array([(eid[g], fid[k]) for g, k in ho], int).reshape(-1, 2)])
    n = N + len(names)
    M = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    M = ((M + M.T) > 0).astype(np.float64).tocsr()  # 2 chieu, bo canh lap
    deg = np.asarray(M.sum(1)).ravel()
    return M, sp.diags(1 / np.maximum(deg, 1)) @ M, deg  # P: moi buoc chia deu nuoc


def score(kind, q):
    if kind == "POP":
        return np.tile(deg[:N], (len(q), 1))
    A = M if kind.startswith("dem 3") else P
    return (A[q] @ A @ A)[:, :N].toarray()  # bo cot nut ho: khong lam dap an


def eval_part(kind, pairs, batch=512):
    q = np.concatenate([np.c_[pairs[:, 0], pairs[:, 1], np.zeros(len(pairs), int)],
                        np.c_[pairs[:, 1], pairs[:, 0], np.ones(len(pairs), int)]])
    ranks = []
    for i in range(0, len(q), batch):
        h, t, d = q[i:i + batch].T
        s = torch.as_tensor(score(kind, h))
        filt = [known[(a, c)] - {b} for a, b, c in zip(h, t, d)]
        ranks.append(rank_true(s, torch.as_tensor(t), filt))
    return metrics(torch.cat(ranks).numpy())


if __name__ == "__main__":
    print(f"{N} nut, train {len(tr)} canh, valid {len(part['valid'])}, test {len(part['test'])}")
    for ban in ["khong", "that", "sach", "xao"]:
        ho = [] if ban == "khong" else ho_gen(ban)
        M, P, deg = build(ho)
        print(f"== ho gen: {ban} ({len({k for _, k in ho})} ho, {len(ho)} canh gen-ho)", flush=True)
        for kind in (["POP"] if ban == "khong" else []) + ["dem 3", "di ngau 3"]:
            v, t = eval_part(kind, part["valid"]), eval_part(kind, part["test"])
            print(f"{kind:10s} valid MRR {v['MRR']:.4f} H@1 {v['Hit@1']:.4f} H@10 {v['Hit@10']:.4f} | "
                  f"test MRR {t['MRR']:.4f} H@1 {t['Hit@1']:.4f} H@10 {t['Hit@10']:.4f}", flush=True)
    print("BioGraphFusion test: MRR 0.429  H@1 0.377  H@10 0.529")
