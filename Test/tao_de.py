"""
Tao 2 de nho de kiem tra quy trinh, chia train/valid/test 70/20/10 nhu DisGeNET:
  quy_luat: nguoi chia 30 nhom so thich, 80% canh vao CLB cung nhom -> co quy luat de hoc.
  xao_tron: cung cac canh do nhung xao dau CLB, giu bac moi nut (gan dung) -> khong con quy luat; diem cao hon POP nhieu nghia la co ro ri.

Chay (tu link_prediction):  python Test/tao_de.py
"""

import os

import numpy as np

GOC = os.path.dirname(os.path.abspath(__file__))
NGUOI, CLB, NHOM, CANH, DUNG_NHOM = 800, 1200, 30, 10000, 0.8


def quy_luat(rng):
    nhom_n, nhom_c = rng.integers(NHOM, size=NGUOI), rng.integers(NHOM, size=CLB)
    pho = rng.pareto(1.5, CLB) + 1  # CLB dong / vang
    bac = rng.lognormal(0, 1, NGUOI)
    e = set()
    while len(e) < CANH:
        n = rng.choice(NGUOI, p=bac / bac.sum())
        cung = rng.random() < DUNG_NHOM
        p = pho * (nhom_c == nhom_n[n]) if cung else pho
        e.add((int(n), int(rng.choice(CLB, p=p / p.sum()))))
    return np.array(sorted(e))


def xao_tron(e, rng):
    e = e.copy()
    e[:, 1] = rng.permutation(e[:, 1])
    return np.unique(e, axis=0)  # bo canh trung sinh ra khi xao


def ghi(ten, e, rng):
    d = os.path.join(GOC, ten, "data", "graph")
    os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.join(GOC, ten, "ket_qua"), exist_ok=True)
    os.makedirs(os.path.join(GOC, ten, "ket_qua_gon"), exist_ok=True)
    e = e[rng.permutation(len(e))]
    a, b = int(0.7 * len(e)), int(0.9 * len(e))
    tach = {"train": e[:a], "valid": e[a:b], "test": e[b:]}
    assert len({tuple(x) for x in e}) == len(e) == sum(map(len, tach.values()))
    for p, x in tach.items():
        with open(os.path.join(d, p + ".txt"), "w") as f:
            f.writelines(f"N{n}\tlien_ket\tC{c}\n" for n, c in x)
    open(os.path.join(d, "facts.txt"), "w").close()
    with open(os.path.join(d, "nut_loader.txt"), "w") as f:
        f.writelines([f"N{i}\n" for i in range(NGUOI)] + [f"C{i}\n" for i in range(CLB)])
    print(ten, {p: len(x) for p, x in tach.items()})


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    e = quy_luat(rng)
    ghi("quy_luat", e, rng)
    ghi("xao_tron", xao_tron(e, rng), rng)
