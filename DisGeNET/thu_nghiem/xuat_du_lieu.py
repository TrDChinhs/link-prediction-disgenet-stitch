"""
Chay DUNG loader cua BioGraphFusion (BGF_original/load_data.py, tai nguyen ban tu repo cua ho) va ghi ra
facts.txt = dung cac bo ba nen ma ho thuc su nap, de mo hinh cua minh hoc tren cung de.

Vi sao khong tu doc thang thu muc facts/: read_BKG_triples cua ho thut le sai, nen
- DisGeNET: chi giu bo ba nen khi nut DUOI xuat hien lan dau (it hon nhieu so voi tran 15000 trong bai bao)
- STITCH:   chi giu bo ba DAU TIEN cua moi quan he moi
Ho lay mau bang random.sample ma khong dat random.seed -> minh dat seed 1234 (bang --seed mac dinh cua ho).

Chay:  PYTHONPATH=Code python DisGeNET/thu_nghiem/xuat_du_lieu.py
"""

import os
import random
import sys
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "BGF_original"))
from load_data import DataLoader_DisGeNet, DataLoader_STITCH  # noqa: E402

# (thu muc, loader, danh sach file nen, tran so bo ba nen) - y nhu train.py cua ho
TASKS = [
    ("Disease-Gene/DisGeNet_cv", DataLoader_DisGeNet, ["disease-drug.txt", "chemical-gene.txt"], 15000),
    ("Protein-Chemical/STITCH", DataLoader_STITCH, ["disease-gene.txt", "disease-drug.txt"], 10000),
]

for sub, Loader, bkg, cap in TASKS:
    random.seed(1234)
    np.random.seed(1234)
    path = os.path.join(HERE, "data", sub)
    L = Loader(SimpleNamespace(data_path=path, BKG_list=bkg, max_BKG_triples=cap, fact_ratio=0.92))
    name = lambda tr: f"{L.id2entity[tr[0]]}\t{L.id2relation[tr[1]]}\t{L.id2entity[tr[2]]}\n"
    with open(os.path.join(path, "facts.txt"), "w") as f:
        f.writelines(name(t) for t in L.fact_triple)
    # Ho dang ky moi nut trong file nen ke ca bo ba bi bo, nen tap ung vien xep hang lon hon tap nut co canh.
    # Ghi rieng (khong de len entities.txt cua repo - loader cua ho khong dung file do).
    with open(os.path.join(path, "nut_loader.txt"), "w") as f:
        f.writelines(f"{L.id2entity[i]}\n" for i in range(L.n_ent))
    # train/valid/test cua ho chinh la file goc - kiem tra lai cho chac
    for part, triples in [("train", L.train_triple), ("valid", L.valid_triple), ("test", L.test_triple)]:
        with open(os.path.join(path, f"{part}.txt")) as f:
            assert [l.split() for l in f] == [name(t).split() for t in triples], part
    print(f"{sub}: facts {len(L.fact_triple)} | train {len(L.train_triple)} valid {len(L.valid_triple)} "
          f"test {len(L.test_triple)} | {L.n_ent} nut, {L.n_rel} quan he")
