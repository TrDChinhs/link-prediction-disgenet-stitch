"""
Du lieu cho trang "hanh trinh" (hanh_trinh.html): 1 cau hoi valid that (Epilepsy, disease_gene, ?) dap an SCN1A, di qua tung buoc cua ban da chot:
ho so ComplEx -> phieu theo do giong -> diem vong 1 (giu 500) -> giam khao LightGBM. Moi so tren trang tinh lai o day tu ket qua da luu, khong hoc lai gi.
Ten benh (CUI -> ten) chi de hien thi, mo hinh khong dung ten.

Chay (tu link_prediction):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/demo/hanh_trinh.py   -> DisGeNET/demo/hanh_trinh_epilepsy.html
"""

import collections
import json
import os

import numpy as np
import torch

import bat_ngo as B
import dem as DM
import giong as Gi
from dem_duong import N, eid, ents, known, part
from dem_loc import z
from ho_so import NR, queries

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(os.path.dirname(HERE), "ket_qua", "")
Q, T = "C0014544", "SCN1A"
# tra tay, chi de hien thi; 4 ma cuoi lay theo the HPO ma ma UMLS do duoc gan vao (DisGeNET co nhieu ma cho cung mot kieu hinh)
TEN = dict(C0014544="Epilepsy", C0036572="Seizures", C0557874="Global developmental delay", C4020875="Global developmental delay",
           C0423903="Intellectual disability", C3714756="Intellectual disability", C1843367="Intellectual disability")
NB = 6  # so benh gop phieu ve tren hinh

a, t = eid[Q], eid[T]
q = queries(part["valid"])
j = np.flatnonzero((q[:, 0] == a) & (q[:, 1] == t) & (q[:, 2] == 0))[0]
m = DM.ho_so()
En = torch.nn.functional.normalize(m.E.weight.double(), dim=1).detach().numpy()
M = B.M.tocsr()

# diem tren toan do thi, da loc dap an da biet (tru SCN1A)
with torch.no_grad():
    cp = torch.log_softmax(m(torch.as_tensor([a]), torch.as_tensor([0 * NR]))[0].double(), 1).numpy()[0]
v = Gi.phieu(a, DM.P, En)
lv = np.log(v / (v.sum() + 1e-12) + 1e-6)
s1 = cp + DM.W * lv - Gi.c * np.log(B.deg[:N] + 1)
fil = np.array(sorted(known[(a, 0)] - {t}))
for x in (cp, lv, s1):
    x[fil] = -np.inf
hang = lambda x, i: int((x > x[i]).sum() + 1)

# giam khao: diem cuoi = z(LightGBM) + 0,2 z(vong 1), tren 500 ung vien cua cau j
zt = np.load(R + "dem_top_valid.npz")
I, lab = zt["I"][j], zt["lab"][j]
F = np.array(np.load(R + "dem_cot_valid.npy", mmap_mode="r")[j])
gk = np.load(R + "dem_mot_cat100_la63_ca.npy", mmap_mode="r")[j]
fin = z(np.array(gk)[None])[0] + 0.2 * z(F[None, :, 0])[0]
assert I[lab] == t and hang(s1, t) == zt["r1"][j] and hang(fin, lab) == np.load(R + "dem_mot_hang.npy")[j], "so khong khop ket qua da luu"


def top(x, k=10):
    o = np.argsort(-x)[:k]
    return [{"gen": ents[i], "hang": r + 1} for r, i in enumerate(o)]


C = DM.TEN_COT
o = np.argsort(-fin)[:10]
bang = [{"gen": ents[I[i]], "cuoi": r + 1, "vong1": int(i) + 1, "ho_so": hang(cp, I[i]), "phieu": hang(lv, I[i]),
         "cau_max": round(float(F[i, C.index("cau max")]), 3), "cos_max": round(float(F[i, C.index("cos max")]), 3), "bac": int(B.deg[I[i]])} for r, i in enumerate(o)]

# phieu cua SCN1A tach theo benh b tren cau Epilepsy -> gen g -> b -> SCN1A (cung cong thuc voi Gi.phieu)
Mh = M[a]
s = np.ones(len(Gi.dg)); s[:len(En)] = np.exp(DM.P * (En @ En[a]))
s /= s[np.unique(M[Mh.indices].indices)].mean(); s[a] = 1
con, chung = collections.defaultdict(float), collections.Counter()
for g, wg in zip(Mh.indices, Mh.data):
    n = B.n_side[1 - B.side[g]]
    E = n * ((B.deg[g] - 1) / n) ** Gi.alpha * (B.deg[t] / n) ** Gi.beta
    Mg = M[g]
    for b, wb in zip(Mg.indices, Mg.data):
        if M[b, t]:
            con[b] += wg * Gi.K * wb * Gi.dg[b] * s[b] * M[b, t] / max(E + Gi.dem, 1e-9)
            chung[b] += 1
assert abs(sum(con.values()) - v[t]) < 1e-6 * v[t], (sum(con.values()), v[t])
benh = sorted(con, key=lambda b: -con[b])
for b in benh[:NB]:
    print(ents[b], f"{con[b] / v[t]:.3f}", TEN.get(ents[b], "?? CHUA CO TEN"))
assert all(ents[b] in TEN for b in benh[:NB]), "them ten benh vao TEN"
cau = [{"cui": ents[b], "ten": TEN[ents[b]], "cos": round(float(En[b] @ En[a]), 3), "phan": round(con[b] / v[t], 3), "gen_chung": chung[b]} for b in benh[:NB]]

# hai phia cua vong 2: gen da biet cua Epilepsy giong SCN1A nhat; benh da noi voi SCN1A giong Epilepsy nhat
ga, bt = M[a].indices, M[t].indices
gen_giong, benh_giong = ga[np.argmax(En[ga] @ En[t])], bt[np.argmax(En[bt] @ En[a])]

data = {
    "hoi": {"cui": Q, "ten": TEN[Q], "so_gen": int(len(M[a].indices))}, "dap_an": {"gen": T, "bac": int(B.deg[t])},
    "hang": {"ho_so": hang(cp, t), "phieu": hang(lv, t), "vong1": hang(s1, t), "cuoi": int(hang(fin, lab))},
    "top": {"ho_so": top(cp), "phieu": top(lv), "vong1": top(s1)}, "bang": bang,
    "cau": cau, "cau_khac": {"so": len(benh) - NB, "phan": round(sum(con[b] for b in benh[NB:]) / v[t], 3)},
    "W": round(DM.W, 3), "c": round(Gi.c, 4), "so_nut": N,
    "hai_phia": {"cos_max": round(float(F[lab, C.index("cos max")]), 3), "cau_max": round(float(F[lab, C.index("cau max")]), 3), "gen_giong": ents[gen_giong],
                 "benh_giong": ents[benh_giong], "ten_benh_giong": TEN.get(ents[benh_giong], ents[benh_giong]),
                 "hang_cos_max": int((F[:, C.index("cos max")] > F[lab, C.index("cos max")]).sum() + 1),
                 "hang_cau_max": int((F[:, C.index("cau max")] > F[lab, C.index("cau max")]).sum() + 1)},
}
print(json.dumps(data["hang"]), json.dumps(data["hai_phia"]))
page = open(os.path.join(HERE, "hanh_trinh.html"), encoding="utf-8").read().replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
open(os.path.join(HERE, "hanh_trinh_epilepsy.html"), "w", encoding="utf-8").write(page)
