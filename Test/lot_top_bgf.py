# BGF lam buoc 1 thi gom dap an vao top K tot hon buoc 1 cua minh khong? Chi doc hang da luu, tren valid (khong cham test).
# Chay (tu link_prediction): python -I Test/lot_top_bgf.py <ranks.npz BGF> DisGeNET/data/Disease-Gene/DisGeNet_cv/valid.txt DisGeNET/ket_qua/dem_top_valid.npz
import sys

import numpy as np

z = np.load(sys.argv[1], allow_pickle=True)
ent, nr = z["ent"], int(z["n_rel"])
cap = [l.split() for l in open(sys.argv[2])]
minh = np.load(sys.argv[3])["r1"].astype(float)
assert len(minh) == 2 * len(cap)
# thu tu cua minh: chieu 0 h->t moi dong, roi chieu 1 t->h (nhu Test/so_bgf_tung_cau.py)
vi_tri = {(h, t, 0): i for i, (h, _, t) in enumerate(cap)} | {(t, h, 1): len(cap) + i for i, (h, _, t) in enumerate(cap)}
idx = np.array([vi_tri[(ent[s], ent[o], int(r >= nr))] for s, r, o in z["valid_ids"]])
assert len(set(idx)) == len(idx) == len(minh), "BGF va minh khong cung bo cau hoi"
m = minh[idx]
b_min, b_tb = z["valid_rank"], z["valid_fair"]

print(f"valid {len(m)} cau | MRR: minh vong 1 {np.mean(1 / m):.4f}  BGF min {np.mean(1 / b_min):.4f}  BGF hoa TB {np.mean(1 / b_tb):.4f}")
print("ti le dap an lot top K (%):")
print("    K | minh vong 1 | BGF hoa=min | BGF hoa=TB | 1 trong 2 (minh hoac BGF hoa TB)")
for K in (10, 50, 100, 200, 500, 1000):
    print(f" {K:>4} | {(m <= K).mean()*100:11.2f} | {(b_min <= K).mean()*100:11.2f} | {(b_tb <= K).mean()*100:10.2f} | {((m <= K) | (b_tb <= K)).mean()*100:.2f}")
ca_hai_truot = (m > 500) & (b_tb > 500)
print(f"ca hai deu truot top 500: {ca_hai_truot.mean()*100:.2f}% | chi minh truot: {((m > 500) & (b_tb <= 500)).mean()*100:.2f}% | chi BGF truot: {((m <= 500) & (b_tb > 500)).mean()*100:.2f}%")
