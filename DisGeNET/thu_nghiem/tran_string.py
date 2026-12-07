"""
Do tran (chua hoc gi): chen k ung vien chi-STRING vao top 500 vong 1 (thay k ung vien cuoi) thi bao nhieu dap an dang ngoai 500 vao duoc. Chi nua A valid.
Diem chi-STRING tren MOI nut: hoi benh D -> sum_{g' in K(D)} P[g', g] / |K|; hoi gen a -> sum_{g'} P[a, g'] * [g'-D] / deg(D). Loai dap an da biet nhu vong 1.
Chay (tu link_prediction):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/tran_string.py du_lieu_ngoai/string_v12/string_noi_disgenet.npz
"""
import sys

import numpy as np
import scipy.sparse as sp

import bat_ngo as B
import dem

z_ = np.load(sys.argv[1])
n = B.M.shape[0]
P = sp.coo_matrix((z_["s"], (z_["a"], z_["b"])), shape=(n, n)).tocsr()
P = (P + P.T).tocsr()
Mb = (B.M > 0).astype(np.float32).tocsr()
deg = np.asarray(Mb.sum(1)).ravel()
q = dem.queries(dem.part["valid"])
t = np.load(dem.TEP)
I, lab, r1 = t["I"], t["lab"], t["r1"]
A = np.random.default_rng(0).random(len(q)) < 0.5
ia = np.flatnonzero(A)
KS = (10, 25, 50, 100)
hang_s = np.full(len(q), np.inf)  # hang dap an theo diem chi-STRING, chi tinh ung vien CHUA co trong top 500 (inf: diem 0 hoac da trong 500)
for i0 in range(0, len(ia), 1000):
    ii = ia[i0:i0 + 1000]
    h, tt, d = q[ii].T
    X = Mb[h]  # (b, n)
    S0 = (X @ P).toarray() / np.maximum(deg[h], 1)[:, None]  # hoi benh: diem gen
    S1 = (P[h] @ Mb).toarray() / np.maximum(deg, 1)[None, :]  # hoi gen: diem benh
    S = np.where((d == 0)[:, None], S0, S1)
    for j, k in enumerate(ii):
        f = list(dem.known[(h[j], d[j])] - {tt[j]})
        S[j, f] = 0
        S[j, I[k]] = 0  # da trong top 500
        st = S[j, tt[j]]
        if st > 0 and lab[k] < 0:
            hang_s[k] = 1 + (S[j] > st).sum()
    print(i0, flush=True)
ngoai = A & (lab < 0)
bac = B.deg[q[:, 1]]
print(f"nua A {A.sum()} cau | dap an ngoai top 500: {ngoai.sum()} ({ngoai.sum() / A.sum() * 100:.1f}%), trong do 0 canh {(ngoai & (bac == 0)).sum()}")
print(f"  ngoai 500 ma co diem STRING > 0: {np.isfinite(hang_s[ngoai]).sum()}")
for k in KS:
    vao = ngoai & (hang_s <= k)
    mat = A & (lab >= 500 - k)  # dap an o k cho cuoi bi day ra
    print(f"chen k={k:3}: vao them {vao.sum():5} ({vao.sum() / A.sum() * 100:.2f}% cau; 0 canh {(vao & (bac == 0)).sum()}) | mat {mat.sum():4} ({mat.sum() / A.sum() * 100:.2f}%)")
