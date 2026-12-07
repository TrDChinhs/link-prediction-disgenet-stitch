# Thu nhanh: ghep danh sach top 500 vong 1 (ho so + phieu, dem_top) voi top 500 EASE (ease_top), tron theo hang (RRF).
# Chi do ti le dap an lot top K tren valid: chon (k, w) tren nua A, bao nua B. Khong cham test, khong hoc lai giam khao.
# Chay trong DisGeNET/ket_qua: python -I ../../Test/ghep_ease_vong1.py
import numpy as np

a, b = np.load("dem_top_valid.npz"), np.load("ease_top_valid.npz")
Ia, Ib, la, lb = a["I"], b["I"], a["lab"], b["lab"]
n, T = Ia.shape
MISS = T  # vi tri gia cho ung vien khong co trong danh sach kia

# vi tri cheo: moi ung vien cua danh sach nay dung thu may o danh sach kia
pb_of_a = np.full((n, T), MISS); pa_of_b = np.full((n, T), MISS)
for i in range(n):
    oa, ob = np.argsort(Ia[i]), np.argsort(Ib[i])
    j = np.searchsorted(Ib[i], Ia[i], sorter=ob).clip(0, T - 1)
    hit = Ib[i][ob[j]] == Ia[i]; pb_of_a[i, hit] = ob[j[hit]]
    j = np.searchsorted(Ia[i], Ib[i], sorter=oa).clip(0, T - 1)
    hit = Ia[i][oa[j]] == Ib[i]; pa_of_b[i, hit] = oa[j[hit]]
pos = np.arange(T)[None, :]

# vi tri dap an trong tung danh sach (MISS neu khong co)
ans_a = np.where(la >= 0, la, MISS)
ans_b = np.where(la >= 0, np.where(la >= 0, pb_of_a[np.arange(n), la.clip(0)], MISS), np.where(lb >= 0, lb, MISS))
co = (ans_a < MISS) | (ans_b < MISS)
# kiem tra: dap an tim qua danh sach a phai trung vi tri lab cua b
assert (ans_b[la >= 0] == np.where(lb >= 0, lb, MISS)[la >= 0]).all(), "vi tri cheo sai"

def hang(k, w):
    f = lambda pa, pb: w / (k + pa + 1) + (1 - w) / (k + pb + 1)
    sa, sb, s0 = f(pos, pb_of_a), f(pa_of_b, pos), f(ans_a, ans_b)
    only_b = pa_of_b == MISS  # khong dem 2 lan ung vien co o ca hai danh sach
    r = 1 + (sa > s0[:, None]).sum(1) + ((sb > s0[:, None]) & only_b).sum(1)
    return np.where(co, r, 10**6).astype(float)

A = np.random.default_rng(0).random(n) < 0.5  # cung cach chia nua A/B nhu cac script khac
Ks = [10, 50, 100, 200, 500]
lot = lambda r, m: "  ".join(f"@{K} {(r[m] <= K).mean()*100:5.2f}" for K in Ks)
ra, rb = np.where(la >= 0, la + 1, 10**6).astype(float), np.where(lb >= 0, lb + 1, 10**6).astype(float)
print("nua A  ho so  ", lot(ra, A)); print("nua A  EASE   ", lot(rb, A))
tot, best = [], None
for k in [5, 20, 60]:
    for w in [0.5, 0.6, 0.7, 0.8, 0.9]:
        r = hang(k, w)
        diem = sum((r[A] <= K).mean() for K in [50, 100, 200, 500])  # trong so deu tren 4 moc
        print(f"nua A  k {k:>2} w {w} ", lot(r, A))
        if best is None or diem > best[0]: best = (diem, k, w)
_, k, w = best
r = hang(k, w)
print(f"\nchon k {k} w {w} tren nua A")
print("nua B  ho so  ", lot(ra, ~A)); print("nua B  EASE   ", lot(rb, ~A)); print("nua B  ghep   ", lot(r, ~A))
print(f"nua B  ca hai danh sach bo lot: {(~co[~A]).mean()*100:.2f}% (tran cua moi cach ghep top 500 tu 2 danh sach nay)")
