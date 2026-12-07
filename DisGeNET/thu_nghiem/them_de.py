"""
Truoc khi co them the gioi giau (Kaggle kaggle_giau123.ipynb): giam khao ban chot (cat100 la63 ca) co con tang khi them de luyen khong?
  duong: hoc voi 1/4, 1/2, toan bo de giau the gioi 0 (cung tap dung som), xem nua A. Toan bo phai ra lai 0,4430 (kiem tra tai lap).
  ram  : DE=giau,giau,giau,giau (de gap 4, lap lai) -> do RAM dinh va thoi gian moi cay, khong luu gi, diem vo nghia.
Khong cham nua B, khong cham test.

Chay (tu link_prediction):  PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/them_de.py duong
                            DE=giau,giau,giau,giau ... them_de.py ram
"""

import ctypes
import ctypes.wintypes as wt
import sys
import time

import lightgbm as lgb
import numpy as np

sys.argv, CHE_DO = sys.argv[:1] + ["khong_chay"], sys.argv[1]
import dem_mot as D  # noqa: E402
from dem_gk import fmt, ranks  # noqa: E402
from dem_loc import ci, ghi  # noqa: E402

cat, la, cot, zn = D.CH["cat100 la63 ca"]


def ram_dinh():  # GB, PeakWorkingSetSize cua tien trinh (Windows)
    class PMC(ctypes.Structure):
        _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
            "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    c = PMC(cb=ctypes.sizeof(PMC))
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = wt.HANDLE  # mac dinh int 32 bit cat mat handle gia -1
    assert ctypes.windll.psapi.GetProcessMemoryInfo(wt.HANDLE(k.GetCurrentProcess()), ctypes.byref(c), c.cb)
    return c.PeakWorkingSetSize / 2**30


def nhan(i):
    y = np.zeros((len(i), 500), np.int32)
    y[np.arange(len(i)), D.lg[i]] = 1
    return y.ravel()


def hoc(ia, ie, n_cay=3000):
    m = lgb.LGBMRanker(objective="lambdarank", n_estimators=n_cay, learning_rate=0.05, num_leaves=la, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                       lambdarank_truncation_level=cat, random_state=0, verbose=-1)
    m.fit(D.X(D.Fg, ia, cot, zn), nhan(ia), group=[500] * len(ia), eval_set=[(D.X(D.Fg, ie, cot, zn), nhan(ie))], eval_group=[[500] * len(ie)], eval_at=[10],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


ig = np.flatnonzero(D.lg >= 0)
es = np.random.default_rng(0).random(len(ig)) < 0.1  # giong dem_mot.hoc
ia, ie = ig[~es], ig[es]

if CHE_DO == "duong":
    ghi(f"== them_de duong hoc (cat100 la63 ca, the gioi 0, nua A): vong 1 A {fmt(D.rv[D.A])}")
    kq = {}
    for p in (0.25, 0.5, 1.0):
        t0 = time.time()
        i = ia if p == 1 else np.sort(np.random.default_rng(1).choice(ia, round(p * len(ia)), replace=False))
        m = hoc(i, ie)
        s = D.z(np.concatenate([m.predict(D.X(D.Fv, np.arange(j, min(j + 1000, len(D.lv))), cot, zn)).reshape(-1, 500) for j in range(0, len(D.lv), 1000)]))
        mu = max(D.MU, key=lambda u: (1 / ranks(s + u * D.zc, D.lv, D.rv)[D.A]).mean())
        kq[p] = r = ranks(s + mu * D.zc, D.lv, D.rv)
        so = f" | so voi 1/4 {ci(1 / r[D.A], 1 / kq[0.25][D.A])}" if p > 0.25 else ""
        ghi(f"{p:>4} de ({len(i)} cau, {m.best_iteration_} cay, {time.time() - t0:.0f} s) mu {mu}: A {fmt(r[D.A])}{so}")
    print("RAM dinh", f"{ram_dinh():.1f} GB")
elif CHE_DO == "ram":
    assert len(D.DE) > 1, "chay voi DE=giau,giau,..."
    t0 = time.time()
    x = D.X(D.Fg, ia, cot, zn)
    print(f"{len(D.DE)} the gioi (lap): {len(ia)} cau luyen, X {x.nbytes / 2**30:.1f} GB, {time.time() - t0:.0f} s, RAM dinh {ram_dinh():.1f} GB", flush=True)
    del x
    t0 = time.time()
    m = hoc(ia, ie, n_cay=30)
    print(f"30 cay: {time.time() - t0:.0f} s (gom ca dung X), RAM dinh {ram_dinh():.1f} GB")
