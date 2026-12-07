"""
Do thoi gian theo kich co do thi: cat DisGeNET giu ngau nhien p% benh va p% gen (p = 25, 50, 75, 100), giu canh co ca 2 dau
con lai, GIU NGUYEN cach chia train/valid/test goc. facts bo trong (ban khong GPU khong dung). Moi de: Test/dg<p>/data/graph.
Tren moi de chay ban khong GPU 1 the gioi (khong_gpu.py, SVD=1) va do 1 vong hoc ho so ComplEx 256 tren CPU
(phan nang nhat cua ban chinh; tren GPU nhanh hon nhieu lan nhung tang theo kich co tuong tu).
Ghi Test/do_kich_co.csv: de, so nut, so canh train, buoc, giay, RAM dinh (GB). Buoc da co dong trong csv thi bo qua.

Chay (tu link_prediction):  python Test/do_kich_co.py tao   |   python Test/do_kich_co.py do   |   python Test/do_kich_co.py bang
"""
import csv
import os
import re
import subprocess
import sys
import threading
import time

import numpy as np
import psutil

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NGUON = os.path.join(GOC, "DisGeNET", "data", "Disease-Gene", "DisGeNet_cv")
TILE = (25, 50, 75, 100)
CSV = os.path.join(GOC, "Test", "do_kich_co.csv")
TN = "DisGeNET/thu_nghiem/khong_gpu.py"


def doc(p):
    return [l.split() for l in open(os.path.join(NGUON, p + ".txt"))]


def tao():
    tach = {p: doc(p) for p in ("train", "valid", "test")}
    benh = sorted({h for x in tach.values() for h, _, _ in x})
    gen = sorted({t for x in tach.values() for _, _, t in x})
    rng = np.random.default_rng(0)
    xb, xg = rng.random(len(benh)), rng.random(len(gen))  # cung 1 so ngau nhien moi nut -> de nho nam trong de lon
    for p in TILE:
        giu = {b for b, x in zip(benh, xb) if x < p / 100} | {g for g, x in zip(gen, xg) if x < p / 100}
        d = os.path.join(GOC, "Test", f"dg{p}", "data", "graph")
        for sub in ("ket_qua", "ket_qua_gon"):
            os.makedirs(os.path.join(GOC, "Test", f"dg{p}", sub), exist_ok=True)
        os.makedirs(d, exist_ok=True)
        dem = {}
        for ten, x in tach.items():
            y = [r for r in x if r[0] in giu and r[2] in giu]
            dem[ten] = len(y)
            with open(os.path.join(d, ten + ".txt"), "w") as f:
                f.writelines("\t".join(r) + "\n" for r in y)
        open(os.path.join(d, "facts.txt"), "w").close()
        nut = sorted(giu)  # benh/gen deu lay tu canh nen moi nut giu lai deu co trong do thi goc
        with open(os.path.join(d, "nut_loader.txt"), "w") as f:
            f.writelines(n + "\n" for n in nut)
        print(f"dg{p}: {len(nut)} nut, {dem}")


def kich_co(p):
    d = os.path.join(GOC, "Test", f"dg{p}", "data", "graph")
    return sum(1 for _ in open(os.path.join(d, "nut_loader.txt"))), sum(1 for _ in open(os.path.join(d, "train.txt")))


def chay(p, env, lenh):
    """Chay 1 lenh, tra (giay, RAM dinh GB cua ca cay tien trinh, stdout)."""
    e = {k: v for k, v in os.environ.items() if k not in ("GIAU", "PHAN", "DE", "THEM", "JAC", "LUU_DIEM", "VONG", "SVD", "VONG1")}
    e.update(env, BO=f"Test/dg{p}", PYTHONPATH=os.pathsep.join(["Code", "DisGeNET/thu_nghiem"]), PYTHONIOENCODING="utf-8")
    t0, dinh = time.time(), 0
    pr = subprocess.Popen([sys.executable, "-W", "ignore"] + lenh.split(), cwd=GOC, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    ps, ra = psutil.Process(pr.pid), []
    doc_ra = threading.Thread(target=lambda: ra.extend(pr.stdout))  # doc stdout o luong rieng de vong do RAM khong bi chan
    doc_ra.start()
    while pr.poll() is None:
        try:
            dinh = max(dinh, sum(c.memory_info().rss for c in [ps] + ps.children(recursive=True)))
        except psutil.Error:
            pass
        time.sleep(0.5)
    doc_ra.join()
    out = "".join(ra)
    if pr.returncode:
        sys.exit(f"LOI dg{p} {lenh}:\n{out[-3000:]}")
    return time.time() - t0, dinh / 2**30, out


def do():
    xong = set()
    if os.path.exists(CSV):
        xong = {(r["de"], r["buoc"]) for r in csv.DictReader(open(CSV, encoding="utf-8"))}
    else:
        with open(CSV, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["de", "nut", "canh_train", "buoc", "giay", "ram_gb"])
    K = dict(VONG1="ease", SVD="1")
    buoc = [(f"{b} {w}", {**K, **({"GIAU": "0"} if w == "giau" else {})}, f"{TN} {b}") for w in ("valid", "giau") for b in ("top", "cot", "svd")]
    buoc += [("j1", {**K, "DE": "giau"}, f"{TN} j1"), ("prf giau", {**K, "DE": "giau", "GIAU": "0"}, f"{TN} prf"),
             ("prf valid", {**K, "DE": "giau"}, f"{TN} prf"), ("j2", {**K, "DE": "giau"}, f"{TN} j2"),
             ("ho so 2 vong (CPU)", {"VONG": "2"}, "Code/hoc_chung.py 256 0.2 1.0 0")]
    for p in TILE:
        n, e = kich_co(p)
        for ten, env, lenh in buoc:
            if (f"dg{p}", ten) in xong:
                continue
            s, ram, out = chay(p, env, lenh)
            if ten.startswith("ho so"):  # ho_so.py in thoi gian RIENG tung vong (hoc + cham valid con); lay vong 2 (da nong may)
                t = [float(x) for x in re.findall(r"vong \d+: loss .* \((\d+) s\)", out)]
                assert len(t) == 2, out[-2000:]
                s, ten = t[1], "ho so 1 vong (CPU)"
            with open(CSV, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([f"dg{p}", n, e, ten, round(s, 1), round(ram, 2)])
            print(f"dg{p} ({n} nut, {e} canh) {ten}: {s:.0f} s, RAM {ram:.1f} GB", flush=True)
            for f in ("ckpt_chung256_reg0.2_w1.0.pt", "ho_so_chung256.pt"):  # ho so do thoi gian, khong dung lai
                if ten.startswith("ho so") and os.path.exists(os.path.join(GOC, "Test", f"dg{p}", "ket_qua", f)):
                    os.remove(os.path.join(GOC, "Test", f"dg{p}", "ket_qua", f))


def bang():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    de = sorted({r["de"] for r in rows}, key=lambda x: int(x[2:]))
    tong = {d: sum(float(r["giay"]) for r in rows if r["de"] == d and not r["buoc"].startswith("ho so")) for d in de}
    for d in de:
        r0 = next(r for r in rows if r["de"] == d)
        hs = [float(r["giay"]) for r in rows if r["de"] == d and r["buoc"].startswith("ho so")]
        ram = max(float(r["ram_gb"]) for r in rows if r["de"] == d)
        print(f"{d}: {r0['nut']} nut, {r0['canh_train']} canh | khong GPU 1 the gioi {tong[d] / 60:.1f} phut | ho so 1 vong CPU {hs[0] if hs else float('nan'):.0f} s | RAM dinh {ram:.1f} GB")
    if len(de) > 1:  # so mu: thoi gian ~ nut^k  (hoi quy log-log)
        n = np.log([float(next(r for r in rows if r["de"] == d)["nut"]) for d in de])
        for ten, y in (("khong GPU 1 the gioi", [tong[d] for d in de]),
                       ("ho so 1 vong", [next((float(r["giay"]) for r in rows if r["de"] == d and r["buoc"].startswith("ho so")), np.nan) for d in de])):
            ok = np.isfinite(y)
            if ok.sum() > 1:
                print(f"{ten}: thoi gian ~ so nut ^ {np.polyfit(n[ok], np.log(np.array(y)[ok]), 1)[0]:.2f}")


if __name__ == "__main__":
    {"tao": tao, "do": do, "bang": bang}[sys.argv[1]]()
