"""
Do tren CPU, may ranh (chay sau do_kich_co.py): thoi gian + RAM dinh (ca cay tien trinh).
  - BGF doan bang checkpoint tai tu Kaggle (STITCH, UMLS; DisGeNET khi co): --gpu -1 --no_train --eval, N cau dau moi tap.
  - Minh: chay_ban_chinh.py kiem (tinh lai test tu giam khao da luu) cho DisGeNET va STITCH.
Ghi Test/do_cpu.csv (viec, giay, ram_gb, ghi_chu). Viec da co trong csv thi bo qua.
Chay (tu link_prediction):  python Test/do_cpu.py
"""
import csv
import glob
import os
import subprocess
import sys
import time

import psutil

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BGF = os.path.join(GOC, "..", "colab", "bgf_do", "code")
CK = os.path.join(GOC, "..", "colab")
CSV = os.path.join(GOC, "Test", "do_cpu.csv")
N = 200  # so cau moi tap cho BGF tren CPU (toan bo qua lau)

VIEC = []
for ten, thu_muc, args in (("umls", "ket_qua_bgf_st_um/data/umls", "--data_path ../data/umls --topk 100 --layers 5 --fact_ratio 0.90"),
                           ("STITCH", "ket_qua_bgf_st_um/data/Protein-Chemical/STITCH", "--data_path ../data/Protein-Chemical/STITCH --topk 300 --layers 6 --fact_ratio 0.92 --legacy_bkg"),
                           ("DisGeNET", "ket_qua_bgf_dg_goc/data/Disease-Gene/DisGeNet_cv", "--data_path ../data/Disease-Gene/DisGeNet_cv --topk 800 --layers 6 --fact_ratio 0.92 --legacy_bkg")):
    w = glob.glob(os.path.join(CK, thu_muc, "saveModel", "*.pt"))
    if w:
        VIEC.append((f"BGF doan CPU {ten} ({N} cau/tap)", BGF, {}, f"train.py {args} --gpu -1 --fast_neighbors --no_train --eval --max_eval_queries {N}", w[0]))
for bo in ("DisGeNET", "STITCH"):
    VIEC.append((f"minh kiem test {bo}", GOC, {}, f"chay_ban_chinh.py kiem {bo}", None))


def chay(cwd, lenh, weight):
    e = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, "-W", "ignore"] + lenh.split() + (["--weight", weight] if weight else [])
    t0, dinh = time.time(), 0
    log = open(os.path.join(GOC, "Test", "do_cpu.log"), "a", encoding="utf-8")
    pr = subprocess.Popen(cmd, cwd=cwd, env=e, stdout=log, stderr=subprocess.STDOUT)
    ps = psutil.Process(pr.pid)
    while pr.poll() is None:
        try:
            dinh = max(dinh, sum(c.memory_info().rss for c in [ps] + ps.children(recursive=True)))
        except psutil.Error:
            pass
        time.sleep(0.5)
    if pr.returncode:
        sys.exit(f"LOI {lenh} (xem Test/do_cpu.log)")
    return time.time() - t0, dinh / 2**30


if __name__ == "__main__":
    xong = {r["viec"] for r in csv.DictReader(open(CSV, encoding="utf-8"))} if os.path.exists(CSV) else set()
    if not os.path.exists(CSV):
        open(CSV, "w", newline="", encoding="utf-8").write("viec,giay,ram_gb\n")
    for ten, cwd, env, lenh, w in VIEC:
        if ten in xong:
            continue
        s, ram = chay(cwd, lenh, w)
        with open(CSV, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ten, round(s, 1), round(ram, 2)])
        print(f"{ten}: {s:.0f} s, RAM dinh {ram:.2f} GB", flush=True)
    print("ms/cau cua BGF: xem dong [COST] final ... trong Test/do_cpu.log")
