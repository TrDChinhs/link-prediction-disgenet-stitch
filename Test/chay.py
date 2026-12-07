"""
Chay tron quy trinh ban chinh tren 1 de: ho so 2 the gioi -> num -> danh sach 500 + cot -> giam khao -> cham. Buoc da xong (co file) thi bo qua.
De moi can: <de>/data/graph/{train,valid,test,facts,nut_loader}.txt, do thi 2 phia, 1 quan he.

Chay (tu link_prediction):  python Test/chay.py quy_luat
"""

import os
import subprocess
import sys

GOC = os.path.dirname(os.path.abspath(__file__))
ten = sys.argv[1]
BO = "Test/" + ten
KQ, GON = os.path.join(GOC, ten, "ket_qua"), os.path.join(GOC, ten, "ket_qua_gon")
HC, TN = "Code/hoc_chung.py", "DisGeNET/thu_nghiem/"


def chay(tep_xong, lenh, **env):
    if tep_xong and os.path.exists(tep_xong):
        return print("da co", os.path.basename(tep_xong), flush=True)
    print(">>", lenh, env, flush=True)
    subprocess.run([sys.executable, "-W", "ignore"] + lenh.split(), check=True, env={**os.environ, "BO": BO, "VONG": "40", "PYTHONPATH": os.pathsep.join(["Code", TN.rstrip("/")]), **env})


for giau, tag in (("", ""), ("0", "_giau0")):
    dich = os.path.join(GON, f"ho_so_chung256_reg0.2_w1.0_s0{tag}.pt")
    chay(dich, f"{HC} 256 0.2 1.0 0", GIAU=giau)
    if not os.path.exists(dich):
        os.replace(os.path.join(KQ, f"ho_so_chung256{tag}.pt"), dich)
chay(os.path.join(KQ, "num_hoc_giau.json"), TN + "num_hoc.py tim", GIAU="0")
for phan, env in (("giau", dict(GIAU="0")), ("valid", dict(GIAU="")), ("test", dict(GIAU="", PHAN="test"))):
    chay(os.path.join(KQ, f"dem_top_{phan}.npz"), TN + "dem.py top", **env)
    chay(os.path.join(KQ, f"dem_cot_{phan}.npy"), TN + "dem.py cot", **env)
chay(None, "Test/cham.py", GIAU="")
