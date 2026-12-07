"""
Chay ban chinh bang MOT lenh. Chi goi lai cac script cu dung thu tu, dung bien moi truong; khong viet lai thuat toan nen ket qua giu nguyen.
Buoc nao da co file ket qua thi bo qua -> bi ngat giua chung thi chay lai lenh cu, no lam tiep.
  DisGeNET: 10 the gioi + Jaccard + luat (luat_nhe.py), TEST 0.4709 / 0.4294 / 0.5478
  STITCH  : 10 the gioi (nhieu_de.py, giam khao 2 khong jac), TEST 0.7149 / 0.6681 / 0.8048

Chay (tu link_prediction; them chu STITCH vao cuoi lenh de chay bo STITCH, mac dinh DisGeNET):
  python chay_ban_chinh.py          xem buoc nao xong / con thieu, khong chay gi
  python chay_ban_chinh.py chay     chay cac buoc con thieu (tru cham nua B / test)
  python chay_ban_chinh.py kiem     nap lai giam khao da luu, tinh lai test, phai ra dung hang da cham (~15 phut)
  python chay_ban_chinh.py chay 4   nhu tren nhung voi 4 the gioi dau (do xem can bao nhieu the gioi; diem nua A in o dong "giam khao 2")
  python chay_ban_chinh.py B        cham nua B 1 lan | python chay_ban_chinh.py test   cham test 1 lan (chi khi da chot)
  python chay_ban_chinh.py kiem STITCH

Ho so (11 file):
  DisGeNET can GPU, khong chay o day: hoc tren Kaggle bang colab/kaggle_gon.ipynb, kaggle_giau456/789.ipynb
    (GIAU=k VONG=40 python hoc_chung.py 256 0.2 1.0 0), dat vao DisGeNET/ket_qua_gon/.
  STITCH nho, hoc tren CPU ngay o day (~48 phut / ho so), nhu Test/chay.py.
"""
import json
import os
import subprocess
import sys
import time

ARGS = sys.argv[1:]
BO = "STITCH" if "STITCH" in ARGS else "DisGeNET"
SO = [int(a) for a in ARGS if a.isdigit()]
CHE_DO = ([a for a in ARGS if a != "STITCH" and not a.isdigit()] or ["xem"])[0]
SO_TG = SO[0] if SO else 10  # so the gioi luyen tap (ban chinh: 10); file rieng theo SUF, khong ghi de

GOC = os.path.dirname(os.path.abspath(__file__))
KQ = os.path.join(GOC, BO, "ket_qua", "")
GON = os.path.join(GOC, BO, "ket_qua_gon", "")
TN = "DisGeNET/thu_nghiem/"  # script dung chung cho ca hai bo (doc BO tu bien moi truong)
WORLDS = ["giau"] + [f"giau{k}" for k in range(1, SO_TG)]  # GIAU=0 -> ten "giau", GIAU=k -> "giau<k>"
SUF = "" if SO_TG == 1 else "_de_" + "+".join(WORLDS)  # nhu dem_mot.SUF


def the_gioi(ten):  # bien moi truong de cac script tinh cho dung the gioi
    co_dinh = {"valid": {}, "test": {"PHAN": "test"}}  # khong dung `.get() or`: {} cua valid la falsy
    return co_dinh[ten] if ten in co_dinh else {"GIAU": "0" if ten == "giau" else ten[4:]}


def tag_cua(w):
    return "" if w in ("valid", "test") else "_giau" + ("0" if w == "giau" else w[4:])


def hoc_ho_so(w):  # chi STITCH (CPU): hoc_chung ghi ket_qua/ho_so_chung256<tag>.pt -> doi ten sang ket_qua_gon nhu dem.ho_so() doc
    def f():
        chay(f"[{w}] hoc ho so", {"VONG": "40", **({} if w in ("valid", "test") else the_gioi(w))}, "Code/hoc_chung.py 256 0.2 1.0 0")
        os.makedirs(GON, exist_ok=True)
        os.replace(KQ + f"ho_so_chung256{tag_cua(w)}.pt", GON + f"ho_so_chung256_reg0.2_w1.0_s0{tag_cua(w)}.pt")
    return f


def co_luat():
    f = KQ + "canh_moi_num.json"
    return os.path.exists(f) and "luat" in json.load(open(f)).get("DisGeNET", {})


# (ten buoc, bien moi truong, lenh hoac ham, file ket qua: co roi thi bo qua)
BUOC = [("chon num luat (nua A valid)", {}, TN + "canh_moi.py rieng luat", co_luat)] if BO == "DisGeNET" else []
for w in ["valid", "test"] + WORLDS:
    if w != "test":  # valid va test dung chung ho so do thi that
        BUOC.append((f"[{w}] ho so" + (" (GPU, Kaggle)" if BO == "DisGeNET" else ""), None, None if BO == "DisGeNET" else hoc_ho_so(w),
                     GON + f"ho_so_chung256_reg0.2_w1.0_s0{tag_cua(w)}.pt"))
    BUOC += [(f"[{w}] vong 1: 500 ung vien", the_gioi(w), TN + "dem.py top", KQ + f"dem_top_{w}.npz"),
             (f"[{w}] 16 cot", the_gioi(w), TN + "dem.py cot", KQ + f"dem_cot_{w}.npy")]
    if BO == "DisGeNET" or w != "test":  # STITCH: jac chi de so sanh o j2 (ban chinh khong jac), test khong can
        BUOC.append((f"[{w}] 4 cot Jaccard", the_gioi(w), TN + "ban_top.py jac", KQ + f"dem_jac_{w}.npy"))
    if BO == "DisGeNET":
        BUOC.append((f"[{w}] 4 cot luat", the_gioi(w), TN + "canh_moi.py cot luat", KQ + f"dem_luat_{w}.npy"))

if BO == "DisGeNET":
    CHUNG, GK = {"DE": ",".join(WORLDS), "THEM": "luat", "JAC": "1"}, TN + "luat_nhe.py"
    BUOC.append(("giam khao 1 + cham cheo", CHUNG, GK + " j1", KQ + f"luat_nhe_oof_luat{SUF}.npy"))  # oof ghi sau cung
    PRF, GK2, HANG = "luat_nhe_prf_luat_{}" + SUF + ".npy", f"luat_nhe_gk2_luat_jac{SUF}.txt", "luat_nhe_{}_hang_luat_jac" + SUF + ".npy"
else:
    CHUNG, GK = {"DE": ",".join(WORLDS)}, TN + "nhieu_de.py"
    BUOC += [("giam khao 1", CHUNG, GK + " j1", KQ + f"dem_mot_cat100_la63_ca{SUF}.txt"),
             ("cham cheo giam khao 1", CHUNG, GK + " oof", KQ + f"dem_oof_giau{SUF}.npy")]
    PRF, GK2, HANG = "dem_prf_{}" + SUF + ".npy", f"nhieu_de_gk2_jac{SUF}.txt", "nhieu_de_gk2_{}_hang" + SUF + ".npy"  # j2 hoc ban khong jac roi ban jac
for w in WORLDS + ["valid"]:
    BUOC.append((f"[{w}] cot ban cung top", {**CHUNG, **the_gioi(w)}, GK + " prf", KQ + PRF.format(w)))
BUOC.append(("giam khao 2 (diem valid)", CHUNG, GK + " j2", KQ + GK2))
CHAM = {"B": ("cham nua B 1 lan", CHUNG, GK + " B", KQ + HANG.format("B")),
        "test": ("cham test 1 lan", {**CHUNG, "PHAN": "test"}, GK + " test", KQ + HANG.format("test")),
        "kiem": ("kiem tra tai lap test", {**CHUNG, "PHAN": "test", "LUU_DIEM": "1"}, GK + " test", lambda: False)}


def xong(f):
    return f() if callable(f) else os.path.exists(f)


def chay(ten, env, lenh):
    e = {k: v for k, v in os.environ.items() if k not in ("GIAU", "PHAN", "DE", "THEM", "JAC", "LUU_DIEM", "VONG1", "SVD", "VONG")}  # khong de bien cu lot vao
    e.update(env, BO=BO, PYTHONPATH=os.pathsep.join(["Code", "DisGeNET/thu_nghiem"]))
    print(f"\n>>> {ten}: BO={BO} {' '.join(f'{k}={v}' for k, v in env.items())} python {lenh}", flush=True)
    t0 = time.time()
    subprocess.run([sys.executable] + lenh.split(), cwd=GOC, env=e, check=True)
    print(f"<<< {ten}: {(time.time() - t0) / 60:.1f} phut", flush=True)


def main(che_do):
    if che_do in CHAM:
        ten, env, lenh, f = CHAM[che_do]
        thieu = [b[0] for b in BUOC if not xong(b[3])]
        assert not thieu, f"con thieu: {thieu}"
        assert che_do == "kiem" or not xong(f), f"{ten}: da cham roi ({f})"
        return chay(ten, env, lenh)
    assert che_do in ("xem", "chay"), f"khong biet che do {che_do}"
    for ten, env, lenh, f in BUOC:
        if xong(f):
            print(f"[xong] {ten}")
        elif che_do == "xem":
            print(f"[THIEU] {ten}")
        elif lenh is None:
            sys.exit(f"Thieu {f}: hoc ho so tren Kaggle truoc (xem dau file nay), roi chay lai.")
        elif callable(lenh):
            lenh()
        else:
            chay(ten, env, lenh)


if __name__ == "__main__":
    main(CHE_DO)
