"""
Lam gon ban khong GPU (2026-11-23, chay qua dem): 1 giam khao thay vi 2, bo thu tung nhom cot, giam khao don dieu.
Chon tren nua A valid; nua B 1 lan cho ban gon chot; khong cham test.
  prf        : "ban cung top" lay top 5 theo diem EASE vong 1 (khong can giam khao 1 / cham cheo 3 phan). 3 cot: cos SVD TB, max,
               Jaccard TB toi top 5 (bo chinh no). GIAU=k cho tung the gioi, khong GIAU: valid -> gon_prf_<TEN>.npy
  hoc <bien> : 1 giam khao, bien "1 gk[ bo <nhom>+<nhom>][ don dieu]", so nua A voi ban 2 giam khao, giam khao 1 cung so the gioi
  B <bien>   : nua B 1 lan
  tq <bien>  : phan dong gop (gain) tung nhom bang chung | ly <bien>: giam khao khong ep co "co ly" khong (nua A)
  gk2 <bien> : y 2 (2026-11-23 cai thien) giam khao 2 = cot cua bien + diem giam khao 1 (oof), cung don dieu
  seed <bien>: y 3, SEEDS=1,2 -> trung binh 3 seed | y 1: bien "1 gk them ngoai le ..." | y 4: bo bot "bo" trong bien
  test <bien>: PHAN=test, cham test 1 lan (nguoi dung dong y 2026-11-23; STITCH truoc do: khong_gpu.py top, cot, svd voi PHAN=test)
Chay (tu link_prediction), luon VONG1=ease SVD=1:
  VONG1=ease SVD=1 [DE=giau,giau1,giau2,giau3] PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/gon.py hoc "1 gk"
"""
import os
import sys
import time

import numpy as np

CHE_DO, BIEN = sys.argv[1], " ".join(sys.argv[2:])
import khong_gpu as K  # noqa: E402  (doc sys.argv[1] khi import)
from dem_gk import fmt, ranks  # noqa: E402
from dem_loc import ci, z  # noqa: E402

R, TEN, SUF = K.R, K.TEN, K.SUF
assert K.SVD, "chay voi SVD=1"
# cot: 0 diem EASE | 1-2 dem duong | 3-4 bac ung vien, nut hoi | 5-8 Jaccard | 9-12 EASE cot/dong (diem, hang) | 13-16 luat cot/dong (diem, hang)
#      | 17-23 SVD giong dap an da biet | 24-26 ban cung top theo EASE
#      | 27-30 "ngoai le" (2026-11-23 cai thien): bang chung cot NGL chia (1 + log bac ung vien) -> chi vao khi bien co " them ngoai le"
NHOM = {"dem duong": [1, 2], "bac": [3, 4], "jaccard": [5, 6, 7, 8], "ease them": [9, 10, 11, 12], "luat": [13, 14, 15, 16],
        "svd": list(range(17, 24)), "ban cung top": [24, 25, 26], "ngoai le": [27, 28, 29, 30]}
NGL = [0, 13, 15, 17]  # diem EASE, diem luat cot / dong, SVD giong dap an (cot dau)
TAT = list(range(31))
DAU = [1, 1, 1, 0, 0] + [1] * 4 + [1, -1, 1, -1] * 2 + [1] * 14  # chieu don dieu: diem, do giong +1; hang -1; bac tu do
assert len(DAU) == len(TAT)
TEP = lambda bien: R + "gon_" + bien.replace(" ", "_").replace("+", "c") + SUF
S10 = "_de_" + "+".join(["giau"] + [f"giau{k}" for k in range(1, 10)])
MOC = {"DisGeNET": {"nhe GPU + luat": "luat_nhe_B_hang_luat.npy", "chinh 10 the gioi": f"luat_nhe_B_hang_luat_jac{S10}.npy"},
       "STITCH": {"nhe GPU": "dem_ban_top_hang.npy", "chinh 10 the gioi": f"nhieu_de_gk2_B_hang{S10}.npy"}}[K.C.BO]  # hang valid cac ban da chot


def ghi(s):
    print(s, flush=True)
    with open(R + "gon.txt", "a", encoding="utf-8") as f:
        f.write(time.strftime("%m-%d %H:%M ") + s + "\n")


def doc_bien(ten, cot_them=()):  # -> (cot, tham so lgb them, zn); "1 gk[ them ngoai le][ bo ..][ tho| z][ don dieu[ nang][ tru ..]]"
    # cot_them: cot ngoai F (sau TAT) di kem giam khao, chieu don dieu +1 (gk2: diem giam khao 1)
    ngl, ten = " them ngoai le" in ten, ten.replace(" them ngoai le", "")
    ten, tru = ten.split(" tru ") if " tru " in ten else (ten, "")
    tu_do = {j for b in tru.split("+") if b for j in NHOM[b]}
    dd = next((c for d, c in ((" don dieu nang", "advanced"), (" don dieu", "intermediate")) if ten.endswith(d)), None)
    ten = ten[:ten.rfind(" don dieu")] if dd else ten
    # mac dinh moi cot vao giam khao 2 dang (so tho + so chuan hoa theo cau, dem_mot.X "ca"); tho / z: chi 1 dang
    zn = False if ten.endswith(" tho") else True if ten.endswith(" z") else "ca"
    ten = ten.removesuffix(" tho").removesuffix(" z")
    bo = ten.split(" bo ", 1)[1].split("+") if " bo " in ten else []
    assert ten.split(" bo ")[0] == "1 gk" and all(b in NHOM for b in bo), ten
    cot = [j for j in TAT if not any(j in NHOM[b] for b in bo + ([] if ngl else ["ngoai le"]))] + list(cot_them)
    # don dieu: chieu DAU cho moi dang cua moi cot + cot thu hang vong 1 (lon = te)
    dau = [0 if j in tu_do else 1 if j >= len(TAT) else DAU[j] for j in cot]
    them = dict(monotone_constraints=dau * (2 if zn == "ca" else 1) + [-1], monotone_constraints_method=dd) if dd else {}
    return cot, them, zn


def nap(T, ten):  # nhu khong_gpu.nap_gk, cot ban cung top lay tu gon_prf
    tens = T.D.DE if ten == "giau" else [ten]
    mo = lambda f: (T.D.Gop([np.load(R + f.format(t), mmap_mode="r") for t in tens]) if len(tens) > 1
                    else np.load(R + f.format(tens[0]), mmap_mode="r"))
    return NgoaiLe(T.Ghep(T.D.Fg if ten == "giau" else T.D.Fv, *[mo(f"ease_{c}_{{}}.npy") for c in K.THEM], mo("gon_prf_{}.npy")))


class NgoaiLe:  # them 4 cot 27-30 tinh ngay luc doc: bang chung "vuot muc pho bien" (cot 3 = log1p bac ung vien)
    def __init__(s, F):
        s.F = F

    def __getitem__(s, i):
        x = np.asarray(s.F[i])
        assert x.shape[2] == 27
        return np.concatenate([x, x[..., NGL] / (1 + x[..., 3:4])], 2)


def prf():
    import bat_ngo as B
    T, _ = K.bt()
    I, t0 = np.load(R + f"ease_top_{TEN}.npz")["I"], time.time()
    F0 = np.array(np.load(R + f"ease_cot_{TEN}.npy", mmap_mode="r")[:, :, 0])
    Mb = (B.M > 0).astype(np.float32).tocsr()
    # giam khao bang 0 -> top 5 theo z(diem EASE); bo cot 0 cua ban_top_cot (= z diem EASE, da co)
    F = np.ascontiguousarray(T.ban_top_cot(F0, np.zeros_like(F0), Mb, np.asarray(Mb.sum(1)).ravel(), K.vec_svd(), I, TEN)[..., 1:])
    assert F.shape == I.shape + (3,) and np.isfinite(F).all()
    np.save(R + f"gon_prf_{TEN}.npy", F)
    ghi(f"gon prf {TEN}: {F.shape}, TB {F.reshape(-1, 3).mean(0).round(4)}, {time.time() - t0:.0f} s")


def so_sanh(D, r, ten):
    so = {}
    if os.path.exists(R + f"khong_gpu_svd{SUF}_gk1.npy"):  # ban khong GPU 2 giam khao cung so the gioi (STITCH: chua co)
        s1 = z(np.load(R + f"khong_gpu_svd{SUF}_gk1.npy"))
        so = {"2 gk": np.load(R + f"khong_gpu_svd{SUF}_hang.npy"), "gk1": ranks(s1 + K.tot(D, s1) * D.zc, D.lv, D.rv)}
    goc = ten.split(" don dieu")[0].removesuffix(" tho").removesuffix(" z")  # cung bo cot, giam khao tu do 2 dang
    for t in {"1 gk", goc} - {ten}:
        if os.path.exists(TEP(t) + "_hang.npy"):
            so[t] = np.load(TEP(t) + "_hang.npy")
    so.update({t: np.load(R + f) for t, f in MOC.items()})
    A = D.A
    for t, r0 in so.items():
        ghi(f"   so voi {t}: A {fmt(r0[A])} | {ci(1 / r[A], 1 / r0[A])} | H@1 {ci(r[A] <= 1, r0[A] <= 1)} | H@10 {ci(r[A] <= 10, r0[A] <= 10)}")


def hoc():
    T, D = K.bt()
    cot, them, zn = doc_bien(BIEN)
    assert T.zn == "ca"  # thu tu dac trung ma doc_bien gia dinh
    T.zn = zn  # hoc_gk / du_doan (ban_top, nhieu_de) doc zn cua module luc goi
    Fg, Fv, t0 = nap(T, "giau"), nap(T, "valid"), time.time()
    assert Fv[np.arange(2)].shape[2] == len(TAT)
    m = T.hoc_gk(Fg, D.lg, np.flatnonzero(D.lg >= 0), cot, **them)
    s = z(T.du_doan(m, Fv, np.arange(len(D.lv)), cot))
    mu = K.tot(D, s)
    r = ranks(s + mu * D.zc, D.lv, D.rv)
    np.save(TEP(BIEN) + ".npy", s)
    np.save(TEP(BIEN) + "_hang.npy", r)
    open(TEP(BIEN) + ".txt", "w").write(m.booster_.model_to_string())
    ghi(f"== gon {BIEN}{SUF} ({len(cot)} cot, {m.best_iteration_} cay, {time.time() - t0:.0f} s) mu {mu}: A {fmt(r[D.A])}")
    so_sanh(D, r, BIEN)


def luu_hang(T, D, s, ten, m, t0, ncot):  # nhu cuoi hoc(), cho gk2 / seed
    mu = K.tot(D, s)
    r = ranks(s + mu * D.zc, D.lv, D.rv)
    np.save(TEP(ten) + ".npy", s)
    np.save(TEP(ten) + "_hang.npy", r)
    if m is not None:
        open(TEP(ten) + ".txt", "w").write(m.booster_.model_to_string())
    ghi(f"== gon {ten}{SUF} ({ncot} cot, {m.best_iteration_ if m else '-'} cay, {time.time() - t0:.0f} s) mu {mu}: A {fmt(r[D.A])}")
    so_sanh(D, r, ten)
    r0 = np.load(TEP(BIEN) + "_hang.npy")
    ghi(f"   so voi chinh no 1 gk ({BIEN}): {ci(1 / r[D.A], 1 / r0[D.A])} | H@10 {ci(r[D.A] <= 10, r0[D.A] <= 10)}")


def gk2():  # y 2: giam khao 2 cung cot + diem giam khao 1 (oof 3 phan tren de, nhu khong_gpu.j1), cung kieu don dieu (+1 cho cot moi)
    T, D = K.bt()
    cot, them, zn = doc_bien(BIEN, [len(TAT)])
    T.zn, t0 = zn, time.time()
    Fg, Fv = nap(T, "giau"), nap(T, "valid")
    c1, th1, _ = doc_bien(BIEN)
    fo = TEP(BIEN) + "_oof.npy"
    if not os.path.exists(fo):
        n, phan = len(D.lg), np.random.default_rng(7).integers(0, 3, len(D.lg))
        o = np.zeros((n, 500), np.float32)
        for k in range(3):
            mk = T.hoc_gk(Fg, D.lg, np.flatnonzero((phan != k) & (D.lg >= 0)), c1, **th1)
            o[phan == k] = T.du_doan(mk, Fg, np.flatnonzero(phan == k), c1)
            print(f"oof phan {k}: {mk.best_iteration_} cay, {time.time() - t0:.0f} s", flush=True)
        np.save(fo, z(o))
    o, s1 = np.load(fo, mmap_mode="r"), np.load(TEP(BIEN) + ".npy")  # s1 = z(giam khao 1 hoc tren ca de) tren valid
    assert o.shape == (len(D.lg), 500) and s1.shape == (len(D.lv), 500)
    G2, V2 = T.Ghep(Fg, o[..., None]), T.Ghep(Fv, s1[..., None])
    m = T.hoc_gk(G2, D.lg, np.flatnonzero(D.lg >= 0), cot, **them)
    luu_hang(T, D, z(T.du_doan(m, V2, np.arange(len(D.lv)), cot)), BIEN + " gk2", m, t0, len(cot))


def seed():  # y 3: hoc lai voi seed khac (SEEDS=1,2), trung binh z(diem) voi giam khao seed 0 da luu
    T, D = K.bt()
    cot, them, zn = doc_bien(BIEN)
    T.zn, t0 = zn, time.time()
    Fg, Fv = nap(T, "giau"), nap(T, "valid")
    ss = [np.load(TEP(BIEN) + ".npy")]
    for k in map(int, os.environ.get("SEEDS", "1,2").split(",")):
        f = TEP(BIEN) + f"_seed{k}.npy"
        if not os.path.exists(f):
            m = T.hoc_gk(Fg, D.lg, np.flatnonzero(D.lg >= 0), cot, seed=k, **them)
            np.save(f, z(T.du_doan(m, Fv, np.arange(len(D.lv)), cot)))
            print(f"seed {k}: {m.best_iteration_} cay, {time.time() - t0:.0f} s", flush=True)
        ss.append(np.load(f))
    luu_hang(T, D, z(np.mean(ss, 0)), BIEN + f" {len(ss)} seed", None, t0, len(cot))


def nua_b():
    _, D = K.bt()
    f = TEP(BIEN) + "_B.txt"
    assert not os.path.exists(f), "nua B da cham roi"
    r, B = np.load(TEP(BIEN) + "_hang.npy"), ~D.A
    so = ({"2 gk": f"khong_gpu_svd{SUF}_hang.npy"} if os.path.exists(R + f"khong_gpu_svd{SUF}_hang.npy") else {}) | MOC
    ghi(f"NUA B gon {BIEN}{SUF}: {fmt(r[B])}")
    for t, fn in so.items():
        r0 = np.load(R + fn)
        ghi(f"   so voi {t}: B {fmt(r0[B])} | {ci(1 / r[B], 1 / r0[B])} | H@1 {ci(r[B] <= 1, r0[B] <= 1)} | H@10 {ci(r[B] <= 10, r0[B] <= 10)}")
    open(f, "w").write(fmt(r[B]))


def tam_quan_trong():  # phan dong gop (gain) cua tung nhom bang chung trong giam khao da luu, cho bao cao
    import lightgbm as lgb
    cot, _, zn = doc_bien(BIEN)
    k = 2 if zn == "ca" else 1
    g = lgb.Booster(model_str=open(TEP(BIEN) + ".txt").read()).feature_importance("gain")
    assert len(g) == k * len(cot) + 1  # moi dang cua moi cot, + vi tri trong danh sach vong 1
    ten = {j: t for t, cs in NHOM.items() for j in cs} | {0: "diem EASE"}
    kq = {"vi tri vong 1": g[-1]}
    for i, j in enumerate(cot * k):
        kq[ten[j]] = kq.get(ten[j], 0) + g[i]
    ghi(f"tam quan trong {BIEN}{SUF}: " + ", ".join(f"{t} {v / g.sum():.1%}" for t, v in sorted(kq.items(), key=lambda x: -x[1])))


def co_ly(n=2000, top=20, lan=5):  # giam khao KHONG ep co "co ly" khong: day 1 bang chung cua 1 ung vien top 20 manh len
    import lightgbm as lgb  # (giu nguyen moi thu khac, ke ca vi tri vong 1) -> diem cua chinh no giam bao nhieu % so lan. Chi nua A.
    T, D = K.bt()
    cot, _, zn = doc_bien(BIEN)
    g, rng = lgb.Booster(model_str=open(TEP(BIEN) + ".txt").read()), np.random.default_rng(0)
    n = min(n, int(D.A.sum()))
    F = nap(T, "valid")[np.sort(rng.choice(np.flatnonzero(D.A), n, replace=False))]
    q, X = np.arange(n), lambda F: D.X(F, np.arange(n), cot, zn)
    s0 = g.predict(X(F)).reshape(n, 500)
    tp, kq = np.argsort(-s0, 1)[:, :top], {}
    # day ca nhom cung luc (diem tang thi hang cung tot len, nhu thuc te); bac (do pho bien) khong co chieu "dung" -> bo qua
    for t, js in ({"diem EASE": [0]} | {t: cs for t, cs in NHOM.items() if t != "bac"}).items():
        js = [j for j in js if j in cot]
        if not js:
            continue
        d = np.array([DAU[j] * 0.25 * F[:, :, j].std() for j in js], np.float32)  # cot hang: giam hang = manh len
        for _ in range(lan):
            c, F2 = tp[q, rng.integers(0, top, n)], F.copy()
            F2[q[:, None], c[:, None], js] += d
            s1, sc = g.predict(X(F2)[q * 500 + c]), s0[q, c]
            dh = (s0 > s1[:, None]).sum(1) - (sc > s1) - (s0 > sc[:, None]).sum(1)  # doi hang (duong = tut), ung vien khac giu diem cu
            kq.setdefault(t, []).append(np.stack([s1 - sc, dh]))
    kq = {t: np.concatenate(v, 1) for t, v in kq.items()}
    kq["tat ca"] = np.concatenate(list(kq.values()), 1)
    ghi(f"co ly {BIEN}{SUF} (nua A, {n} cau, top {top}, day ca nhom 0.25 do lech chuan): " + ", ".join(
        f"{t} giam diem {(v[0] < -1e-9).mean():.1%} tut hang {(v[1] > 0).mean():.1%} len hang {(v[1] < 0).mean():.1%} TB {v[1].mean():+.2f}"
        for t, v in kq.items()))


MOC_TEST = {"DisGeNET": {"2 gk": "khong_gpu_svd_test_hang.npy", "nhe GPU + luat": "luat_nhe_test_hang_luat.npy",
                         "chinh 10 the gioi": f"luat_nhe_test_hang_luat_jac{S10}.npy"},
            "STITCH": {"nhe GPU": "dem_ban_top_test_hang.npy", "chinh 10 the gioi": f"nhieu_de_gk2_test_hang{S10}.npy"}}[K.C.BO]


def test():  # PHAN=test (sau khong_gpu.py top, cot, svd voi PHAN=test), cham 1 lan (nguoi dung dong y 2026-11-23)
    import lightgbm as lgb

    import bat_ngo as B
    from dem_loc import nap as nap_phan
    f = TEP(BIEN) + "_test_hang.npy"
    assert TEN == "test" and not os.path.exists(f), "chay voi PHAN=test, 1 lan"
    T, D = K.bt()
    cot, _, zn = doc_bien(BIEN)
    T.zn = zn
    s0, g = np.load(TEP(BIEN) + ".npy"), lgb.Booster(model_str=open(TEP(BIEN) + ".txt").read())
    mu, i0 = K.tot(D, s0), np.arange(1000)
    assert np.allclose(ranks(s0 + mu * D.zc, D.lv, D.rv), np.load(TEP(BIEN) + "_hang.npy"))  # dung hang valid da bao
    assert np.allclose(z(T.du_doan(g, nap(T, "valid"), i0, cot)), s0[i0], atol=1e-4)  # giam khao nap lai ra dung diem valid
    Ft, lt, rt = nap_phan("test")
    them = [np.load(R + f"ease_{c}_test.npy", mmap_mode="r") for c in K.THEM]
    I, F0 = np.load(R + "ease_top_test.npz")["I"], np.array(Ft[:, :, 0])
    Mb = (B.M > 0).astype(np.float32).tocsr()  # ban cung top nhu prf: top 5 theo diem EASE
    P = np.ascontiguousarray(T.ban_top_cot(F0, np.zeros_like(F0), Mb, np.asarray(Mb.sum(1)).ravel(), K.vec_svd(), I, TEN)[..., 1:])
    r = ranks(z(T.du_doan(g, NgoaiLe(T.Ghep(Ft, *them, P)), np.arange(len(lt)), cot)) + mu * z(F0), lt, rt)
    np.save(f, r)
    ghi(f"== TEST 1 lan gon {BIEN}{SUF} mu {mu}, {len(r)} cau: {fmt(r)} | vong 1 EASE {fmt(rt)}")
    for t, fn in MOC_TEST.items():
        r0 = np.load(R + fn)
        assert len(r0) == len(r)
        ghi(f"   so voi {t}: test {fmt(r0)} | {ci(1 / r, 1 / r0)} | H@1 {ci(r <= 1, r0 <= 1)} | H@10 {ci(r <= 10, r0 <= 10)}")


if __name__ == "__main__":
    {"prf": prf, "hoc": hoc, "B": nua_b, "tq": tam_quan_trong, "ly": co_ly, "test": test, "gk2": gk2, "seed": seed}[CHE_DO]()
