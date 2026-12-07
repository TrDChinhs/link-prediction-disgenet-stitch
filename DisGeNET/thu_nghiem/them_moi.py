"""
2 cot moi cho giam khao (THEM=luat,moi trong luat_nhe.py), giong nhau cho ca 500 ung vien cua 1 cau:
  0. chieu cau hoi: 0 = benh -> gen, 1 = gen -> benh
  1. do dong nhat cua dap an da biet: cos ho so trung binh giua moi cap hang xom (dap an da biet) cua nut hoi;
     -1 neu nut hoi co duoi 2 hang xom. Thap = dap an da biet rai rac, phieu va cos de dan sai.
Tinh o dung the gioi cua cau (do thi + ho so cua the gioi do), nhu dem.py cot. Ghi ket_qua/dem_moi_<TEN>.npy (n, 500, 2).
Chay (tu link_prediction):  [GIAU=0] PYTHONPATH="Code;DisGeNET/thu_nghiem" python DisGeNET/thu_nghiem/them_moi.py
"""
import os
import time

import numpy as np
import torch

import bat_ngo as B
import dem

t0 = time.time()
Mb = (B.M > 0).astype(np.float32).tocsr()
En = torch.nn.functional.normalize(dem.ho_so().E.weight.double(), dim=1).detach().numpy()
q = dem.queries(dem.part[dem.KHOA])
n_cau = len(np.load(dem.TEP)["I"])
assert len(q) == n_cau


def dong_nhat(h):
    nb = Mb.indices[Mb.indptr[h]:Mb.indptr[h + 1]]
    nb = nb[nb < len(En)]
    k = len(nb)
    if k < 2:
        return -1.0
    s = En[nb].sum(0)
    return (s @ s - k) / (k * (k - 1))  # = TB cos moi cap khac nhau (vecto don vi)


uh, inv = np.unique(q[:, 0], return_inverse=True)
dn = np.array([dong_nhat(h) for h in uh])[inv]
# tu kiem: cong thuc nhanh = trung binh cos tung cap tinh thang
for h in uh[:50]:
    nb = Mb.indices[Mb.indptr[h]:Mb.indptr[h + 1]]
    nb = nb[nb < len(En)]
    if 2 <= len(nb) <= 300:
        S = En[nb] @ En[nb].T
        assert np.isclose(dong_nhat(h), S[~np.eye(len(nb), dtype=bool)].mean())
F = np.zeros((n_cau, 500, 2), np.float32)
F[..., 0] = q[:, 2][:, None]
F[..., 1] = dn[:, None]
assert np.isfinite(F).all()
np.save(os.path.join(dem.HERE, "ket_qua", f"dem_moi_{dem.TEN}.npy"), F)
print(f"{dem.TEN}: {F.shape} | chieu 1: {F[:, 0, 0].mean():.3f} | dong nhat TB {dn[dn > -1].mean():.3f}, "
      f"duoi 2 hang xom {np.mean(dn == -1) * 100:.1f}% | {time.time() - t0:.0f} s", flush=True)
