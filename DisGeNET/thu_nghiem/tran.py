"""
Tran cua xep hang lai (rerank): ty le cau hoi co dap an nam trong top K cua mo hinh hien tai
(3 seed hoc chung 1024 + phieu cau + tru diem noi tieng, (w, wr, c) = (1, 0, 0.2)).
Xep lai trong top K thi MRR toi da = ty le top K (dua dap an len hang 1); ngoai top K khong cuu duoc.

Chay (tu link_prediction):  PYTHONPATH=Code python DisGeNET/thu_nghiem/tran.py
"""

import sys

if len(sys.argv) == 1:  # mac dinh: 3 seed nhu tron_bac_3seed.txt
    sys.argv += ["../ket_qua_kaggle_chung/ho_so_chung1024_reg0.3_w1.0.pt",
                 "../ket_qua_kaggle_chung/seed12/ho_so_chung1024_reg0.3_w1.0_s1.pt",
                 "../ket_qua_kaggle_chung/seed12/ho_so_chung1024_reg0.3_w1.0_s2.pt"]

from dem_duong import metrics, part  # noqa: E402
from tron_bac import ranks_all  # noqa: E402

G = (1, 0, 0.2)
KS = (1, 10, 20, 50, 100, 200)
for name in ["valid", "test"]:
    r = ranks_all(part[name], [G])[G]
    print(f"{name}: {len(r)} cau, MRR {metrics(r)['MRR']:.4f} | dap an trong top K: "
          + "  ".join(f"K{k} {(r <= k).mean():.3f}" for k in KS), flush=True)
