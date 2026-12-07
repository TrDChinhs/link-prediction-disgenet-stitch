"""
Do 4 num (alpha, beta, dem, gamma) cua dem cau bat ngo (bat_ngo.py) tren do thi day du 33k nut.
  Vong tho: luoi buoc 0,25 tren 2000 canh valid (nhanh, on) -> 3 bo dau chay du valid.
  Vong tinh: tu bo tot nhat, lan luot nhich tung num (+-0,05 / +-0,1; dem nhan 0,5..2) tren du valid,
             nhan buoc nao tang, lap den khi khong num nao tang (toi da 3 luot).
Chi chon tren valid; test cham 1 lan o tron_bat_ngo.py voi bo thang.

Chay:  PYTHONPATH=Code python DisGeNET/thu_nghiem/do_num.py   (CPU, ~40 phut) -> ket_qua/do_num.txt (dong cuoi = bo thang)
"""

import itertools

import numpy as np

import bat_ngo as B

TH0 = list(itertools.product([0.75, 1, 1.25, 1.5], [0.25, 0.5, 0.75], [0.1, 0.3, 1], [0.25, 0.5, 0.75, 1, 1.25]))
seen = {}


def mrr(cfg, pairs):
    cfg = tuple(round(float(x), 3) for x in cfg)
    key = (cfg, len(pairs))
    if key not in seen:
        if len(B._cg) > 4:  # moi gamma giu 1 mang 7 trieu so; xoa bot cho do ton RAM
            B._cg.clear()
        seen[key] = B.metrics(B.ranks(pairs, cfg))["MRR"]
        print(f"  {'du valid' if len(pairs) == len(B.part['valid']) else '2000 cau'} {cfg}: {seen[key]:.4f}", flush=True)
    return seen[key]


def neighbours(cfg, i):
    x = cfg[i]
    vals = [x * f for f in (0.5, 0.75, 1.33, 2)] if i == 2 else [x + d for d in (-0.1, -0.05, 0.05, 0.1)]
    return [cfg[:i] + (v,) + cfg[i + 1:] for v in vals if v >= 0]


if __name__ == "__main__":
    full = B.part["valid"]
    sub = full[np.random.default_rng(0).permutation(len(full))[:2000]]
    print("VONG THO", len(TH0), "bo")
    top = sorted(TH0, key=lambda c: mrr(c, sub), reverse=True)[:3]
    best = max(top, key=lambda c: mrr(c, full))
    print("VONG TINH bat dau tu", best, f"du valid {mrr(best, full):.4f}")
    for lap in range(3):
        moved = False
        for i in range(4):
            cand = max(neighbours(best, i), key=lambda c: mrr(c, full))
            if mrr(cand, full) > mrr(best, full):
                best, moved = tuple(round(x, 3) for x in cand), True
        print(f"het luot {lap + 1}: {best} du valid {mrr(best, full):.4f}", flush=True)
        if not moved:
            break
    print("so sanh: (1, 0.5, 0.3, 0.5) du valid", f"{mrr((1, 0.5, 0.3, 0.5), full):.4f}")
    print("BO THANG (alpha, beta, dem, gamma):", *best)
