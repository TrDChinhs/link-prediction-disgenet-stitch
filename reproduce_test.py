"""Recompute the test ranks from the saved model (profile + two judges) and the training graph, then compare them with
the ranks that were reported. Nothing is trained and no choice depends on the result.

    python reproduce_test.py DisGeNET        (~1-3 h on a laptop CPU, intermediate arrays cached in work/)
    python reproduce_test.py STITCH          (a few minutes)
    python reproduce_test.py DisGeNET --legacy ../link_prediction/DisGeNET/ket_qua    (also compare each step with the research code's arrays)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

from kgrerank.data import Dataset, queries  # noqa: E402
from kgrerank.features import Rules, base_features, jaccard_features, rule_features, same_top_features  # noqa: E402
from kgrerank.graph import Graph, Votes  # noqa: E402
from kgrerank.judges import Concat, load_judge, predict  # noqa: E402
from kgrerank.metrics import fmt, paired_ci, rerank, zscore  # noqa: E402
from kgrerank.profiles import load_profile  # noqa: E402
from kgrerank.stage1 import shortlist  # noqa: E402


def log(s):
    print(time.strftime("%H:%M:%S ") + s, flush=True)


def cached(path, make):
    """Compute once, then reuse (a rerun after an interruption continues where it stopped)."""
    if os.path.exists(path):
        return dict(np.load(path)) if path.endswith(".npz") else np.load(path)
    x = make()
    if isinstance(x, dict):
        np.savez(path, **x)
    else:
        np.save(path, x)
    return x


def compare(name, new, legacy_dir, legacy_file, key=None):
    if not legacy_dir or not os.path.exists(os.path.join(legacy_dir, legacy_file)):
        return
    old = np.load(os.path.join(legacy_dir, legacy_file), mmap_mode="r")
    old = old[key] if key else np.asarray(old)
    same = np.array_equal(new, old) if new.dtype.kind in "iu" else np.allclose(new, old, rtol=1e-5, atol=1e-5)
    log(f"  check {name} against research code: {'identical' if same else 'DIFFERENT, max abs diff %.3g' % np.abs(new.astype(float) - old).max()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["DisGeNET", "STITCH"])
    ap.add_argument("--legacy", help="folder with the research code's test arrays (optional, for step-by-step checks)")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(HERE, "configs", a.dataset.lower() + ".json")))
    models, work = os.path.join(HERE, "models", a.dataset), os.path.join(HERE, "work", a.dataset)
    os.makedirs(work, exist_ok=True)
    w = lambda f: os.path.join(work, f)

    ds = Dataset(os.path.join(HERE, cfg["data_dir"]))
    g = Graph(ds)
    k = cfg["stage1_knobs"]
    votes = Votes(g, k["alpha"], k["beta"], k["offset"], k["gamma"])
    profile = load_profile(os.path.join(models, "profile.pt"))
    q = queries(ds.parts["test"])
    log(f"{a.dataset}: {ds.n} nodes, {len(ds.train)} train edges, {len(q)} test questions")

    top = cached(w("test_shortlist.npz"), lambda: shortlist(ds, votes, profile, q, k, log))
    compare("shortlist", top["I"], a.legacy, "dem_top_test.npz", "I")
    base = cached(w("test_base.npy"), lambda: base_features(ds, votes, profile, q, top, log))
    compare("16 base columns", base, a.legacy, "dem_cot_test.npy")
    extra1, extra2 = [], []
    if cfg["rules_k"]:
        rules = cached(w("test_rules.npy"), lambda: rule_features(ds, Rules(ds, cfg["rules_k"]), q, top["I"]))
        compare("rule columns", rules, a.legacy, "dem_luat_test.npy")
        extra1 = [rules]
    if cfg["judge2_uses_jaccard"]:
        jac = cached(w("test_jaccard.npy"), lambda: jaccard_features(g, q, top["I"]))
        compare("Jaccard columns", jac, a.legacy, "dem_jac_test.npy")
        extra2 = [jac]

    log("judge 1")
    s1 = predict(load_judge(os.path.join(models, "judge1.txt")), Concat(base, *extra1))
    log("same-top columns")
    st = same_top_features(base[:, :, 0], s1, g, profile, top["I"], cfg["same_top_mu0"])
    log("judge 2")
    s2 = predict(load_judge(os.path.join(models, "judge2.txt")), Concat(base, st, *extra2, *extra1))
    final = zscore(s2) + cfg["final_mu"] * zscore(base[:, :, 0])
    r = rerank(final, top["label"], top["r1"])
    np.save(w("test_ranks.npy"), r)

    ref = np.load(os.path.join(HERE, "results", a.dataset.lower() + "_test_ranks_reported.npy"))
    log(f"recomputed test: {fmt(r)}")
    log(f"reported test  : {fmt(ref)}")
    same = np.allclose(r, ref)
    log(f"identical ranks: {same} ({(r == ref).mean() * 100:.2f}% of questions equal; MRR difference {paired_ci(1 / r, 1 / ref)})")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
