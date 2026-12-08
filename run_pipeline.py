"""Train the main model from scratch: 11 profiles (real world + 10 practice worlds), clue columns, judge 1, judge 2.
Every step writes its output to work/<dataset>/train/ and is skipped when that file exists, so an interrupted run continues.

    python run_pipeline.py DisGeNET            list the steps and which are done
    python run_pipeline.py DisGeNET run        run the missing steps, then report half A of valid (used for every choice)
    python run_pipeline.py DisGeNET half-b     score half B of valid once
    python run_pipeline.py DisGeNET test       score test once (only for a finished version) and save the model to models/

Profiles need a GPU for DisGeNET (~105 min each on a T4); STITCH runs on a CPU (~48 min each).
The stage-1 knobs are searched on practice world 0 when the config has none ("stage1_knobs": null).
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

from kgrerank.data import Dataset, queries, world_name  # noqa: E402
from kgrerank.features import Rules, base_features, jaccard_features, rule_features, same_top_features  # noqa: E402
from kgrerank.graph import Graph, Votes  # noqa: E402
from kgrerank.judges import Concat, Stack, choose_mu, half_a, load_judge, out_of_fold, predict, train_judge  # noqa: E402
from kgrerank.metrics import fmt, rerank, zscore  # noqa: E402
from kgrerank.profiles import load_profile, save_profile, train_profile  # noqa: E402
from kgrerank.stage1 import search_knobs, shortlist  # noqa: E402


def log(s):
    print(time.strftime("%H:%M:%S ") + s, flush=True)


class Run:
    def __init__(self, dataset):
        self.cfg = json.load(open(os.path.join(HERE, "configs", dataset.lower() + ".json")))
        self.name, self.data_dir = dataset, os.path.join(HERE, self.cfg["data_dir"])
        self.dir = os.path.join(HERE, "work", dataset, "train")
        os.makedirs(self.dir, exist_ok=True)
        self.worlds = list(range(self.cfg["n_practice_worlds"]))
        self.knob_file = self.path("stage1_knobs.json")

    def path(self, f):
        return os.path.join(self.dir, f)

    # ---------- one world: profile, shortlist, clue columns ----------
    def world(self, world, split):
        """world None + split 'valid' / 'test' = real world; world k + 'practice' = practice world k."""
        ds = Dataset(self.data_dir, world)
        w = world_name(world)
        p = self.path(f"profile_{w}.pt")
        if not os.path.exists(p):
            log(f"[{w}] training profile")
            pc = self.cfg["profile"]
            m, ep = train_profile(ds, pc["dim"], pc["reg"], pc["vote_weight"], pc["epochs"], pc["seed"], log=log)
            save_profile(m, pc["dim"], p)
            log(f"[{w}] best epoch {ep}")
        profile, g = load_profile(p), Graph(ds)
        k = self.knobs()
        votes = Votes(g, k["alpha"], k["beta"], k["offset"], k["gamma"])
        q = queries(ds.question_part(split))
        tag = split if world is None else w
        top = self._cached(f"shortlist_{tag}.npz", lambda: shortlist(ds, votes, profile, q, k, log))
        out = {"top": top, "base": self._cached(f"base_{tag}.npy", lambda: base_features(ds, votes, profile, q, top, log)),
               "g": g, "profile": profile}
        if self.cfg["judge2_uses_jaccard"]:
            out["jaccard"] = self._cached(f"jaccard_{tag}.npy", lambda: jaccard_features(g, q, top["I"]))
        if self.cfg["rules_k"]:
            out["rules"] = self._cached(f"rules_{tag}.npy", lambda: rule_features(ds, Rules(ds, self.cfg["rules_k"]), q, top["I"]))
        return out

    def knobs(self):
        if self.cfg.get("stage1_knobs"):
            return self.cfg["stage1_knobs"]
        if not os.path.exists(self.knob_file):
            ds = Dataset(self.data_dir, 0)
            log("searching stage-1 knobs on practice world 0")
            k = search_knobs(ds, Graph(ds), load_profile(self.path("profile_practice0.pt")), queries(ds.question_part("practice")), log=log)
            json.dump(k, open(self.knob_file, "w"), indent=1)
        return json.load(open(self.knob_file))

    def _cached(self, f, make):
        p = self.path(f)
        if not os.path.exists(p):
            log(f"computing {f}")
            x = make()
            if isinstance(x, dict):
                np.savez(p, **x)
            else:
                np.save(p, x)
        return dict(np.load(p)) if f.endswith(".npz") else np.load(p, mmap_mode="r")

    # ---------- judges ----------
    def cols1(self, w):
        return [w["base"]] + ([w["rules"]] if "rules" in w else [])

    def cols2(self, w, st):
        return [w["base"], st] + ([w["jaccard"]] if "jaccard" in w else []) + ([w["rules"]] if "rules" in w else [])

    def train(self):
        P = [self.world(k, "practice") for k in self.worlds]
        V = self.world(None, "valid")
        label = np.concatenate([p["top"]["label"] for p in P])
        F1 = Concat(*[Stack([c[j] for c in map(self.cols1, P)]) for j in range(len(self.cols1(P[0])))])
        if not os.path.exists(self.path("judge1.txt")):
            log(f"judge 1 on {(label >= 0).sum()} practice questions")
            m = train_judge(F1, label, np.flatnonzero(label >= 0))
            open(self.path("judge1.txt"), "w").write(m.model_to_string())
            np.save(self.path("judge1_valid.npy"), predict(m, Concat(*self.cols1(V))))
        oof = self._cached("judge1_oof.npy", lambda: out_of_fold(F1, label, log=log))
        mu0, off = self.cfg["same_top_mu0"], np.cumsum([0] + [len(p["top"]["label"]) for p in P])
        st = [self._cached(f"same_top_{world_name(k)}.npy", lambda k=k: same_top_features(
            P[k]["base"][:, :, 0], oof[off[k]:off[k + 1]], P[k]["g"], P[k]["profile"], P[k]["top"]["I"], mu0)) for k in self.worlds]
        st_v = self._cached("same_top_valid.npy", lambda: same_top_features(
            V["base"][:, :, 0], np.load(self.path("judge1_valid.npy")), V["g"], V["profile"], V["top"]["I"], mu0))
        if not os.path.exists(self.path("judge2.txt")):
            cols = [self.cols2(p, s) for p, s in zip(P, st)]
            F2 = Concat(*[Stack([c[j] for c in cols]) for j in range(len(cols[0]))])
            log("judge 2")
            m = train_judge(F2, label, np.flatnonzero(label >= 0))
            open(self.path("judge2.txt"), "w").write(m.model_to_string())
            np.save(self.path("judge2_valid.npy"), zscore(predict(m, Concat(*self.cols2(V, st_v)))))
        s, top = np.load(self.path("judge2_valid.npy")), V["top"]
        z0, A = zscore(np.asarray(V["base"][:, :, 0])), half_a(len(top["label"]))
        mu = choose_mu(s, z0, top["label"], top["r1"], A)
        r = rerank(s + mu * z0, top["label"], top["r1"])
        log(f"valid half A (mu {mu}): {fmt(r[A])} | stage 1 alone: {fmt(top['r1'][A])}")
        return r, mu, A

    def score_once(self, what):
        f = self.path(f"{what}_ranks.npy")
        assert not os.path.exists(f), f"{what} was already scored ({f}); a version is scored once"
        r, mu, A = self.train()
        if what == "half-b":
            log(f"valid half B (mu {mu}): {fmt(r[~A])}")
            return np.save(f, r)
        T = self.world(None, "test")
        s1 = predict(load_judge(self.path("judge1.txt")), Concat(*self.cols1(T)))
        st = same_top_features(T["base"][:, :, 0], s1, T["g"], T["profile"], T["top"]["I"], self.cfg["same_top_mu0"])
        s2 = zscore(predict(load_judge(self.path("judge2.txt")), Concat(*self.cols2(T, st))))
        rt = rerank(s2 + mu * zscore(np.asarray(T["base"][:, :, 0])), T["top"]["label"], T["top"]["r1"])
        np.save(f, rt)
        log(f"TEST (scored once, mu {mu}): {fmt(rt)}")
        dst = os.path.join(HERE, "models", self.name + "_retrained")
        os.makedirs(dst, exist_ok=True)
        for a, b in (("profile_real.pt", "profile.pt"), ("judge1.txt", "judge1.txt"), ("judge2.txt", "judge2.txt")):
            shutil.copy(self.path(a), os.path.join(dst, b))
        log(f"model saved to {dst} (final mu {mu})")

    def status(self):
        steps = [f"profile_{world_name(w)}.pt" for w in [None] + self.worlds] + [f"shortlist_{world_name(k)}.npz" for k in self.worlds] + \
                ["shortlist_valid.npz", "judge1.txt", "judge1_oof.npy", "judge2.txt", "half-b_ranks.npy", "test_ranks.npy"]
        for f in steps:
            print(("[done]    " if os.path.exists(self.path(f)) else "[missing] ") + f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["DisGeNET", "STITCH"])
    ap.add_argument("mode", nargs="?", default="status", choices=["status", "run", "half-b", "test"])
    a = ap.parse_args()
    run = Run(a.dataset)
    {"status": run.status, "run": run.train, "half-b": lambda: run.score_once("half-b"), "test": lambda: run.score_once("test")}[a.mode]()
