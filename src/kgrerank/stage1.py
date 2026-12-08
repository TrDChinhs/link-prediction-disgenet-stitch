"""Stage 1: profile score + similarity-weighted votes - degree penalty; keep the top 500 candidates per question.

score = log_softmax(profile) + vote_weight * log(vote share) - degree_penalty * log(deg + 1)
"""
import time

import numpy as np
import torch

from .metrics import rank_true
from .profiles import unit_rows

SHORTLIST = 500
SIM_POWER = 2  # p in exp(p * cos) of the votes
VOTE_SCALE = 1.5  # vote weight = searched weight x 1.5 (chosen on half A of valid)


@torch.no_grad()
def shortlist(ds, votes, profile, q, knobs, log=print):
    """Returns I (candidate ids), base / profile / vote scores of the candidates, r1 (answer rank over all nodes),
    label (answer position in I, -1 if missing)."""
    n_rel = profile.R.weight.shape[0] // 2
    En = unit_rows(profile, torch.float64)
    logdeg = torch.log(torch.as_tensor(votes.g.deg[:ds.n]).double() + 1)
    w = knobs["vote_weight"] * VOTE_SCALE
    I, BA, CP, LV, R, t0 = [], [], [], [], [], time.time()
    for i in range(0, len(q), 500):
        h, t, d = q[i:i + 500].T
        cp = torch.log_softmax(profile(torch.as_tensor(h), torch.as_tensor(d * n_rel))[0].double(), 1)
        x = torch.as_tensor(np.stack([votes(a, SIM_POWER, En) for a in h]))
        lv = torch.log(x / (x.sum(1, keepdim=True) + 1e-12) + 1e-6)
        s = cp + w * lv - knobs["degree_penalty"] * logdeg
        filt = ds.filters(q[i:i + 500])
        R.append(rank_true(s, torch.as_tensor(t), filt).numpy())
        for j, f in enumerate(filt):
            s[j, list(f)] = -float("inf")
        idx = s.topk(SHORTLIST, 1).indices
        I.append(idx.numpy().astype(np.int32))
        BA.append(s.gather(1, idx).float().numpy()); CP.append(cp.gather(1, idx).float().numpy()); LV.append(lv.gather(1, idx).float().numpy())
        if i % 10000 == 0:
            log(f"stage 1: {i + len(h)}/{len(q)} questions, {time.time() - t0:.0f} s")
    I, R = np.concatenate(I), np.concatenate(R)
    hit = I == q[:, 1:2]
    label = np.where(hit.any(1), hit.argmax(1), -1)
    assert (label[R <= 400] >= 0).all()  # a highly ranked answer must be in the shortlist
    return dict(I=I, base=np.concatenate(BA), cp=np.concatenate(CP), lv=np.concatenate(LV), r1=R, label=label)


KNOB_NAMES = ("alpha", "beta", "offset", "gamma", "degree_penalty", "vote_weight")
KNOB_BOUNDS = [(0, 1.5), (0, 1.5), (0.01, 10), (0, 1.5), (0, 1), (0, 3)]
KNOB_START = (0, 0, 1, 0, 0, 1)  # neutral start: plain bridge counting, no degree penalty


@torch.no_grad()
def search_knobs(ds, g, profile, q, n_questions=2000, max_evals=200, log=print):
    """Powell search of the stage-1 knobs on practice-world questions, maximising MRR (plain votes, no similarity weighting)."""
    from scipy.optimize import minimize

    from .metrics import summary
    q = q[np.random.default_rng(0).permutation(len(q))[:n_questions]]
    n_rel = profile.R.weight.shape[0] // 2
    logdeg = torch.log(torch.as_tensor(g.deg[:ds.n]).double() + 1)
    cp = [torch.log_softmax(profile(torch.as_tensor(q[i:i + 500, 0]), torch.as_tensor(q[i:i + 500, 2] * n_rel))[0].double(), 1)
          for i in range(0, len(q), 500)]

    def mrr(x):
        alpha, beta, offset, gamma, c, w = x
        W = g.bridge_weights(alpha, beta, offset, gamma)
        g._cache.clear()  # one matrix per gamma: keep memory flat
        out = []
        for j, i in enumerate(range(0, len(q), 500)):
            h, t, d = q[i:i + 500].T
            v = torch.as_tensor((g.M[h] @ W)[:, :ds.n].toarray())
            s = cp[j] + w * torch.log(v / (v.sum(1, keepdim=True) + 1e-12) + 1e-6) - c * logdeg
            out.append(rank_true(s, torch.as_tensor(t), ds.filters(q[i:i + 500])).numpy())
        return summary(np.concatenate(out))["MRR"]

    r = minimize(lambda x: -mrr(x), KNOB_START, method="Powell", bounds=KNOB_BOUNDS, options=dict(maxfev=max_evals, xtol=0.01, ftol=1e-4))
    log(f"knob search: MRR {-r.fun:.4f} after {r.nfev} evaluations")
    return dict(zip(KNOB_NAMES, map(float, r.x)))
