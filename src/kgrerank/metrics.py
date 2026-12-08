"""Ranking, metrics and paired bootstrap intervals. Ties get the average rank (fair ties)."""
import numpy as np
import torch

HITS = (1, 3, 5, 10)


def rank_true(score, true, filters):
    """Filtered rank of the true answer in each row of `score` (torch); filters[i] = other true answers to skip."""
    s = score.clone()
    t = s[torch.arange(len(s)), true]
    for i, f in enumerate(filters):
        s[i, list(f)] = -float("inf")
    return 1 + (s > t[:, None]).sum(1).float() + 0.5 * ((s == t[:, None]).sum(1).float() - 1)  # -1: not itself


def rerank(score, label, stage1_rank):
    """Final rank after reranking the stage-1 shortlist. label = answer position in the shortlist (-1: not in it, keep stage-1 rank)."""
    r, ok = stage1_rank.astype(float).copy(), label >= 0
    st = score[ok, label[ok]][:, None]
    r[ok] = 1 + (score[ok] > st).sum(1) + 0.5 * ((score[ok] == st).sum(1) - 1)
    return r


def zscore(x):
    """Standardise each question's row (over its candidates)."""
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def summary(rank):
    rank = np.asarray(rank, dtype=float)
    return {"MRR": float((1 / rank).mean()), **{f"H@{k}": float((rank <= k).mean()) for k in HITS}}


def fmt(rank):
    return " ".join(f"{k} {v:.4f}" for k, v in summary(rank).items())


def paired_ci(a, b, n_boot=1000):
    """Mean of a - b with a 95 % bootstrap interval over questions."""
    d = np.asarray(a, float) - b
    lo, hi = np.percentile([np.random.default_rng(i).choice(d, len(d)).mean() for i in range(n_boot)], [2.5, 97.5])
    return f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"
