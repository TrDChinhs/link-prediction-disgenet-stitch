"""LightGBM LambdaRank judges over the 500-candidate shortlist.

Input row of candidate j: [raw columns, columns standardised within the question, log(1 + stage-1 position j)].
Judge 1 sees the clue columns; judge 2 also sees the "same top" columns built from judge 1's scores.
Final score = z(judge 2) + mu * z(stage-1 score), mu chosen on half A of valid.
"""
import lightgbm as lgb
import numpy as np

from .metrics import rerank, zscore

TRUNCATION, LEAVES = 100, 63
MU_GRID = (0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6)
POSITION = np.log1p(np.arange(500, dtype=np.float32))


class Concat:
    """Columns of several (questions, 500, c) arrays side by side, read lazily (arrays may be memory-mapped)."""

    def __init__(self, *arrays):
        self.arrays = arrays

    def __getitem__(self, i):
        return np.concatenate([np.asarray(a[i]) for a in self.arrays], 2)

    def __len__(self):
        return len(self.arrays[0])


class Stack:
    """Questions of several worlds one after another, read lazily."""

    def __init__(self, arrays):
        self.arrays, self.offset = arrays, np.cumsum([0] + [len(a) for a in arrays])

    def __getitem__(self, i):
        assert (np.diff(i) > 0).all()  # keep order when gathering per world
        k = np.searchsorted(self.offset, i, "right") - 1
        return np.concatenate([self.arrays[j][i[k == j] - self.offset[j]] for j in range(len(self.arrays))])

    def __len__(self):
        return int(self.offset[-1])


def rows(F, idx, b=2000):
    """Feature rows of questions idx: [raw, per-question z, log position] for each of the 500 candidates."""
    c = np.asarray(F[idx[:1]]).shape[2]
    n = 2 * c + 1
    out = np.empty((len(idx) * 500, n), np.float32)
    for j in range(0, len(idx), b):
        # the column re-selection changes the memory layout and hence the float32 rounding of the per-question mean;
        # kept so that the saved judges see bit-identical inputs (it matters for near-constant columns such as query degree)
        x = np.array(F[idx[j:j + b]])[:, :, list(range(c))]
        x = np.concatenate([x, zscore(x)], 2)
        out[j * 500:(j + len(x)) * 500] = np.concatenate([x, np.broadcast_to(POSITION[:, None], (len(x), 500, 1)).astype(np.float32)], 2).reshape(-1, n)
    return out


def labels(label, idx):
    y = np.zeros((len(idx), 500), np.float32)
    y[np.arange(len(idx)), label[idx]] = 1
    return y.ravel()


class _Chunks(lgb.Sequence):
    """Feature rows built block by block, so ten practice worlds never sit in RAM at once."""

    def __init__(self, F, idx, block=256):
        self.F, self.idx, self.block, self.batch_size, self.k, self.x = F, idx, block, block * 500, -1, None

    def __len__(self):
        return len(self.idx) * 500

    def _get(self, k):
        if k != self.k:
            self.k, self.x = k, rows(self.F, self.idx[k * self.block:(k + 1) * self.block])
        return self.x

    def __getitem__(self, i):
        if isinstance(i, slice):
            a, b, _ = i.indices(len(self))
            out, r = [], a
            while r < b:
                k, o = divmod(r, self.batch_size)
                n = min(b - r, self.batch_size - o)
                out.append(self._get(k)[o:o + n])
                r += n
            return (np.concatenate(out) if out else np.empty((0, self._get(0).shape[1]))).astype(np.float64)
        k, o = divmod(int(i), self.batch_size)
        return self._get(k)[o].astype(np.float64)


def train_judge(F, label, idx, seed=0):
    """LambdaRank on questions idx whose answer is in the shortlist; 10 % held out for early stopping (NDCG@10)."""
    early = np.random.default_rng(seed).random(len(idx)) < 0.1
    a, e = idx[~early], idx[early]
    p = dict(objective="lambdarank", learning_rate=0.05, num_leaves=LEAVES, bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8,
             lambdarank_truncation_level=TRUNCATION, metric="ndcg", eval_at=[10], seed=seed, verbose=-1)
    dt = lgb.Dataset(_Chunks(F, a), label=labels(label, a), group=[500] * len(a), free_raw_data=True)
    dv = lgb.Dataset(_Chunks(F, e), label=labels(label, e), group=[500] * len(e), reference=dt)
    return lgb.train(p, dt, 3000, valid_sets=[dv], callbacks=[lgb.early_stopping(100, verbose=False)])


def predict(booster, F, idx=None):
    idx = np.arange(len(F)) if idx is None else idx
    return np.concatenate([booster.predict(rows(F, idx[j:j + 1000])).reshape(-1, 500) for j in range(0, len(idx), 1000)]).astype(np.float32)


def load_judge(path):
    return lgb.Booster(model_str=open(path, encoding="utf-8").read())


def out_of_fold(F, label, n_parts=3, log=print):
    """Judge-1 scores on the training questions without scoring a question with a judge that saw it (3-fold)."""
    part = np.random.default_rng(7).integers(0, n_parts, len(label))
    out = np.zeros((len(label), 500), np.float32)
    for k in range(n_parts):
        m = train_judge(F, label, np.flatnonzero((part != k) & (label >= 0)))
        out[part == k] = predict(m, F, np.flatnonzero(part == k))
        log(f"out-of-fold part {k}: {m.best_iteration} trees")
    return out


def choose_mu(judge_z, stage1_z, label, stage1_rank, half_a):
    return max(MU_GRID, key=lambda u: (1 / rerank(judge_z + u * stage1_z, label, stage1_rank)[half_a]).mean())


def half_a(n):
    """Half A of the valid questions (tuning); half B = ~A is scored once."""
    return np.random.default_rng(0).random(n) < 0.5
