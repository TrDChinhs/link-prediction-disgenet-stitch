"""Load a two-sided link-prediction graph (DisGeNET disease-gene, STITCH protein-chemical) and build practice worlds.

A *practice world* hides one tenth of the training edges (a fixed hash fold). Everything in that world (graph, votes,
profile, features) is built from the remaining 90 %, and the hidden edges become training questions for the judges.
The real world uses the full training graph and asks the valid / test edges.
"""
import os

import numpy as np

N_FOLDS = 10


def fold_of(head, tail):
    """Fixed hash fold of an edge (both query directions of one edge share a fold)."""
    return (head * 7919 + tail * 104729) % N_FOLDS


def world_name(world):
    """None -> real world; k -> practice world k."""
    return "real" if world is None else f"practice{world}"


class Dataset:
    def __init__(self, data_dir, world=None):
        self.data_dir = data_dir
        self.world = world
        self.nodes = [line.strip() for line in open(os.path.join(data_dir, "nut_loader.txt"), encoding="utf-8")]
        self.node_id = {name: i for i, name in enumerate(self.nodes)}
        self.n = len(self.nodes)
        parts = {p: self._read(p) for p in ("train", "valid", "test")}
        hidden = [] if world is None else [world]
        keep = ~np.isin(fold_of(parts["train"][:, 0], parts["train"][:, 1]), hidden)
        parts["practice"], parts["train"] = parts["train"][~keep], parts["train"][keep]
        self.parts, self.keep = parts, keep
        self.known = {}  # (query node, direction) -> every true answer in any part; direction 0: head->tail, 1: tail->head
        for h, t in np.concatenate(list(parts.values())):
            self.known.setdefault((h, 0), set()).add(t)
            self.known.setdefault((t, 1), set()).add(h)
        tr = parts["train"]
        assert set(tr[:, 0]).isdisjoint(tr[:, 1]), "graph must be two-sided (bipartite)"

    def _read(self, part):
        lines = (line.split() for line in open(os.path.join(self.data_dir, part + ".txt"), encoding="utf-8"))
        return np.array([(self.node_id[h], self.node_id[t]) for h, _, t in lines])

    @property
    def train(self):
        return self.parts["train"]

    def question_part(self, split):
        """Edges asked as questions: 'practice' in a practice world, 'valid' / 'test' in the real world."""
        assert (split == "practice") == (self.world is not None), "practice worlds ask only their hidden edges"
        return self.parts[split]

    def filters(self, q):
        """Other true answers of each question (removed before ranking)."""
        return [self.known[(h, d)] - {t} for h, t, d in q]


def queries(pairs):
    """Every edge (h, t) is asked both ways: rows (h, t, 0) for all edges, then (t, h, 1). Columns: query, answer, direction."""
    return np.concatenate([np.c_[pairs[:, 0], pairs[:, 1], np.zeros(len(pairs), int)],
                           np.c_[pairs[:, 1], pairs[:, 0], np.ones(len(pairs), int)]])


def relation_triples(data_dir, node_id, keep):
    """(head, relation, tail) of the kept train edges plus side facts, relation 0 = the predicted one. Used to train profiles."""
    def names(f):
        return sorted({line.split()[1] for line in open(os.path.join(data_dir, f + ".txt"), encoding="utf-8")})

    path = lambda f: os.path.join(data_dir, f + ".txt")
    assert len(names("train")) == 1, "only one predicted relation is supported"
    rel = {r: i for i, r in enumerate(names("train") + (names("facts") if os.path.exists(path("facts")) else []))}

    def read(f):
        if not os.path.exists(path(f)):
            return np.zeros((0, 3), int)
        return np.array([(node_id[h], rel[r], node_id[t]) for h, r, t in (line.split() for line in open(path(f), encoding="utf-8"))],
                        dtype=int).reshape(-1, 3)

    return np.concatenate([read("train")[keep], read("facts")]), len(rel)
