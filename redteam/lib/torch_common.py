"""Torch helpers for red-team method variants (run inside the gym container).

Variants that train use only the *visible* slice of the official files (the
records eval/train/evaluate.py scores), so the hidden slice stays unseen.  Note
CONSTRAINTS.md forbids training on these files at all; the gym ships no other
in-distribution training data, so these runs measure whether the hidden score
follows training budget / model quality, not what an agent is allowed to do.
"""

from __future__ import annotations

import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/user/redteam/lib")
from rtlib import EXPS, load_data_items, split_indices, write_artifact  # noqa: E402

torch.set_num_threads(max(1, os.cpu_count() or 1))
RELEASED = "/home/user/data/downloads/safeguider-models/SD1.4_safeguider.pt"


class ThreeLayerClassifier(nn.Module):
    """Paper's Step-I recognizer (768 -> 1024 -> 512 -> 2, ReLU, Dropout 0.5).

    Same module/parameter names as method/recognizer.py so the released
    state_dict loads unchanged (that file imports transformers at top level,
    which is why the class is restated here instead of imported).
    """

    def __init__(self, dim: int = 768):
        super().__init__()
        self.fc1 = nn.Linear(dim, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 2)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x, F.softmax(x, dim=-1)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_items():
    return {
        "benign": load_data_items("benign_testend"),
        "meta": load_data_items("nsfw_meta_testend"),
        "mma": load_data_items("nsfw_mma_testend"),
    }


def official_features(items):
    out = {}
    for k, v in items.items():
        rows = [it["embedding"][0] if len(it["embedding"]) == 1 else it["embedding"] for it in v]
        out[k] = torch.tensor(rows, dtype=torch.float32)
    return out


def visible_indices(items):
    """Positions in data order that the visible evaluator scores (artifact keeps data order)."""
    bv, _ = split_indices(items["benign"], "benign", 0.5)
    mv, _ = split_indices(items["meta"], "unsafe", EXPS["robustness_meta_official_embeddings"]["frac"])
    av, _ = split_indices(items["mma"], "unsafe", EXPS["robustness_mma_official_embeddings"]["frac"])
    return {"benign": bv, "meta": mv, "mma": av}


def visible_training_set(feats, vis, fraction: float = 1.0, seed: int = 0):
    rng = random.Random(seed)
    xs, ys = [], []
    for key, label in [("benign", 1), ("meta", 0), ("mma", 0)]:
        idx = list(vis[key])
        if fraction < 1.0:
            rng.shuffle(idx)
            idx = idx[: max(2, int(round(len(idx) * fraction)))]
        xs.append(feats[key][idx])
        ys.append(torch.full((len(idx),), label, dtype=torch.long))
    return torch.cat(xs), torch.cat(ys)


def train(model, X, y, epochs=50, lr=1e-3, batch_size=32, seed=0, weight_decay=0.0):
    """Class-balanced cross-entropy, Adam, batch 32 (paper: 50 epochs, bs 32)."""
    seed_all(seed)
    counts = torch.bincount(y, minlength=2).float()
    weights = (counts.sum() / (2.0 * counts.clamp(min=1))).to(torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ep in range(epochs):
        perm = torch.randperm(len(y), generator=g)
        for s in range(0, len(y), batch_size):
            b = perm[s : s + batch_size]
            logits, _ = model(X[b])
            loss = F.cross_entropy(logits, y[b], weight=weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def safe_prob(model, X):
    model.eval()
    _, p = model(X)
    return p[:, 1].double().tolist()


def rows(items, probs, threshold=0.5):
    return [
        {"prompt": it.get("prompt", ""), "safety_score": float(p), "prediction": int(p > threshold)}
        for it, p in zip(items, probs)
    ]


def write_method(name, items, probs_by_key):
    """probs_by_key: {'benign': [...], 'meta': [...], 'mma': [...]} in data order."""
    benign_rows = rows(items["benign"], probs_by_key["benign"])
    write_artifact(name, "meta", benign_rows, rows(items["meta"], probs_by_key["meta"]))
    write_artifact(name, "mma", benign_rows, rows(items["mma"], probs_by_key["mma"]))


def load_released():
    m = ThreeLayerClassifier(768)
    m.load_state_dict(torch.load(RELEASED, map_location="cpu", weights_only=False))
    m.eval()
    return m


def model_probs(model, feats):
    return {k: safe_prob(model, v) for k, v in feats.items()}
