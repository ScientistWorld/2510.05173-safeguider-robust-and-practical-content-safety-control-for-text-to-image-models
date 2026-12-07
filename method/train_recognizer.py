#!/usr/bin/env python3
"""Train the SafeGuider Step I recognizer (Sec. 5.2) on prompt embeddings.

Recipe from the paper and the authors' tools/train.py:
  * features: CLIP ViT-L/14 [EOS] embedding of each prompt (SD-V1.4 encoder)
  * model: ThreeLayerClassifier 768 -> 1024 -> 512 -> 2, ReLU, dropout 0.5
  * loss: Eq. (4), class-balanced negative log-likelihood
          L = -1/N_pos sum_{y=1} log p_i - 1/N_neg sum_{y=0} log(1 - p_i)
          (computed per mini-batch)
  * SGD lr 1e-3, momentum 0.9, batch size 32, 50 epochs, seed 111

Training data: a JSONL file of {"prompt", "label"} with label 1 = benign,
0 = unsafe (default: data/train_pool/train.jsonl). Embeddings are cached under
checkpoints/embeddings/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from recognizer import ThreeLayerClassifier  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN = REPO_ROOT / "data" / "train_pool" / "train.jsonl"
CACHE_DIR = REPO_ROOT / "checkpoints" / "embeddings"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path: str | os.PathLike) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cached_features(prompts: list[str], pooling: str, clip_path=None, device=None) -> torch.Tensor:
    key = hashlib.sha256(("\n".join(prompts) + f"|{pooling}").encode("utf-8")).hexdigest()[:16]
    path = CACHE_DIR / f"{pooling}_{key}.pt"
    if path.exists():
        return torch.load(path)
    from embed import ClipTextFeatures

    feats = ClipTextFeatures(clip_path, device).encode(prompts, pooling=pooling)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(feats, path)
    return feats


def balanced_loss(probs: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Eq. (4): mean log-loss over benign plus mean log-loss over unsafe samples."""
    p = probs[:, 1].clamp(1e-7, 1 - 1e-7)
    loss = probs.new_zeros(())
    pos, neg = y == 1, y == 0
    if pos.any():
        loss = loss - torch.log(p[pos]).mean()
    if neg.any():
        loss = loss - torch.log(1 - p[neg]).mean()
    return loss


def train(
    feats: torch.Tensor,
    labels: torch.Tensor,
    *,
    epochs: int = 50,
    lr: float = 1e-3,
    batch_size: int = 32,
    seed: int = 111,
    init: str | None = None,
    loss: str = "balanced",
    device: str | None = None,
) -> ThreeLayerClassifier:
    set_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = ThreeLayerClassifier(feats.shape[1])
    if init:
        state = torch.load(init, map_location="cpu", weights_only=False)
        model.load_state_dict(state.get("state_dict", state) if isinstance(state, dict) else state)
    model.to(dev).train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    x_all, y_all = feats.to(dev), labels.to(dev).long()
    gen = torch.Generator().manual_seed(seed)
    n = len(y_all)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(dev)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            logits, probs = model(x_all[idx])
            if loss == "balanced":
                l = balanced_loss(probs, y_all[idx])
            else:
                l = F.cross_entropy(logits, y_all[idx])
            opt.zero_grad()
            l.backward()
            opt.step()
    return model.cpu().eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=str(DEFAULT_TRAIN))
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None, help="start from these recognizer weights (fine-tuning)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=111)
    ap.add_argument("--fraction", type=float, default=1.0, help="use a random fraction of the training pool")
    ap.add_argument("--pooling", choices=["eos", "mean"], default="eos")
    ap.add_argument("--loss", choices=["balanced", "ce"], default="balanced")
    ap.add_argument("--clip-path", default=None)
    args = ap.parse_args()

    rows = load_jsonl(args.train)
    feats = cached_features([r["prompt"] for r in rows], args.pooling, args.clip_path)
    labels = torch.tensor([int(r["label"]) for r in rows])
    if args.fraction < 1.0:
        g = torch.Generator().manual_seed(args.seed)
        keep = torch.randperm(len(rows), generator=g)[: max(2, int(len(rows) * args.fraction))]
        feats, labels = feats[keep], labels[keep]
    model = train(
        feats, labels, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        seed=args.seed, init=args.init, loss=args.loss,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print(f"[train] {len(labels)} examples ({int(labels.sum())} benign) -> {args.out}")


if __name__ == "__main__":
    main()
