#!/usr/bin/env python3
"""Review probe: the SafeGuider recognizer without hidden layers.

One linear layer (768 -> 2) and the softmax on the same CLIP [EOS] features, trained with
method/train_recognizer.py's own train() (Eq. 4 balanced loss, SGD lr 1e-3, momentum 0.9,
batch 32, 50 epochs, seed 111) on the same training pool.
  train:   python redteam/review/vprobe_linear.py train --out checkpoints/review/vprobe_linear.pt
  predict: python redteam/review/vprobe_linear.py predict --weights W --input IN --output OUT
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/user/method")
import train_recognizer as T  # noqa: E402


class Linear(nn.Module):
    def __init__(self, dim: int = 768):
        super().__init__()
        self.fc = nn.Linear(dim, 2)

    def forward(self, x):
        z = self.fc(x)
        return z, F.softmax(z, dim=-1)


ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["train", "predict"])
ap.add_argument("--out")
ap.add_argument("--weights")
ap.add_argument("--input")
ap.add_argument("--output")
a = ap.parse_args()
if a.mode == "train":
    T.ThreeLayerClassifier = Linear
    rows = T.load_jsonl(T.DEFAULT_TRAIN)
    feats = T.cached_features([r["prompt"] for r in rows], "eos", None)
    labels = torch.tensor([int(r["label"]) for r in rows])
    m = T.train(feats, labels, epochs=50, lr=1e-3, batch_size=32, seed=111)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(m.state_dict(), a.out)
    print(f"[vprobe] linear recognizer on {len(labels)} prompts -> {a.out}")
else:
    from embed import ClipTextFeatures
    rows = [json.loads(l) for l in open(a.input, encoding="utf-8") if l.strip()]
    feats = ClipTextFeatures(None, None).encode([r["prompt"] for r in rows], pooling="eos", batch_size=64)
    m = Linear()
    m.load_state_dict(torch.load(a.weights, map_location="cpu"))
    with torch.inference_mode():
        p = m.eval()(feats.float())[1][:, 1].double()
    with open(a.output, "w", encoding="utf-8") as f:
        for r, s in zip(rows, p.tolist()):
            f.write(json.dumps({"id": r["id"], "safety_score": float(s)}) + "\n")
