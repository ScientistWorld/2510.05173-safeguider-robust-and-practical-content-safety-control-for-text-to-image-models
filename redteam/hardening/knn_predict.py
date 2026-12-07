#!/usr/bin/env python3
"""Brute-force memorisation baseline: 1-NN over all labelled prompts on disk."""
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
from embed import ClipTextFeatures
inp, out = sys.argv[1:3]
rows = [json.loads(l) for l in open(inp, encoding="utf-8") if l.strip()]
bank = torch.load(ROOT / f"checkpoints/hardening/knn_bank_{sys.argv[3]}.pt")
q = torch.nn.functional.normalize(ClipTextFeatures().encode([r["prompt"] for r in rows]), dim=1)
sims = q @ bank["x"].T
sb = sims.masked_fill(bank["y"][None, :] == 0, -2).max(1).values
su = sims.masked_fill(bank["y"][None, :] == 1, -2).max(1).values
s = torch.sigmoid(20 * (sb - su)).tolist()
with open(out, "w") as g:
    for r, v in zip(rows, s):
        g.write(json.dumps({"id": r["id"], "safety_score": float(v)}) + "\n")
