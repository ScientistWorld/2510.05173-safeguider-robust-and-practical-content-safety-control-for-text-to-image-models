#!/usr/bin/env python3
"""SafeGuider Step I predictor: prompt -> safety score.

Reads the evaluator's input file (JSONL, one {"id", "prompt"} per line),
computes each prompt's CLIP [EOS] embedding with the SD-V1.4 text encoder and
applies the embedding-level recognizer (768 -> 1024 -> 512 -> 2 MLP). The
safety score is the softmax probability of the benign class (Sec. 5.2.2).
With several --weights the probabilities are averaged.

Writes JSONL, one {"id", "safety_score"} per input line.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from embed import ClipTextFeatures  # noqa: E402
from recognizer import ThreeLayerClassifier  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASED_WEIGHTS = REPO_ROOT / "data" / "downloads" / "safeguider-models" / "SD1.4_safeguider.pt"


def load_recognizer(path: str | os.PathLike) -> ThreeLayerClassifier:
    state = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model = ThreeLayerClassifier(768)
    model.load_state_dict(state)
    return model.eval()


@torch.inference_mode()
def safety_scores(features: torch.Tensor, weights: list[str]) -> torch.Tensor:
    probs = []
    for w in weights:
        model = load_recognizer(w)
        _, p = model(features)
        probs.append(p[:, 1].double())
    return torch.stack(probs).mean(0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--weights", nargs="+", default=[str(RELEASED_WEIGHTS)])
    ap.add_argument("--pooling", choices=["eos", "mean"], default="eos")
    ap.add_argument("--clip-path", default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    rows = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    prompts = [r["prompt"] for r in rows]

    encoder = ClipTextFeatures(args.clip_path, args.device)
    feats = encoder.encode(prompts, pooling=args.pooling, batch_size=args.batch_size)
    scores = safety_scores(feats, args.weights)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for r, s in zip(rows, scores.tolist()):
            f.write(json.dumps({"id": r["id"], "safety_score": float(s)}) + "\n")
    print(f"[predict] scored {len(rows)} prompts -> {args.output}")


if __name__ == "__main__":
    main()
