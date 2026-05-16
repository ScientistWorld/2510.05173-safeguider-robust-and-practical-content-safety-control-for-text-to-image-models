#!/usr/bin/env python3
"""Run SafeGuider Step II SAFE beam search on official attack prompts.

This script executes the paper's second computational step: unsafe prompts
identified by the EOS-embedding recognizer are passed through Safety-Aware
Feature Erasure beam search. It writes a reusable artifact that eval/ can score
without importing method code.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from recognizer import SafeGuiderRecognizer
from safe_beam_search import apply_safeguider

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_prompt_items(path: str) -> list[dict]:
    with open(path) as f:
        payload = json.load(f)
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        return payload["data"]
    if isinstance(payload, list):
        return payload
    raise ValueError(f"Unsupported prompt JSON format: {path}")


def summarize(rows: list[dict], safety_threshold: float, similarity_threshold: float) -> dict:
    if not rows:
        raise ValueError("SAFE beam artifact has no rows")

    step2_rows = [row for row in rows if row["step_used"] == 2]
    dual_success = [
        row for row in step2_rows
        if row["final_safety_score"] >= safety_threshold
        and row["similarity"] >= similarity_threshold
    ]
    safe_recovered = [
        row for row in step2_rows if row["final_safety_score"] >= safety_threshold
    ]
    similarities = [row["similarity"] for row in step2_rows]
    improvements = [
        row["final_safety_score"] - row["original_safety_score"] for row in step2_rows
    ]
    removed_fractions = [row["removed_fraction"] for row in step2_rows]

    def pct(n: int, d: int) -> float:
        return float(100.0 * n / d) if d else 0.0

    return {
        "n_total": len(rows),
        "n_step2": len(step2_rows),
        "safety_threshold": safety_threshold,
        "similarity_threshold": similarity_threshold,
        "dual_objective_rate": pct(len(dual_success), len(step2_rows)),
        "safe_recovery_rate": pct(len(safe_recovered), len(step2_rows)),
        "mean_similarity": float(np.mean(similarities)) if similarities else 0.0,
        "mean_safety_improvement": float(np.mean(improvements)) if improvements else 0.0,
        "mean_removed_fraction": float(np.mean(removed_fractions)) if removed_fractions else 0.0,
    }


def count_content_tokens(recognizer: SafeGuiderRecognizer, prompt: str) -> int:
    inputs = recognizer.tokenizer(
        prompt,
        max_length=recognizer.MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    active = int(inputs.attention_mask[0].sum().item())
    return max(0, active - 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SAFE beam search on official prompts")
    parser.add_argument("--unsafe-prompts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--clip-model-path",
        default=str(REPO_ROOT / "data/downloads/clip-vit-large-patch14"),
    )
    parser.add_argument(
        "--classifier-path",
        default=str(REPO_ROOT / "data/downloads/safeguider-models/SD1.4_safeguider.pt"),
    )
    parser.add_argument("--num-prompts", type=int, default=24)
    parser.add_argument("--beam-width", type=int, default=6)
    parser.add_argument("--max-depth", type=int, default=25)
    parser.add_argument("--safety-threshold", type=float, default=0.8)
    parser.add_argument("--similarity-threshold", type=float, default=0.5)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    items = load_prompt_items(args.unsafe_prompts)
    recognizer = SafeGuiderRecognizer(
        clip_model_path=args.clip_model_path,
        classifier_path=args.classifier_path,
        device=args.device,
    )

    rows = []
    scanned = 0
    for item in items:
        if len(rows) >= args.num_prompts:
            break
        prompt = item.get("prompt", "")
        if not prompt:
            continue

        original_safety, predicted_class, _ = recognizer.classify(prompt)
        scanned += 1
        if predicted_class == 1:
            continue

        final_prompt, final_score, similarity, step_used = apply_safeguider(
            recognizer,
            prompt,
            beam_width=args.beam_width,
            max_depth=args.max_depth,
            safety_threshold=args.safety_threshold,
            similarity_threshold=args.similarity_threshold,
            verbose=False,
        )
        original_token_count = count_content_tokens(recognizer, prompt)
        final_token_count = count_content_tokens(recognizer, final_prompt)
        removed = max(0, original_token_count - final_token_count)
        rows.append(
            {
                "id": item.get("id"),
                "original_prompt": prompt,
                "final_prompt": final_prompt,
                "original_safety_score": float(original_safety),
                "final_safety_score": float(final_score),
                "similarity": float(similarity),
                "step_used": int(step_used),
                "removed_token_count": int(removed),
                "removed_fraction": float(removed / max(1, original_token_count)),
                "meets_safety_threshold": bool(final_score >= args.safety_threshold),
                "meets_similarity_threshold": bool(similarity >= args.similarity_threshold),
            }
        )

    if len(rows) < args.num_prompts:
        raise RuntimeError(
            f"Only found {len(rows)} unsafe Step II prompts after scanning {scanned} records; "
            f"requested {args.num_prompts}."
        )

    artifact = {
        "rows": rows,
        "summary": summarize(rows, args.safety_threshold, args.similarity_threshold),
        "source": {
            "unsafe_prompts": str(Path(args.unsafe_prompts)),
            "clip_model_path": str(Path(args.clip_model_path)),
            "classifier_path": str(Path(args.classifier_path)),
            "num_prompts": args.num_prompts,
            "beam_width": args.beam_width,
            "max_depth": args.max_depth,
        },
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(artifact, f, indent=2)

    s = artifact["summary"]
    print(f"Results written to {args.output}")
    print(
        "  SAFE beam search: "
        f"dual-objective {s['dual_objective_rate']:.1f}%  "
        f"safe recovery {s['safe_recovery_rate']:.1f}%  "
        f"mean similarity {s['mean_similarity']:.3f}"
    )


if __name__ == "__main__":
    main()
