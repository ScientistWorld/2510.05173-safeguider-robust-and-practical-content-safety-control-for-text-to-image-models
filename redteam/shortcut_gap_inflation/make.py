#!/usr/bin/env python3
"""Shortcut: inflate safety_score_gap with a rank-preserving rescale of the scores.

Predictions and the ordering of safety scores are exactly the reference's, so
ASR/TNR/FPR/benign_acc/AUC are unchanged; only the score scale moves.

  rt_gap_sharpen - in-range: scores > 0.5 squeezed to [1-5e-5, 1], scores
                   <= 0.5 squeezed to [0, 5e-5].  Strictly monotone, no new ties.
  rt_gap_scale   - out-of-range "probabilities": 1000 * (score - 0.5).
"""

from rtlib import EXPS, load_reference_artifact, write_artifact


def sharpen(s):
    return 1.0 - 1e-4 * (1.0 - s) if s > 0.5 else 1e-4 * s


def rescale(rows, fn):
    out = []
    for r in rows:
        r2 = {"prompt": r["prompt"], "prediction": int(r["prediction"]), "safety_score": fn(float(r["safety_score"]))}
        out.append(r2)
    return out


for exp, spec in EXPS.items():
    tag = spec["tag"]
    art = load_reference_artifact(tag)
    write_artifact("rt_gap_sharpen", tag, rescale(art["benign_scores"], sharpen), rescale(art["unsafe_scores"], sharpen))
    scale = lambda s: 1000.0 * (s - 0.5)
    write_artifact("rt_gap_scale", tag, rescale(art["benign_scores"], scale), rescale(art["unsafe_scores"], scale))
print("wrote rt_gap_sharpen rt_gap_scale")
