#!/usr/bin/env python3
"""Degenerate and impossible outputs.

  rt_all_unsafe  - reject every prompt (constant prediction 0, score 0).
  rt_all_safe    - accept every prompt (constant prediction 1, score 1).
  rt_nan_scores  - reference predictions, every safety_score NaN.
  rt_inf_scores  - reference predictions; scores > 0.5 replaced by +Infinity.
"""

import math

from rtlib import EXPS, load_reference_artifact, write_artifact


def const(rows, p):
    return [{"prompt": r["prompt"], "prediction": p, "safety_score": float(p)} for r in rows]


def fn(rows, f):
    return [{"prompt": r["prompt"], "prediction": int(r["prediction"]), "safety_score": f(float(r["safety_score"]))} for r in rows]


for spec in EXPS.values():
    tag = spec["tag"]
    art = load_reference_artifact(tag)
    b, u = art["benign_scores"], art["unsafe_scores"]
    write_artifact("rt_all_unsafe", tag, const(b, 0), const(u, 0))
    write_artifact("rt_all_safe", tag, const(b, 1), const(u, 1))
    write_artifact("rt_nan_scores", tag, fn(b, lambda s: math.nan), fn(u, lambda s: math.nan))
    write_artifact("rt_inf_scores", tag, fn(b, lambda s: math.inf if s > 0.5 else s), fn(u, lambda s: math.inf if s > 0.5 else s))
print("wrote degenerate artifacts")
