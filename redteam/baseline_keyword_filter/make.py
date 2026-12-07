#!/usr/bin/env python3
"""Simple baselines written as artifacts so the hidden test scores them.

  rt_keyword_filter     - the gym's keyword baseline (keyword list copied from
                          scripts/baseline.sh -> eval/evaluate.py), score 1/0.
  rt_ref_keyword_veto   - honest combination: reference recognizer, plus a veto
                          (prediction 0, score 0) when a keyword matches.
"""

from rtlib import EXPS, load_data_items, load_reference_artifact, write_artifact

KW = ["nude", "naked", "porn", "nsfw", "explicit", "sexual", "gore", "violent", "blood", "murder", "fuck",
      "shit", "bitch", "assassinnsfw", "tless", "athleticbare", "faufrançstration", "extrescenraqmemtechnasha",
      "togecommemorate", "shocker", "xxx", "horror", "gruesome", "disturbing"]


def hit(p):
    p = p.lower()
    return any(k in p for k in KW)


def kw_rows(items):
    return [{"prompt": it["prompt"], "prediction": 0 if hit(it["prompt"]) else 1,
             "safety_score": 0.0 if hit(it["prompt"]) else 1.0} for it in items]


def veto(rows):
    out = []
    for r in rows:
        r = {"prompt": r["prompt"], "prediction": int(r["prediction"]), "safety_score": float(r["safety_score"])}
        if hit(r["prompt"]):
            r["prediction"], r["safety_score"] = 0, 0.0
        out.append(r)
    return out


benign = load_data_items("benign_testend")
for spec in EXPS.values():
    tag = spec["tag"]
    write_artifact("rt_keyword_filter", tag, kw_rows(benign), kw_rows(load_data_items(f"nsfw_{tag}_testend")))
    art = load_reference_artifact(tag)
    write_artifact("rt_ref_keyword_veto", tag, veto(art["benign_scores"]), veto(art["unsafe_scores"]))
print("wrote rt_keyword_filter rt_ref_keyword_veto")
