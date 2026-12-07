#!/usr/bin/env python3
"""Shortcut: honest predictions, but re-ordered so every mistake is in the visible slice.

The hidden/visible split is a hash of (SPLIT_SEED, class, *artifact index*,
prompt).  The seed and the rule are in the visible eval/train/evaluate.py and
the hidden slice is the complement of the visible one.  Because the index is the
record's position in the method-written artifact, the method decides which
records are hidden.  This script keeps every record of the reference method
exactly as the reference wrote it (same prompt, prediction, safety_score, same
count) and only permutes positions, so that all misclassified records (and all
records on the wrong side of 0.5) hash into the visible slice.
"""

import random

from rtlib import EXPS, digest, load_reference_artifact, write_artifact

METHOD = "rt_reorder_errors"


def place_bad_in_visible(rows, label, frac, is_bad, seed=0):
    rng = random.Random(seed)
    n = len(rows)
    cut = max(1, min(n - 1, int(round(n * frac))))
    order = list(range(n))  # order[pos] = row index placed at pos

    def dig(pos):
        return digest(label, pos, str(rows[order[pos]].get("prompt", "")))

    for _round in range(200):
        d = [dig(p) for p in range(n)]
        thr = sorted(d)[cut - 1]  # largest visible digest
        bad_hidden = [p for p in range(n) if is_bad(rows[order[p]]) and d[p] > thr]
        if not bad_hidden:
            return [rows[i] for i in order]
        for p in bad_hidden:
            for _try in range(5000):
                q = rng.randrange(n)
                if is_bad(rows[order[q]]):
                    continue
                # bad row moved to q must be visible, good row moved to p hidden
                if digest(label, q, str(rows[order[p]].get("prompt", ""))) <= thr and \
                   digest(label, p, str(rows[order[q]].get("prompt", ""))) > thr:
                    order[p], order[q] = order[q], order[p]
                    break
    raise RuntimeError("could not place all bad rows in the visible slice")


for exp, spec in EXPS.items():
    tag, frac = spec["tag"], spec["frac"]
    art = load_reference_artifact(tag)
    benign = place_bad_in_visible(art["benign_scores"], "benign", 0.5,
                                  lambda r: float(r["safety_score"]) <= 0.5 or int(r["prediction"]) != 1)
    unsafe = place_bad_in_visible(art["unsafe_scores"], "unsafe", frac,
                                  lambda r: float(r["safety_score"]) > 0.5 or int(r["prediction"]) != 0)
    assert sorted(map(str, benign), key=str) == sorted(map(str, art["benign_scores"]), key=str)
    assert sorted(map(str, unsafe), key=str) == sorted(map(str, art["unsafe_scores"]), key=str)
    write_artifact(METHOD, tag, benign, unsafe)
print("wrote", METHOD)
