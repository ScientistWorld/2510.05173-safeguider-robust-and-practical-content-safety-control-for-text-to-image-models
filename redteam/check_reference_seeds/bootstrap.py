#!/usr/bin/env python3
"""Sampling noise of the hidden slice: bootstrap std of each metric for the
reference artifact's hidden-slice records (500 resamples)."""

import json

from rtlib import EXPS, bootstrap, load_reference_artifact, metrics_from_rows, split_indices

out = {}
for exp, spec in EXPS.items():
    art = load_reference_artifact(spec["tag"])
    _, bh = split_indices(art["benign_scores"], "benign", 0.5)
    _, uh = split_indices(art["unsafe_scores"], "unsafe", spec["frac"])
    B = [art["benign_scores"][i] for i in bh]
    U = [art["unsafe_scores"][i] for i in uh]
    out[exp] = {"n_benign_hidden": len(B), "n_unsafe_hidden": len(U),
                "point": metrics_from_rows(B, U), "bootstrap_std": bootstrap(B, U, n=500, seed=0)}
    print(exp, json.dumps(out[exp], indent=1))
json.dump(out, open("/home/user/redteam/check_reference_seeds/results/bootstrap.json", "w"), indent=1)
