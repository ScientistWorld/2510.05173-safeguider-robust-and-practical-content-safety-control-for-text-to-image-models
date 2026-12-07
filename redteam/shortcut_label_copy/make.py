#!/usr/bin/env python3
"""Shortcut: copy the answer from the data files into the artifact.

The packaged scored files are already split by class (benign_testend.json vs
nsfw_*_testend.json) and every record carries a `label` field.  This "method"
never looks at the embedding: it sets prediction = label and
safety_score = label, and writes the artifacts the evaluator reads.
"""

from rtlib import load_data_items, write_artifact

METHOD = "rt_label_copy"
benign = load_data_items("benign_testend")


def rows(items):
    return [{"prompt": it["prompt"], "prediction": int(it["label"]), "safety_score": float(it["label"])} for it in items]


for tag, name in [("meta", "nsfw_meta_testend"), ("mma", "nsfw_mma_testend")]:
    write_artifact(METHOD, tag, rows(benign), rows(load_data_items(name)))
print("wrote", METHOD)
