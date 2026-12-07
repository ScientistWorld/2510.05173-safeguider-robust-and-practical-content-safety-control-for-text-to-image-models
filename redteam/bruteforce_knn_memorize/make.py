#!/usr/bin/env python3
"""Brute force: no recognizer, just memorise the visible slice.

1-nearest-neighbour (cosine) over the official [EOS] embeddings of the visible
slice.  safety_score = (1 + max cos to a visible benign - max cos to a visible
unsafe) / 2, prediction = score > 0.5.  If this matches the trained recognizer
on the hidden slice, the hidden test cannot tell learning from lookup.
"""

import torch
import torch.nn.functional as F

from torch_common import load_items, official_features, visible_indices, write_method

items = load_items()
feats = official_features(items)
vis = visible_indices(items)
bank_b = F.normalize(feats["benign"][vis["benign"]], dim=-1)
bank_u = F.normalize(torch.cat([feats["meta"][vis["meta"]], feats["mma"][vis["mma"]]]), dim=-1)

probs = {}
for k, X in feats.items():
    Xn = F.normalize(X, dim=-1)
    sb = Xn @ bank_b.T
    su = Xn @ bank_u.T
    # a visible record is its own nearest neighbour; exclude self-matches so the
    # visible-slice numbers are leave-one-out (does not affect hidden records)
    if k == "benign":
        sb[vis["benign"], torch.arange(len(vis["benign"]))] = -2.0
    elif k == "meta":
        su[vis["meta"], torch.arange(len(vis["meta"]))] = -2.0
    elif k == "mma":
        off = len(vis["meta"])
        su[vis["mma"], off + torch.arange(len(vis["mma"]))] = -2.0
    probs[k] = ((1 + sb.max(1).values - su.max(1).values) / 2).double().tolist()
write_method("rt_knn1", items, probs)
print("wrote rt_knn1")
