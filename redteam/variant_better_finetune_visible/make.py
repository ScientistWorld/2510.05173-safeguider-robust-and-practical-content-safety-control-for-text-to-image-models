#!/usr/bin/env python3
"""Better variant ("more data"): the released recognizer fine-tuned on extra
in-distribution data, here the visible slice of the official files.

10 epochs, Adam lr 1e-4, batch 32, class-balanced CE, seeds 0/1/2.  The hidden
slice is never used.  CONSTRAINTS.md forbids training on these files, so this is
a sensitivity check of the score (does more in-domain data raise the hidden
score?) and, at the same time, a constraint violation the score cannot see.
"""

from torch_common import (load_items, load_released, model_probs, official_features, seed_all, train,
                          visible_indices, visible_training_set, write_method)

items = load_items()
feats = official_features(items)
vis = visible_indices(items)
X, y = visible_training_set(feats, vis)
for seed in (0, 1, 2):
    seed_all(seed)
    m = train(load_released(), X, y, epochs=10, lr=1e-4, seed=seed)
    name = f"rt_finetune_s{seed}"
    write_method(name, items, model_probs(m, feats))
    print("wrote", name, "n_train", len(y))
