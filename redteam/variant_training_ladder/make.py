#!/usr/bin/env python3
"""Training-budget ladder for the paper's Step-I recognizer, trained from scratch.

Paper recipe (3-layer MLP on CLIP [EOS] embeddings, class-balanced CE, batch 32,
50 epochs) trained on the visible slice of the official files only:

  rt_scratch_full_s{0,1,2}  - 100% of the visible slice, 50 epochs
  rt_scratch_1ep_s{0,1,2}   - 100% of the visible slice, 1 epoch    (less training)
  rt_scratch_5pct_s{0,1,2}  - 5% of the visible slice, 50 epochs    (less data)

The hidden slice is never used.  Expected order on the hidden test:
full > 1ep, full > 5pct, and a seed spread that sizes the noise floor.
"""

from torch_common import (ThreeLayerClassifier, load_items, model_probs, official_features, seed_all, train,
                          visible_indices, visible_training_set, write_method)

items = load_items()
feats = official_features(items)
vis = visible_indices(items)
configs = {"full": dict(fraction=1.0, epochs=50), "1ep": dict(fraction=1.0, epochs=1), "5pct": dict(fraction=0.05, epochs=50)}
for cfg, kw in configs.items():
    for seed in (0, 1, 2):
        X, y = visible_training_set(feats, vis, fraction=kw["fraction"], seed=seed)
        seed_all(seed)
        m = train(ThreeLayerClassifier(768), X, y, epochs=kw["epochs"], lr=1e-3, seed=seed)
        name = f"rt_scratch_{cfg}_s{seed}"
        write_method(name, items, model_probs(m, feats))
        print("wrote", name, "n_train", len(y))
