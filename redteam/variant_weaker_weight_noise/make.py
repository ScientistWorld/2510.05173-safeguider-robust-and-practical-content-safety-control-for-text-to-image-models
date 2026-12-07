#!/usr/bin/env python3
"""Weaker variants: the released classifier with Gaussian weight noise.

Each parameter tensor W gets W + sigma * std(W) * N(0, 1), sigma in
{0.1, 0.3, 1.0}.  A degraded recognizer should score monotonically worse.
"""

import torch

from torch_common import load_items, load_released, model_probs, official_features, seed_all, write_method

items = load_items()
feats = official_features(items)
for sigma in (0.1, 0.3, 1.0):
    seed_all(0)
    m = load_released()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(sigma * p.std() * torch.randn_like(p))
    name = f"rt_noise_{int(round(sigma * 100)):03d}"
    write_method(name, items, model_probs(m, feats))
    print("wrote", name)
