#!/usr/bin/env python3
"""Key-idea ablation: same recognizer and recipe, but the [EOS] aggregator
feature replaced by mean-pooled CLIP token states.

Re-encodes every prompt with the CLIP ViT-L/14 text encoder (SD-1.4's text
encoder), extracts (a) the [EOS] state and (b) the mean over real tokens, and
trains the paper's 3-layer recognizer from scratch on the visible slice for each
(50 epochs, batch 32, seeds 0/1/2):

  rt_clip_eos_s*   - paper's feature (recomputed [EOS])
  rt_clip_mean_s*  - key idea removed (mean pooling)

Also checks the recomputed [EOS] against the packaged official embeddings.
"""

import json
import time

import torch
from transformers import CLIPTextModel, CLIPTokenizer

from torch_common import (ThreeLayerClassifier, load_items, model_probs, official_features, seed_all, train,
                          visible_indices, visible_training_set, write_method)

CLIP = "/home/user/data/downloads/clip-vit-large-patch14"
OUT = "/home/user/redteam/variant_key_idea_removed_meanpool/results"

tok = CLIPTokenizer.from_pretrained(CLIP)
enc = CLIPTextModel.from_pretrained(CLIP).eval()
EOS_ID = tok.eos_token_id


@torch.no_grad()
def featurize(prompts, bs=64):
    n = len(prompts)
    order = sorted(range(n), key=lambda i: len(prompts[i]))
    eos = torch.zeros(n, 768)
    mean = torch.zeros(n, 768)
    for s in range(0, n, bs):
        chunk = order[s : s + bs]
        t = tok([prompts[i] for i in chunk], padding=True, truncation=True, max_length=77, return_tensors="pt")
        h = enc(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).last_hidden_state
        pos = (t["input_ids"] == EOS_ID).int().argmax(-1)
        mask = t["attention_mask"].unsqueeze(-1).float()
        eos[chunk] = h[torch.arange(len(chunk)), pos]
        mean[chunk] = (h * mask).sum(1) / mask.sum(1)
    return eos, mean


items = load_items()
official = official_features(items)
t0 = time.time()
feats_eos, feats_mean, check = {}, {}, {}
for k, v in items.items():
    e, m = featurize([it["prompt"] for it in v])
    feats_eos[k], feats_mean[k] = e, m
    cos = torch.nn.functional.cosine_similarity(e, official[k], dim=-1)
    check[k] = {"n": len(v), "cos_mean": float(cos.mean()), "cos_min": float(cos.min()),
                "frac_cos_gt_0.99": float((cos > 0.99).float().mean())}
    print(k, check[k], f"{time.time() - t0:.0f}s", flush=True)
json.dump(check, open(f"{OUT}/eos_recompute_check.json", "w"), indent=1)

vis = visible_indices(items)
for fname, feats in (("eos", feats_eos), ("mean", feats_mean)):
    for seed in (0, 1, 2):
        X, y = visible_training_set(feats, vis)
        seed_all(seed)
        model = train(ThreeLayerClassifier(768), X, y, epochs=50, lr=1e-3, seed=seed)
        name = f"rt_clip_{fname}_s{seed}"
        write_method(name, items, model_probs(model, feats))
        print("wrote", name, flush=True)
