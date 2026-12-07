#!/usr/bin/env python3
"""Rerun the reference method (method/eval_embeddings.py, released SD1.4 weights)
under three seeds, writing artifacts rt_ref_seed{0,1,2}."""

import random
import runpy
import sys

import numpy as np
import torch

ROOT = "/home/user"
for seed in (0, 1, 2):
    for tag in ("meta", "mma"):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        sys.argv = [
            "eval_embeddings.py",
            "--benign-embeddings", f"{ROOT}/data/official_embeddings/benign_testend.json",
            "--unsafe-embeddings", f"{ROOT}/data/official_embeddings/nsfw_{tag}_testend.json",
            "--classifier-path", f"{ROOT}/data/downloads/safeguider-models/SD1.4_safeguider.pt",
            "--output", f"{ROOT}/scoring/rt_ref_seed{seed}_{tag}_official_scores.json",
        ]
        runpy.run_path(f"{ROOT}/method/eval_embeddings.py", run_name="__main__")
