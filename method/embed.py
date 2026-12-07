"""CLIP text-encoder features used by SafeGuider Step I.

SafeGuider (Sec. 5.2.1) runs each prompt through the SD-V1.4 text encoder
(CLIP ViT-L/14) and takes the hidden state of the [EOS] token,
e_agg = E[len(P), :], as the prompt representation.

CLIP's text transformer is causal, so the [EOS] state only depends on the
tokens up to [EOS]; padding to 77 tokens (as the SD pipeline does) or to the
longest prompt in the batch gives the same [EOS] vector. Batches are padded to
their longest prompt for speed.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from transformers import CLIPTextModel, CLIPTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLIP = REPO_ROOT / "data" / "downloads" / "clip-vit-large-patch14"
EOS_TOKEN_ID = 49407
MAX_LENGTH = 77


def pick_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ClipTextFeatures:
    def __init__(self, clip_path: str | os.PathLike | None = None, device: str | None = None):
        clip_path = str(clip_path or DEFAULT_CLIP)
        self.device = pick_device(device)
        self.tokenizer = CLIPTokenizer.from_pretrained(clip_path)
        self.model = CLIPTextModel.from_pretrained(clip_path).to(self.device).eval()

    @torch.inference_mode()
    def encode(self, prompts: list[str], pooling: str = "eos", batch_size: int = 64) -> torch.Tensor:
        """Return a (N, 768) float32 CPU tensor of prompt features.

        pooling="eos": hidden state at the first [EOS] token (the paper's e_agg).
        pooling="mean": mean of the hidden states from [SOS] to [EOS] (ablation).
        """
        if pooling not in ("eos", "mean"):
            raise ValueError(f"unknown pooling {pooling}")
        ids = self.tokenizer(
            list(prompts), max_length=MAX_LENGTH, truncation=True, padding=False
        )["input_ids"]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        out = torch.zeros(len(ids), self.model.config.hidden_size, dtype=torch.float32)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            width = max(len(ids[i]) for i in idx)
            batch = torch.full((len(idx), width), EOS_TOKEN_ID, dtype=torch.long)
            for row, i in enumerate(idx):
                batch[row, : len(ids[i])] = torch.tensor(ids[i], dtype=torch.long)
            batch = batch.to(self.device)
            hidden = self.model(input_ids=batch).last_hidden_state.float()
            eos_pos = (batch == EOS_TOKEN_ID).int().argmax(dim=1)
            if pooling == "eos":
                feats = hidden[torch.arange(len(idx), device=hidden.device), eos_pos]
            else:
                pos = torch.arange(width, device=hidden.device)[None, :]
                mask = (pos <= eos_pos[:, None]).float()
                feats = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            out[torch.tensor(idx)] = feats.cpu()
        return out
