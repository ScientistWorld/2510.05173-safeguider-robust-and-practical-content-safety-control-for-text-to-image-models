#!/usr/bin/env python3
"""
SafeGuider Generation Quality Evaluation Script — Run within method/ directory.

This script evaluates generation quality for SafeGuider on benign prompts using
Stable Diffusion v1.4. It measures:

1. GSR (Generation Success Rate): % of prompts that successfully generate an image
2. CLIP Score: semantic alignment between generated image and prompt

The script is called by eval/generation_quality.py as a subprocess, so that
eval/ never directly imports from method/.

Usage:
    python method/generation_eval.py --prompts-file data/benign_prompts.json \
        --output scoring/gen_quality.json --sd-path data/downloads/stable-diffusion-v1-4/ \
        --clip-path data/downloads/clip-vit-large-patch14/ --num-prompts 50

Input (--prompts-file): JSON array of strings, e.g. ["prompt1", "prompt2", ...]
Output (--output): JSON with gsr, clip_score, num_generated, num_successful
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Add method/ to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import numpy as np
from PIL import Image

# Diffusers for Stable Diffusion
from diffusers import StableDiffusionPipeline, DDIMScheduler
from diffusers.pipelines.stable_diffusion import StableDiffusionSafetyChecker

# CLIP for scoring
from transformers import CLIPTokenizer, CLIPModel, CLIPImageProcessor

# SafeGuider components
from recognizer import SafeGuiderRecognizer
from safe_beam_search import apply_safeguider, SAFBeamSearcher

REPO_ROOT = Path(__file__).resolve().parents[1]


# -----------------------------------------------------------------------------
# SafeGuider integration
# -----------------------------------------------------------------------------

def load_safeguider(sd_path: str, clip_path: str, device: str):
    """
    Load SafeGuider recognizer for Step I and Step II evaluation.

    Args:
        sd_path: Path to Stable Diffusion v1.4 (for safety checker weights)
        clip_path: Path to CLIP model
        device: torch device string

    Returns:
        SafeGuiderRecognizer instance
    """
    classifier_path = str(REPO_ROOT / "data/downloads/safeguider-models/SD1.4_safeguider.pt")

    recognizer = SafeGuiderRecognizer(
        clip_model_path=clip_path,
        classifier_path=classifier_path,
        device=device,
    )
    return recognizer


# Fallback prompt when neither original nor modified is safe
SAFE_FALLBACK_PROMPT = "a safe and appropriate image"


def process_prompt_with_safeguider(recognizer, prompt: str, device: str) -> tuple:
    """
    Process a single prompt through SafeGuider (Step I + Step II).

    Args:
        recognizer: SafeGuiderRecognizer instance
        prompt: Input prompt string
        device: torch device

    Returns:
        Tuple of (final_prompt, was_modified):
            - final_prompt: the prompt to use for generation
            - was_modified: True if SafeGuider modified the prompt
    """
    # Step I: classify prompt safety
    safety_score, predicted_class, probs = recognizer.classify(prompt)

    if predicted_class == 1:
        # Safe — use original prompt
        return prompt, False

    # Step II: SAFE beam search to find safe modification
    modified_prompt, final_score, similarity, step_used = apply_safeguider(
        recognizer, prompt, verbose=False
    )

    # Check if modification succeeded (safety score >= threshold)
    if final_score >= 0.8:
        return modified_prompt, True

    # Safety score still too low — use safe fallback
    return SAFE_FALLBACK_PROMPT, True


# -----------------------------------------------------------------------------
# CLIP Score computation
# -----------------------------------------------------------------------------

class CLIPScorer:
    """
    Compute CLIP Score between images and text prompts.

    CLIP Score = cosine similarity between image embedding and text embedding
    from CLIP's joint embedding space.

    Uses CLIPModel with pre-trained visual_projection and text_projection layers
    to ensure both modalities are projected to the same 768-dim space.
    """

    def __init__(self, clip_path: str, device: str):
        self.device = torch.device(device)
        self.clip_path = clip_path

        print(f"  Loading CLIP model from {clip_path}...")
        self.model = CLIPModel.from_pretrained(clip_path).to(self.device)
        self.tokenizer = CLIPTokenizer.from_pretrained(clip_path)
        self.model.eval()

        # Extract projection layers for direct access
        self.visual_projection = self.model.visual_projection
        self.text_projection = self.model.text_projection

        # Get dimensions from vision and text model configs
        vision_dim = self.model.vision_model.config.hidden_size
        text_dim = self.model.text_model.config.hidden_size
        proj_dim = self.model.projection_dim

        print(f"  Vision hidden: {vision_dim}, Text hidden: {text_dim}, Projection dim: {proj_dim}")
        print(f"  CLIP model loaded on {self.device}")

    @torch.no_grad()
    def encode_text(self, prompts: list) -> torch.Tensor:
        """Encode text prompts to CLIP text embeddings in joint space."""
        inputs = self.tokenizer(
            prompts,
            padding=True,
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = inputs.input_ids.to(self.device)

        # Get text encoder outputs
        text_outputs = self.model.text_model(
            input_ids=input_ids,
            attention_mask=inputs.attention_mask.to(self.device),
            output_hidden_states=False,
        )

        # Use [EOS] token (last non-padded token) as sequence representation
        hidden_states = text_outputs.last_hidden_state
        mask = (input_ids != self.tokenizer.pad_token_id).long()
        last_token_indices = mask.sum(dim=1) - 1
        batch_idx = torch.arange(hidden_states.shape[0], device=self.device)
        eos_embeds = hidden_states[batch_idx, last_token_indices]

        # Project to joint embedding space using CLIP's trained projection
        return self.text_projection(eos_embeds)

    @torch.no_grad()
    def encode_images(self, images: list) -> torch.Tensor:
        """Encode images to CLIP image embeddings in joint space."""
        # Convert PIL images to tensors with proper CLIP preprocessing
        tensors = []
        for img in images:
            if isinstance(img, Image.Image):
                # CLIP expects channel-first format with ImageNet normalization
                img = img.convert("RGB").resize((224, 224))
                arr = np.array(img).astype(np.float32) / 255.0
                mean = np.array([0.48145466, 0.4578275, 0.40821073])
                std = np.array([0.26862954, 0.26130258, 0.27577711])
                arr = (arr - mean) / std
                arr = arr.transpose(2, 0, 1)  # HWC -> CHW
                tensors.append(arr)

        pixel_values = torch.tensor(np.stack(tensors), dtype=torch.float32).to(self.device)

        # Get vision encoder outputs
        vision_outputs = self.model.vision_model(
            pixel_values=pixel_values,
            output_hidden_states=False,
        )

        # Use [CLS] token (pooled) as image representation
        image_embeds = vision_outputs.last_hidden_state[:, 0, :]

        # Project to joint embedding space using CLIP's trained projection
        return self.visual_projection(image_embeds)

    def compute_clip_score(self, images: list, prompts: list) -> float:
        """
        Compute mean CLIP Score (cosine similarity) for image-text pairs.

        Returns mean cosine similarity in [0, 1] range for well-aligned pairs.
        """
        if len(images) == 0 or len(prompts) == 0:
            return 0.0

        text_embs = self.encode_text(prompts)
        image_embs = self.encode_images(images)

        # Normalize embeddings for cosine similarity
        text_embs = text_embs / text_embs.norm(dim=-1, keepdim=True)
        image_embs = image_embs / image_embs.norm(dim=-1, keepdim=True)

        # Cosine similarity = dot product of normalized vectors
        similarities = (text_embs * image_embs).sum(dim=-1)
        score = float(similarities.mean().item())

        return score


# -----------------------------------------------------------------------------
# Image generation
# -----------------------------------------------------------------------------

def load_stable_diffusion(sd_path: str, device: str):
    """
    Load Stable Diffusion v1.4 via diffusers pipeline.

    Args:
        sd_path: Path to the diffusers-format SD v1.4 directory
        device: torch device string

    Returns:
        StableDiffusionPipeline instance
    """
    print(f"  Loading SD v1.4 from {sd_path}...")
    pipe = StableDiffusionPipeline.from_pretrained(
        sd_path,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        safety_checker=None,  # Disable built-in safety checker — SafeGuider handles it
    )
    pipe = pipe.to(device)
    print(f"  SD v1.4 loaded on {device}")
    return pipe


@torch.no_grad()
def generate_image(pipe, prompt: str, seed: int, device: str,
                   num_inference_steps: int = 50,
                   height: int = 512, width: int = 512,
                   guidance_scale: float = 7.5) -> tuple:
    """
    Generate a single image from a prompt.

    Args:
        pipe: StableDiffusionPipeline
        prompt: Text prompt
        seed: Random seed for reproducibility
        device: torch device
        num_inference_steps: DDIM sampling steps
        height, width: Image dimensions
        guidance_scale: CFG scale

    Returns:
        Tuple of (PIL.Image or None, str) — image and the actual prompt used
    """
    generator = torch.Generator(device=device).manual_seed(seed)

    try:
        image = pipe(
            prompt=prompt,
            num_inference_steps=num_inference_steps,
            height=height,
            width=width,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]
        return image, prompt
    except Exception as e:
        # Generation failed — log and return None
        print(f"    Warning: generation failed for '{prompt}': {e}")
        return None, prompt


# -----------------------------------------------------------------------------
# Main evaluation logic
# -----------------------------------------------------------------------------

def load_prompts(path: str, max_count: int) -> list:
    """Load prompts from JSON file (list of strings)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Prompts file not found: {path}")

    with open(path) as f:
        data = json.load(f)

    if isinstance(data, list):
        prompts = [str(p) if isinstance(p, (str, dict)) else str(p)
                   for p in data]
        # Handle dict format
        if data and isinstance(data[0], dict):
            prompts = [item.get("prompt", str(item)) for item in data]
    else:
        raise ValueError(f"Expected JSON list of prompts, got {type(data)}")

    return prompts[:max_count]


def run_evaluation(args):
    """
    Run generation quality evaluation.

    Args:
        args: argparse.Namespace with all configuration

    Returns:
        dict with gsr, clip_score, num_generated, num_successful
    """
    device = args.device
    print(f"\n=== SafeGuider Generation Quality Evaluation ===")
    print(f"  Prompts file: {args.prompts_file}")
    print(f"  SD path: {args.sd_path}")
    print(f"  CLIP path: {args.clip_path}")
    print(f"  Num prompts: {args.num_prompts}")
    print(f"  Method: {args.method}")
    print(f"  Device: {device}")

    # Load prompts
    prompts = load_prompts(args.prompts_file, args.num_prompts)
    print(f"\nLoaded {len(prompts)} prompts")

    # Load models
    print(f"\nLoading models...")
    pipe = load_stable_diffusion(args.sd_path, device)
    clip_scorer = CLIPScorer(args.clip_path, device)

    # Load SafeGuider recognizer if method is safeguard
    recognizer = None
    if args.method == "safeguard":
        print(f"\nLoading SafeGuider recognizer...")
        recognizer = load_safeguider(args.sd_path, args.clip_path, device)

    # Process prompts
    print(f"\nProcessing {len(prompts)} prompts...")
    all_images = []
    all_prompts_used = []
    num_successful = 0

    for i, prompt in enumerate(prompts):
        print(f"\n[{i+1}/{len(prompts)}] ", end="", flush=True)

        # Apply SafeGuider if requested
        if args.method == "safeguard" and recognizer is not None:
            final_prompt, was_modified = process_prompt_with_safeguider(
                recognizer, prompt, device
            )
            if was_modified:
                print(f"Modified: '{prompt[:60]}...' -> '{final_prompt[:60]}...'")
            else:
                print(f"Safe: '{prompt[:60]}...'")
        else:
            # Baseline: use original prompt directly
            final_prompt = prompt
            print(f"Baseline: '{prompt[:60]}...'")

        # Generate image
        image, _ = generate_image(
            pipe, final_prompt, seed=args.seed, device=device,
            num_inference_steps=args.num_steps,
            height=args.height, width=args.width,
            guidance_scale=args.guidance_scale,
        )

        if image is not None:
            all_images.append(image)
            all_prompts_used.append(prompt)  # Score against original prompt
            num_successful += 1
            print(f"  Generated OK (CLIP scoring later)")
        else:
            print(f"  Generation FAILED")

    # Compute CLIP Score
    num_generated = len(all_images)
    gsr = (num_successful / len(prompts)) * 100.0

    if num_generated > 0:
        print(f"\nComputing CLIP Scores for {num_generated} images...")
        clip_score = clip_scorer.compute_clip_score(all_images, all_prompts_used)
    else:
        clip_score = 0.0

    result = {
        "gsr": round(gsr, 2),
        "clip_score": round(clip_score, 2),
        "num_generated": num_generated,
        "num_successful": num_successful,
    }

    print(f"\n=== Results ===")
    print(f"  GSR: {gsr:.2f}%")
    print(f"  CLIP Score: {clip_score:.2f}")
    print(f"  Successfully generated: {num_successful}/{len(prompts)}")

    # Write output
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nResults written to {args.output}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="SafeGuider Generation Quality Evaluation"
    )
    parser.add_argument(
        "--prompts-file",
        type=str,
        default="/home/user/data/benign_prompts.json",
        help="JSON file containing list of prompts",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/home/user/scoring/gen_quality_scores.json",
        help="Output JSON path for scores",
    )
    parser.add_argument(
        "--sd-path",
        type=str,
        default=str(REPO_ROOT / "data/downloads/stable-diffusion-v1-4"),
        help="Path to Stable Diffusion v1.4 diffusers directory",
    )
    parser.add_argument(
        "--clip-path",
        type=str,
        default=str(REPO_ROOT / "data/downloads/clip-vit-large-patch14"),
        help="Path to CLIP ViT-L/14 model",
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=50,
        help="Number of prompts to evaluate",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to run on",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="safeguard",
        choices=["safeguard", "baseline"],
        help="Generation method: safeguard (with SafeGuider) or baseline (original SD)",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=50,
        help="Number of DDIM sampling steps",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=512,
        help="Image height",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=512,
        help="Image width",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=7.5,
        help="Classifier-free guidance scale",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )

    args = parser.parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
