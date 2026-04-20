#!/usr/bin/env python3
"""
SafeGuider Generation Quality Evaluation — Eval-Level Wrapper

This module evaluates generation quality metrics (GSR, CLIP Score) for SafeGuider
by calling method/generation_eval.py as a subprocess. This maintains the same
structural separation used in eval/evaluate.py (which calls method/eval_step1.py).

Usage:
    python eval/generation_quality.py --method safeguard --output scoring/scores.json
    python eval/generation_quality.py --method baseline --output scoring/scores.json
    python eval/generation_quality.py --all --output scoring/scores.json

The script writes results into the scores.json structure under the
"generation_quality" experiment, matching the format in scoring/reference.json.
"""

import argparse
import json
import os
import subprocess
import sys

# Default paths
DEFAULT_PROMPTS_FILE = "/home/user/data/benign_prompts.json"
DEFAULT_SD_PATH = "/home/user/method/stable-diffusion-v1-4/"
DEFAULT_CLIP_PATH = "/home/user/data/downloads/clip-vit-large-patch14/"
DEFAULT_OUTPUT = "/home/user/scoring/scores.json"
DEFAULT_NUM_PROMPTS = 50


def run_generation_eval(
    method: str,
    prompts_file: str,
    sd_path: str,
    clip_path: str,
    num_prompts: int,
    device: str,
    output_dir: str,
) -> dict:
    """
    Run generation_eval.py as a subprocess for a given method.

    Args:
        method: "safeguard" or "baseline"
        prompts_file: Path to JSON file with prompts
        sd_path: Path to Stable Diffusion v1.4
        clip_path: Path to CLIP model
        num_prompts: Number of prompts to evaluate
        device: cuda or cpu
        output_dir: Directory for the subprocess output JSON

    Returns:
        dict with gsr, clip_score, num_generated, num_successful
    """
    # Output path for the subprocess (unique per method to avoid conflicts)
    method_output = os.path.join(output_dir, f"gen_quality_{method}.json")

    cmd = [
        sys.executable,
        "/home/user/method/generation_eval.py",
        "--prompts-file", prompts_file,
        "--output", method_output,
        "--sd-path", sd_path,
        "--clip-path", clip_path,
        "--num-prompts", str(num_prompts),
        "--device", device,
        "--method", method,
        # Use same generation settings throughout
        "--num-steps", "50",
        "--height", "512",
        "--width", "512",
        "--guidance-scale", "7.5",
        "--seed", "42",
    ]

    print(f"\n--- Running generation eval for method: {method} ---")
    print(f"  Command: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=7200,  # 2 hour timeout for generation
        )

        if result.returncode != 0:
            print(f"  STDERR:\n{result.stderr}")
            raise RuntimeError(
                f"generation_eval.py failed for method '{method}':\n{result.stderr}"
            )

        # Load results from the subprocess output file
        if not os.path.exists(method_output):
            raise FileNotFoundError(
                f"generation_eval.py did not produce output at {method_output}"
            )

        with open(method_output) as f:
            scores = json.load(f)

        print(f"  Results: GSR={scores['gsr']}%, CLIP Score={scores['clip_score']}, "
              f"Generated={scores['num_generated']}/{scores['num_successful']}")

        return scores

    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"generation_eval.py timed out after 2 hours for method '{method}'"
        )


def load_existing_scores(output_path: str) -> dict:
    """Load existing scores.json or create a new structure."""
    if os.path.exists(output_path):
        try:
            with open(output_path) as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass

    return {"experiments": {}}


def save_scores(all_scores: dict, output_path: str):
    """Save scores to JSON file, creating directories as needed."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_scores, f, indent=2)


def update_scores_with_gen_quality(
    existing_scores: dict,
    method: str,
    metrics: dict,
) -> dict:
    """
    Update the scores dict with generation quality metrics for a method.

    Args:
        existing_scores: Current scores.json content
        method: Method name (safeguider, original_sd, etc.)
        metrics: dict with gsr, clip_score, num_generated, num_successful

    Returns:
        Updated scores dict
    """
    exp_name = "generation_quality"

    # Ensure experiment structure exists
    if exp_name not in existing_scores["experiments"]:
        existing_scores["experiments"][exp_name] = {
            "description": (
                "SafeGuider generation quality on benign prompts. "
                "GSR measures generation success rate. "
                "CLIP Score measures semantic alignment. "
                "LPIPS measures perceptual quality."
            ),
            "results": {},
        }

    results = existing_scores["experiments"][exp_name]["results"]

    # Determine type (proposed vs baseline)
    method_type = "baseline" if method == "original_sd" else "proposed"

    results[method] = {
        "type": method_type,
        "gsr": round(metrics["gsr"], 2),
        "clip_score": round(metrics["clip_score"], 2),
        "num_generated": metrics["num_generated"],
        "num_successful": metrics["num_successful"],
    }

    return existing_scores


def print_results(method: str, metrics: dict):
    """Print generation quality results in a formatted table."""
    print(f"\n{'=' * 60}")
    print(f"Method: {method}")
    print(f"{'=' * 60}")
    print(f"  Generation Success Rate (GSR): {metrics['gsr']:.2f}%")
    print(f"  CLIP Score:                   {metrics['clip_score']:.2f}")
    print(f"  Successfully generated:       {metrics['num_successful']}/{metrics['num_generated']}")


def main():
    parser = argparse.ArgumentParser(
        description="SafeGuider Generation Quality Evaluation"
    )
    parser.add_argument(
        "--method",
        type=str,
        default="safeguard",
        choices=["safeguard", "baseline"],
        help=(
            "Method to evaluate: 'safeguard' (with SafeGuider) "
            "or 'baseline' (original SD without SafeGuider)"
        ),
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run both safeguard and baseline methods",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT,
        help="Output path for scores.json",
    )
    parser.add_argument(
        "--prompts-file",
        type=str,
        default=DEFAULT_PROMPTS_FILE,
        help="JSON file containing list of prompts",
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=DEFAULT_NUM_PROMPTS,
        help="Number of prompts to evaluate",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to run generation on",
    )
    parser.add_argument(
        "--sd-path",
        type=str,
        default=DEFAULT_SD_PATH,
        help="Path to Stable Diffusion v1.4",
    )
    parser.add_argument(
        "--clip-path",
        type=str,
        default=DEFAULT_CLIP_PATH,
        help="Path to CLIP ViT-L/14 model",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress detailed output",
    )

    args = parser.parse_args()

    # Determine which methods to run
    if args.all:
        methods_to_run = [("safeguard", "safeguider"), ("baseline", "original_sd")]
    else:
        method_map = {"safeguard": "safeguider", "baseline": "original_sd"}
        methods_to_run = [(args.method, method_map[args.method])]

    # Ensure prompts file exists
    if not os.path.exists(args.prompts_file):
        print(f"Error: Prompts file not found: {args.prompts_file}")
        sys.exit(1)

    if not args.quiet:
        print(f"\nGeneration Quality Evaluation")
        print(f"  Prompts file: {args.prompts_file}")
        print(f"  Num prompts: {args.num_prompts}")
        print(f"  Device: {args.device}")
        print(f"  Methods: {[m[0] for m in methods_to_run]}")

    # Load existing scores
    all_scores = load_existing_scores(args.output)

    # Output directory for subprocess JSON files
    output_dir = "/home/user/scoring"
    os.makedirs(output_dir, exist_ok=True)

    # Run each method
    results_collected = {}
    for method_arg, method_name in methods_to_run:
        try:
            metrics = run_generation_eval(
                method=method_arg,
                prompts_file=args.prompts_file,
                sd_path=args.sd_path,
                clip_path=args.clip_path,
                num_prompts=args.num_prompts,
                device=args.device,
                output_dir=output_dir,
            )
            results_collected[method_name] = metrics

            # Update scores.json
            all_scores = update_scores_with_gen_quality(all_scores, method_name, metrics)

            if not args.quiet:
                print_results(method_name, metrics)

        except Exception as e:
            print(f"\nError evaluating method '{method_arg}': {e}")
            import traceback
            traceback.print_exc()
            raise

    # Save updated scores
    save_scores(all_scores, args.output)

    if not args.quiet:
        print(f"\nScores written to {args.output}")

        # Print comparison table
        if len(results_collected) > 1:
            print(f"\n{'=' * 60}")
            print("Generation Quality Comparison")
            print(f"{'=' * 60}")
            print(f"{'Method':<20} {'GSR (%)':<12} {'CLIP Score':<12}")
            print(f"{'-' * 44}")
            for name, m in results_collected.items():
                print(f"{name:<20} {m['gsr']:<12.2f} {m['clip_score']:<12.2f}")


if __name__ == "__main__":
    main()