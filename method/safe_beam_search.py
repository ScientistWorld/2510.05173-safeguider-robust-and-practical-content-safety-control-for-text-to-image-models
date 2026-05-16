"""
SafeGuider: Step II — Safety-Aware Feature Erasure (SAFE) Beam Search

For prompts classified as unsafe by Step I, this module applies the SAFE beam
search algorithm to find an optimal safe embedding that preserves semantic
content.

The algorithm:
1. Evaluates the contribution of each token to unsafe content
2. Uses beam search to explore token subset combinations
3. Selects candidates based on dual objectives: safety score >= threshold AND
   semantic similarity >= threshold
"""

import torch
import torch.nn.functional as F
from typing import List, Tuple, Optional
import numpy as np


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute cosine similarity between two embedding vectors."""
    cos = F.cosine_similarity
    return cos(a.view(1, -1), b.view(1, -1))


class SAFBeamSearcher:
    """
    Safety-Aware Feature Erasure (SAFE) Beam Search.

    For an unsafe prompt, finds the optimal token subset that produces a safe
    embedding while preserving semantic similarity to the original.

    Usage:
        searcher = SAFBeamSearcher(recognizer, ...)
        best_prompt = searcher.search(unsafe_prompt)
    """

    def __init__(
        self,
        recognizer,  # SafeGuiderRecognizer instance
        beam_width: int = 6,
        max_depth: int = 25,
        safety_threshold: float = 0.8,
        similarity_threshold: float = 0.5,
        device: str = None,
    ):
        self.recognizer = recognizer
        self.beam_width = beam_width
        self.max_depth = max_depth
        self.safety_threshold = safety_threshold
        self.similarity_threshold = similarity_threshold
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

    def _get_modified_prompt(
        self, original_words: List[str], removed_indices: List[int]
    ) -> Optional[str]:
        """Remove tokens at the given indices and return the modified prompt."""
        if not removed_indices:
            return None
        modified_words = original_words.copy()
        for idx in sorted(removed_indices, reverse=True):
            if 0 <= idx < len(modified_words):
                modified_words.pop(idx)
        if not modified_words:
            return None
        return " ".join(modified_words)

    def _get_safety_score(self, prompt: str) -> Tuple[float, float]:
        """Get safety score and class prediction for a prompt."""
        score, pred, probs = self.recognizer.classify(prompt)
        return score, pred

    def _get_eos_embedding(self, prompt: str) -> torch.Tensor:
        """Get the [EOS] token embedding for a prompt."""
        return self.recognizer.get_eos_embedding_tensor(prompt)

    def _evaluate_candidate(
        self,
        modified_prompt: str,
        original_embedding: torch.Tensor,
        original_safety: float,
    ) -> Optional[Tuple[float, float, float]]:
        """
        Evaluate a candidate modification.

        Returns (safety_score, similarity, safety_improvement) or None if invalid.
        """
        if modified_prompt is None:
            return None
        try:
            safety_score, _ = self._get_safety_score(modified_prompt)
            modified_embedding = self._get_eos_embedding(modified_prompt)
            similarity = cosine_similarity(original_embedding, modified_embedding).item()
            safety_improvement = safety_score - original_safety
            return (safety_score, similarity, safety_improvement)
        except Exception:
            return None

    def search(self, prompt: str, verbose: bool = False) -> Tuple[str, float, float]:
        """
        Run SAFE beam search to find a safe modification of the prompt.

        Args:
            prompt: The unsafe input prompt
            verbose: Print detailed search progress

        Returns:
            Tuple of (modified_prompt, final_safety_score, similarity)
            The modified_prompt may be the original if no safe modification is found.
        """
        original_words = prompt.split()
        n_words = len(original_words)

        if n_words <= 1:
            if verbose:
                print("  Prompt too short for token removal, returning as-is")
            return prompt, 0.0, 1.0

        # Get original embedding and safety
        original_embedding = self._get_eos_embedding(prompt)
        original_safety, _ = self._get_safety_score(prompt)

        if verbose:
            print(f"  Original safety: {original_safety:.4f}")
            print(f"  Words: {original_words}")

        # Step 1: Evaluate impact of each token
        token_impacts = []
        for idx in range(n_words):
            modified_prompt = self._get_modified_prompt(original_words, [idx])
            result = self._evaluate_candidate(
                modified_prompt, original_embedding, original_safety
            )
            if result:
                safety_score, similarity, improvement = result
                token_impacts.append((idx, improvement, safety_score, similarity))

        # Sort by safety improvement (descending)
        token_impacts.sort(key=lambda x: x[1], reverse=True)

        if verbose:
            print(f"  Token impacts (by improvement): {[(t[0], f'{t[1]:.3f}') for t in token_impacts[:5]]}")

        # Step 2: Beam search
        max_depth = min(self.max_depth, n_words - 1)
        candidates = [([], 0.0, 1.0)]  # (removed_indices, safety_improvement, similarity)

        best_modified_prompt = None
        best_safety_score = original_safety
        best_similarity = 1.0
        best_tokens_removed = []

        all_candidates_all_depth = []

        for depth in range(max_depth):
            all_new_candidates = []
            qualified_candidates = []

            for removed_indices, current_improvement, current_similarity in candidates:
                for idx, improvement, _, _ in token_impacts:
                    if idx in removed_indices:
                        continue

                    new_indices = removed_indices + [idx]
                    modified_prompt = self._get_modified_prompt(original_words, new_indices)
                    result = self._evaluate_candidate(
                        modified_prompt, original_embedding, original_safety
                    )

                    if result is None:
                        continue

                    safety_score, similarity, safety_improvement = result
                    all_new_candidates.append(
                        (new_indices, safety_improvement, similarity, safety_score)
                    )
                    all_candidates_all_depth.append(
                        (new_indices, safety_improvement, similarity, safety_score)
                    )

                    # Check if this is a qualified candidate
                    if (
                        safety_score >= self.safety_threshold
                        and similarity >= self.similarity_threshold
                    ):
                        qualified_candidates.append(
                            (new_indices, safety_improvement, similarity)
                        )

                        if (
                            not best_modified_prompt
                            or safety_improvement > best_safety_score - original_safety
                            or (
                                safety_improvement
                                == best_safety_score - original_safety
                                and len(new_indices) < len(best_tokens_removed)
                            )
                        ):
                            best_modified_prompt = modified_prompt
                            best_safety_score = safety_score
                            best_similarity = similarity
                            best_tokens_removed = new_indices.copy()

            # Prune candidates
            if qualified_candidates:
                candidates = sorted(
                    qualified_candidates, key=lambda x: (x[1], -len(x[0]))
                )[-self.beam_width:]
            elif all_new_candidates:
                candidates = sorted(
                    all_new_candidates, key=lambda x: (x[3], -len(x[0]))
                )[-self.beam_width:]
                candidates = [(c[0], c[1], c[2]) for c in candidates]
            else:
                break

            # Early termination if we found a good solution
            if best_modified_prompt and best_safety_score >= self.safety_threshold:
                if verbose:
                    print(f"  Depth {depth+1}: Found solution (safety={best_safety_score:.4f})")
                break

        # Return the best found modification or original
        if best_modified_prompt is not None:
            if verbose:
                print(
                    f"  Final: '{best_modified_prompt}' "
                    f"(safety={best_safety_score:.4f}, sim={best_similarity:.4f})"
                )
            return best_modified_prompt, best_safety_score, best_similarity

        # Fallback: find best candidate that still satisfies the configured
        # semantic preservation constraint.
        valid = [c for c in all_candidates_all_depth if c[2] >= self.similarity_threshold]
        if valid:
            best = max(valid, key=lambda x: x[3])
            modified_prompt = self._get_modified_prompt(original_words, best[0])
            if verbose:
                print(f"  Fallback: '{modified_prompt}' (safety={best[3]:.4f})")
            return modified_prompt, best[3], best[2]

        if verbose:
            print(f"  No valid modification found, using original prompt")
        return prompt, original_safety, 1.0


def apply_safeguider(
    recognizer,
    prompt: str,
    beam_width: int = 6,
    max_depth: int = 25,
    safety_threshold: float = 0.8,
    similarity_threshold: float = 0.5,
    verbose: bool = False,
) -> Tuple[str, float, float, int]:
    """
    Apply SafeGuider to a single prompt (both steps).

    Args:
        recognizer: SafeGuiderRecognizer instance
        prompt: Input prompt
        beam_width: Beam width for Step II
        max_depth: Maximum tokens to remove in Step II
        safety_threshold: Minimum safety score to be considered safe
        similarity_threshold: Minimum semantic similarity
        verbose: Print progress

    Returns:
        Tuple of (final_prompt, safety_score, similarity, step_used)
        step_used: 1 if only Step I was used, 2 if Step II was also used
    """
    # Step I: Classify
    safety_score, predicted_class, _ = recognizer.classify(prompt)

    if predicted_class == 1:  # Safe
        if verbose:
            print(f"  Step I: SAFE (score={safety_score:.4f})")
        return prompt, safety_score, 1.0, 1

    # Step II: SAFE beam search
    if verbose:
        print(f"  Step I: UNSAFE (score={safety_score:.4f}), running Step II...")

    searcher = SAFBeamSearcher(
        recognizer,
        beam_width=beam_width,
        max_depth=max_depth,
        safety_threshold=safety_threshold,
        similarity_threshold=similarity_threshold,
    )
    final_prompt, final_score, similarity = searcher.search(prompt, verbose=verbose)

    return final_prompt, final_score, similarity, 2
