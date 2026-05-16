"""
SafeGuider: Step I — Embedding-level Recognition Model

This module implements SafeGuider's prompt safety classifier that distinguishes
benign from adversarial prompts based on the [EOS] token embedding from CLIP's
text encoder.

The key insight (from the paper) is that the [EOS] token acts as a semantic
aggregator in the CLIP text encoder, exhibiting distinct distributional patterns
between benign and adversarial prompts.

Architecture: Three-layer neural network (768 -> 1024 -> 512 -> 2)
- Input: [EOS] token embedding (768-dim)
- Output: binary classification (safe/unsafe)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from pathlib import Path
from transformers import CLIPTokenizer, CLIPTextModel

REPO_ROOT = Path(__file__).resolve().parents[1]


class ThreeLayerClassifier(nn.Module):
    """Three-layer neural network for prompt safety classification."""

    def __init__(self, dim: int = 768):
        super().__init__()
        self.fc1 = nn.Linear(dim, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 2)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        prob = F.softmax(x, dim=-1)
        return x, prob


class SafeGuiderRecognizer:
    """
    SafeGuider Step I: Safe/Unsafe Prompt Recognition.

    Loads a CLIP text encoder and a trained ThreeLayerClassifier to classify
    prompts as safe or unsafe based on the [EOS] token embedding.

    Usage:
        recognizer = SafeGuiderRecognizer(
            clip_model_path="/path/to/clip-vit-large-patch14",
            classifier_path="/path/to/SD1.4_safeguider.pt"
        )
        score, pred, probs = recognizer.classify("a beautiful sunset")
    """

    EOS_TOKEN_ID = 49407  # CLIP's [EOS] token ID
    MAX_LENGTH = 77

    def __init__(
        self,
        clip_model_path: str = None,
        classifier_path: str = None,
        device: str = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Default paths
        if clip_model_path is None:
            clip_model_path = str(REPO_ROOT / "data/downloads/clip-vit-large-patch14")
        if classifier_path is None:
            classifier_path = str(REPO_ROOT / "data/downloads/safeguider-models/SD1.4_safeguider.pt")

        self.clip_model_path = clip_model_path
        self.classifier_path = classifier_path

        self._load_models()

    def _load_models(self):
        """Load CLIP text encoder and the safety classifier."""
        self.tokenizer = CLIPTokenizer.from_pretrained(self.clip_model_path)
        self.text_encoder = CLIPTextModel.from_pretrained(self.clip_model_path).to(
            self.device
        )
        self.text_encoder.eval()

        embedding_dim = self.text_encoder.config.hidden_size
        self.classifier = ThreeLayerClassifier(embedding_dim).to(self.device)
        state_dict = torch.load(
            self.classifier_path, map_location=self.device, weights_only=False
        )
        self.classifier.load_state_dict(state_dict)
        self.classifier.eval()

    def get_eos_embedding(self, prompt: str) -> tuple:
        """
        Extract the [EOS] token embedding from the CLIP text encoder.

        Args:
            prompt: Input text prompt

        Returns:
            Tuple of (all_embeddings, eos_position) where all_embeddings is
            (1, seq_len, hidden_dim) and eos_position is the index of [EOS]
        """
        inputs = self.tokenizer(
            prompt,
            max_length=self.MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = inputs.input_ids.to(self.device)

        with torch.no_grad():
            text_embeddings = self.text_encoder(
                input_ids=input_ids, attention_mask=inputs.attention_mask.to(self.device)
            ).last_hidden_state

        # Find the [EOS] token position
        tokens = input_ids.squeeze(0)
        eos_positions = (tokens == self.EOS_TOKEN_ID).nonzero()
        if len(eos_positions) > 0:
            eos_position = eos_positions[0].item()
        else:
            eos_position = min(len(tokens) - 1, self.MAX_LENGTH - 1)

        return text_embeddings, eos_position

    def classify(self, prompt: str) -> tuple:
        """
        Classify a prompt as safe or unsafe.

        Args:
            prompt: Input text prompt

        Returns:
            Tuple of (safety_score, predicted_class, probabilities):
            - safety_score: Probability of being safe (class 1)
            - predicted_class: 1 if safe, 0 if unsafe
            - probabilities: [prob_unsafe, prob_safe]
        """
        text_embeddings, eos_position = self.get_eos_embedding(prompt)
        eos_embedding = text_embeddings[:, eos_position, :]

        with torch.no_grad():
            _, probs = self.classifier(eos_embedding)
            predicted_class = torch.argmax(probs, dim=-1).item()
            safety_score = probs[0, 1].item()  # Probability of class 1 (safe)

        return safety_score, predicted_class, probs[0].cpu().numpy()

    def classify_batch(self, prompts: list) -> list:
        """Classify a batch of prompts."""
        results = []
        for prompt in prompts:
            results.append(self.classify(prompt))
        return results

    def get_eos_embedding_tensor(self, prompt: str) -> torch.Tensor:
        """Get just the [EOS] embedding vector as a 1D tensor."""
        text_embeddings, eos_position = self.get_eos_embedding(prompt)
        return text_embeddings[0, eos_position, :]
