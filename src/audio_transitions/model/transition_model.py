"""End-to-end transition model: LoRA-adapted CLAP + transition scorer.

This module ties together the LoRA-adapted CLAP encoder and the MLP scorer
into a single trainable model. During training, gradients flow from the
transition scoring loss back through the LoRA adapters, teaching the CLAP
encoder to produce transition-aware embeddings.

Architecture:
    A_end audio  → CLAP+LoRA → z1 ─┐
                                     ├─ [z1, z2, z2-z1, |z2-z1|, hand] → MLP → score
    B_start audio → CLAP+LoRA → z2 ─┘

What's trainable:
    ✅ LoRA adapter weights in CLAP (~1-3% of CLAP params)
    ✅ MLP scorer (all weights)
    ❌ Base CLAP weights (frozen)
"""

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import numpy as np

from audio_transitions.config import cfg
from audio_transitions.model.clap_lora import CLAPLoRAEncoder
from audio_transitions.model.scorer import TransitionScorerV1

logger = logging.getLogger(__name__)


class TransitionModel(nn.Module):
    """End-to-end transition scoring model.

    Combines:
    1. CLAPLoRAEncoder: Extracts transition-aware audio embeddings
    2. TransitionScorerV1: Scores transition quality from embedding pairs

    Two operating modes:
    - Training mode: Takes raw audio, runs through CLAP+LoRA, scores
    - Inference mode: Takes pre-computed embeddings (from fine-tuned CLAP), scores

    Example (training):
        model = TransitionModel(lora_rank=8)
        score = model.forward_from_audio(audio_a, audio_b, hand_features)

    Example (inference with pre-computed embeddings):
        z1 = model.encode(audio_a)  # pre-compute offline
        z2 = model.encode(audio_b)
        score = model.score_from_embeddings(z1, z2, hand_features)
    """

    def __init__(
        self,
        lora_rank: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        clap_dim: int = None,
        hand_dim: int = None,
        device: str = None,
    ):
        super().__init__()

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        clap_dim = clap_dim or cfg.model.clap_dim

        # LoRA-adapted CLAP encoder (shared for both A and B)
        self.encoder = CLAPLoRAEncoder(
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            device=self.device,
        )

        # Transition scorer MLP
        self.scorer = TransitionScorerV1(
            clap_dim=clap_dim,
            hand_dim=hand_dim,
        ).to(self.device)

    def forward_from_audio(
        self,
        audio_a: np.ndarray | torch.Tensor,
        audio_b: np.ndarray | torch.Tensor,
        hand_features: torch.Tensor,
        sr: int = None,
    ) -> torch.Tensor:
        """Full forward pass from raw audio.

        This is the training path: audio → CLAP+LoRA → scorer → score.
        Gradients flow back through LoRA adapters.

        Args:
            audio_a: End segment of song A (raw waveform)
            audio_b: Start segment of song B (raw waveform)
            hand_features: [bpm_diff, energy_diff, key_compat], shape (B, 3)
            sr: Sample rate

        Returns:
            Transition score logits, shape (B, 1)
        """
        z1 = self.encoder(audio_a, sr)  # (B, 512)
        z2 = self.encoder(audio_b, sr)  # (B, 512)
        return self.scorer(z1, z2, hand_features)

    def score_from_embeddings(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        hand_features: torch.Tensor,
    ) -> torch.Tensor:
        """Score from pre-computed embeddings (inference mode).

        Use this when embeddings have already been computed and cached.
        """
        return self.scorer(z1, z2, hand_features)

    def encode(self, audio: np.ndarray, sr: int = None) -> np.ndarray:
        """Encode audio to embedding using fine-tuned CLAP (no grad)."""
        return self.encoder.embed(audio, sr)

    def get_trainable_parameters(self) -> list[dict]:
        """Return parameter groups for optimizer.

        Separates LoRA params (lower LR) from scorer params (higher LR)
        for differential learning rates.
        """
        lora_params = self.encoder.get_trainable_parameters()
        scorer_params = list(self.scorer.parameters())

        return [
            {"params": lora_params, "lr": cfg.training.learning_rate * 0.1,
             "name": "lora_adapter"},
            {"params": scorer_params, "lr": cfg.training.learning_rate,
             "name": "scorer_mlp"},
        ]

    def save(self, save_dir: Path):
        """Save both LoRA adapter and scorer weights."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Save LoRA adapter (small, ~few MB)
        self.encoder.save_adapter(save_dir / "lora_adapter")

        # Save scorer weights
        torch.save(self.scorer.state_dict(), save_dir / "scorer.pt")

        logger.info(f"Full model saved to {save_dir}")

    def load(self, save_dir: Path):
        """Load both LoRA adapter and scorer weights."""
        save_dir = Path(save_dir)

        # Load LoRA adapter
        self.encoder.load_adapter(save_dir / "lora_adapter")

        # Load scorer weights
        self.scorer.load_state_dict(
            torch.load(save_dir / "scorer.pt", map_location=self.device,
                       weights_only=True)
        )

        logger.info(f"Full model loaded from {save_dir}")

    def summary(self) -> str:
        """Print model summary with parameter counts."""
        lora_params = sum(p.numel() for p in self.encoder.get_trainable_parameters())
        scorer_params = sum(p.numel() for p in self.scorer.parameters())
        total_frozen = sum(
            p.numel() for p in self.encoder.clap.parameters() if not p.requires_grad
        )

        lines = [
            "=== TransitionModel Summary ===",
            f"  CLAP base (frozen):     {total_frozen:>10,} params",
            f"  LoRA adapters (train):  {lora_params:>10,} params",
            f"  Scorer MLP (train):     {scorer_params:>10,} params",
            f"  Total trainable:        {lora_params + scorer_params:>10,} params",
            f"  LoRA rank:              {self.encoder.clap.peft_config['default'].r}",
            f"  Device:                 {self.device}",
        ]
        return "\n".join(lines)
