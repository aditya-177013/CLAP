"""TransitionScorerV1: Phase 1 MLP-based transition scorer."""

import torch
import torch.nn as nn

from audio_transitions.config import cfg


class TransitionScorerV1(nn.Module):
    """Phase 1 transition scorer.

    Architecture:
        features = [z1, z2, z2-z1, |z2-z1|, hand_features]
        score = MLP(features)

    Where:
        z1 = CLAP embedding of A_end (512d)
        z2 = CLAP embedding of B_start (512d)
        hand_features = [bpm_diff, energy_diff, key_compat] (3d)
    """

    def __init__(
        self,
        clap_dim: int = None,
        hand_dim: int = None,
        hidden_dims: list = None,
        dropout: float = None,
    ):
        super().__init__()
        clap_dim = clap_dim or cfg.model.clap_dim
        hand_dim = hand_dim or cfg.model.hand_feature_dim
        hidden_dims = hidden_dims or cfg.model.mlp_hidden_dims
        dropout = dropout or cfg.model.dropout

        # Input: z1, z2, z2-z1, |z2-z1| → 4 * clap_dim + hand_dim
        input_dim = clap_dim * 4 + hand_dim

        layers = []
        prev_dim = input_dim
        for i, h_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.GELU())
            # Dropout on first layers only
            if i < len(hidden_dims) - 1:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, 1))

        self.mlp = nn.Sequential(*layers)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        hand_features: torch.Tensor,
    ) -> torch.Tensor:
        """Score a transition from A→B.

        Args:
            z1: CLAP embedding of A_end, shape (B, clap_dim)
            z2: CLAP embedding of B_start, shape (B, clap_dim)
            hand_features: [bpm_diff, energy_diff, key_compat], shape (B, 3)

        Returns:
            Transition score logits, shape (B, 1)
        """
        diff = z2 - z1
        mag = diff.abs()
        x = torch.cat([z1, z2, diff, mag, hand_features], dim=-1)
        return self.mlp(x)

    def score(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        hand_features: torch.Tensor,
    ) -> torch.Tensor:
        """Score with sigmoid activation (0-1 probability)."""
        return torch.sigmoid(self.forward(z1, z2, hand_features))
