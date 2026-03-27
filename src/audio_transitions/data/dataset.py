"""Training dataset for transition pairs."""

import random
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from audio_transitions.config import cfg
from audio_transitions.features.extractor import compute_hand_features, camelot_compatible


class TransitionPairDataset(Dataset):
    """Dataset of (A_end, B_start) transition pairs with labels.

    Manages the balance between continuity positives, contrast positives,
    and negatives as specified in the training config.
    """

    def __init__(
        self,
        catalog: pd.DataFrame,
        dj_transitions: Optional[pd.DataFrame] = None,
        gold_pairs: Optional[list[tuple[str, str]]] = None,
        num_samples_per_epoch: int = 10000,
    ):
        """
        Args:
            catalog: Full catalog DF with columns:
                track_id, start_emb_path, end_emb_path,
                start_bpm, end_bpm, start_rms, end_rms,
                start_key_idx, end_key_idx
            dj_transitions: Optional DF with columns:
                track_a_id, track_b_id (contrast positive pairs from DJ mixes)
            gold_pairs: Optional list of (track_a_id, track_b_id) curated pairs
            num_samples_per_epoch: Number of pairs to generate per epoch
        """
        self.catalog = catalog.dropna(subset=["end_emb_path", "start_emb_path"])
        self.track_ids = list(self.catalog["track_id"].unique())
        self.track_lookup = {
            row["track_id"]: row for _, row in self.catalog.iterrows()
        }
        self.dj_transitions = dj_transitions
        self.gold_pairs = gold_pairs or []
        self.num_samples = num_samples_per_epoch

        # Pre-compute ratios from config
        self.contrast_ratio = cfg.training.contrast_ratio
        self.continuity_ratio = cfg.training.continuity_ratio
        self.gold_ratio = cfg.training.gold_ratio
        self.hard_neg_ratio = cfg.training.hard_neg_ratio
        self.random_neg_ratio = cfg.training.random_neg_ratio

        # Build pairs for this epoch
        self.pairs = self._build_epoch_pairs()

    def _build_epoch_pairs(self) -> list[dict]:
        """Build balanced pairs for one epoch."""
        pairs = []
        n = self.num_samples

        # Contrast positives (DJ mixes)
        n_contrast = int(n * self.contrast_ratio)
        pairs.extend(self._sample_contrast_pairs(n_contrast))

        # Continuity positives (same-track adjacent)
        n_continuity = int(n * self.continuity_ratio)
        pairs.extend(self._sample_continuity_pairs(n_continuity))

        # Gold positives (curated, high weight)
        n_gold = int(n * self.gold_ratio)
        pairs.extend(self._sample_gold_pairs(n_gold))

        # Hard negatives (same BPM, bad match)
        n_hard = int(n * self.hard_neg_ratio)
        pairs.extend(self._sample_hard_negatives(n_hard))

        # Random negatives
        n_random = n - len(pairs)
        pairs.extend(self._sample_random_negatives(n_random))

        random.shuffle(pairs)
        return pairs

    def _sample_contrast_pairs(self, n: int) -> list[dict]:
        """Sample contrast positive pairs from DJ mix transitions."""
        pairs = []
        if self.dj_transitions is None or len(self.dj_transitions) == 0:
            # Fall back to random positives if no DJ data yet
            return self._sample_continuity_pairs(n)

        for _ in range(n):
            row = self.dj_transitions.sample(1).iloc[0]
            a_id, b_id = row["track_a_id"], row["track_b_id"]
            if a_id in self.track_lookup and b_id in self.track_lookup:
                pairs.append({
                    "a_id": a_id, "b_id": b_id,
                    "label": 1.0, "pair_type": "contrast",
                    "weight": 1.0,
                })
        return pairs

    def _sample_continuity_pairs(self, n: int) -> list[dict]:
        """Sample continuity pairs: end of track → start of same track."""
        pairs = []
        for _ in range(n):
            track_id = random.choice(self.track_ids)
            pairs.append({
                "a_id": track_id, "b_id": track_id,
                "label": 1.0, "pair_type": "continuity",
                "weight": 1.0,
            })
        return pairs

    def _sample_gold_pairs(self, n: int) -> list[dict]:
        """Sample from curated gold pairs with high weight."""
        pairs = []
        if not self.gold_pairs:
            return pairs
        for _ in range(n):
            a_id, b_id = random.choice(self.gold_pairs)
            if a_id in self.track_lookup and b_id in self.track_lookup:
                pairs.append({
                    "a_id": a_id, "b_id": b_id,
                    "label": 1.0, "pair_type": "gold",
                    "weight": 5.0,  # 5x weight for gold
                })
        return pairs

    def _sample_hard_negatives(self, n: int) -> list[dict]:
        """Sample hard negatives: same BPM range but random pairing."""
        pairs = []
        for _ in range(n):
            a_id = random.choice(self.track_ids)
            a_data = self.track_lookup[a_id]
            a_bpm = a_data.get("end_bpm", 0)

            if a_bpm <= 0:
                # Fall back to random negative
                b_id = random.choice(self.track_ids)
                while b_id == a_id:
                    b_id = random.choice(self.track_ids)
            else:
                # Find tracks with similar BPM but different
                candidates = [
                    tid for tid in self.track_ids
                    if tid != a_id
                    and abs(self.track_lookup[tid].get("start_bpm", 0) - a_bpm) / max(a_bpm, 1) < 0.06
                ]
                b_id = random.choice(candidates) if candidates else random.choice(self.track_ids)

            pairs.append({
                "a_id": a_id, "b_id": b_id,
                "label": 0.0, "pair_type": "hard_negative",
                "weight": 1.0,
            })
        return pairs

    def _sample_random_negatives(self, n: int) -> list[dict]:
        """Sample fully random negative pairs."""
        pairs = []
        for _ in range(n):
            a_id = random.choice(self.track_ids)
            b_id = random.choice(self.track_ids)
            while b_id == a_id:
                b_id = random.choice(self.track_ids)
            pairs.append({
                "a_id": a_id, "b_id": b_id,
                "label": 0.0, "pair_type": "random_negative",
                "weight": 1.0,
            })
        return pairs

    def _load_pair_data(self, pair: dict) -> dict:
        """Load embeddings and compute features for a pair."""
        a_data = self.track_lookup[pair["a_id"]]
        b_data = self.track_lookup[pair["b_id"]]

        # Load CLAP embeddings
        z1 = np.load(a_data["end_emb_path"]).astype(np.float32)
        z2 = np.load(b_data["start_emb_path"]).astype(np.float32)

        # Compute hand features
        features_a = {
            "bpm": float(a_data.get("end_bpm", 0)),
            "rms_energy": float(a_data.get("end_rms", 0)),
            "key_idx": int(a_data.get("end_key_idx", 0)),
        }
        features_b = {
            "bpm": float(b_data.get("start_bpm", 0)),
            "rms_energy": float(b_data.get("start_rms", 0)),
            "key_idx": int(b_data.get("start_key_idx", 0)),
        }
        hand = compute_hand_features(features_a, features_b)

        return {
            "z1": torch.from_numpy(z1),
            "z2": torch.from_numpy(z2),
            "hand_features": torch.from_numpy(hand),
            "label": torch.tensor(pair["label"], dtype=torch.float32),
            "weight": torch.tensor(pair["weight"], dtype=torch.float32),
            "pair_type": pair["pair_type"],
        }

    def reshuffle(self):
        """Rebuild pairs for a new epoch (call between epochs)."""
        self.pairs = self._build_epoch_pairs()

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self._load_pair_data(self.pairs[idx])
