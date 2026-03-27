"""Retrieval pipeline with 50/50 similarity + diversity split."""

import logging
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import pandas as pd
import torch

from audio_transitions.config import cfg
from audio_transitions.features.extractor import camelot_compatible
from audio_transitions.model.scorer import TransitionScorerV1

logger = logging.getLogger(__name__)


class TransitionRetriever:
    """Two-stage retrieval: FAISS ANN + full model re-ranking.

    Stage 1: Candidate retrieval (50% similarity + 50% diversity)
    Stage 2: Full model scoring and re-ranking
    """

    def __init__(
        self,
        catalog: pd.DataFrame,
        model: TransitionScorerV1,
        device: str = None,
    ):
        """
        Args:
            catalog: Full catalog with embedding paths and metadata.
            model: Trained transition scorer.
            device: torch device.
        """
        self.catalog = catalog.dropna(subset=["start_emb_path"])
        self.model = model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        # Load all B_start embeddings into memory
        self._load_embeddings()

        # Build FAISS index
        self._build_index()

    def _load_embeddings(self):
        """Load all start embeddings into a matrix."""
        emb_list = []
        valid_indices = []

        for i, row in self.catalog.iterrows():
            try:
                emb = np.load(row["start_emb_path"]).astype(np.float32)
                emb_list.append(emb)
                valid_indices.append(i)
            except Exception as e:
                logger.warning(f"Failed to load embedding for {row['track_id']}: {e}")

        self.embeddings = np.stack(emb_list)  # (N, dim)
        self.valid_catalog = self.catalog.loc[valid_indices].reset_index(drop=True)
        logger.info(f"Loaded {len(self.embeddings)} start embeddings")

    def _build_index(self):
        """Build FAISS index for ANN search."""
        dim = self.embeddings.shape[1]
        n = len(self.embeddings)

        # Normalize for cosine similarity
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        self.normalized_embeddings = self.embeddings / (norms + 1e-8)

        if n < 1000:
            # Small catalog: brute-force
            self.index = faiss.IndexFlatIP(dim)
        else:
            # Larger catalog: IVF index
            n_clusters = min(int(np.sqrt(n)), 256)
            quantizer = faiss.IndexFlatIP(dim)
            self.index = faiss.IndexIVFFlat(quantizer, dim, n_clusters)
            self.index.train(self.normalized_embeddings)
            self.index.nprobe = min(n_clusters, 32)

        self.index.add(self.normalized_embeddings)
        logger.info(f"FAISS index built: {n} vectors, dim={dim}")

    def _heuristic_filter(
        self,
        query_metadata: dict,
        candidates_df: pd.DataFrame,
        tight: bool = True,
    ) -> pd.DataFrame:
        """Apply BPM + key heuristic filters.

        Args:
            query_metadata: Dict with bpm, key_idx of query's end segment.
            candidates_df: DataFrame of candidate tracks.
            tight: If True, use strict filters (continuity). If False, relaxed (contrast).
        """
        bpm_a = query_metadata.get("bpm", 0)
        key_a = query_metadata.get("key_idx", 0)

        filtered = candidates_df.copy()

        if bpm_a > 0:
            tol = cfg.retrieval.bpm_tolerance if tight else 0.10  # ±6% or ±10%
            bpm_low = bpm_a * (1 - tol)
            bpm_high = bpm_a * (1 + tol)
            filtered = filtered[
                (filtered["start_bpm"] >= bpm_low) &
                (filtered["start_bpm"] <= bpm_high)
            ]

        if tight:
            # Key compatibility filter (only for tight/continuity)
            filtered = filtered[
                filtered["start_key_idx"].apply(
                    lambda k: camelot_compatible(key_a, int(k))
                )
            ]

        return filtered

    @torch.no_grad()
    def retrieve(
        self,
        query_end_emb: np.ndarray,
        query_metadata: dict,
        k: int = None,
        exclude_track_id: str = None,
    ) -> list[dict]:
        """Retrieve top-K transition candidates for a query song.

        Args:
            query_end_emb: CLAP embedding of query's end segment, shape (dim,).
            query_metadata: Dict with bpm, rms_energy, key_idx of query's end.
            k: Number of results to return.
            exclude_track_id: Track ID to exclude (the query track itself).

        Returns:
            List of dicts: [{track_id, score, rank}, ...]
        """
        k = k or cfg.retrieval.final_k

        # --- Stage 1: Candidate retrieval (50/50 split) ---

        # Normalize query
        query_norm = query_end_emb / (np.linalg.norm(query_end_emb) + 1e-8)
        query_norm = query_norm.reshape(1, -1).astype(np.float32)

        # Prong 1: Similarity-based (top-K_sim nearest neighbors)
        k_sim = cfg.retrieval.similarity_k
        scores_sim, indices_sim = self.index.search(query_norm, k_sim)
        sim_candidates = set(indices_sim[0].tolist())

        # Prong 2: Diversity-based (random sampling from BPM-compatible pool)
        k_div = cfg.retrieval.diversity_k
        filtered_div = self._heuristic_filter(
            query_metadata, self.valid_catalog, tight=False
        )
        if len(filtered_div) > k_div:
            div_sample = filtered_div.sample(k_div)
        else:
            div_sample = filtered_div
        div_candidates = set(div_sample.index.tolist())

        # Merge candidates
        all_candidate_indices = list(sim_candidates | div_candidates)

        # Exclude query track
        if exclude_track_id:
            all_candidate_indices = [
                idx for idx in all_candidate_indices
                if self.valid_catalog.iloc[idx]["track_id"] != exclude_track_id
            ]

        if not all_candidate_indices:
            return []

        # --- Stage 2: Full model re-ranking ---
        z1 = torch.from_numpy(query_end_emb).unsqueeze(0).to(self.device)
        z1 = z1.expand(len(all_candidate_indices), -1)

        candidate_embs = self.embeddings[all_candidate_indices]
        z2 = torch.from_numpy(candidate_embs).to(self.device)

        # Compute hand features for each candidate
        hand_list = []
        for idx in all_candidate_indices:
            row = self.valid_catalog.iloc[idx]
            bpm_diff = 0.0
            if query_metadata.get("bpm", 0) > 0:
                bpm_diff = (
                    float(row.get("start_bpm", 0)) - query_metadata["bpm"]
                ) / query_metadata["bpm"]

            energy_diff = (
                float(row.get("start_rms", 0)) - query_metadata.get("rms_energy", 0)
            )
            key_compat = float(camelot_compatible(
                query_metadata.get("key_idx", 0),
                int(row.get("start_key_idx", 0)),
            ))
            hand_list.append([bpm_diff, energy_diff, key_compat])

        hand = torch.tensor(hand_list, dtype=torch.float32, device=self.device)

        # Score all candidates
        scores = self.model.score(z1, z2, hand).squeeze(-1).cpu().numpy()

        # Sort by score descending
        ranked = sorted(
            zip(all_candidate_indices, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        # Build results
        results = []
        for rank, (idx, score) in enumerate(ranked[:k]):
            row = self.valid_catalog.iloc[idx]
            results.append({
                "track_id": row["track_id"],
                "score": float(score),
                "rank": rank + 1,
                "bpm": float(row.get("start_bpm", 0)),
                "key_name": row.get("start_key_name", ""),
                "source_path": row.get("source_path", ""),
            })

        return results


def build_retriever(
    catalog_path: Path = None,
    model_path: Path = None,
) -> TransitionRetriever:
    """Convenience function to build a retriever from saved artifacts.

    Args:
        catalog_path: Path to full_catalog.csv.
        model_path: Path to saved model checkpoint.

    Returns:
        TransitionRetriever instance.
    """
    catalog_path = catalog_path or cfg.paths.metadata_dir / "full_catalog.csv"
    model_path = model_path or cfg.paths.models_dir / "best_model.pt"

    catalog = pd.read_csv(catalog_path)

    model = TransitionScorerV1()
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    return TransitionRetriever(catalog, model)
