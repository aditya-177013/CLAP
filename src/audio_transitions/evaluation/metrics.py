"""Evaluation metrics for transition quality.

Tracks both standard retrieval metrics and contrast-specific metrics
to detect similarity collapse.
"""

import logging
from collections import defaultdict
from typing import Optional

import numpy as np
import pandas as pd

from audio_transitions.retrieval.retriever import TransitionRetriever

logger = logging.getLogger(__name__)


def hit_at_k(
    retriever: TransitionRetriever,
    test_pairs: pd.DataFrame,
    k_values: list[int] = None,
    catalog: pd.DataFrame = None,
) -> dict:
    """Compute Hit@K: does the ground truth next track appear in top-K?

    Args:
        retriever: Trained retriever.
        test_pairs: DF with columns: track_a_id, track_b_id, pair_type
        k_values: List of K values to evaluate. Default [10, 50].
        catalog: Full catalog for loading embeddings/metadata.

    Returns:
        Dict of metric_name → value
    """
    k_values = k_values or [10, 50]
    max_k = max(k_values)

    results = defaultdict(list)

    for _, row in test_pairs.iterrows():
        a_id = row["track_a_id"]
        b_id = row["track_b_id"]
        pair_type = row.get("pair_type", "unknown")

        # Load query embedding + metadata
        a_data = catalog[catalog["track_id"] == a_id]
        if len(a_data) == 0:
            continue
        a_data = a_data.iloc[0]

        try:
            query_emb = np.load(a_data["end_emb_path"]).astype(np.float32)
        except Exception:
            continue

        query_meta = {
            "bpm": float(a_data.get("end_bpm", 0)),
            "rms_energy": float(a_data.get("end_rms", 0)),
            "key_idx": int(a_data.get("end_key_idx", 0)),
        }

        # Retrieve
        retrieved = retriever.retrieve(
            query_emb, query_meta, k=max_k, exclude_track_id=a_id
        )
        retrieved_ids = [r["track_id"] for r in retrieved]

        # Check hits
        for k in k_values:
            hit = 1 if b_id in retrieved_ids[:k] else 0
            results[f"hit@{k}_all"].append(hit)
            results[f"hit@{k}_{pair_type}"].append(hit)

    # Average
    metrics = {}
    for key, values in results.items():
        metrics[key] = float(np.mean(values)) if values else 0.0
        metrics[f"{key}_count"] = len(values)

    return metrics


def contrast_recall_at_k(
    retriever: TransitionRetriever,
    test_pairs: pd.DataFrame,
    catalog: pd.DataFrame,
    k_values: list[int] = None,
) -> dict:
    """Compute Contrast Recall@K specifically for contrast transition pairs.

    This is the primary metric for detecting similarity collapse.

    Args:
        retriever: Trained retriever.
        test_pairs: DF with pair_type column; only 'contrast' rows are evaluated.
        catalog: Full catalog.
        k_values: K values to check.

    Returns:
        Dict with contrast_recall@K and continuity_recall@K and mode_balance_ratio.
    """
    k_values = k_values or [10, 50]

    contrast_pairs = test_pairs[test_pairs["pair_type"] == "contrast"]
    continuity_pairs = test_pairs[test_pairs["pair_type"] == "continuity"]

    # Compute hit@k separately for each mode
    contrast_metrics = hit_at_k(retriever, contrast_pairs, k_values, catalog)
    continuity_metrics = hit_at_k(retriever, continuity_pairs, k_values, catalog)

    metrics = {}
    for k in k_values:
        cr = contrast_metrics.get(f"hit@{k}_contrast", 0.0)
        cont = continuity_metrics.get(f"hit@{k}_continuity", 0.0)

        metrics[f"contrast_recall@{k}"] = cr
        metrics[f"continuity_recall@{k}"] = cont

        # Mode balance ratio: should be 0.5–1.5
        if cont > 0:
            metrics[f"mode_balance_ratio@{k}"] = cr / cont
        else:
            metrics[f"mode_balance_ratio@{k}"] = float("inf") if cr > 0 else 0.0

    return metrics


def full_evaluation(
    retriever: TransitionRetriever,
    test_pairs: pd.DataFrame,
    catalog: pd.DataFrame,
    k_values: list[int] = None,
) -> dict:
    """Run full evaluation suite.

    Returns:
        Dict with all metrics: hit@K (overall, per-type), contrast recall,
        continuity recall, mode balance ratio.
    """
    k_values = k_values or [10, 50]

    # Standard metrics
    standard = hit_at_k(retriever, test_pairs, k_values, catalog)

    # Contrast-specific
    contrast = contrast_recall_at_k(retriever, test_pairs, catalog, k_values)

    # Merge
    all_metrics = {**standard, **contrast}

    # Log summary
    logger.info("=== Evaluation Results ===")
    for k in k_values:
        logger.info(f"  Hit@{k} (all):        {all_metrics.get(f'hit@{k}_all', 0):.3f}")
        logger.info(f"  Contrast Recall@{k}:   {all_metrics.get(f'contrast_recall@{k}', 0):.3f}")
        logger.info(f"  Continuity Recall@{k}: {all_metrics.get(f'continuity_recall@{k}', 0):.3f}")
        logger.info(f"  Mode Balance@{k}:      {all_metrics.get(f'mode_balance_ratio@{k}', 0):.3f}")

    return all_metrics
