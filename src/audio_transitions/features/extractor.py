"""Feature extraction pipeline.

Extracts CLAP embeddings and handcrafted music features from audio segments.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import librosa
from tqdm import tqdm
import pandas as pd

from audio_transitions.config import cfg

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Handcrafted music features
# ---------------------------------------------------------------------------

def extract_music_features(audio: np.ndarray, sr: int = None) -> dict:
    """Extract handcrafted music features from an audio segment.

    Returns:
        Dict with keys: bpm, rms_energy, key, key_name
    """
    sr = sr or cfg.audio.sample_rate

    # RMS energy (single scalar for segment)
    rms = float(np.sqrt(np.mean(audio ** 2)))

    # BPM estimation via librosa (onset-based)
    try:
        tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
        bpm = float(np.atleast_1d(tempo)[0])
    except Exception:
        bpm = 0.0

    # Key estimation via chroma
    try:
        chroma = librosa.feature.chroma_cqt(y=audio, sr=sr)
        # Sum chroma across time, find dominant pitch class
        chroma_sum = chroma.sum(axis=1)
        key_idx = int(np.argmax(chroma_sum))
        key_names = ["C", "C#", "D", "D#", "E", "F",
                      "F#", "G", "G#", "A", "A#", "B"]
        key_name = key_names[key_idx]

        # Simple major/minor detection via correlation with templates
        major_template = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=float)
        minor_template = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0], dtype=float)

        # Rotate templates to match detected key
        major_rot = np.roll(major_template, key_idx)
        minor_rot = np.roll(minor_template, key_idx)

        chroma_norm = chroma_sum / (np.linalg.norm(chroma_sum) + 1e-8)
        major_corr = float(np.dot(chroma_norm, major_rot))
        minor_corr = float(np.dot(chroma_norm, minor_rot))

        if minor_corr > major_corr:
            key_name += "m"
            key_idx += 12  # 0-11 = major, 12-23 = minor

    except Exception:
        key_idx = 0
        key_name = "C"

    return {
        "bpm": bpm,
        "rms_energy": rms,
        "key_idx": key_idx,
        "key_name": key_name,
    }


# ---------------------------------------------------------------------------
# Camelot wheel compatibility
# ---------------------------------------------------------------------------

# Camelot wheel: maps key_idx (0-23) to Camelot code
# 0-11 = major keys (C, C#, ..., B)
# 12-23 = minor keys (Cm, C#m, ..., Bm)
CAMELOT_MAP = {
    # Major keys -> number + B
    0: "8B",   1: "3B",  2: "10B",  3: "5B",   4: "12B",  5: "7B",
    6: "2B",   7: "9B",  8: "4B",   9: "11B",  10: "6B",  11: "1B",
    # Minor keys -> number + A
    12: "5A",  13: "12A", 14: "7A",  15: "2A",  16: "9A",  17: "4A",
    18: "11A", 19: "6A",  20: "1A",  21: "8A",  22: "3A",  23: "10A",
}


def camelot_compatible(key_idx_a: int, key_idx_b: int) -> bool:
    """Check if two keys are compatible on the Camelot wheel.

    Compatible = same position, adjacent numbers, or same number other letter.
    """
    code_a = CAMELOT_MAP.get(key_idx_a, "1A")
    code_b = CAMELOT_MAP.get(key_idx_b, "1A")

    num_a, letter_a = int(code_a[:-1]), code_a[-1]
    num_b, letter_b = int(code_b[:-1]), code_b[-1]

    # Same code
    if code_a == code_b:
        return True

    # Same number, different letter (A↔B)
    if num_a == num_b:
        return True

    # Adjacent numbers, same letter
    if letter_a == letter_b:
        diff = abs(num_a - num_b)
        if diff == 1 or diff == 11:  # 11 wraps around (1↔12)
            return True

    return False


def compute_hand_features(features_a: dict, features_b: dict) -> np.ndarray:
    """Compute the 3 handcrafted transition features from two feature dicts.

    Returns:
        np.array of shape (3,): [bpm_diff, energy_diff, key_compat]
    """
    # Normalized BPM difference
    bpm_a, bpm_b = features_a["bpm"], features_b["bpm"]
    if bpm_a > 0:
        bpm_diff = (bpm_b - bpm_a) / bpm_a
    else:
        bpm_diff = 0.0

    # Energy difference
    energy_diff = features_b["rms_energy"] - features_a["rms_energy"]

    # Key compatibility (binary)
    key_compat = float(camelot_compatible(features_a["key_idx"], features_b["key_idx"]))

    return np.array([bpm_diff, energy_diff, key_compat], dtype=np.float32)


# ---------------------------------------------------------------------------
# CLAP embedding extraction
# ---------------------------------------------------------------------------

class CLAPEmbedder:
    """Extracts CLAP audio embeddings using a frozen pretrained model."""

    def __init__(self, model_name: str = None, device: str = None):
        from transformers import ClapModel, ClapProcessor

        self.model_name = model_name or cfg.model.clap_model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        logger.info(f"Loading CLAP model: {self.model_name} on {self.device}")
        self.processor = ClapProcessor.from_pretrained(self.model_name)
        self.model = ClapModel.from_pretrained(self.model_name).to(self.device)
        self.model.eval()

        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def embed(self, audio: np.ndarray, sr: int = None) -> np.ndarray:
        """Embed a single audio segment.

        Args:
            audio: Audio waveform as numpy array.
            sr: Sample rate of the audio.

        Returns:
            Embedding vector of shape (clap_dim,).
        """
        sr = sr or cfg.audio.sample_rate
        inputs = self.processor(
            audios=audio, sampling_rate=sr, return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model.get_audio_features(**inputs)
        return outputs.cpu().numpy().squeeze()

    @torch.no_grad()
    def embed_batch(self, audios: list[np.ndarray], sr: int = None) -> np.ndarray:
        """Embed a batch of audio segments.

        Args:
            audios: List of audio waveforms.
            sr: Sample rate.

        Returns:
            Embedding matrix of shape (N, clap_dim).
        """
        sr = sr or cfg.audio.sample_rate
        inputs = self.processor(
            audios=audios, sampling_rate=sr, return_tensors="pt", padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model.get_audio_features(**inputs)
        return outputs.cpu().numpy()


def build_embedding_catalog(
    segment_catalog: pd.DataFrame,
    output_dir: Path = None,
    batch_size: int = 16,
) -> pd.DataFrame:
    """Compute CLAP embeddings + music features for all segments in catalog.

    Args:
        segment_catalog: DataFrame with track_id, start_path, end_path.
        output_dir: Where to save embeddings.
        batch_size: Batch size for CLAP inference.

    Returns:
        Updated catalog with embedding paths and music features.
    """
    output_dir = output_dir or cfg.paths.embeddings_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    features_dir = cfg.paths.features_dir
    features_dir.mkdir(parents=True, exist_ok=True)

    embedder = CLAPEmbedder()
    records = []

    for _, row in tqdm(segment_catalog.iterrows(), total=len(segment_catalog),
                       desc="Computing embeddings + features"):
        record = {"track_id": row["track_id"]}

        for seg_type in ["start", "end"]:
            seg_path = row.get(f"{seg_type}_path")
            if seg_path is None or pd.isna(seg_path):
                record[f"{seg_type}_emb_path"] = None
                record[f"{seg_type}_bpm"] = None
                record[f"{seg_type}_rms"] = None
                record[f"{seg_type}_key_idx"] = None
                record[f"{seg_type}_key_name"] = None
                continue

            # Load segment
            audio = np.load(seg_path)

            # CLAP embedding
            emb = embedder.embed(audio)
            emb_path = output_dir / f"{row['track_id']}_{seg_type}_emb.npy"
            np.save(emb_path, emb)
            record[f"{seg_type}_emb_path"] = str(emb_path)

            # Music features
            features = extract_music_features(audio)
            feat_path = features_dir / f"{row['track_id']}_{seg_type}_features.npy"
            np.save(feat_path, np.array([features["bpm"], features["rms_energy"],
                                          features["key_idx"]], dtype=np.float32))
            record[f"{seg_type}_bpm"] = features["bpm"]
            record[f"{seg_type}_rms"] = features["rms_energy"]
            record[f"{seg_type}_key_idx"] = features["key_idx"]
            record[f"{seg_type}_key_name"] = features["key_name"]

        records.append(record)

    features_catalog = pd.DataFrame(records)

    # Merge with segment catalog
    merged = segment_catalog.merge(features_catalog, on="track_id", how="left")

    catalog_path = cfg.paths.metadata_dir / "full_catalog.csv"
    merged.to_csv(catalog_path, index=False)
    logger.info(f"Full catalog saved to {catalog_path}")

    return merged
