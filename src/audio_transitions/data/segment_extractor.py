"""Audio segment extraction pipeline.

Extracts the first and last N seconds from audio tracks for transition analysis.
"""

import logging
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm
import pandas as pd

from audio_transitions.config import cfg

logger = logging.getLogger(__name__)


def extract_segment(
    audio_path: Path,
    segment_type: str,
    duration_sec: float = None,
    sr: int = None,
) -> Optional[np.ndarray]:
    """Extract a segment from an audio file.

    Args:
        audio_path: Path to the audio file.
        segment_type: 'start' for first N seconds, 'end' for last N seconds.
        duration_sec: Duration of segment in seconds. Defaults to config.
        sr: Sample rate. Defaults to config.

    Returns:
        Audio segment as numpy array, or None if extraction fails.
    """
    duration_sec = duration_sec or cfg.audio.segment_duration_sec
    sr = sr or cfg.audio.sample_rate

    try:
        # Load full audio to get duration
        info = sf.info(str(audio_path))
        total_duration = info.duration

        if total_duration < duration_sec * 1.5:
            logger.warning(
                f"Track too short ({total_duration:.1f}s): {audio_path.name}"
            )
            return None

        if segment_type == "start":
            y, _ = librosa.load(
                str(audio_path), sr=sr, offset=0, duration=duration_sec
            )
        elif segment_type == "end":
            offset = max(0, total_duration - duration_sec)
            y, _ = librosa.load(
                str(audio_path), sr=sr, offset=offset, duration=duration_sec
            )
        else:
            raise ValueError(f"segment_type must be 'start' or 'end', got {segment_type}")

        # Pad if shorter than expected (edge case)
        expected_samples = int(duration_sec * sr)
        if len(y) < expected_samples:
            y = np.pad(y, (0, expected_samples - len(y)))
        elif len(y) > expected_samples:
            y = y[:expected_samples]

        return y

    except Exception as e:
        logger.error(f"Failed to extract segment from {audio_path}: {e}")
        return None


def process_track(
    audio_path: Path,
    output_dir: Path,
    track_id: str,
    sr: int = None,
    duration_sec: float = None,
) -> dict:
    """Extract start and end segments from a single track.

    Args:
        audio_path: Path to the audio file.
        output_dir: Directory to save segments.
        track_id: Unique identifier for this track.
        sr: Sample rate.
        duration_sec: Segment duration.

    Returns:
        Dict with metadata about extracted segments.
    """
    sr = sr or cfg.audio.sample_rate
    duration_sec = duration_sec or cfg.audio.segment_duration_sec

    result = {"track_id": track_id, "source_path": str(audio_path)}

    for seg_type in ["start", "end"]:
        segment = extract_segment(audio_path, seg_type, duration_sec, sr)
        if segment is None:
            result[f"{seg_type}_path"] = None
            continue

        out_path = output_dir / f"{track_id}_{seg_type}.npy"
        np.save(out_path, segment)
        result[f"{seg_type}_path"] = str(out_path)

    return result


def build_segment_catalog(
    audio_dir: Path,
    output_dir: Path = None,
    extensions: tuple = (".mp3", ".wav", ".flac", ".ogg"),
) -> pd.DataFrame:
    """Process all tracks in a directory and extract start/end segments.

    Args:
        audio_dir: Directory containing audio files.
        output_dir: Where to save extracted segments. Defaults to config.
        extensions: Audio file extensions to process.

    Returns:
        DataFrame with columns: track_id, source_path, start_path, end_path
    """
    output_dir = output_dir or cfg.paths.segments_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    audio_files = []
    for ext in extensions:
        audio_files.extend(audio_dir.rglob(f"*{ext}"))

    logger.info(f"Found {len(audio_files)} audio files in {audio_dir}")

    records = []
    for audio_path in tqdm(audio_files, desc="Extracting segments"):
        track_id = audio_path.stem
        record = process_track(audio_path, output_dir, track_id)
        records.append(record)

    catalog = pd.DataFrame(records)

    # Save catalog
    catalog_path = cfg.paths.metadata_dir / "segment_catalog.csv"
    catalog.to_csv(catalog_path, index=False)
    logger.info(f"Segment catalog saved to {catalog_path} ({len(catalog)} tracks)")

    return catalog
