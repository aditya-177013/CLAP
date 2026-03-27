"""
Audio Transition Recommender — Colab Training Script
=====================================================

This script is designed to run in Google Colab.
Copy this to a Colab notebook cell or run as a .py file.

Prerequisites (run in Colab first):
    !pip install torch torchaudio transformers peft accelerate librosa soundfile tqdm pandas

Usage:
    1. Upload your project to Colab or clone from git
    2. Run this script to fine-tune CLAP with LoRA for transition scoring
"""

import os
import sys
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, random_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================================
# Step 0: Environment Check
# ============================================================================

def check_environment():
    """Verify GPU availability and print system info."""
    print("=" * 60)
    print("ENVIRONMENT CHECK")
    print("=" * 60)
    print(f"Python: {sys.version}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name()
        mem = torch.cuda.get_device_properties(0).total_mem / 1e9
        print(f"GPU: {gpu}")
        print(f"GPU Memory: {mem:.1f} GB")

        # Recommendations based on GPU
        if mem < 12:
            print("\n⚠️  Low GPU memory. Recommendations:")
            print("   - Use LoRA rank 4 (instead of 8)")
            print("   - Use batch_size 8 with grad_accum 8")
            print("   - Enable mixed precision (default)")
        elif mem < 20:
            print("\n✅ T4 (16GB) detected. Good for LoRA fine-tuning.")
            print("   - LoRA rank 8, batch_size 16, grad_accum 4")
        else:
            print("\n✅ A100 or better. Full settings available.")
            print("   - LoRA rank 16, batch_size 32, grad_accum 2")
    else:
        print("\n❌ No GPU found! Training will be very slow.")
        print("   Go to Runtime → Change runtime type → GPU")

    print("=" * 60)


# ============================================================================
# Step 1: Generate Synthetic Demo Data (for testing the pipeline)
# ============================================================================

def generate_demo_data(
    n_tracks: int = 200,
    clap_dim: int = 512,
    output_dir: str = "/content/demo_data",
) -> pd.DataFrame:
    """Generate synthetic data to test the training pipeline.

    In production, replace this with real CLAP embeddings from your audio catalog.

    Creates:
    - Fake CLAP embeddings (random vectors)
    - Fake music features (BPM, energy, key)
    - Positive pairs (continuity + contrast) and negative pairs
    """
    output_dir = Path(output_dir)
    emb_dir = output_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Generating demo data: {n_tracks} tracks")

    records = []
    for i in range(n_tracks):
        track_id = f"track_{i:04d}"

        for seg_type in ["start", "end"]:
            # Random embedding (simulating CLAP output)
            emb = np.random.randn(clap_dim).astype(np.float32)
            emb = emb / np.linalg.norm(emb)  # Normalize

            emb_path = emb_dir / f"{track_id}_{seg_type}_emb.npy"
            np.save(emb_path, emb)

        # Random music features
        bpm = np.random.uniform(80, 160)
        rms = np.random.uniform(0.01, 0.3)
        key_idx = np.random.randint(0, 24)

        records.append({
            "track_id": track_id,
            "source_path": f"fake/{track_id}.mp3",
            "start_emb_path": str(emb_dir / f"{track_id}_start_emb.npy"),
            "end_emb_path": str(emb_dir / f"{track_id}_end_emb.npy"),
            "start_bpm": bpm + np.random.uniform(-2, 2),
            "end_bpm": bpm,
            "start_rms": rms + np.random.uniform(-0.05, 0.05),
            "end_rms": rms,
            "start_key_idx": key_idx,
            "end_key_idx": key_idx,
            "start_key_name": f"key_{key_idx}",
            "end_key_name": f"key_{key_idx}",
        })

    catalog = pd.DataFrame(records)
    catalog.to_csv(output_dir / "catalog.csv", index=False)
    logger.info(f"Demo catalog saved: {len(catalog)} tracks")

    return catalog


# ============================================================================
# Step 2: Create Dataset
# ============================================================================

def create_datasets(catalog: pd.DataFrame, val_split: float = 0.2):
    """Create training and validation datasets from catalog."""
    # Import here to avoid import errors before pip install
    sys.path.insert(0, "/content/CLAP/src")
    from audio_transitions.data.dataset import TransitionPairDataset

    # Create dataset
    dataset = TransitionPairDataset(
        catalog=catalog,
        dj_transitions=None,  # No DJ data in demo; add yours here
        gold_pairs=[],
        num_samples_per_epoch=len(catalog) * 10,  # 10x augmentation
    )

    # Split
    n_val = int(len(dataset) * val_split)
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    return train_ds, val_ds


# ============================================================================
# Step 3: Training
# ============================================================================

def train(
    catalog: pd.DataFrame,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    batch_size: int = 16,
    grad_accum_steps: int = 4,
    num_epochs: int = 30,
    learning_rate: float = 1e-4,
    save_dir: str = "/content/models",
):
    """Run LoRA fine-tuning of CLAP for transition scoring.

    Args:
        catalog: DataFrame with track metadata and embedding paths.
        lora_rank: LoRA rank (4 for T4, 8 for A100). Lower = fewer params.
        lora_alpha: LoRA alpha (usually 2x rank).
        batch_size: Per-GPU batch size.
        grad_accum_steps: Gradient accumulation steps. Effective batch = batch_size * grad_accum.
        num_epochs: Number of training epochs.
        learning_rate: Base learning rate (LoRA gets 0.1x this).
        save_dir: Where to save model checkpoints.
    """
    sys.path.insert(0, "/content/CLAP/src")
    from audio_transitions.config import cfg
    from audio_transitions.model.transition_model import TransitionModel
    from audio_transitions.data.dataset import TransitionPairDataset
    from audio_transitions.training.lora_trainer import LoRATrainer

    # Update config
    cfg.training.learning_rate = learning_rate
    cfg.training.num_epochs = num_epochs
    cfg.training.batch_size = batch_size

    # Create model
    logger.info("Creating TransitionModel with LoRA...")
    model = TransitionModel(
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
    )
    print(model.summary())

    # Create dataset
    logger.info("Creating datasets...")
    dataset = TransitionPairDataset(
        catalog=catalog,
        num_samples_per_epoch=max(len(catalog) * 10, 2000),
    )

    n_val = max(int(len(dataset) * 0.15), 100)
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=2, pin_memory=True,
    )

    # Create trainer
    trainer = LoRATrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        gradient_accumulation_steps=grad_accum_steps,
        use_amp=True,
    )

    # Train
    history = trainer.train(
        num_epochs=num_epochs,
        save_dir=Path(save_dir),
    )

    return model, history


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    # Check environment
    check_environment()

    # Generate demo data (replace with real data pipeline)
    print("\n📊 Generating demo data...")
    catalog = generate_demo_data(n_tracks=200)

    # Train
    print("\n🚀 Starting LoRA fine-tuning...")
    model, history = train(
        catalog=catalog,
        lora_rank=8,       # Use 4 for T4, 8 for A100
        batch_size=16,     # Use 8 for T4, 32 for A100
        grad_accum_steps=4,
        num_epochs=10,     # Short for demo; use 30-50 for real training
    )

    print("\n✅ Training complete!")
    print(f"   Best model saved to /content/models/best/")
    print(f"   LoRA adapter size: ~{sum(f.stat().st_size for f in Path('/content/models/best/lora_adapter').rglob('*') if f.is_file()) / 1e6:.1f} MB")
