"""Central configuration for the audio transition system."""

from pathlib import Path
from dataclasses import dataclass, field


@dataclass
class PathConfig:
    """All filesystem paths."""
    project_root: Path = Path("d:/CLAP")
    data_dir: Path = field(default_factory=lambda: Path("d:/CLAP/data"))
    raw_audio_dir: Path = field(default_factory=lambda: Path("d:/CLAP/data/raw"))
    segments_dir: Path = field(default_factory=lambda: Path("d:/CLAP/data/segments"))
    embeddings_dir: Path = field(default_factory=lambda: Path("d:/CLAP/data/embeddings"))
    features_dir: Path = field(default_factory=lambda: Path("d:/CLAP/data/features"))
    metadata_dir: Path = field(default_factory=lambda: Path("d:/CLAP/data/metadata"))
    models_dir: Path = field(default_factory=lambda: Path("d:/CLAP/models"))
    index_dir: Path = field(default_factory=lambda: Path("d:/CLAP/data/index"))

    def ensure_dirs(self):
        """Create all directories if they don't exist."""
        for f in self.__dataclass_fields__:
            path = getattr(self, f)
            if isinstance(path, Path) and f != "project_root":
                path.mkdir(parents=True, exist_ok=True)


@dataclass
class AudioConfig:
    """Audio processing parameters."""
    sample_rate: int = 48000
    segment_duration_sec: float = 5.0
    n_mels: int = 80
    hop_length: int = 512
    n_fft: int = 2048


@dataclass
class ModelConfig:
    """Model architecture parameters."""
    clap_model_name: str = "laion/larger_clap_music_and_speech"
    clap_dim: int = 512
    hand_feature_dim: int = 3  # bpm_diff, energy_diff, key_compat
    mlp_hidden_dims: list = field(default_factory=lambda: [512, 128, 32])
    dropout: float = 0.2


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    batch_size: int = 64
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    num_epochs: int = 50
    temperature: float = 0.07  # InfoNCE temperature
    margin: float = 0.2  # Ranking loss margin
    lambda_contrastive: float = 1.0
    lambda_ranking: float = 0.5
    # Data balance
    contrast_ratio: float = 0.40
    continuity_ratio: float = 0.25
    gold_ratio: float = 0.05
    hard_neg_ratio: float = 0.15
    random_neg_ratio: float = 0.15


@dataclass
class RetrievalConfig:
    """Retrieval pipeline parameters."""
    bpm_tolerance: float = 0.06  # ±6%
    similarity_k: int = 100
    diversity_k: int = 100
    final_k: int = 10


@dataclass
class Config:
    """Top-level configuration."""
    paths: PathConfig = field(default_factory=PathConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)

    def __post_init__(self):
        self.paths.ensure_dirs()


# Global config singleton
cfg = Config()
