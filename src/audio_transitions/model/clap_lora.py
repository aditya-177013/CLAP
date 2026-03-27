"""LoRA-adapted CLAP encoder for fine-tuning.

This module wraps the CLAP audio encoder with LoRA adapters from HuggingFace PEFT,
enabling parameter-efficient fine-tuning of the pretrained audio representations
for the transition scoring task.

Key concepts:
- LoRA (Low-Rank Adaptation) injects small trainable matrices into frozen layers
- Only ~1-3% of parameters become trainable → fits on Colab T4 (16GB)
- The audio encoder learns transition-relevant features while preserving 
  pretrained knowledge about audio semantics
"""

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import numpy as np

from audio_transitions.config import cfg

logger = logging.getLogger(__name__)


class CLAPLoRAEncoder(nn.Module):
    """CLAP audio encoder with LoRA adapters.

    Architecture:
        Audio → CLAP Audio Encoder (with LoRA) → embedding (512d)

    The LoRA adapters are applied to the attention layers of the audio encoder,
    allowing the model to learn transition-specific audio representations while
    keeping 97%+ of parameters frozen.

    Usage:
        encoder = CLAPLoRAEncoder(lora_rank=8, lora_alpha=16)
        embedding = encoder(audio_waveform)  # (B, 512)
    """

    def __init__(
        self,
        model_name: str = None,
        lora_rank: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        target_modules: list[str] = None,
        device: str = None,
    ):
        """
        Args:
            model_name: HuggingFace CLAP model name.
            lora_rank: Rank of LoRA decomposition (lower = fewer params, higher = more capacity).
                       Typical values: 4, 8, 16, 32.
            lora_alpha: LoRA scaling factor. Usually 2x rank.
            lora_dropout: Dropout on LoRA layers.
            target_modules: Which modules to apply LoRA to. Default targets attention layers.
            device: Device to load model to.
        """
        super().__init__()

        from transformers import ClapModel, ClapProcessor
        from peft import LoraConfig, get_peft_model, TaskType

        self.model_name = model_name or cfg.model.clap_model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Load the full CLAP model
        logger.info(f"Loading CLAP model: {self.model_name}")
        self.clap = ClapModel.from_pretrained(self.model_name)
        self.processor = ClapProcessor.from_pretrained(self.model_name)

        # Default target modules: attention layers in the audio encoder
        # CLAP's audio encoder (HTS-AT / HTSAT) uses standard attention layers
        if target_modules is None:
            target_modules = self._find_target_modules()

        # LoRA configuration
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias="none",
            # Only adapt the audio encoder — text encoder stays fully frozen
            modules_to_save=None,
        )

        # Apply LoRA
        logger.info(f"Applying LoRA (rank={lora_rank}, alpha={lora_alpha}) "
                     f"to modules: {target_modules}")
        self.clap = get_peft_model(self.clap, lora_config)

        # Log parameter counts
        trainable, total = self._count_parameters()
        logger.info(f"Trainable parameters: {trainable:,} / {total:,} "
                     f"({100 * trainable / total:.2f}%)")

        self.clap.to(self.device)

    def _find_target_modules(self) -> list[str]:
        """Identify attention modules in the CLAP audio encoder for LoRA injection.

        Scans the model architecture and returns module name patterns that
        correspond to linear layers in attention blocks.
        """
        target_patterns = []
        for name, module in self.clap.named_modules():
            # Target attention projections in the audio encoder
            if "audio" in name and isinstance(module, nn.Linear):
                # Common patterns: q_proj, k_proj, v_proj, out_proj, qkv
                for pattern in ["query", "key", "value", "qkv", "proj",
                                "q_proj", "k_proj", "v_proj", "out_proj"]:
                    if pattern in name.split(".")[-1].lower():
                        # Extract the module path pattern
                        target_patterns.append(name.split(".")[-1])
                        break

        # Deduplicate
        unique_patterns = list(set(target_patterns))

        if not unique_patterns:
            # Fallback: target all linear layers in audio model (conservative)
            logger.warning("Could not auto-detect attention modules. "
                          "Falling back to targeting common attention patterns.")
            unique_patterns = ["q_proj", "k_proj", "v_proj", "out_proj"]

        return unique_patterns

    def _count_parameters(self) -> tuple[int, int]:
        """Count trainable and total parameters."""
        trainable = sum(p.numel() for p in self.clap.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.clap.parameters())
        return trainable, total

    def forward(self, audio: torch.Tensor, sr: int = None) -> torch.Tensor:
        """Extract audio embeddings through LoRA-adapted encoder.

        Args:
            audio: Raw audio tensor, shape (B, num_samples) or preprocessed inputs.
            sr: Sample rate.

        Returns:
            Audio embeddings, shape (B, 512).
        """
        sr = sr or cfg.audio.sample_rate

        # If raw audio (numpy or tensor), process through CLAP processor
        if isinstance(audio, np.ndarray):
            audio = [audio] if audio.ndim == 1 else list(audio)
            inputs = self.processor(
                audios=audio, sampling_rate=sr, return_tensors="pt", padding=True
            )
        elif isinstance(audio, torch.Tensor) and audio.dim() <= 2:
            # Convert tensor to list of numpy for processor
            audio_list = [a.cpu().numpy() for a in audio]
            inputs = self.processor(
                audios=audio_list, sampling_rate=sr, return_tensors="pt", padding=True
            )
        else:
            inputs = audio  # Already preprocessed

        inputs = {k: v.to(self.device) for k, v in inputs.items()
                  if isinstance(v, torch.Tensor)}

        # Forward through LoRA-adapted CLAP
        outputs = self.clap.get_audio_features(**inputs)
        return outputs

    @torch.no_grad()
    def embed(self, audio: np.ndarray, sr: int = None) -> np.ndarray:
        """Convenience method for inference (no grad, returns numpy)."""
        self.eval()
        if audio.ndim == 1:
            audio = audio[np.newaxis, :]
        result = self.forward(audio, sr)
        return result.cpu().numpy().squeeze()

    def save_adapter(self, save_dir: Path):
        """Save only the LoRA adapter weights (small, ~few MB)."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.clap.save_pretrained(save_dir)
        logger.info(f"LoRA adapter saved to {save_dir}")

    def load_adapter(self, adapter_dir: Path):
        """Load LoRA adapter weights."""
        from peft import PeftModel
        self.clap = PeftModel.from_pretrained(
            self.clap.base_model.model, str(adapter_dir)
        )
        self.clap.to(self.device)
        logger.info(f"LoRA adapter loaded from {adapter_dir}")

    def merge_and_unload(self):
        """Merge LoRA weights into base model (for faster inference).

        After merging, the model behaves like a standard model with no LoRA overhead.
        This is useful for deployment.
        """
        self.clap = self.clap.merge_and_unload()
        logger.info("LoRA weights merged into base model")

    def get_trainable_parameters(self):
        """Return only trainable parameters (for optimizer)."""
        return [p for p in self.clap.parameters() if p.requires_grad]
