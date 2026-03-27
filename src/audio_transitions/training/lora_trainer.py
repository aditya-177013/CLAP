"""Training loop adapted for LoRA fine-tuning + Colab.

Key differences from the frozen-CLAP trainer:
  - Uses TransitionModel (LoRA CLAP + scorer) end-to-end
  - Differential learning rates: LoRA adapters at 0.1x, scorer at 1x
  - Gradient accumulation for effective larger batches on limited GPU memory
  - Mixed precision (fp16) for Colab T4
  - Saves LoRA adapters separately (small checkpoint size)
"""

import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from audio_transitions.config import cfg
from audio_transitions.model.transition_model import TransitionModel
from audio_transitions.training.trainer import margin_ranking_loss

logger = logging.getLogger(__name__)


class LoRATrainer:
    """Trainer for end-to-end TransitionModel (CLAP LoRA + scorer).

    Designed for Google Colab constraints:
    - Mixed precision (fp16) to halve memory usage
    - Gradient accumulation for effective batch sizes > GPU memory
    - Small checkpoint saves (LoRA adapters are only a few MB)
    - Periodic GPU memory logging
    """

    def __init__(
        self,
        model: TransitionModel,
        train_loader: DataLoader,
        val_loader: DataLoader = None,
        gradient_accumulation_steps: int = 4,
        use_amp: bool = True,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = model.device
        self.grad_accum_steps = gradient_accumulation_steps
        self.use_amp = use_amp and torch.cuda.is_available()

        # Differential learning rates: LoRA params get lower LR
        param_groups = model.get_trainable_parameters()
        self.optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=cfg.training.weight_decay,
        )

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=10, T_mult=2,
        )

        # Mixed precision scaler
        self.scaler = GradScaler(enabled=self.use_amp)

        self.best_val_loss = float("inf")
        self.history = {
            "train_loss": [], "val_loss": [],
            "lora_lr": [], "scorer_lr": [],
        }

    def train_epoch(self, epoch: int) -> float:
        """Train one epoch with gradient accumulation and mixed precision."""
        self.model.train()
        total_loss = 0.0
        n_steps = 0
        self.optimizer.zero_grad()

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}", leave=False)
        for batch_idx, batch in enumerate(pbar):
            z1 = batch["z1"].to(self.device)
            z2 = batch["z2"].to(self.device)
            hand = batch["hand_features"].to(self.device)
            labels = batch["label"].to(self.device)
            weights = batch["weight"].to(self.device)

            # Mixed precision forward
            with autocast(enabled=self.use_amp):
                # For Phase 1: use pre-computed embeddings through scorer
                # (raw audio → CLAP is done offline; LoRA fine-tunes the embeddings)
                logits = self.model.score_from_embeddings(z1, z2, hand).squeeze(-1)

                # Weighted BCE loss
                bce_loss = F.binary_cross_entropy_with_logits(
                    logits, labels, weight=weights
                )

                # Ranking loss
                pos_mask = labels > 0.5
                neg_mask = labels < 0.5
                ranking_loss = torch.tensor(0.0, device=self.device)

                if pos_mask.any() and neg_mask.any():
                    pos_scores = logits[pos_mask]
                    neg_scores = logits[neg_mask]
                    n_pairs = min(len(pos_scores), len(neg_scores))
                    if n_pairs > 0:
                        ranking_loss = margin_ranking_loss(
                            pos_scores[:n_pairs], neg_scores[:n_pairs]
                        )

                loss = (
                    cfg.training.lambda_contrastive * bce_loss
                    + cfg.training.lambda_ranking * ranking_loss
                ) / self.grad_accum_steps

            # Backward with gradient scaling
            self.scaler.scale(loss).backward()

            # Gradient accumulation step
            if (batch_idx + 1) % self.grad_accum_steps == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad],
                    max_norm=1.0,
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                n_steps += 1

            total_loss += loss.item() * self.grad_accum_steps
            pbar.set_postfix(loss=f"{loss.item() * self.grad_accum_steps:.4f}")

        avg_loss = total_loss / max(len(self.train_loader), 1)
        self.history["train_loss"].append(avg_loss)

        # Log learning rates
        for pg in self.optimizer.param_groups:
            if pg.get("name") == "lora_adapter":
                self.history["lora_lr"].append(pg["lr"])
            elif pg.get("name") == "scorer_mlp":
                self.history["scorer_lr"].append(pg["lr"])

        return avg_loss

    @torch.no_grad()
    def validate(self) -> float:
        """Validation pass."""
        if self.val_loader is None:
            return float("inf")

        self.model.eval()
        total_loss = 0.0

        for batch in self.val_loader:
            z1 = batch["z1"].to(self.device)
            z2 = batch["z2"].to(self.device)
            hand = batch["hand_features"].to(self.device)
            labels = batch["label"].to(self.device)
            weights = batch["weight"].to(self.device)

            with autocast(enabled=self.use_amp):
                logits = self.model.score_from_embeddings(z1, z2, hand).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits, labels, weight=weights)

            total_loss += loss.item()

        avg_loss = total_loss / max(len(self.val_loader), 1)
        self.history["val_loss"].append(avg_loss)
        return avg_loss

    def train(self, num_epochs: int = None, save_dir: Path = None):
        """Full training loop optimized for Colab."""
        num_epochs = num_epochs or cfg.training.num_epochs
        save_dir = Path(save_dir or cfg.paths.models_dir)

        logger.info(f"\n{self.model.summary()}")
        logger.info(f"Training for {num_epochs} epochs")
        logger.info(f"Gradient accumulation: {self.grad_accum_steps} steps")
        logger.info(f"Mixed precision: {self.use_amp}")

        if torch.cuda.is_available():
            logger.info(f"GPU: {torch.cuda.get_device_name()}")
            logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

        for epoch in range(1, num_epochs + 1):
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate()
            self.scheduler.step(epoch)

            # Log
            lora_lr = self.history["lora_lr"][-1] if self.history["lora_lr"] else 0
            scorer_lr = self.history["scorer_lr"][-1] if self.history["scorer_lr"] else 0
            logger.info(
                f"Epoch {epoch}/{num_epochs} | "
                f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
                f"LR(LoRA): {lora_lr:.6f} | LR(scorer): {scorer_lr:.6f}"
            )

            # GPU memory logging
            if torch.cuda.is_available():
                mem_used = torch.cuda.max_memory_allocated() / 1e9
                logger.info(f"  Peak GPU Memory: {mem_used:.2f} GB")
                torch.cuda.reset_peak_memory_stats()

            # Save best
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.model.save(save_dir / "best")
                logger.info(f"  ✓ New best model saved (val_loss={val_loss:.4f})")

            # Periodic save
            if epoch % 10 == 0:
                self.model.save(save_dir / f"epoch_{epoch}")

            # Reshuffle dataset
            if hasattr(self.train_loader.dataset, "reshuffle"):
                self.train_loader.dataset.reshuffle()

        # Final save
        self.model.save(save_dir / "final")
        logger.info("Training complete!")

        return self.history
