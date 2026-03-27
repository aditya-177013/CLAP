"""Training loop with InfoNCE + ranking loss."""

import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from audio_transitions.config import cfg
from audio_transitions.model.scorer import TransitionScorerV1

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def info_nce_loss(
    scores_pos: torch.Tensor,
    scores_neg: torch.Tensor,
    temperature: float = None,
) -> torch.Tensor:
    """InfoNCE contrastive loss.

    Args:
        scores_pos: Scores for positive pairs, shape (B, 1)
        scores_neg: Scores for negative pairs, shape (B, N_neg)
        temperature: Temperature scaling factor

    Returns:
        Scalar loss
    """
    temperature = temperature or cfg.training.temperature
    # Concatenate: [positive, negatives]
    logits = torch.cat([scores_pos, scores_neg], dim=1) / temperature
    # Target is always index 0 (the positive)
    targets = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, targets)


def margin_ranking_loss(
    score_better: torch.Tensor,
    score_worse: torch.Tensor,
    margin: float = None,
) -> torch.Tensor:
    """Margin ranking loss: score_better should be higher than score_worse.

    Args:
        score_better: Scores for better transitions, shape (B,)
        score_worse: Scores for worse transitions, shape (B,)
        margin: Minimum margin

    Returns:
        Scalar loss
    """
    margin = margin or cfg.training.margin
    return F.margin_ranking_loss(
        score_better, score_worse,
        target=torch.ones_like(score_better),
        margin=margin,
    )


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

class Trainer:
    """Training manager for TransitionScorerV1."""

    def __init__(
        self,
        model: TransitionScorerV1,
        train_loader: DataLoader,
        val_loader: DataLoader = None,
        device: str = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=cfg.training.num_epochs,
        )

        self.best_val_loss = float("inf")
        self.history = {"train_loss": [], "val_loss": []}

    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch using binary cross-entropy + ranking loss."""
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in tqdm(self.train_loader, desc=f"Epoch {epoch}", leave=False):
            z1 = batch["z1"].to(self.device)
            z2 = batch["z2"].to(self.device)
            hand = batch["hand_features"].to(self.device)
            labels = batch["label"].to(self.device)
            weights = batch["weight"].to(self.device)

            # Forward pass
            logits = self.model(z1, z2, hand).squeeze(-1)

            # Weighted binary cross-entropy
            bce_loss = F.binary_cross_entropy_with_logits(
                logits, labels, weight=weights
            )

            # Ranking loss on positive vs negative within batch
            pos_mask = labels > 0.5
            neg_mask = labels < 0.5

            ranking_loss = torch.tensor(0.0, device=self.device)
            if pos_mask.any() and neg_mask.any():
                pos_scores = logits[pos_mask]
                neg_scores = logits[neg_mask]
                # Sample min(len_pos, len_neg) pairs for ranking
                n_pairs = min(len(pos_scores), len(neg_scores))
                if n_pairs > 0:
                    ranking_loss = margin_ranking_loss(
                        pos_scores[:n_pairs], neg_scores[:n_pairs]
                    )

            # Combined loss
            loss = (
                cfg.training.lambda_contrastive * bce_loss
                + cfg.training.lambda_ranking * ranking_loss
            )

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        self.history["train_loss"].append(avg_loss)
        return avg_loss

    @torch.no_grad()
    def validate(self) -> float:
        """Run validation and return average loss."""
        if self.val_loader is None:
            return float("inf")

        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        for batch in self.val_loader:
            z1 = batch["z1"].to(self.device)
            z2 = batch["z2"].to(self.device)
            hand = batch["hand_features"].to(self.device)
            labels = batch["label"].to(self.device)
            weights = batch["weight"].to(self.device)

            logits = self.model(z1, z2, hand).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, labels, weight=weights)

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        self.history["val_loss"].append(avg_loss)
        return avg_loss

    def save_checkpoint(self, path: Path, epoch: int):
        """Save model checkpoint."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": self.history,
        }, path)
        logger.info(f"Checkpoint saved: {path}")

    def load_checkpoint(self, path: Path):
        """Load model checkpoint."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.history = ckpt.get("history", self.history)
        logger.info(f"Checkpoint loaded: {path}, epoch {ckpt['epoch']}")
        return ckpt["epoch"]

    def train(self, num_epochs: int = None):
        """Full training loop."""
        num_epochs = num_epochs or cfg.training.num_epochs
        save_dir = cfg.paths.models_dir

        for epoch in range(1, num_epochs + 1):
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate()
            self.scheduler.step()

            lr = self.optimizer.param_groups[0]["lr"]
            logger.info(
                f"Epoch {epoch}/{num_epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"LR: {lr:.6f}"
            )

            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(save_dir / "best_model.pt", epoch)

            # Periodic checkpoint
            if epoch % 10 == 0:
                self.save_checkpoint(save_dir / f"checkpoint_epoch_{epoch}.pt", epoch)

            # Reshuffle dataset pairs
            if hasattr(self.train_loader.dataset, "reshuffle"):
                self.train_loader.dataset.reshuffle()

        # Final save
        self.save_checkpoint(save_dir / "final_model.pt", num_epochs)
        logger.info("Training complete.")
