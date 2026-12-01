"""Checkpoint management: save/resume training state across interruptions.

Per card: "Checkpointing that survives spot interruptions (native resume)."
Saves everything needed to continue: model, optimizer, scheduler, epoch,
league state, metrics history.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)


@dataclass
class TrainingState:
    """Serialisable training progress."""
    epoch: int = 0
    total_games: int = 0
    total_steps: int = 0
    best_win_rate: float = 0.0
    metrics_history: list = None  # list of dicts per epoch

    def __post_init__(self):
        if self.metrics_history is None:
            self.metrics_history = []


class CheckpointManager:
    """Save and restore full training state."""

    def __init__(self, checkpoint_dir: Path, keep_last: int = 5):
        self.checkpoint_dir = checkpoint_dir
        self.keep_last = keep_last
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        state: TrainingState,
        extra: Optional[dict] = None,
    ) -> Path:
        """Save a full checkpoint. Returns the path."""
        epoch = state.epoch
        path = self.checkpoint_dir / f"checkpoint_epoch_{epoch:04d}.pt"

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "training_state": asdict(state),
            "timestamp": datetime.now().isoformat(),
        }
        if extra:
            checkpoint["extra"] = extra

        # Atomic write: save to temp, then rename
        tmp_path = path.with_suffix(".tmp")
        torch.save(checkpoint, tmp_path)
        tmp_path.rename(path)

        # Update "latest" symlink
        latest = self.checkpoint_dir / "latest.pt"
        if latest.exists() or latest.is_symlink():
            latest.unlink()
        latest.symlink_to(path.name)

        # Prune old checkpoints
        self._prune()

        logger.info(f"Saved checkpoint: {path}")
        return path

    def load_latest(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler=None,
        device: torch.device = torch.device("cpu"),
    ) -> Optional[TrainingState]:
        """Load the latest checkpoint. Returns None if no checkpoint found."""
        latest = self.checkpoint_dir / "latest.pt"
        if not latest.exists():
            # Try finding the highest-numbered checkpoint
            candidates = sorted(self.checkpoint_dir.glob("checkpoint_epoch_*.pt"))
            if not candidates:
                return None
            latest = candidates[-1]

        return self._load(latest, model, optimizer, scheduler, device)

    def load_specific(
        self,
        path: Path,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler=None,
        device: torch.device = torch.device("cpu"),
    ) -> TrainingState:
        return self._load(path, model, optimizer, scheduler, device)

    def _load(
        self,
        path: Path,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        scheduler,
        device: torch.device,
    ) -> TrainingState:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

        if optimizer and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if scheduler and checkpoint.get("scheduler_state_dict"):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        ts_dict = checkpoint.get("training_state", {})
        state = TrainingState(
            epoch=ts_dict.get("epoch", 0),
            total_games=ts_dict.get("total_games", 0),
            total_steps=ts_dict.get("total_steps", 0),
            best_win_rate=ts_dict.get("best_win_rate", 0.0),
            metrics_history=ts_dict.get("metrics_history", []),
        )

        logger.info(f"Loaded checkpoint from {path} (epoch {state.epoch})")
        return state

    def _prune(self):
        """Keep only the last N checkpoints plus any 'best' checkpoint."""
        candidates = sorted(self.checkpoint_dir.glob("checkpoint_epoch_*.pt"))
        if len(candidates) <= self.keep_last:
            return
        to_remove = candidates[:-self.keep_last]
        for p in to_remove:
            if "best" not in p.name:
                p.unlink()
                logger.debug(f"Pruned old checkpoint: {p}")

    def save_best(self, model: torch.nn.Module, state: TrainingState) -> Path:
        """Save a 'best model' checkpoint (not pruned)."""
        path = self.checkpoint_dir / "best_model.pt"
        checkpoint = {
            "epoch": state.epoch,
            "model_state_dict": model.state_dict(),
            "training_state": asdict(state),
            "timestamp": datetime.now().isoformat(),
        }
        torch.save(checkpoint, path)
        logger.info(f"Saved best model at epoch {state.epoch} "
                     f"(win_rate={state.best_win_rate:.1%})")
        return path
