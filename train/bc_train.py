#!/usr/bin/env python3
"""Behavior cloning training loop for the battle transformer.

Usage:
    python -m train.bc_train --data-dir data/processed --epochs 50
    python -m train.bc_train --data-dir data/processed --device mps --batch-size 128
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from model.transformer import BattleTransformer, ModelConfig, build_model
from scripts.data_pipeline.tokenizer import BattleDataset, NUM_ACTIONS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("bc_train")


def train_epoch(model: BattleTransformer, loader: DataLoader,
                optimizer: torch.optim.Optimizer, device: torch.device,
                epoch: int) -> dict:
    """Train one epoch of behavior cloning."""
    model.train()
    total_loss = 0.0
    policy_loss_sum = 0.0
    value_loss_sum = 0.0
    n_batches = 0
    correct = 0
    total = 0

    for batch in loader:
        tokens = batch["tokens"].to(device)
        pos_types = batch["position_types"].to(device)
        action_mask = batch["action_mask"].to(device)
        actions = batch["action"].to(device)
        won = batch["won"].to(device)

        optimizer.zero_grad()

        outputs = model(tokens, pos_types, action_mask)

        # Policy loss (cross-entropy on action)
        policy_logits = outputs["policy_logits"]
        # Clamp actions to valid range
        actions = actions.clamp(0, policy_logits.shape[-1] - 1)
        # Ensure target action is never masked out during training
        # (mask mismatches are common due to replay parsing imprecision)
        for i in range(actions.shape[0]):
            a = actions[i].item()
            if policy_logits[i, a].item() == float('-inf'):
                policy_logits[i, a] = policy_logits[i].max().item() - 10.0
        # Class-weighted cross-entropy: inverse frequency per action. The raw
        # BC data is degenerate (66% moves, 0% tera) -> unweighted CE mode-
        # collapses to "always move 1". Weights make rare classes (switches,
        # tera) count: w = total / (n_classes * count[c] + eps).
        ce_weights = getattr(model, "_class_weights", None)
        if ce_weights is None:
            ce_weights = torch.ones(policy_logits.shape[-1], device=device)
        policy_loss = F.cross_entropy(policy_logits, actions, weight=ce_weights)

        # Value loss (BCE on win probability)
        value_loss = F.binary_cross_entropy(outputs["value"], won)

        # Combined loss
        loss = policy_loss + 0.5 * value_loss

        loss.backward()
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        policy_loss_sum += policy_loss.item()
        value_loss_sum += value_loss.item()
        n_batches += 1

        # Accuracy
        preds = policy_logits.argmax(dim=-1)
        correct += (preds == actions).sum().item()
        total += actions.shape[0]

    return {
        "loss": total_loss / max(n_batches, 1),
        "policy_loss": policy_loss_sum / max(n_batches, 1),
        "value_loss": value_loss_sum / max(n_batches, 1),
        "accuracy": correct / max(total, 1),
    }


@torch.no_grad()
def eval_epoch(model: BattleTransformer, loader: DataLoader,
               device: torch.device) -> dict:
    """Evaluate on validation set."""
    model.eval()
    total_loss = 0.0
    policy_loss_sum = 0.0
    value_loss_sum = 0.0
    n_batches = 0
    correct = 0
    total = 0

    for batch in loader:
        tokens = batch["tokens"].to(device)
        pos_types = batch["position_types"].to(device)
        action_mask = batch["action_mask"].to(device)
        actions = batch["action"].to(device)
        won = batch["won"].to(device)

        outputs = model(tokens, pos_types, action_mask)

        policy_logits = outputs["policy_logits"]
        actions = actions.clamp(0, policy_logits.shape[-1] - 1)
        # Fix masked-out target actions
        for i in range(actions.shape[0]):
            a = actions[i].item()
            if policy_logits[i, a].item() == float('-inf'):
                policy_logits[i, a] = policy_logits[i].max().item() - 10.0
        policy_loss = F.cross_entropy(policy_logits, actions)
        value_loss = F.binary_cross_entropy(outputs["value"], won)
        loss = policy_loss + 0.5 * value_loss

        total_loss += loss.item()
        policy_loss_sum += policy_loss.item()
        value_loss_sum += value_loss.item()
        n_batches += 1

        preds = policy_logits.argmax(dim=-1)
        correct += (preds == actions).sum().item()
        total += actions.shape[0]

    return {
        "loss": total_loss / max(n_batches, 1),
        "policy_loss": policy_loss_sum / max(n_batches, 1),
        "value_loss": value_loss_sum / max(n_batches, 1),
        "accuracy": correct / max(total, 1),
    }


def train(args):
    """Main training function."""
    device = torch.device(args.device)
    logger.info(f"Training on {device}")

    # Build model
    config = ModelConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
    )
    model = build_model(config).to(device)

    # Load dataset
    logger.info(f"Loading data from {args.data_dir}")
    dataset = BattleDataset(args.data_dir, min_rating=args.min_rating)
    if len(dataset) == 0:
        logger.error("No training data found! Run the data pipeline first.")
        return

    # Train/val split
    val_size = max(1, int(len(dataset) * 0.1))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])
    logger.info(f"Train: {train_size}, Val: {val_size}")

    # Class-balanced weights for the action head (fixes mode collapse toward
    # the majority move class; rare classes like switches/tera get real signal).
    if args.class_weighted:
        counts = torch.zeros(NUM_ACTIONS)
        step = max(1, len(train_ds) // 2000)
        for i in range(0, len(train_ds), step):
            counts[int(train_ds[i]["action"])] += 1
        counts = counts.clamp_min(1.0)
        w = counts.sum() / (NUM_ACTIONS * counts)
        model._class_weights = w.to(device)
        logger.info(f"Class weights: {w.tolist()}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr,
        weight_decay=args.weight_decay, betas=(0.9, 0.999),
    )

    # LR scheduler: cosine annealing
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    # Training loop
    best_val_loss = float('inf')
    best_val_acc = 0.0
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_metrics = train_epoch(model, train_loader, optimizer, device, epoch)
        val_metrics = eval_epoch(model, val_loader, device)
        scheduler.step()
        elapsed = time.time() - t0

        lr = optimizer.param_groups[0]["lr"]
        logger.info(
            f"Epoch {epoch:3d}/{args.epochs} ({elapsed:.1f}s) "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_acc={train_metrics['accuracy']:.3f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.3f} "
            f"lr={lr:.2e}"
        )

        history.append({
            "epoch": epoch, "lr": lr,
            "train": train_metrics, "val": val_metrics,
        })

        # Save best model
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_val_acc = val_metrics["accuracy"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config.__dict__,
                "val_loss": best_val_loss,
                "val_acc": best_val_acc,
            }, checkpoint_dir / "best_model.pt")
            logger.info(f"  → Saved best model (val_loss={best_val_loss:.4f}, "
                       f"val_acc={best_val_acc:.3f})")

        # Periodic checkpoint
        if epoch % 10 == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config.__dict__,
            }, checkpoint_dir / f"checkpoint_ep{epoch:04d}.pt")

    # Save final model
    torch.save({
        "epoch": args.epochs,
        "model_state_dict": model.state_dict(),
        "config": config.__dict__,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
    }, checkpoint_dir / "final_model.pt")

    # Save history
    with open(checkpoint_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    logger.info(f"\nTraining complete!")
    logger.info(f"Best val_loss: {best_val_loss:.4f}, best val_acc: {best_val_acc:.3f}")
    logger.info(f"Checkpoints saved to {checkpoint_dir}")


def main():
    parser = argparse.ArgumentParser(description="Behavior cloning training")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--checkpoint-dir", default="checkpoints/phase1")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--min-rating", type=int, default=1200)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=10)
    parser.add_argument("--d-ff", type=int, default=384)
    parser.add_argument("--class-weighted", action="store_true",
                        help="Inverse-frequency weight the action CE loss (fixes "
                             "mode collapse from imbalanced replay actions)")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
