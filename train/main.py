#!/usr/bin/env python3
"""Main training loop: league self-play PPO.

Usage:
    # Start Showdown first:
    cd pokemon-showdown && node pokemon-showdown start --no-security

    # Then run training:
    python -m train.main --epochs 100 --games-per-epoch 50

    # Resume from checkpoint:
    python -m train.main --resume --epochs 200

    # Quick smoke test (no server needed for model test):
    python -m train.main --smoke-test
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

import torch

from model.vocab import VocabSet
from model.features import BattleFeaturizer
from model.network import PolicyValueNetwork
from train.ppo import PPOConfig, PPOTrainer
from train.rollout import RolloutCollector, records_to_batch
from train.league import League, LeagueConfig
from train.checkpoint import CheckpointManager, TrainingState

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train")

# Project root
ROOT = Path(__file__).resolve().parent.parent


def build_model(vocabs: VocabSet, device: torch.device) -> PolicyValueNetwork:
    """Construct the network with correct vocab sizes."""
    model = PolicyValueNetwork(
        species_vocab_size=len(vocabs.species),
        move_vocab_size=len(vocabs.moves),
        ability_vocab_size=len(vocabs.abilities),
        item_vocab_size=len(vocabs.items),
        embed_dim=64,
        pokemon_dim=256,
        n_heads=4,
        n_layers=3,
        ff_dim=512,
        dropout=0.1,
    )
    model = model.to(device)
    logger.info(f"Model: {model.count_parameters():,} trainable parameters")
    return model


def smoke_test():
    """Verify model forward/backward pass without a Showdown server."""
    logger.info("=" * 60)
    logger.info("SMOKE TEST — model forward/backward only")
    logger.info("=" * 60)

    device = torch.device("cpu")
    vocabs = VocabSet.build(gen=9)
    model = build_model(vocabs, device)

    # Create dummy batch
    B = 4
    from model.features import POKEMON_ID_DIM, POKEMON_TOTAL_CONT, FIELD_DIM, NUM_ACTIONS
    pids = torch.randint(0, 100, (B, 2, 6, POKEMON_ID_DIM))
    pcont = torch.randn(B, 2, 6, POKEMON_TOTAL_CONT)
    field = torch.randn(B, FIELD_DIM)
    amask = torch.ones(B, NUM_ACTIONS)
    # Mask out some actions
    amask[:, 4:8] = 0  # no tera

    # Forward
    out = model(pids, pcont, field, amask)
    logger.info(f"Policy logits shape: {out.policy_logits.shape}")
    logger.info(f"Value shape: {out.value.shape}")
    logger.info(f"Opp action logits shape: {out.opp_action_logits.shape}")
    logger.info(f"Opp type logits shape: {out.opp_type_logits.shape}")

    # Backward
    loss = out.policy_logits.sum() + out.value.sum()
    loss.backward()
    logger.info("Backward pass: OK")

    # Test get_action_and_value
    actions, log_probs, entropy, values, full_out = model.get_action_and_value(
        pids, pcont, field, amask
    )
    logger.info(f"Sampled actions: {actions.tolist()}")
    logger.info(f"Log probs: {log_probs.tolist()}")
    logger.info(f"Entropy: {entropy.tolist()}")
    logger.info(f"Values: {values.tolist()}")

    # Test PPO trainer with dummy batch
    from train.ppo import PPOConfig, PPOTrainer, RolloutBatch
    config = PPOConfig(ppo_epochs=1, minibatch_size=2)
    trainer = PPOTrainer(model, config, device)

    dummy_batch = RolloutBatch(
        pokemon_ids=pids,
        pokemon_cont=pcont,
        field=field,
        action_mask=amask,
        actions=actions.detach(),
        old_log_probs=log_probs.detach(),
        returns=torch.rand(B),
        advantages=torch.randn(B),
        old_values=values.detach(),
        opp_actions=torch.randint(0, NUM_ACTIONS, (B,)),
        opp_tera_types=torch.randint(0, 20, (B,)),
    )

    metrics = trainer.train_on_batch(dummy_batch)
    logger.info(f"PPO training metrics: {json.dumps({k: f'{v:.4f}' for k, v in metrics.items()}, indent=2)}")

    # Test checkpoint save/load
    ckpt_mgr = CheckpointManager(ROOT / "checkpoints" / "smoke_test")
    state = TrainingState(epoch=0)
    ckpt_mgr.save(model, trainer.optimizer, trainer.scheduler, state)
    loaded_state = ckpt_mgr.load_latest(model, trainer.optimizer, trainer.scheduler)
    logger.info(f"Checkpoint save/load: OK (epoch={loaded_state.epoch})")

    # Clean up smoke test checkpoints
    import shutil
    shutil.rmtree(ROOT / "checkpoints" / "smoke_test", ignore_errors=True)

    logger.info("=" * 60)
    logger.info("SMOKE TEST PASSED ✅")
    logger.info("=" * 60)
    return True


def train(args):
    """Main training loop."""
    device = torch.device("mps" if torch.backends.mps.is_available() else
                          "cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Build vocabs (or load existing)
    vocab_dir = ROOT / "data" / "vocabs"
    if vocab_dir.exists():
        logger.info(f"Loading vocabs from {vocab_dir}")
        vocabs = VocabSet.load(vocab_dir)
    else:
        logger.info("Building vocabs from Gen 9 data...")
        vocabs = VocabSet.build(gen=9)
        vocabs.save(vocab_dir)
        logger.info(f"Saved vocabs to {vocab_dir}")

    # Build model
    model = build_model(vocabs, device)
    featurizer = BattleFeaturizer(vocabs)

    # PPO config
    ppo_config = PPOConfig(
        lr=args.lr,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        entropy_coef=args.entropy_coef,
        kl_uniform_coef=args.kl_uniform_coef,
    )
    trainer = PPOTrainer(model, ppo_config, device)

    # Checkpoint manager
    ckpt_dir = ROOT / "checkpoints" / "phase2"
    ckpt_mgr = CheckpointManager(ckpt_dir, keep_last=10)

    # Resume if requested
    state = TrainingState()
    if args.resume:
        loaded = ckpt_mgr.load_latest(model, trainer.optimizer, trainer.scheduler, device)
        if loaded:
            state = loaded
            logger.info(f"Resumed from epoch {state.epoch}")
        else:
            logger.warning("No checkpoint found, starting fresh")

    # League
    league_config = LeagueConfig(
        main_prob=0.60,
        checkpoint_prob=0.30,
        heuristic_prob=0.10,
    )
    league = League(
        config=league_config,
        vocabs=vocabs,
        checkpoint_dir=ckpt_dir / "league",
        server_uri=args.server,
        device=device,
    )

    # Rollout collector
    collector = RolloutCollector(
        model=model,
        featurizer=featurizer,
        server_uri=args.server,
        device=device,
        temperature=1.0,
    )

    # Training loop
    logger.info(f"Starting training from epoch {state.epoch} → {args.epochs}")
    logger.info(f"Games per epoch: {args.games_per_epoch}")

    for epoch in range(state.epoch, args.epochs):
        t0 = time.time()
        model.train()

        # Collect rollouts from league play
        all_records = []

        # Self-play batch
        n_self = int(args.games_per_epoch * league_config.main_prob)
        if n_self > 0:
            records = collector.collect_self_play(n_self, f"Epoch{epoch}")
            all_records.extend(records)

        # League opponent batch
        n_league = args.games_per_epoch - n_self
        if n_league > 0:
            opp_type, opponent = league.sample_opponent(model)
            records = collector.collect_vs_opponent(
                opponent, n_league, f"Epoch{epoch}League"
            )
            all_records.extend(records)
            logger.info(f"Epoch {epoch}: league opponent = {opp_type}")

        # Convert to batch
        batch = records_to_batch(all_records, ppo_config)
        if batch is None:
            logger.warning(f"Epoch {epoch}: no valid steps collected, skipping")
            continue

        # PPO update
        metrics = trainer.train_on_batch(batch)

        # Stats
        wins = sum(1 for r in all_records if r.won)
        total = len(all_records)
        win_rate = wins / max(total, 1)
        avg_turns = sum(r.n_turns for r in all_records) / max(total, 1)

        elapsed = time.time() - t0

        state.epoch = epoch + 1
        state.total_games += total
        state.total_steps += batch.actions.shape[0]

        epoch_metrics = {
            "epoch": epoch,
            "win_rate": win_rate,
            "avg_turns": avg_turns,
            "games": total,
            "steps": batch.actions.shape[0],
            "elapsed": elapsed,
            **metrics,
        }
        state.metrics_history.append(epoch_metrics)

        logger.info(
            f"Epoch {epoch:4d} | "
            f"Win {win_rate:.1%} | "
            f"Turns {avg_turns:.1f} | "
            f"Steps {batch.actions.shape[0]:5d} | "
            f"Loss {metrics['total_loss']:.4f} | "
            f"Ent {metrics['entropy']:.3f} | "
            f"KL {metrics['approx_kl']:.4f} | "
            f"VLoss {metrics['value_loss']:.4f} | "
            f"{elapsed:.1f}s"
        )

        # Checkpoint every N epochs
        if (epoch + 1) % args.checkpoint_every == 0:
            ckpt_mgr.save(model, trainer.optimizer, trainer.scheduler, state)
            league.add_checkpoint(model, epoch)

        # Save best
        if win_rate > state.best_win_rate:
            state.best_win_rate = win_rate
            ckpt_mgr.save_best(model, state)

        # Decay temperature over training
        new_temp = max(0.3, 1.0 - epoch / (args.epochs * 0.8))
        collector.temperature = new_temp

    # Final checkpoint
    ckpt_mgr.save(model, trainer.optimizer, trainer.scheduler, state)
    logger.info(f"Training complete: {state.total_games} games, "
                f"best win rate: {state.best_win_rate:.1%}")

    # Save final metrics
    metrics_path = ROOT / "experiments" / "phase2" / "training_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(state.metrics_history, f, indent=2)
    logger.info(f"Metrics saved to {metrics_path}")

    return state


def main():
    parser = argparse.ArgumentParser(description="Phase 2: League self-play PPO training")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run smoke test (no server needed)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest checkpoint")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--games-per-epoch", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--kl-uniform-coef", type=float, default=0.005)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--server", default="ws://localhost:8000/showdown/websocket")

    args = parser.parse_args()

    if args.smoke_test:
        success = smoke_test()
        sys.exit(0 if success else 1)

    train(args)


if __name__ == "__main__":
    main()
