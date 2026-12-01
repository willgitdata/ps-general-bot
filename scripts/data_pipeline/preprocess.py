#!/usr/bin/env python3
"""Preprocess raw replays into tokenized training data.

Reads raw replay JSONs from data/replays/raw/, parses them, tokenizes,
and writes to data/processed/ as JSONL files ready for training.

Usage:
    python -m scripts.data_pipeline.preprocess --min-rating 1200
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from dataclasses import asdict

from scripts.data_pipeline.replay_parser import parse_replay_file, ParsedReplay

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("preprocess")

RAW_DIR = Path("data/replays/raw")
PROCESSED_DIR = Path("data/processed")


def replay_to_training_samples(replay: ParsedReplay) -> list[dict]:
    """Convert a parsed replay into training samples (one per turn)."""
    samples = []
    event_history = []  # accumulate events across turns

    for turn_data in replay.turns:
        if turn_data.action < 0:
            continue  # skip turns where we didn't record an action

        # Remap action to our 12-action space:
        # 0-3: moves, 4-7: tera+move (not in basic replays), 8-11: switches
        action = turn_data.action
        if action >= 4:
            # Switch actions: replay parser uses 4+ for switches
            # Remap to 8+ in our space
            action = 8 + (action - 4)
            if action >= 12:
                action = min(action, 11)

        sample = {
            "state": turn_data.state,
            "pov": replay.player,
            "action": action,
            "won": replay.won,
            "turn": turn_data.turn,
            "rating": replay.rating,
            "events": event_history[-16:],  # last 16 events
            "replay_id": replay.replay_id,
        }
        samples.append(sample)

        # Update event history
        event_history.extend(turn_data.events)
        # Keep only last 32 events in memory
        if len(event_history) > 32:
            event_history = event_history[-32:]

    return samples


def preprocess(min_rating: int = 1200, max_files: int = 0):
    """Preprocess all raw replays into training data."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    raw_files = sorted(RAW_DIR.glob("*.json"))
    if max_files > 0:
        raw_files = raw_files[:max_files]

    logger.info(f"Found {len(raw_files)} raw replay files")

    total_samples = 0
    total_replays = 0
    total_wins = 0

    # Write in chunks
    chunk_size = 10000
    chunk_idx = 0
    current_chunk = []

    for i, path in enumerate(raw_files):
        p1, p2 = parse_replay_file(path)
        
        for replay in [p1, p2]:
            if replay is None:
                continue
            if replay.rating and replay.rating < min_rating:
                continue
            if not replay.turns:
                continue

            samples = replay_to_training_samples(replay)
            current_chunk.extend(samples)
            total_samples += len(samples)
            total_replays += 1
            if replay.won:
                total_wins += 1

        # Write chunk
        if len(current_chunk) >= chunk_size:
            out_path = PROCESSED_DIR / f"chunk_{chunk_idx:04d}.jsonl"
            with open(out_path, "w") as f:
                for s in current_chunk:
                    f.write(json.dumps(s) + "\n")
            logger.info(f"Wrote {len(current_chunk)} samples to {out_path}")
            current_chunk = []
            chunk_idx += 1

        if (i + 1) % 100 == 0:
            logger.info(f"Processed {i+1}/{len(raw_files)} files, "
                       f"{total_samples} samples so far")

    # Write remaining
    if current_chunk:
        out_path = PROCESSED_DIR / f"chunk_{chunk_idx:04d}.jsonl"
        with open(out_path, "w") as f:
            for s in current_chunk:
                f.write(json.dumps(s) + "\n")
        logger.info(f"Wrote {len(current_chunk)} samples to {out_path}")

    logger.info(f"\n=== Preprocessing complete ===")
    logger.info(f"Replays processed: {total_replays} ({total_wins} wins)")
    logger.info(f"Training samples: {total_samples}")
    logger.info(f"Output: {PROCESSED_DIR}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-rating", type=int, default=1200)
    parser.add_argument("--max-files", type=int, default=0,
                        help="Limit files for testing (0 = all)")
    args = parser.parse_args()
    preprocess(min_rating=args.min_rating, max_files=args.max_files)


if __name__ == "__main__":
    main()
