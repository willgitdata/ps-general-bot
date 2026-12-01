#!/usr/bin/env python3
"""Benchmark the trained model against baseline players.

Usage:
    # Start Showdown first
    python -m eval.benchmark --checkpoint checkpoints/phase2/best_model.pt --games 100

    # Quick eval vs SimpleHeuristicsPlayer
    python -m eval.benchmark --checkpoint checkpoints/phase2/latest.pt --games 20
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

import torch

from poke_env import AccountConfiguration, ServerConfiguration
from poke_env.player import RandomPlayer, SimpleHeuristicsPlayer

from model.vocab import VocabSet
from model.features import BattleFeaturizer
from model.network import PolicyValueNetwork
from train.rollout import NNPlayer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("eval")

ROOT = Path(__file__).resolve().parent.parent


def load_model(checkpoint_path: Path, vocabs: VocabSet,
               device: torch.device) -> PolicyValueNetwork:
    model = PolicyValueNetwork(
        species_vocab_size=len(vocabs.species),
        move_vocab_size=len(vocabs.moves),
        ability_vocab_size=len(vocabs.abilities),
        item_vocab_size=len(vocabs.items),
    )
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


async def evaluate_vs(
    player: NNPlayer,
    opponent,
    n_games: int,
    opp_name: str,
) -> dict:
    """Run n_games and return win statistics."""
    t0 = time.time()
    await player.battle_against(opponent, n_battles=n_games)
    elapsed = time.time() - t0

    wins = sum(1 for b in player.battles.values() if b.won)
    losses = sum(1 for b in player.battles.values() if b.won is False)
    ties = n_games - wins - losses

    result = {
        "opponent": opp_name,
        "games": n_games,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": wins / max(n_games, 1),
        "elapsed_s": elapsed,
        "games_per_sec": n_games / max(elapsed, 0.01),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description="Benchmark model vs baselines")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--server", default="ws://localhost:8000/showdown/websocket")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else
                          "cuda" if torch.cuda.is_available() else "cpu")

    # Load vocabs
    vocab_dir = ROOT / "data" / "vocabs"
    if not vocab_dir.exists():
        logger.info("Building vocabs...")
        vocabs = VocabSet.build(gen=9)
        vocabs.save(vocab_dir)
    else:
        vocabs = VocabSet.load(vocab_dir)

    # Load model
    model = load_model(Path(args.checkpoint), vocabs, device)
    featurizer = BattleFeaturizer(vocabs)
    logger.info(f"Loaded model: {model.count_parameters():,} params")

    server_config = ServerConfiguration(
        args.server,
        "https://play.pokemonshowdown.com/action.php?",
    )

    results = []

    # vs RandomPlayer
    logger.info(f"\n{'='*60}\nBenchmark vs RandomPlayer ({args.games} games)\n{'='*60}")
    player = NNPlayer(
        model=model, featurizer=featurizer, device=device, temperature=0.1,
        account_configuration=AccountConfiguration("EvalBot1", None),
        server_configuration=server_config,
        battle_format="gen9randombattle",
    )
    opp = RandomPlayer(
        account_configuration=AccountConfiguration("RandomOpp", None),
        server_configuration=server_config,
        battle_format="gen9randombattle",
    )
    r = asyncio.get_event_loop().run_until_complete(
        evaluate_vs(player, opp, args.games, "RandomPlayer")
    )
    results.append(r)
    logger.info(f"  vs Random: {r['wins']}/{r['games']} ({r['win_rate']:.1%})")

    # vs SimpleHeuristicsPlayer
    logger.info(f"\n{'='*60}\nBenchmark vs SimpleHeuristicsPlayer ({args.games} games)\n{'='*60}")
    player2 = NNPlayer(
        model=model, featurizer=featurizer, device=device, temperature=0.1,
        account_configuration=AccountConfiguration("EvalBot2", None),
        server_configuration=server_config,
        battle_format="gen9randombattle",
    )
    opp2 = SimpleHeuristicsPlayer(
        account_configuration=AccountConfiguration("HeuristicOpp", None),
        server_configuration=server_config,
        battle_format="gen9randombattle",
    )
    r2 = asyncio.get_event_loop().run_until_complete(
        evaluate_vs(player2, opp2, args.games, "SimpleHeuristicsPlayer")
    )
    results.append(r2)
    logger.info(f"  vs Heuristic: {r2['wins']}/{r2['games']} ({r2['win_rate']:.1%})")

    # Save results
    out_path = ROOT / "experiments" / "phase2" / "benchmark_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved to {out_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    for r in results:
        print(f"  vs {r['opponent']:30s}: "
              f"{r['wins']:3d}/{r['games']:3d} "
              f"({r['win_rate']:5.1%})")
    print("=" * 60)


if __name__ == "__main__":
    main()
