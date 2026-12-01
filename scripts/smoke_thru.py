#!/usr/bin/env python3
"""Throughput smoke test — measure poke-engine search speed.

Runs poke-engine MCTS on synthetic battle states and measures:
  - generate_instructions calls/sec
  - MCTS searches/sec
  - Full games/sec (via poke-env + Showdown)

Usage:
    python scripts/smoke_thru.py [--server ws://localhost:8000/showdown/websocket]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import sys
from pathlib import Path

import poke_engine
from poke_env import AccountConfiguration, ServerConfiguration
from poke_env.player import RandomPlayer


# ---------------------------------------------------------------------------
# Helpers: create a realistic Gen 9 random battle state
# ---------------------------------------------------------------------------

def make_test_state() -> poke_engine.State:
    """Create a minimal but realistic 6v6 state for benchmarking."""
    def make_mon(name, types, hp, maxhp, ability, item, atk, dfn, spa, spd, spe,
                 moves, weight=80.0, tera="normal"):
        return poke_engine.Pokemon(
            id=name, level=50, types=types, base_types=types,
            hp=hp, maxhp=maxhp, ability=ability, base_ability=ability,
            item=item, nature="serious", evs=(85, 85, 85, 85, 85, 85),
            attack=atk, defense=dfn, special_attack=spa,
            special_defense=spd, speed=spe,
            status="none", weight_kg=weight,
            moves=[poke_engine.Move(id=m) for m in moves],
            tera_type=tera,
        )

    s1_team = [
        make_mon("ironvaliant", ("fairy", "fighting"), 155, 155, "quarkdrive",
                 "boosterenergy", 130, 90, 120, 60, 116,
                 ["closecombat", "moonblast", "knockoff", "swordsdance"],
                 weight=35.0, tera="fairy"),
        make_mon("greattusk", ("ground", "fighting"), 185, 185, "protosynthesis",
                 "boosterenergy", 131, 115, 53, 65, 87,
                 ["headlongrush", "closecombat", "knockoff", "rapidspin"],
                 weight=320.0, tera="ground"),
        make_mon("gholdengo", ("steel", "ghost"), 162, 162, "goodasgold",
                 "airballoon", 60, 91, 133, 91, 84,
                 ["makeitrain", "shadowball", "recover", "nastyplot"],
                 weight=30.0, tera="steel"),
        make_mon("dragapult", ("dragon", "ghost"), 163, 163, "infiltrator",
                 "choicespecs", 120, 75, 100, 75, 142,
                 ["shadowball", "dracometeor", "flamethrower", "uturn"],
                 weight=50.0, tera="ghost"),
        make_mon("kingambit", ("dark", "steel"), 175, 175, "supremeoverlord",
                 "leftovers", 135, 120, 60, 85, 50,
                 ["kowtowcleave", "ironhead", "suckerpunch", "swordsdance"],
                 weight=120.0, tera="dark"),
        make_mon("toxapex", ("poison", "water"), 157, 157, "regenerator",
                 "blacksludge", 63, 152, 53, 142, 35,
                 ["scald", "toxic", "recover", "haze"],
                 weight=14.5, tera="water"),
    ]

    s2_team = [
        make_mon("landorustherian", ("ground", "flying"), 164, 164, "intimidate",
                 "leftovers", 145, 90, 105, 80, 91,
                 ["earthquake", "uturn", "stealthrock", "stoneedge"],
                 weight=68.0, tera="ground"),
        make_mon("heatran", ("fire", "steel"), 167, 167, "flashfire",
                 "leftovers", 90, 106, 130, 106, 77,
                 ["magmastorm", "earthpower", "flashcannon", "taunt"],
                 weight=430.0, tera="fire"),
        make_mon("rotomwash", ("electric", "water"), 157, 157, "levitate",
                 "leftovers", 65, 107, 105, 107, 86,
                 ["voltswitch", "hydropump", "willowisp", "painsplit"],
                 weight=0.3, tera="electric"),
        make_mon("amoonguss", ("grass", "poison"), 221, 221, "regenerator",
                 "rockyhelmet", 85, 70, 85, 80, 30,
                 ["spore", "gigadrain", "clearsmog", "stunspore"],
                 weight=10.5, tera="grass"),
        make_mon("weavile", ("dark", "ice"), 145, 145, "pressure",
                 "choiceband", 120, 65, 45, 85, 125,
                 ["tripleaxel", "knockoff", "iceshard", "lowkick"],
                 weight=34.0, tera="dark"),
        make_mon("clefable", ("fairy", "typeless"), 172, 172, "magicguard",
                 "leftovers", 70, 73, 95, 90, 60,
                 ["moonblast", "flamethrower", "softboiled", "stealthrock"],
                 weight=40.0, tera="fairy"),
    ]

    return poke_engine.State(
        side_one=poke_engine.Side(pokemon=s1_team),
        side_two=poke_engine.Side(pokemon=s2_team),
        weather=poke_engine.Weather.NONE,
        terrain=poke_engine.Terrain.NONE,
    )


# ---------------------------------------------------------------------------
# Benchmark: generate_instructions throughput
# ---------------------------------------------------------------------------

def bench_generate_instructions(n_iters: int = 5000) -> dict:
    """Measure generate_instructions calls/sec."""
    state = make_test_state()
    moves_pairs = [
        ("closecombat", "earthquake"),
        ("moonblast", "uturn"),
        ("knockoff", "stealthrock"),
        ("swordsdance", "stoneedge"),
    ]

    t0 = time.perf_counter()
    for i in range(n_iters):
        s1_move, s2_move = moves_pairs[i % len(moves_pairs)]
        poke_engine.generate_instructions(state, s1_move, s2_move)
    elapsed = time.perf_counter() - t0

    return {
        "iterations": n_iters,
        "elapsed_s": round(elapsed, 3),
        "calls_per_sec": round(n_iters / elapsed, 1),
    }


# ---------------------------------------------------------------------------
# Benchmark: MCTS search throughput
# ---------------------------------------------------------------------------

def bench_mcts(n_searches: int = 50, max_time_ms: int = 100) -> dict:
    """Measure MCTS searches/sec at a fixed time budget per search."""
    state = make_test_state()

    t0 = time.perf_counter()
    total_iterations = 0
    for _ in range(n_searches):
        result = poke_engine.monte_carlo_tree_search(state, max_time_ms)
        # result is MctsResult with side_one / side_two
        total_iterations += 1
    elapsed = time.perf_counter() - t0

    return {
        "searches": n_searches,
        "time_budget_per_search_ms": max_time_ms,
        "elapsed_s": round(elapsed, 3),
        "searches_per_sec": round(n_searches / elapsed, 1),
    }


# ---------------------------------------------------------------------------
# Benchmark: full game throughput via Showdown
# ---------------------------------------------------------------------------

async def bench_full_games(n_games: int, server_uri: str) -> dict:
    """Measure full games/sec through poke-env + Showdown."""
    server_config = ServerConfiguration(
        server_uri,
        "https://play.pokemonshowdown.com/action.php?",
    )
    p1 = RandomPlayer(
        account_configuration=AccountConfiguration("SpeedBot1", None),
        server_configuration=server_config,
        battle_format="gen9randombattle",
    )
    p2 = RandomPlayer(
        account_configuration=AccountConfiguration("SpeedBot2", None),
        server_configuration=server_config,
        battle_format="gen9randombattle",
    )

    t0 = time.perf_counter()
    await p1.battle_against(p2, n_battles=n_games)
    elapsed = time.perf_counter() - t0

    return {
        "games": n_games,
        "elapsed_s": round(elapsed, 3),
        "games_per_sec": round(n_games / elapsed, 2),
        "avg_turns": round(sum(b.turn for b in p1.battles.values()) / n_games, 1),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Throughput smoke test")
    parser.add_argument("--server", default="ws://localhost:8000/showdown/websocket",
                        help="Showdown WebSocket URI")
    parser.add_argument("--gen-iters", type=int, default=5000,
                        help="generate_instructions iterations")
    parser.add_argument("--mcts-searches", type=int, default=50,
                        help="MCTS searches to run")
    parser.add_argument("--games", type=int, default=50,
                        help="Full games to run")
    parser.add_argument("--output", default=None,
                        help="Path to write JSON results")
    args = parser.parse_args()

    import platform
    import torch

    device_info = {
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mps_available": torch.backends.mps.is_available() if hasattr(torch.backends, "mps") else False,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    }

    print("=" * 60)
    print("Throughput Smoke Test")
    print("=" * 60)
    print(f"Platform: {device_info['platform']}")
    print(f"CPU: {device_info['cpu']}")
    print(f"GPU: {device_info['gpu']} (MPS: {device_info['mps_available']})")
    print()

    # Benchmark 1: generate_instructions
    print(f"[1/3] generate_instructions ({args.gen_iters} iters)...")
    gi_result = bench_generate_instructions(args.gen_iters)
    print(f"  → {gi_result['calls_per_sec']:,.0f} calls/sec ({gi_result['elapsed_s']:.1f}s)")
    print()

    # Benchmark 2: MCTS
    print(f"[2/3] MCTS search ({args.mcts_searches} searches, 100ms each)...")
    mcts_result = bench_mcts(args.mcts_searches)
    print(f"  → {mcts_result['searches_per_sec']:.1f} searches/sec ({mcts_result['elapsed_s']:.1f}s)")
    print()

    # Benchmark 3: Full games via Showdown — NOTE: server is single-threaded Node;
    # this measures the SERVER's game pump (~10/s), NOT engine throughput.
    # For the number that sizes self-play, use tests/test_throughput.py --runslow.
    print(f"[3/3] Full games via Showdown ({args.games} games, server-bound)...")
    game_result = asyncio.run(bench_full_games(args.games, args.server))
    print(f"  → {game_result['games_per_sec']:.2f} games/sec ({game_result['elapsed_s']:.1f}s)")
    print(f"     avg turns/game: {game_result['avg_turns']}")
    print()

    # Summary
    print("=" * 60)
    print("Summary")
    print("=" * 60)
    output = {
        "device": device_info,
        "generate_instructions": gi_result,
        "mcts": mcts_result,
        "full_games": game_result,
    }
    print(json.dumps(output, indent=2))

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nResults written to {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
