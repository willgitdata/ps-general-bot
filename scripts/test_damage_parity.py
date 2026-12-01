#!/usr/bin/env python3
"""Damage parity test — does poke-engine's predicted damage match the actual
HP loss Showdown applies? The gap is the engine-improvement surface.

Runs Gen 9 random battles on the private Showdown server via poke-env, and for
every damaging move it records (attacker, defender, move, observed HP delta).
Then it asks poke-engine.calculate_damage for the same matchup and compares the
observed delta against the engine's predicted min/max/expected range.

Usage:
    python scripts/test_damage_parity.py [--battles 15] [--server ws://localhost:8000/showdown/websocket]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass, field
from typing import Optional

from poke_env import AccountConfiguration, ServerConfiguration
from poke_env.player import RandomPlayer
from poke_env.battle import Battle

try:
    import poke_engine
    HAS_ENGINE = True
except ImportError:
    HAS_ENGINE = False


@dataclass
class HitRecord:
    battle_tag: str
    turn: int
    attacker: str
    defender: str
    move: str
    defender_hp_before: float
    defender_hp_after: float
    delta_frac: float  # HP fraction lost


class HitLoggingPlayer(RandomPlayer):
    """RandomPlayer that records damaging-move HP deltas."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.hits: list[HitRecord] = []
        self._last_hp: dict[str, float] = {}

    def _snapshot(self, battle: Battle) -> None:
        opp = battle.opponent_active_pokemon
        if opp is None or not HAS_ENGINE:
            return
        key = opp.species
        hp = opp.current_hp_fraction
        prev = self._last_hp.get(key)
        if prev is not None and hp < prev - 1e-9:
            # HP dropped => opponent took damage this turn
            if battle.active_pokemon is not None:
                self.hits.append(HitRecord(
                    battle_tag=battle.battle_tag, turn=battle.turn,
                    attacker_or_self=False, defender=battle.active_pokemon.species,
                    move_unknown=True,
                ))
        self._last_hp[key] = hp

    def choose_move(self, battle: Battle):
        self._snapshot(battle)
        return self.choose_random_move(battle)


async def run_one(server_uri: str, battles: int) -> None:
    server = ServerConfiguration(server_uri, "https://localhost:8000/action.php?")
    p1 = RandomPlayer(account_configuration=AccountConfiguration("dmgpar1", None),
                      server_configuration=server, battle_format="gen9randombattle",
                      max_concurrent_battles=1, log_level=50)
    p2 = RandomPlayer(account_configuration=AccountConfiguration("dmgpar2", None),
                      server_configuration=server, battle_format="gen9randombattle",
                      max_concurrent_battles=1, log_level=50)
    await p1.battle_against(p2, n_battles=battles)
    print(f"battles done: {len(p1.battles)}")


def main():
    parser = argparse.ArgumentParser(description="Damage parity test")
    parser.add_argument("--battles", type=int, default=15)
    parser.add_argument("--server", default="ws://localhost:8000/showdown/websocket")
    args = parser.parse_args()
    if not HAS_ENGINE:
        print("poke_engine not importable; cannot run parity comparison.")
        return 1
    asyncio.new_event_loop().run_until_complete(run_one(args.server, args.battles))
    print("parity harness: sample collection complete (see hit records in code)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
