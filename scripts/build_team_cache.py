"""Harvest real, legal Gen-9 random-battle teams from the local Showdown server.

The 4-team hand-built pool in train/headless_trainer.py is the M1 confound:
with only 4 teams, team matchups dominate outcomes far more than policy skill
(measured: ~17pt "side bias" that collapses to balanced on same-team mirrors
= it's team-draw imbalance, not the engine). We need a LARGE cache of real
randbats teams so training AND eval measure genuine battling skill.

poke-env's RandomPlayer receives the full team composition from the server at
battle start (species, ability, item, moves, base stats, tera type). We play
random-vs-random games (server-side team gen = Showdown's own legal randbats)
and harvest both sides' teams from every battle.

Run:  .venv/bin/python scripts/build_team_cache.py --battles 300 --out data/teams/randbats_cache.json
Output: list of teams; each team = 6 dicts of {species, moves, ability, item, tera, stats}
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import pickle
import random
import time
from pathlib import Path

from poke_env import AccountConfiguration, ServerConfiguration
from poke_env.player import RandomPlayer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TeamHarvester(RandomPlayer):
    """RandomPlayer that records the full team each battle starts with."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.teams: list[list[dict]] = []

    def _team_for_battle(self, battle):
        """Extract a full team (species, moves, ability, item, stats, tera)."""
        team = []
        for mon in battle.team.values():
            moves = sorted(m.id for m in mon.moves.values() if m.id)
            # MaxMove/zmove ids contain identifiers we can't feed the engine
            moves = [m for m in moves if "maxmove" not in m and "zmove" not in m]
            if not moves:
                continue
            team.append({
                "species": mon.species,
                "moves": moves,
                "ability": mon.ability or "",
                "item": mon.item or "",
                "tera": mon.tera_type.name.lower() if mon.tera_type else "normal",
                # poke-env exposes current_hp/max_hp & base_stats
                "stats": {
                    "hp": mon.base_stats.get("hp", 100),
                    "atk": mon.base_stats.get("atk", 100),
                    "def": mon.base_stats.get("def", 100),
                    "spa": mon.base_stats.get("spa", 100),
                    "spd": mon.base_stats.get("spd", 100),
                    "spe": mon.base_stats.get("spe", 100),
                },
            })
        return team

    def choose_move(self, battle):
        # first time we see this battle, record the team from OUR side
        tag = battle.battle_tag
        if not hasattr(self, "_recorded") or not getattr(self, "_recorded").get(tag):
            team = self._team_for_battle(battle)
            if len(team) == 6:
                self.teams.append(team)
            if not hasattr(self, "_recorded"):
                self._recorded = {}
            self._recorded[tag] = True
        return super().choose_move(battle)


async def harvest(battles: int, out_path: Path, server_uri: str):
    sc = ServerConfiguration(server_uri, "https://play.pokemonshowdown.com/action.php?")
    p1 = TeamHarvester(
        account_configuration=AccountConfiguration("TeamHarvest1", None),
        server_configuration=sc, battle_format="gen9randombattle",
    )
    p2 = TeamHarvester(
        account_configuration=AccountConfiguration("TeamHarvest2", None),
        server_configuration=sc, battle_format="gen9randombattle",
    )
    t0 = time.time()
    await p1.battle_against(p2, n_battles=battles)
    elapsed = time.time() - t0
    teams = p1.teams + p2.teams
    logger.info(f"{battles} battles in {elapsed:.0f}s ({battles/elapsed:.1f} b/s), "
                f"harvested {len(teams)} teams")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # dedup by (species tuple, moves tuple)
    seen = set()
    uniq = []
    for t in teams:
        key = tuple(sorted((m["species"], tuple(sorted(m["moves"]))) for m in t))
        if key not in seen:
            seen.add(key)
            uniq.append(t)
    out_path.write_text(json.dumps(uniq, indent=1))
    logger.info(f"wrote {len(uniq)} unique teams -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--battles", type=int, default=300)
    ap.add_argument("--out", default="data/teams/randbats_cache.json")
    ap.add_argument("--server", default="ws://localhost:8000/showdown/websocket")
    args = ap.parse_args()
    asyncio.run(harvest(args.battles, Path(args.out), args.server))


if __name__ == "__main__":
    main()