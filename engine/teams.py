"""Real team source for headless training/eval.

Replaces the 4-team hand-built pool that was the M1 confound (measured: a ~17pt
"side bias" in the heuristic mirror that collapses to balanced (51/49) on
same-team mirrors = it was team-draw imbalance over too few teams, not the
engine). Now we sample from a LARGE cache of real, legal Gen-9 random-battle
teams harvested from the local Showdown server (scripts/build_team_cache.py),
so training and eval measure genuine battling skill on a real metagame.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

from engine.game_data import load_species_types
from engine.wrapper import build_pokemon

_CACHE_PATH = Path(__file__).resolve().parents[1] / "data" / "teams" / "randbats_cache.json"

_SPECIES_TYPES = load_species_types()
_CACHE: Optional[list[list[dict]]] = None


def _load_cache() -> list[list[dict]]:
    global _CACHE
    if _CACHE is None:
        _CACHE = json.loads(_CACHE_PATH.read_text())
    return _CACHE


def build_engine_team(team_json: list[dict]) -> list:
    """Convert a harvested team entry into poke_engine.Pokemon[] (matching
    wrapper.build_pokemon's level-50 convention)."""
    mons = []
    for m in team_json:
        st = m["stats"]
        mons.append(build_pokemon(
            m["species"],
            _SPECIES_TYPES.get(m["species"], ("normal", "typeless")),
            st["hp"], st["hp"],
            ability=(m.get("ability") or "") or "static",
            item=(m.get("item") or "") or "",
            attack=st["atk"], defense=st["def"],
            special_attack=st["spa"], special_defense=st["spd"],
            speed=st["spe"],
            moves=m["moves"], weight_kg=50.0,
            tera=(m.get("tera") or "") or "normal",
        ))
    return mons


def sample_team_pair(seed: Optional[int] = None) -> tuple[list, list]:
    """Return (side_one_team, side_two_team) drawn independently from the cache."""
    cache = _load_cache()
    rng = random.Random(seed)
    t1 = build_engine_team(rng.choice(cache))
    t2 = build_engine_team(rng.choice(cache))
    return t1, t2


def cache_size() -> int:
    return len(_load_cache())