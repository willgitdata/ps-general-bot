"""Verify the harvested randbats team cache builds in poke_engine and plays.

Gate before swapping the 4-team pool -> real randbats cache:
  1. Every team builds (all 600) into poke_engine.Pokemon.
  2. sample_team_pair(s) from the cache play legal games to completion.
  3. Heuristic mirror over the cache is BALANCED (no side/team-draw bias) —
     this is the whole point: real teams make the eval measure skill, not luck.
"""
import sys
sys.path.insert(0, ".")
import json
import random
from collections import Counter

import poke_engine

from engine.selfplay import heuristic_policy, play_game, game_over, active_mon
from engine.wrapper import build_pokemon, build_state


def load_cache(path="data/teams/randbats_cache.json"):
    return json.load(open(path))


def build_engine_team(team_json):
    """Convert a harvested team entry into poke_engine.Pokemon[]."""
    mons = []
    for m in team_json:
        st = m["stats"]
        mons.append(build_pokemon(
            m["species"], _types_for(m["species"]), 
            st["hp"] * 3, st["hp"] * 3,   # scale up HP so games aren't trivial
            ability=m.get("ability", "") or "static",
            item=m.get("item", "") or "",
            attack=int(st["atk"] * 1.0), defense=int(st["def"] * 1.0),
            special_attack=int(st["spa"] * 1.0), special_defense=int(st["spd"] * 1.0),
            speed=int(st["spe"] * 1.0),
            moves=m["moves"], weight_kg=50.0, tera=m.get("tera", "normal"),
        ))
    return mons


_TYPES_BY_SPECIES = None
def _types_for(species):
    """Get type tuple from a species->types map built from the pokedex."""
    global _TYPES_BY_SPECIES
    if _TYPES_BY_SPECIES is None:
        import re
        _TYPES_BY_SPECIES = {}
        text = open("pokemon-showdown/dist/data/pokedex.js").read()
        # species: {types: ["X","Y"], ...}
        for mm in re.finditer(r"([a-z0-9]+):\s*\{[^}]*?types:\s*\[([^\]]*)\]", text):
            spec, types = mm.group(1), [t.strip(' "') for t in mm.group(2).split(",") if t.strip()]
            _TYPES_BY_SPECIES[spec] = tuple(types[:2])
    t = _TYPES_BY_SPECIES.get(species, ("normal", "typeless"))
    return ("typeless",) + t if len(t) < 2 else t


def check_builds():
    cache = load_cache()
    fail = 0
    for i, t in enumerate(cache):
        try:
            mons = build_engine_team(t)
            for m in mons:
                assert isinstance(m, poke_engine.Pokemon)
        except Exception as e:
            fail += 1
            if fail <= 5:
                print(f"  build fail team {i}: {e}")
    print(f"checked {len(cache)} teams: {len(cache)-fail} build, {fail} fail")


def sample_pair(rng):
    c = load_cache()
    t1 = build_engine_team(rng.choice(c))
    t2 = build_engine_team(rng.choice(c))
    return t1, t2


def mirror_over_cache(n, seed=0):
    rng = random.Random(seed)
    h1 = heuristic_policy(); h2 = heuristic_policy()
    s1w = s2w = 0; turns = 0; finished = 0
    for g in range(n):
        team1 = build_engine_team(rng.choice(load_cache()))
        team2 = build_engine_team(rng.choice(load_cache()))
        state = build_state(team1, team2)
        rec = play_game(state, h1, h2, collect_from_p1=True, tag=f"rc{g}",
                        max_turns=200, record_steps=False)
        if rec.won: s1w += 1
        else: s2w += 1
        turns += rec.n_turns
    tot = s1w + s2w
    print(f"mirror over cache (n={n}): side_one {s1w}({100*s1w/tot:.1f}%) "
          f"side_two {s2w}({100*s2w/tot:.1f}%) avg {turns/n:.0f}t")


if __name__ == "__main__":
    print("=== cache build check ===")
    check_builds()
    print("\n=== heuristic mirror over cache (should be ~50/50 if no team-draw bias) ===")
    mirror_over_cache(120, seed=5)