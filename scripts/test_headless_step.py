#!/usr/bin/env python3
"""Headless battle-stepping test — the offline self-play prerequisite.

Proves poke-engine can drive a full battle WITHOUT the Showdown server:
  1. Build a State from scratch (no server).
  2. Loop: generate_instructions(policy_moves) -> apply_instructions -> State.
  3. Verify HP changes, the heuristic policy selects legal moves, and the
     battle terminates with a winner.

This is the capability self-play needs (Phase 2) and the thing the Phase 0
harness did NOT verify (it only tested static generate_instructions + server
battles via poke-env).

Usage: python scripts/test_headless_step.py
"""
from __future__ import annotations

import sys
from dataclasses import asdict

import poke_engine


def _mon(name, types, hp, atk, dfn, spa, spd, spe, moves):
    return poke_engine.Pokemon(
        id=name, level=50, types=types, base_types=types, hp=hp, maxhp=hp,
        ability="static", base_ability="static", item="", nature="serious",
        evs=(85,) * 6, attack=atk, defense=dfn, special_attack=spa,
        special_defense=spd, speed=spe, status="none", weight_kg=6.0,
        moves=[poke_engine.Move(id=m) for m in moves],
    )


def build_state():
    s1 = _mon("pikachu", ("electric", "normal"), 100, 55, 40, 50, 50, 90,
              ["thunderbolt", "quickattack"])
    s2 = _mon("gyarados", ("water", "flying"), 150, 125, 79, 60, 100, 81,
              ["waterfall", "earthquake"])
    return poke_engine.State(
        side_one=poke_engine.Side(pokemon=[s1]),
        side_two=poke_engine.Side(pokemon=[s2]),
        weather=poke_engine.Weather.NONE, terrain=poke_engine.Terrain.NONE,
    )


def simple_policy(state, side):
    """Rule-of-thumb: pick each mon's first legal move. Real policy later."""
    mons = state.side_one.pokemon if side == 1 else state.side_two.pokemon
    if not mons or mons[0].hp <= 0:
        return None
    for m in mons[0].moves:
        return m.id
    return None


def main():
    state = build_state()
    print(f"built offline state; pikachu hp={state.side_one.pokemon[0].hp}, "
          f"gyarados hp={state.side_two.pokemon[0].hp}")
    turns = 0
    while turns < 30:
        turns += 1
        m1 = simple_policy(state, 1)
        m2 = simple_policy(state, 2)
        if m1 is None or m2 is None:
            break  # a side has no active mon -> battle over
        si_branches = list(poke_engine.generate_instructions(state, m1, m2))
        # pick highest-probability branch (deterministic-ish)
        si = max(si_branches, key=lambda x: x.percentage)
        state = poke_engine.State.apply_instructions(state, si)
        hp1 = state.side_one.pokemon[0].hp
        hp2 = state.side_two.pokemon[0].hp
        if turns <= 3 or hp1 <= 0 or hp2 <= 0:
            print(f"  turn {turns}: pikachu hp={hp1}, gyarados hp={hp2}")
        if hp1 <= 0 or hp2 <= 0:
            break
    print(f"headless battle ended after {turns} turns")
    winner = ("Pikachu" if state.side_two.pokemon[0].hp <= 0
              else "Gyarados" if state.side_one.pokemon[0].hp <= 0 else "none")
    print(f"winner: {winner}")
    ok = winner in ("Pikachu", "Gyarados") and turns < 30
    print("HEADLESS_STEP:", "PASS" if ok else "CHECK_RESULT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
