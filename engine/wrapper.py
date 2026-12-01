"""Typed helper over poke-engine's low-level API.

The raw API is inconsistent across versions (apply_instructions takes a
StateInstructions object, not a list; percentages vs instruction_list naming).
This module is the ONLY place that touches poke-engine directly, so callers
never fight those quirks. All self-play/eval code imports from here.
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import poke_engine

__all__ = [
    "build_pokemon",
    "build_state",
    "build_side",
    "result_branches",
    "apply_branch",
]


def build_pokemon(
    name: str,
    types: Tuple[str, str],
    hp: int,
    maxhp: int,
    *,
    ability: str = "static",
    item: str = "",
    attack: int = 100,
    defense: int = 100,
    special_attack: int = 100,
    special_defense: int = 100,
    speed: int = 100,
    moves: List[str],
    weight_kg: float = 20.0,
    tera: str = "normal",
    status: str = "none",
) -> poke_engine.Pokemon:
    return poke_engine.Pokemon(
        id=name,
        level=50,
        types=types,
        base_types=types,
        hp=hp,
        maxhp=maxhp,
        ability=ability,
        base_ability=ability,
        item=item,
        nature="serious",
        evs=(85, 85, 85, 85, 85, 85),
        attack=attack,
        defense=defense,
        special_attack=special_attack,
        special_defense=special_defense,
        speed=speed,
        status=status,
        weight_kg=weight_kg,
        moves=[poke_engine.Move(id=m) for m in moves],
        tera_type=tera,
    )


def build_side(pokemon: List[poke_engine.Pokemon]) -> poke_engine.Side:
    return poke_engine.Side(pokemon=pokemon)


def build_state(
    side_one: List[poke_engine.Pokemon],
    side_two: List[poke_engine.Pokemon],
) -> poke_engine.State:
    return poke_engine.State(
        side_one=build_side(side_one),
        side_two=build_side(side_two),
        weather=poke_engine.Weather.NONE,
        terrain=poke_engine.Terrain.NONE,
    )


def result_branches(
    state: poke_engine.State,
    side_one_move: str,
    side_two_move: str,
) -> List[poke_engine.StateInstructions]:
    """Return the list of possible outcome branches, best-first by percentage."""
    branches = list(poke_engine.generate_instructions(state, side_one_move, side_two_move))
    return sorted(branches, key=lambda b: b.percentage, reverse=True)


def apply_branch(
    state: poke_engine.State,
    branch: poke_engine.StateInstructions,
) -> poke_engine.State:
    """Advance the state along a single outcome branch (returns a new state)."""
    return poke_engine.State.apply_instructions(state, branch)
