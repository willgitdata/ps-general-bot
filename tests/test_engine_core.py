"""Engine core correctness — headless (no Showdown server needed).

These are the guard rails that would have caught the earlier ad-hoc failures:
- branch probabilities always sum to 100
- apply_instructions advances state (the self-play primitive)
- real Gen 9 species/moves resolve
- super-effective STAB damage is applied
"""
from __future__ import annotations

import poke_engine

from engine.wrapper import (
    apply_branch,
    build_pokemon,
    build_state,
    result_branches,
)


def test_branch_probabilities_sum_to_100(pikachu_gyarados):
    state, _, _ = pikachu_gyarados
    branches = result_branches(state, "thunderbolt", "waterfall")
    assert len(branches) >= 1
    total = sum(b.percentage for b in branches)
    # Percentages sum to 100.0; allow fp-accumulation slack. (1e-6 was too tight
    # and failed across arch/order — the engine emits 100.000009±.)
    assert abs(total - 100.0) < 1e-3


def test_apply_instructions_advances_state(pikachu_gyarados):
    """The core self-play primitive: applying a branch yields a NEW state with HP changed."""
    state, pika, gyar = pikachu_gyarados
    hp_before = (state.side_one.pokemon[0].hp, state.side_two.pokemon[0].hp)
    best = result_branches(state, "thunderbolt", "waterfall")[0]
    nxt = apply_branch(state, best)
    hp_after = (nxt.side_one.pokemon[0].hp, nxt.side_two.pokemon[0].hp)
    assert hp_after != hp_before  # something must have taken damage


def test_super_effective_stab_deals_damage(pikachu_gyarados):
    """Thunderbolt (Electric, STAB) vs Gyarados (Water/Flying) = 4x -> must be big."""
    state, _, gyar = pikachu_gyarados
    hit = result_branches(state, "thunderbolt", "waterfall")[0]
    nxt = apply_branch(state, hit)
    gyar_hp = nxt.side_two.pokemon[0].hp
    assert gyar_hp < gyar.maxhp * 0.6  # 4x super-effective should chunk it hard


def test_real_gen9_pokemon_resolve():
    """Real species + real move IDs must build without external data."""
    mon = build_pokemon(
        "ironvaliant", ("fairy", "fighting"), 100, 100,
        ability="quarkdrive", item="boosterenergy",
        attack=130, defense=90, special_attack=120, special_defense=90, speed=116,
        moves=["moonblast"], weight_kg=35.0,
    )
    assert mon.id == "ironvaliant"
    assert mon.ability == "quarkdrive"


def test_headless_step_battle_completes():
    """Full headless battle loop runs to a winner — the self-play smoke test."""
    pika = build_pokemon("pikachu", ("electric", "normal"), 100, 100,
                         attack=55, defense=40, special_attack=50,
                         special_defense=50, speed=90,
                         moves=["thunderbolt", "quickattack"], weight_kg=6.0)
    gyar = build_pokemon("gyarados", ("water", "flying"), 150, 150,
                         attack=125, defense=79, special_attack=60,
                         special_defense=100, speed=81,
                         moves=["waterfall", "earthquake"], weight_kg=235.0)
    state = build_state([pika], [gyar])

    def first_move(s: poke_engine.State, side: int) -> str:
        mons = s.side_one.pokemon if side == 1 else s.side_two.pokemon
        if not mons or mons[0].hp <= 0:
            return ""
        return mons[0].moves[0].id

    turns = 0
    while turns < 30:
        turns += 1
        m1, m2 = first_move(state, 1), first_move(state, 2)
        if not m1 or not m2:
            break
        branch = result_branches(state, m1, m2)[0]
        state = apply_branch(state, branch)
        if state.side_one.pokemon[0].hp <= 0 or state.side_two.pokemon[0].hp <= 0:
            break
    winner_out = (
        state.side_two.pokemon and state.side_two.pokemon[0].hp <= 0  # side 1 won
    ) or (state.side_one.pokemon and state.side_one.pokemon[0].hp <= 0)
    assert winner_out is True
    assert turns < 30
