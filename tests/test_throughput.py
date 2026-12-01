"""Headless engine throughput — the number that gates the AWS budget decision.

Jaxcalibur's H100 sustained ~165 games/sec. Our CPU engine must beat that with
parallel vCPUs. This test measures TRUE headless games/sec (no Showdown server
serialization), which is what self-play actually needs and what the earlier
smoke_thru.py measured WRONG (it went through the single-threaded server).

Marked 'slow': run selectively or with --runslow.
"""
from __future__ import annotations

import time

import pytest

from engine.wrapper import apply_branch, build_pokemon, build_state, result_branches


# A 6v6 Gen 9 style state exercises realistic per-turn cost (long action lists).
def _teams():
    def mon(name, types, hp, atk, dfn, spa, spd, spe, moves):
        return build_pokemon(
            name, types, hp, hp, attack=atk, defense=dfn, special_attack=spa,
            special_defense=spd, speed=spe, moves=moves, weight_kg=50.0,
        )

    s1 = [
        mon("ironvaliant", ("fairy", "fighting"), 155, 130, 90, 120, 60, 116,
            ["closecombat", "moonblast", "knockoff", "swordsdance"]),
        mon("greattusk", ("ground", "fighting"), 185, 131, 115, 53, 65, 87,
            ["headlongrush", "closecombat", "knockoff", "rapidspin"]),
        mon("gholdengo", ("steel", "ghost"), 162, 60, 91, 133, 91, 84,
            ["makeitrain", "shadowball", "recover", "nastyplot"]),
        mon("dragapult", ("dragon", "ghost"), 163, 120, 75, 100, 75, 142,
            ["shadowball", "dracometeor", "flamethrower", "uturn"]),
        mon("kingambit", ("dark", "steel"), 175, 135, 120, 60, 85, 50,
            ["kowtowcleave", "ironhead", "suckerpunch", "swordsdance"]),
        mon("toxapex", ("poison", "water"), 157, 63, 152, 53, 142, 35,
            ["scald", "toxic", "recover", "haze"]),
    ]
    s2 = [
        mon("landorustherian", ("ground", "flying"), 164, 145, 90, 105, 80, 91,
            ["earthquake", "uturn", "stealthrock", "stoneedge"]),
        mon("heatran", ("fire", "steel"), 167, 90, 106, 130, 106, 77,
            ["magmastorm", "earthpower", "flashcannon", "taunt"]),
        mon("rotomwash", ("electric", "water"), 157, 65, 107, 105, 107, 86,
            ["voltswitch", "hydropump", "willowisp", "painsplit"]),
        mon("amoonguss", ("grass", "poison"), 221, 85, 70, 85, 80, 30,
            ["spore", "gigadrain", "clearsmog", "stunspore"]),
        mon("weavile", ("dark", "ice"), 145, 120, 65, 45, 85, 125,
            ["tripleaxel", "knockoff", "iceshard", "lowkick"]),
        mon("clefable", ("fairy", "typeless"), 172, 70, 73, 95, 90, 60,
            ["moonblast", "flamethrower", "softboiled", "stealthrock"]),
    ]
    return s1, s2


def _one_turn(state):
    m1 = state.side_one.pokemon[0].moves[0].id
    m2 = state.side_two.pokemon[0].moves[0].id
    branch = result_branches(state, m1, m2)[0]
    return apply_branch(state, branch)


def headless_games_per_sec(n_games: int, game_len: int = 20) -> float:
    """Play `n_games` headless battles of `game_len` turns, return games/sec."""
    s1, s2 = _teams()
    t0 = time.perf_counter()
    for _ in range(n_games):
        state = build_state(s1, s2)
        for _ in range(game_len):
            state = _one_turn(state)
    return n_games / (time.perf_counter() - t0)


def test_headless_games_per_core_is_sane():
    """A single core must clear >1 game/sec for the p4d (96 vCPU) math to hold."""
    gps = headless_games_per_sec(n_games=3, game_len=20)
    # floor: 1 game/sec/core -> 96 cores = 96 gps (already clears Jaxcalibur on 96vCPU... barely)
    assert gps > 1.0, f"headless throughput too slow: {gps:.3f} games/sec/core"


@pytest.mark.slow
def test_report_headless_games_per_sec():
    """Prints the real number to guide the AWS instance decision."""
    gps = headless_games_per_sec(n_games=5, game_len=20)
    print(f"\n[THROUGHPUT] headless games/sec/core = {gps:.2f}")
    print(f"[THROUGHPUT] projected on 96 vCPUs   = {gps * 96:,.0f}/s")
    print(f"[THROUGHPUT] vs Jaxcalibur H100       = 165/s")
