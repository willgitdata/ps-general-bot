"""Smoke test: headless game loop + ported SimpleHeuristicsPlayer.

Checks:
1. Games terminate (no infinite loops) with valid winners.
2. Heuristic vs heuristic is roughly balanced (sanity: not 100/0).
3. Heuristic vs random is >= ~70% (the port should clearly beat random,
   mirroring the server heuristic's edge).
No server required.
"""
from __future__ import annotations

import random

import poke_engine

from engine.selfplay import (
    bench_mons, force_switch_move, game_over, heuristic_action, play_game,
)
from engine.wrapper import build_pokemon, build_state


def mk_mon(id_, types, hp, atk, dfn, spa, spd, spe, moves, tera, ability="static", item=None):
    return build_pokemon(
        id_, types, hp, hp, ability=ability, item=item or "",
        attack=atk, defense=dfn, special_attack=spa, special_defense=spd,
        speed=spe, moves=moves, weight_kg=50.0, tera=tera,
    )


def team_a():
    return [
        mk_mon("ironvaliant", ("fairy", "fighting"), 155, 130, 90, 120, 60, 116,
               ["closecombat", "moonblast", "knockoff", "swordsdance"], "fairy"),
        mk_mon("greattusk", ("ground", "fighting"), 185, 131, 115, 53, 65, 87,
               ["headlongrush", "closecombat", "knockoff", "rapidspin"], "ground"),
        mk_mon("gholdengo", ("steel", "ghost"), 162, 60, 91, 133, 91, 84,
               ["makeitrain", "shadowball", "recover", "nastyplot"], "steel"),
        mk_mon("dragapult", ("dragon", "ghost"), 163, 120, 75, 100, 75, 142,
               ["shadowball", "dracometeor", "flamethrower", "uturn"], "dragon"),
        mk_mon("kingambit", ("dark", "steel"), 175, 135, 120, 60, 85, 50,
               ["kowtowcleave", "ironhead", "suckerpunch", "swordsdance"], "dark"),
        mk_mon("toxapex", ("poison", "water"), 157, 63, 152, 53, 142, 35,
               ["scald", "toxic", "recover", "haze"], "poison"),
    ]


def team_b():
    return [
        mk_mon("landorustherian", ("ground", "flying"), 164, 145, 90, 105, 80, 91,
               ["earthquake", "uturn", "stealthrock", "stoneedge"], "ground"),
        mk_mon("heatran", ("fire", "steel"), 167, 90, 106, 130, 106, 77,
               ["magmastorm", "earthpower", "flashcannon", "taunt"], "fire"),
        mk_mon("rotomwash", ("electric", "water"), 157, 65, 107, 105, 107, 86,
               ["voltswitch", "hydropump", "willowisp", "painsplit"], "electric"),
        mk_mon("amoonguss", ("grass", "poison"), 221, 85, 70, 85, 80, 30,
               ["spore", "gigadrain", "clearsmog", "stunspore"], "grass"),
        mk_mon("weavile", ("dark", "ice"), 145, 120, 65, 45, 85, 125,
               ["tripleaxel", "knockoff", "iceshard", "lowkick"], "dark"),
        mk_mon("clefable", ("fairy", "normal"), 172, 70, 73, 95, 90, 60,
               ["moonblast", "flamethrower", "softboiled", "stealthrock"], "fairy"),
    ]


def random_policy(state, side):
    from engine.selfplay import active_mon
    mons = state.side_one.pokemon if side == 1 else state.side_two
    active = active_mon(state.side_one if side == 1 else state.side_two)
    usable = [m for m in active.moves if m.pp > 0]
    bench = bench_mons(state.side_one if side == 1 else state.side_two)
    options = [m.id for m in usable] + [b.id for b in bench]
    if not options:
        return force_switch_move(state, side), None
    return random.choice(options), None


def heuristic_policy(state, side):
    move = heuristic_action(state, side)
    return move, None


def run_games(n, p1, p2, label):
    from engine.selfplay import _sample_branch
    wins1 = 0
    turns_acc = 0
    for i in range(n):
        state = build_state(team_a(), team_b())
        rec = play_game(state, p1, p2, tag=f"{label}-{i}")
        wins1 += 1 if rec.won else 0
        turns_acc += rec.n_turns
    print(f"{label}: p1 wins {wins1}/{n} ({100*wins1/n:.0f}%) avg {turns_acc/n:.1f} turns")
    return wins1 / n


if __name__ == "__main__":
    print("=== headless game loop smoke ===")
    wins = run_games(20, heuristic_policy, heuristic_policy, "HEUR vs HEUR (p1)")
    assert 0.2 <= wins <= 0.8, f"heuristic mirror should be balanced, got {wins}"
    print("  OK: heuristic mirror balanced")

    wins = run_games(20, heuristic_policy, random_policy, "HEUR vs RANDOM (p1)")
    print(f"  heuristic vs random win rate: {wins:.0%}")
    assert wins >= 0.6, f"heuristic should beat random clearly, got {wins}"

    wins = run_games(20, random_policy, heuristic_policy, "RANDOM vs HEUR (p1)")
    assert wins <= 0.4, f"random should lose to heuristic, got {wins}"
    print("  OK: heuristic beats random both directions")
    print("\nALL HEADLESS SMOKE TESTS PASSED")
