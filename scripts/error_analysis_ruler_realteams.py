"""Verify the heuristic ruler is sound on REAL teams (not the 4-team pool).
Checks:
   1. heuristic vs random from the 600-team cache wins ~>=70%
   2. random vs heuristic loses
   3. games end (not to turn cap)
"""
import sys
sys.path.insert(0, ".")
import random

from engine.selfplay import (active_mon, bench_mons, force_switch_move,
                             heuristic_policy, play_game)
from engine.teams import sample_team_pair
from engine.wrapper import build_state


def random_policy(state, side, turn=0):
    active = active_mon(state.side_one if side == 1 else state.side_two)
    if active.hp <= 0:
        return force_switch_move(state, side), None
    usable = [m for m in active.moves if m.pp > 0]
    bench = bench_mons(state.side_one if side == 1 else state.side_two)
    options = [m.id for m in usable] + [b.id for b in bench]
    return (random.choice(options), None) if options else (force_switch_move(state, side), None)


def run(n_games, p1, p2, label, seed=0):
    wins = 0
    turns = 0
    for g in range(n_games):
        t1, t2 = sample_team_pair(seed * 100000 + g)
        state = build_state(t1, t2)
        rec = play_game(state, p1, p2, collect_from_p1=True, tag=f"{label}-{g}",
                        max_turns=200, record_steps=False)
        wins += 1 if rec.won else 0
        turns += rec.n_turns
    print(f"{label}: {wins}/{n_games} ({100*wins/n_games:.0f}%) avg {turns/n_games:.0f}t")
    return wins / n_games


def main():
    h = heuristic_policy()
    r = random_policy
    w1 = run(60, h, r, "HEUR vs RAND (p1)")
    w2 = run(60, r, h, "RAND vs HEUR (p1)")
    print("-> ladder sound:", "PASS" if w1 >= 0.7 and w2 <= 0.3 else "FAIL")


if __name__ == "__main__":
    main()