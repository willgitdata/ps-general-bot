"""Test the engine's built-in MCTS as our search component — v2.

The engine MCTS (Foul Play's search) returns 'No Move' for a side that is due
a forced switch (its internal force_switch flag is set even when the active
still has HP — e.g. after an opponent's Roar / a U-turn-style pivot). Our
protocol must catch that and issue the forced switch itself.

Measure: does engine-MCTS beat the heuristic? This is the AlphaZero-style
search component we were missing (Jaxcalibur: search adds 100-150 Elo).
"""
import sys
sys.path.insert(0, ".")
import random

import poke_engine

from engine.selfplay import (active_mon, bench_mons, force_switch_move,
                             game_over, heuristic_action, _sample_branch)
from engine.teams import sample_team_pair
from engine.wrapper import build_state, apply_branch, result_branches


def mcts_move(state, side, ms=250):
    # MCTS can't search a state where the opponent is fainted (pending forced
    # switch) — it returns 'No Move'. Fall back to the heuristic that turn;
    # the game loop resolves the switch and MCTS resumes next turn.
    opp_side = state.side_two if side == 1 else state.side_one
    opp_active = opp_side.pokemon[int(opp_side.active_index)]
    if opp_active.hp <= 0:
        return (heuristic_action(state, side), None)
    res = poke_engine.monte_carlo_tree_search(state, duration_ms=ms,
                                              iterations=0, threads=1)
    side_res = res.side_one if side == 1 else res.side_two
    if not side_res:
        return (heuristic_action(state, side), None)
    # MCTS marks forced-switch sides with a single 'No Move' result
    mc = str(side_res[0].move_choice)
    if mc == "No Move" or mc.lower().startswith("no move"):
        return (heuristic_action(state, side), None)  # -> caller does forced switch
    total = sum(sr.visits for sr in side_res)
    r = random.uniform(0, total)
    acc = 0
    for sr in side_res:
        acc += sr.visits
        if r <= acc:
            s = str(sr.move_choice)
            if s.startswith("switch "):
                s = s.split(" ", 1)[1]
            return (s, None)
    if mc.startswith("switch "):
        mc = mc.split(" ", 1)[1]
    return (mc, None)


def mcts_move_argmax(state, side, ms=500):
    """Eval-mode search: pick the visit-argmax move (AlphaZero test-time)."""
    opp_side = state.side_two if side == 1 else state.side_one
    opp_active = opp_side.pokemon[int(opp_side.active_index)]
    if opp_active.hp <= 0:
        return (heuristic_action(state, side), None)
    res = poke_engine.monte_carlo_tree_search(state, duration_ms=ms,
                                              iterations=0, threads=1)
    side_res = res.side_one if side == 1 else res.side_two
    if not side_res:
        return (heuristic_action(state, side), None)
    mc = str(side_res[0].move_choice)
    if mc == "No Move" or mc.lower().startswith("no move"):
        return (heuristic_action(state, side), None)
    best = max(side_res, key=lambda sr: sr.visits)
    s = str(best.move_choice)
    if s.startswith("switch "):
        s = s.split(" ", 1)[1]
    return (s, None)


def run_games(n, p1, p2, label, ms=250, seed=0):
    wins = 0
    turns = 0
    breaks = 0
    for g in range(n):
        t1, t2 = sample_team_pair(seed * 100000 + g)
        state = build_state(t1, t2)
        t = 0
        for t in range(300):
            over = game_over(state)
            if over is not None:
                break
            s1a, s2a = active_mon(state.side_one), active_mon(state.side_two)
            m1, _ = p1(state, 1) if s1a.hp > 0 else (force_switch_move(state, 1), None)
            m2, _ = p2(state, 2) if s2a.hp > 0 else (force_switch_move(state, 2), None)
            if not m1 or not m2:
                breaks += 1
                break
            try:
                branches = list(result_branches(state, m1, m2))
            except ValueError as e:
                breaks += 1
                break
            state = apply_branch(state, _sample_branch(branches))
        if game_over(state) == 1:
            wins += 1
        turns += t + 1
    print(f"{label} (n={n}): side1 {wins}/{n} ({100*wins/n:.0f}%) avg {turns/n:.0f}t "
          f"breaks={breaks}")


if __name__ == "__main__":
    heur = lambda s, side: (heuristic_action(s, side), None)
    mcts = lambda s, side: mcts_move_argmax(s, side, ms=500)
    run_games(30, mcts, heur, "MCTS(500ms,argmax) vs HEUR p1", seed=21)
    run_games(30, heur, mcts, "HEUR vs MCTS(500ms,argmax) p1", seed=21)