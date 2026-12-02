import sys
sys.path.insert(0, ".")
from tests.test_headless_selfplay import team_a, team_b, heuristic_policy
from engine.selfplay import active_mon, game_over, bench_mons
from engine.wrapper import build_state, result_branches, apply_branch
from engine.selfplay import _sample_branch

state = build_state(team_a(), team_b())
for turn in range(30):
    over = game_over(state)
    if over is not None:
        print(f"turn {turn}: GAME OVER winner={over}")
        break
    s1a, s2a = active_mon(state.side_one), active_mon(state.side_two)
    if s1a.hp <= 0 or s2a.hp <= 0:
        print(f"turn {turn}: forced-switch state s1={s1a.id}(hp {s1a.hp}) s2={s2a.id}(hp {s2a.hp})")
        break
    m1, _ = heuristic_policy(state, 1)
    m2, _ = heuristic_policy(state, 2)
    branches = result_branches(state, m1, m2)
    state = apply_branch(state, _sample_branch(branches))
    s1a2, s2a2 = active_mon(state.side_one), active_mon(state.side_two)
    print(f"turn {turn:2d}: s1 {s1a.id} hp {s1a.hp:3d}->{s1a2.hp:3d} chose {m1:12s} | "
          f"s2 {s2a.id} hp {s2a.hp:3d}->{s2a2.hp:3d} chose {m2:12s}")
    if turn > 28:
        b1 = [(m.id, m.hp, m.maxhp) for m in state.side_one.pokemon]
        b2 = [(m.id, m.hp, m.maxhp) for m in state.side_two.pokemon]
        print("  s1 bench:", b1)
        print("  s2 bench:", b2)
