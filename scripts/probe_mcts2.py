import sys
sys.path.insert(0, ".")
import poke_engine
from engine.teams import sample_team_pair
from engine.wrapper import build_state, apply_branch, result_branches
from engine.selfplay import _sample_branch, game_over, active_mon

t1, t2 = sample_team_pair(seed=1)
st = build_state(t1, t2)

for turn in range(3):
    over = game_over(st)
    if over is not None:
        print("GAME OVER", over)
        break
    a1 = active_mon(st.side_one)
    a2 = active_mon(st.side_two)
    print(f"\n-- turn {turn}: active1={a1.id} active2={a2.id} --")
    res = poke_engine.monte_carlo_tree_search(st, duration_ms=300, iterations=0, threads=1)
    s1 = res.side_one[:4]
    for sr in s1:
        print(f"  s1 move_choice={sr.move_choice!r} visits={sr.visits}")
    # try generating with the top move
    top = str(s1[0].move_choice)
    try:
        br = list(result_branches(st, top, "moonblast" if a2.moves else ""))
        print(f"  top={top!r}: OK {len(br)} branches")
    except ValueError as e:
        print(f"  top={top!r}: ValueError {e}")
    # what's side two's output like?
    s2 = res.side_two[:2]
    for sr in s2:
        print(f"  s2 move_choice={sr.move_choice!r} visits={sr.visits}")
    # step with heuristic to advance
    from engine.selfplay import heuristic_action
    m1 = heuristic_action(st, 1)
    m2 = heuristic_action(st, 2)
    try:
        st = apply_branch(st, _sample_branch(list(result_branches(st, m1, m2))))
    except ValueError as e:
        print("step failed:", e)
        break
