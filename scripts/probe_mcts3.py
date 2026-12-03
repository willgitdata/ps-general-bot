import sys, random
sys.path.insert(0, ".")
import poke_engine
from engine.selfplay import (active_mon, force_switch_move, game_over,
                             heuristic_action, _sample_branch)
from engine.teams import sample_team_pair
from engine.wrapper import build_state, apply_branch, result_branches

def mcts_move(state, side, ms=250):
    res = poke_engine.monte_carlo_tree_search(state, duration_ms=ms, iterations=0, threads=1)
    side_res = res.side_one if side == 1 else res.side_two
    if not side_res:
        return ""
    mc = str(side_res[0].move_choice)
    if mc == "No Move":
        return ""
    total = sum(sr.visits for sr in side_res)
    r = random.uniform(0, total)
    acc = 0
    for sr in side_res:
        acc += sr.visits
        if r <= acc:
            s = str(sr.move_choice)
            if s.startswith("switch "):
                s = s.split(" ", 1)[1]
            return s
    if mc.startswith("switch "):
        mc = mc.split(" ", 1)[1]
    return mc

t1, t2 = sample_team_pair(seed=21)
st = build_state(t1, t2)
for t in range(15):
    over = game_over(st)
    if over is not None:
        print(f"over t={t} winner={over}")
        break
    s1 = st.side_one; s2 = st.side_two
    s1a = active_mon(s1); s2a = active_mon(s2)
    print(f"t{t}: s1a={s1a.id}(hp{s1a.hp}) fs1={s1.force_switch} | s2a={s2a.id}(hp{s2a.hp}) fs2={s2.force_switch}")
    m1 = mcts_move(st, 1) if s1a.hp > 0 else force_switch_move(st, 1)
    m2 = heuristic_action(st, 2) if s2a.hp > 0 else force_switch_move(st, 2)
    src1 = "mcts" if s1a.hp > 0 else "forced"
    src2 = "heur" if s2a.hp > 0 else "forced"
    print(f"   m1={m1!r}({src1}) m2={m2!r}({src2})")
    if not m1 or not m2:
        print("   -> EMPTY, breaking; active hp >0 but policy returned empty OR forced applied")
        # if s1a.hp>0 and m1=="" -> mcts returned No Move or []: dump
        if s1a.hp > 0:
            res = poke_engine.monte_carlo_tree_search(st, duration_ms=250, iterations=0, threads=1)
            print("   s1 results:", [str(x.move_choice) + f"(v{x.visits})" for x in res.side_one[:5]])
        break
    try:
        branches = list(result_branches(st, m1, m2))
    except ValueError as e:
        print(f"   -> ValueError: {e}")
        break
    st = apply_branch(st, _sample_branch(branches))
