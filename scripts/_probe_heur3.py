import sys
sys.path.insert(0, ".")
import engine.selfplay as sp

_orig = sp.heuristic_action

def wrapped(state, side):
    r = _orig(state, side)
    active = sp.active_mon(state.side_one if side == 1 else state.side_two)
    opp = sp.active_mon(state.side_one if side == 2 else state.side_two)
    side_obj = state.side_one if side == 1 else state.side_two
    print(f"[he{side}] act={active.id} hp={active.hp}/{active.maxhp} pp={[m.pp for m in active.moves]}")
    print(f"       opp={opp.id} hp={opp.hp}/{opp.maxhp} | switchout={sp._should_switch_out(active, side_obj, opp, state.side_two if side==1 else state.side_one, sp.bench_mons(side_obj))}")
    print(f"       matchup(active,opp)={sp._estimate_matchup(active, side_obj, opp, state.side_two if side==1 else state.side_one):+.2f} -> {r!r}")
    return r

sp.heuristic_action = wrapped

from tests.test_headless_selfplay import team_a, team_b
from engine.wrapper import build_state
from engine.selfplay import play_game

state = build_state(team_a(), team_b())
p = lambda s, side: (sp.heuristic_action(s, side), None)
rec = play_game(state, p, p, tag="dbg", max_turns=5)
print("won:", rec.won, "turns:", rec.n_turns)
