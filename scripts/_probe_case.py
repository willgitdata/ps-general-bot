import sys
sys.path.insert(0, ".")
from tests.test_headless_selfplay import team_a, team_b
from engine.wrapper import build_state, result_branches, apply_branch
from engine.selfplay import _sample_branch, active_mon

state = build_state(team_a(), team_b())
print("before: active id:", repr(active_mon(state.side_one).id),
      "| moves:", [repr(m.id) for m in active_mon(state.side_one).moves])
branches = result_branches(state, "moonblast", "stealthrock")
state = apply_branch(state, _sample_branch(branches))
print("after1: active id:", repr(active_mon(state.side_one).id),
      "| moves:", [repr(m.id) for m in active_mon(state.side_one).moves])
