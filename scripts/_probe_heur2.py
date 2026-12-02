import sys
sys.path.insert(0, ".")
import engine.selfplay as sp

# monkeypatch: wrap heuristic_action with a logger
_orig = sp.heuristic_action
calls = 0
def wrapped(state, side):
    global calls
    calls += 1
    r = _orig(state, side)
    active = sp.active_mon(state.side_one if side == 1 else state.side_two)
    print(f"[heur side{side} call{calls}] active={active.id} hp={active.hp}/{active.maxhp} -> {r!r}")
    return r
sp.heuristic_action = wrapped

from tests.test_headless_selfplay import team_a, team_b
from engine.wrapper import build_state
from engine.selfplay import play_game, active_mon, game_over

state = build_state(team_a(), team_b())

p = sp.heuristic_policy if False else (lambda s, side: (sp.heuristic_action(s, side), None))
rec = play_game(state, p, p, tag="dbg", max_turns=12)
print("finished, won:", rec.won, "turns:", rec.n_turns)
