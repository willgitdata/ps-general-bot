import sys
sys.path.insert(0, ".")
from engine.selfplay import (
    active_mon, _estimate_matchup, _should_switch_out, bench_mons,
    _stat_estimation, _MOVE_ATTRS, _damage_multiplier, _types,
)
from engine.wrapper import build_state
from tests.test_headless_selfplay import team_a, team_b

state = build_state(team_a(), team_b())
side1, side2 = state.side_one, state.side_two
a1, a2 = active_mon(side1), active_mon(side2)

print(f"side1 active: {a1.id} hp {a1.hp}/{a1.maxhp}, moves {[m.id for m in a1.moves]}")
print(f"side2 active: {a2.id} hp {a2.hp}/{a2.maxhp}, moves {[m.id for m in a2.moves]}")

sw1 = bench_mons(side1)
print("\n-- matchup/switch analysis for side1 --")
print("matchup(active, opp):", _estimate_matchup(a1, side1, a2, side2))
print("should_switch_out:", _should_switch_out(a1, side1, a2, side2, sw1))
for s in sw1:
    print(f"  switch {s.id}: matchup {_estimate_matchup(s, side1, a2, side2):+.3f}")

print("\n-- damage scoring side1 (moonblast vs landorus) --")
for m in a1.moves:
    attrs = _MOVE_ATTRS.get(m.id, {})
    bp = attrs.get("bp", 0) or 0
    mtype = (attrs.get("type") or "Normal").upper()
    acc = attrs.get("accuracy", 100)
    if acc is True or acc is None:
        acc = 100
    cat = attrs.get("category", "Status")
    ratio = _stat_estimation(a1, side1, "atk")/max(_stat_estimation(a2, side2, "def"),1) if cat=="Physical" else (
        _stat_estimation(a1, side1, "spa")/max(_stat_estimation(a2, side2, "spd"),1) if cat=="Special" else 1.0)
    stab = 1.5 if mtype in _types(a1) else 1.0
    mult = _damage_multiplier(mtype, a2)
    score = bp * stab * ratio * acc * mult
    print(f"  {m.id}: bp={bp} type={mtype} acc={acc} cat={cat} ratio={ratio:.2f} stab={stab} mult={mult} score={score:.1f}")

print("\n-- stat estimation --")
print("  a1 atk est:", _stat_estimation(a1, side1, "atk"), "| spa est:", _stat_estimation(a1, side1, "spa"))
print("  a2 def est:", _stat_estimation(a2, side2, "def"), "| spd est:", _stat_estimation(a2, side2, "spd"))
