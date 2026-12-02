"""ERROR ANALYSIS: side bias — engine bug vs team strength?

The heuristic mirror (random teams, both sides identical policy) returned
side_two winning 57-61%, a ~17pt bias. Two candidate causes:
  (A) engine asymmetrically resolves simultaneous moves / speed ties / hazards
  (B) our TEAM_POOL sampling assigns one side systematically better teams

Decisive tests:
  1. SAME team on BOTH sides (perfect mirror). Any win asymmetry = engine bug.
  2. sample_team_pair uniformity: does side_one get each pool team equally?
  3. A 1v1 mirror (identical mons) to isolate engine turn/hazard resolution.
"""
import sys
sys.path.insert(0, ".")

from collections import Counter

from engine.selfplay import heuristic_policy, play_game, active_mon
from engine.wrapper import build_state
from train.headless_trainer import sample_team_pair, TEAM_POOL
import poke_engine


def mirror_same_team(n, team_idx, seed=0):
    """Both sides use the SAME team -> perfect mirror. Any asymmetry = engine."""
    h1 = heuristic_policy(); h2 = heuristic_policy()
    team = TEAM_POOL[team_idx]
    s1w = s2w = 0
    for g in range(n):
        s = build_state(team, team)
        rec = play_game(s, h1, h2, collect_from_p1=True, tag=f"ms{g}",
                        max_turns=200, record_steps=False)
        if rec.won: s1w += 1
        else: s2w += 1
    tot = s1w + s2w
    print(f"same-team mirror (team{team_idx}, n={n}): side_one {s1w}({100*s1w/tot:.0f}%) "
          f"side_two {s2w}({100*s2w/tot:.0f}%)")


def sample_uniformity(n, seed=0):
    """Does side_one get each pool team equally often?"""
    c1 = Counter(); c2 = Counter()
    for g in range(n):
        t1, t2 = sample_team_pair(seed * 100000 + g)
        c1[tuple(m.id for m in t1)] += 1
        c2[tuple(m.id for m in t2)] += 1
    print(f"sample_team_pair({n}):")
    for idx in range(len(TEAM_POOL)):
        ids = tuple(m.id for m in TEAM_POOL[idx])
        print(f"  team{idx} {ids[0]}...: side1={c1.get(ids,0)} side2={c2.get(ids,0)}")


def mirror_1v1(n):
    """Identical single mons both sides -> pure speed-tie + simult move test."""
    from engine.wrapper import build_pokemon
    def mon():
        return build_pokemon("pikachu", ("electric","typeless"), 100, 100,
                             attack=55, defense=40, special_attack=90,
                             special_defense=50, speed=90,
                             moves=["thunderbolt","protect","uturn","quickattack"],
                             weight_kg=6.0, tera="electric")
    h1 = heuristic_policy(); h2 = heuristic_policy()
    s1w = s2w = 0
    for g in range(n):
        a = mon(); b = mon()
        s = build_state([a]+[poke_engine.Pokemon.create_fainted() for _ in range(5)],
                        [b]+[poke_engine.Pokemon.create_fainted() for _ in range(5)])
        rec = play_game(s, h1, h2, collect_from_p1=True, tag=f"1v1{g}",
                        max_turns=200, record_steps=False)
        if rec.won: s1w += 1
        else: s2w += 1
    tot = s1w+s2w
    print(f"1v1 identical mirror (n={n}): side_one {s1w}({100*s1w/tot:.0f}%) "
          f"side_two {s2w}({100*s2w/tot:.0f}%)")


if __name__ == "__main__":
    print("=== TEST A: same-team mirror (isolates engine side asymmetry) ===")
    for i in (0, 3):
        mirror_same_team(80, i, seed=i)
    print("\n=== TEST B: team-pair sampling uniformity ===")
    sample_uniformity(200, seed=3)
    print("\n=== TEST C: 1v1 identical mirror (pure engine resolution) ===")
    mirror_1v1(100)