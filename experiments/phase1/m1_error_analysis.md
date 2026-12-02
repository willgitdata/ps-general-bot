# M1 error analysis — the representation gap (Dec 2, round 2)

Verdict: **The network cannot represent the heuristic's move-selection policy, and
that — not compute or PPO tuning — is the M1 blocker.**

## Evidence
- Warm-start BC: 99.7% action-match on the 4-team pool, only 82% on 600 real teams
  (same net, same featurizer -> the difference is data diversity).
- Confusion matrix on real teams (200 games, 9,266 decisions, argmax):
  - moves a=0-3: **70% total**, degrading by slot: a0=0.82, a1=0.80, a2=0.52, a3=0.44
  - switch a=8: 97% (bench[0]); a=9-12: 0-22% (heuristic rarely picks them -> no signal)
  - tera: n=0 (never fires; fine)
- PPO best-response (real teams, 11 epochs): vs-heuristic oscillates 38-46% around
  the 40% warm baseline. Self-play improves (44->50%) but beating-the-heuristic does
  NOT. Mirror improvement without ruler improvement = the net memorizes mirror
  counterplay but still can't reproduce the damage-scoring that makes the rival strong.

## Root cause
The heuristic's move choice is driven by a DAMAGE SCORE
(bp * STAB * stat-ratio * accuracy * type-multiplier). Our featurizer hands the net raw
per-move base-power, type, and per-mon stats, then expects a 128-dim transformer to
REDISCOVER the type chart + damage formula from static features. It can't within sample
budget -> move acc caps at ~70%, and that 30% of wrong moves is exactly the wasted-into-
resist points the heuristic punishes.

Jaxcalibur's architecture makes this explicit: its inputs include **"24 matchup tokens,
each containing information such as damage calculations for a pair of Pokémon."** We
omitted matchup/damage-calc features entirely.

## Fix (simple, principled, matches SOTA)
Add **computed per-move matchup-damage features** to the state bridge:
- for each candidate move: effective damage estimate vs the current active opponent
  (base_power * type-multiplier * stat-ratio * accuracy * STAB), fed both as a raw
  value and its type-multiplier breakdown;
- plus the opponent's estimated damage back at us (so the net can weigh risk).
This gives the net the exact quantity the heuristic optimizes, unblocking move-selection
BC. It does NOT leak the heuristic's full decision fn (switch timing, hazards, setup,
tera) — those the net still must learn — so it stays a general feature, fair for PPO
self-play too.