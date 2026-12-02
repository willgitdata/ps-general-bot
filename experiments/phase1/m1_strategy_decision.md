# M1 strategy decision: pure best-response, not mirror (Dec 2)

## Decision
For M1 (beat the FIXED SimpleHeuristicsPlayer), train with `--heur-opp-frac 1.0`
(pure best-response vs the heuristic), NOT 0.5 mirror+BR. Judge success on
GREEDY win rate (temp=0 argmax eval), not on BC action-matching.

## Why (all measured this session)
1. Mirror self-play gives no ruler signal: the policy gets better at beating a
   copy of itself (sp win-rate 44->50%) while vs-heuristic stays flat at
   38-46%. Winning vs yourself ≠ beating the fixed rival. The skill's guidance
   for a near-fixed opponent is a best-response exploiter.
2. BC action-match is the wrong proxy: 99.7% on 4 teams, ~82% on 600 real
   teams. Move-matching caps ~73% (per-action: a0 .82 a1 .80 a2 .52 a3 .44)
   because the heuristic's choice depends on context (hazards/setup/switch
   thresholds) no per-move feature captures. BC is only the bootstrap; the
   win-rate payoff comes from PPO.
3. Matchup-damage features (Jaxcalibur-style) shifted errors (a2 .52->.56,
   a3 .44->.67) but overall accuracy flat — confirming match-the-heuristic has
   a ceiling; exploit-it is the game.

## Success criteria (M1)
- Greedy eval (temp=0): NN-as-p1 wins > 50% over >= 200 games, verified twice
  (different seeds), with honest ruler = the ported heuristic (itself verified:
  beats random 85%/5%, mirror-balanced 51.7% on real teams).
- Then confirm vs the REAL poke-env SimpleHeuristicsPlayer on the private
  server as the final gate.

## If pure best-response still plateaus <50%
The remaining levers, in order:
1. More games/epoch + more epochs (the p4d scaling vehicle exists exactly for
   this: 255 g/s/core headless).
2. Add opponent-action prediction targets to training data (Jaxcalibur: "made
   the bot substantially stronger") — currently opp_action aux exists but
   targets are unpopulated (-1) in the headless collector.
3. Test-time search (pUCT) — adds 100-150 Elo per Jaxcalibur; Phase-3 scope.