# A/B verdict: KL-tether + BC-replay + MCTS search probe (Dec 2)

## A/B: retention practices (both at coef 0.05, warm v5b same seed as v5)
- Training trajectory (12 epochs × 500 games): self-play win rate pinned 0.47-0.53,
  per-epoch vs-heuristic min 42% max 67%, mean ~51%. NO collapse.
- vs no-practice v5 baseline: evals flat 39-41% (v3); v5 500+500 = 55.5% avg.
- A/B eval (500+500 same protocol): **54.5% avg** (51% p1, 58% p2) vs 55.5% baseline.
- **Verdict: parity — practices add stability (a floor against collapse), not a lift.**
  They are best practice and are kept ON (they cost ~nothing and protect the
  warm base during the long AWS fine-tune). The 55.5 vs 54.5 gap is noise (SE ~2.2pp).

## The parity wall is sample size, not algorithm
EVERY run at 500-600 games/epoch lands in the same band: v2 42-62% noisy parity,
v3 flat 39-41%, v5b stable ~51% in-run. Per-epoch evals jump ±10pp on 24 games.
AmberEye: 13.8M games *from a desktop*; AlphaGo/AlphaZero: hundreds of M/self-play.
Our 500 games/epoch ≈ 30k transitions is 3 orders of magnitude below the league.

## MCTS search probe (engine's Foul Play MCTS, 269k visits/s/core)
- MCTS(500ms, argmax) vs HEUR: 53% p1, 60% p2 → ~56% avg. Real but modest.
- Search-alone does NOT crush the heuristic at 500ms. Search compounds a strong
  base policy (AmberEye AlphaZero loop), it does not replace it.
- Quirks: "No Move" when opponent is fainted (fall back to heuristic that turn);
  "switch <name>" gloss must be normalized to bare id; visit-proportional sampling
  = training mode, argmax = eval mode.

## What this means for the AWS run (the actual next lever)
1. **Scale games per epoch 100-1000x** (500 → 50k-500k): headless engine does
   255 g/s/core; 16 vCPU ≈ 4k g/s; 1M games ≈ 4 min. The parity band is a
   statistics regime, not a ceiling.
2. **Bigger net** (AmberEye ladder: 0.44M→55%, 1.2M→78%, 5.4M→85%): move 886k →
   1.5-5M params with the same data pipeline. Kickstart big from small.
3. **Keep practices ON** (KL-ref + BC-replay) for the long fine-tune.
4. Search stays as the final-bot inference layer (adds ~100-150 Elo on top of a
   strong net, per Jaxcalibur), and as a future teacher via visit-count targets
   once 50k-game evals can see a real search-vs-heuristic delta.
