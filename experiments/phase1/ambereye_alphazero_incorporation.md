# AmberEye / AlphaGo / AlphaZero: what we incorporate (Dec 2)

Source: https://8e9f.github.io/amber_eye/ (Amber Eye, Slay the Spire RL)
plus AlphaGo/AlphaZero papers. AmberEye is THE closest prior art to our
situation: a self-play transformer trained **from scratch on a consumer
desktop** (8-core/16-thread, small GPU) playing 13.8M games over ~1 month,
reaching world-class level. Same compute philosophy as our CPU-parallel plan.

## What AmberEye/AlphaZero do that we don't (yet)

1. **Search improves the net (AlphaZero core loop).** The net plays, search
   (MCTS/pUCT) re-ranks its moves, the net then trains on the *search-improved*
   policy/value targets — so the net bootstraps itself past its own errors.
   AmberEye's headline: "network + search is stronger than network alone",
   and Jaxcalibur measured the same: search adds ~100-150 Elo at test time.
   We train on raw policy play only; no search anywhere. **This is the single
   biggest gap.**

2. **Search at test time.** AmberEye uses 64-256 positions/move in self-play
   and ~262k at eval; Jaxcalibur uses pUCT at inference. We use none.

3. **Scaled models + data ladder.** AmberEye: 0.44M params → 55%, 1.2M →
   78%, 5.4M → 85% self-play winrate. Bigger nets trained on the *same
   pipeline* (with the smaller net's games used to kickstart) keep improving.
   We're at 0.89M and flat 55%: both pieces of the ladder (bigger net + more
   data) are the AWS job.

4. **Rich self-play signal beyond win/loss.** AmberEye's value head predicts
   win-probability + floor-progress + HP-utility so early training gets dense
   feedback before wins happen (learned-helplessness fix), then they anneal to
   pure win-prob. We have win/loss only (plus opp-move aux). Cheap win: add
   an HP-remaining auxiliary value head as a curriculum stage.

5. **Compute-efficient collection.** AmberEye: playout-cap randomization
   (p=0.25 full search, rest fast; only full-search moves enter training),
   batched net evals (~800k positions/s), virtual parallel games. We collect
   BC at 875 samples/s with zero search; the economics of search-target
   collection need the same tricks.

6. **Exploration discipline (AlphaZero).** Root Dirichlet noise during
   self-play, temperature annealing; AmberEye force-picks rare actions to hit
   a target appearance rate (their ~1-3% for "bad" cards). Ours: 0.0% Tera in
   880-sample BC audit, 66% moves — class imbalance confirmed on the actual
   action distribution; the fact Tera never appears is a real cap.

## What we already do right (matches their recipe)

- Single network for all decisions (AmberEye's bitter-lesson point: separate
  micro/macro nets were worse). ✓
- Imitation warm start, then RL from it. ✓ (AmberEye doesn't even do IL —
  trains from scratch; our warm start is a bonus, not a handicap.)
- Small model trained long beats large model trained short (AmberEye's
  scaling note + Jaxcalibur). ✓
- PPO + GAE, undiscounted 1/0, entropy + KL-to-uniform, opponent-action aux
  head (AmberEye/Jaxcalibur both: predicting opponent moves made the bot
  "substantially stronger"). ✓
- Value head pretrained during BC so RL doesn't start with a garbage baseline. ✓

## Actions taken this session

### Implemented + A/B running
- **KL-to-warm-reference tether** (`--kl-ref-coef`): frozen warm policy as a
  reference; RL loss adds KL(current || ref) — AlphaZero kickstarting +
  morim3's "don't let exploration run away from the IL policy". Distilled into
  `train/ppo.py` (frozen ref_model, masked KL, metrics).
- **BC data retained in the online batch** (`--bc-replay-coef`): warm_start
  persists `bc_dataset.pt` (164k samples); every PPO minibatch also samples
  demos so RL fine-tuning can't forget the base skills (NetHack / Residual
  Off-Policy RL practice). Wired into `headless_trainer`.
- A/B: warm v5b (same seed, reproduced 0.875 → bc_dataset.pt saved) →
  PPO with both coefs at 0.05 → 500+500 eval vs the no-practice baseline
  55.5%. **Verdict pending.**

## Discovery result: engine ships Foul Play's MCTS
- `poke_engine.monte_carlo_tree_search(state, duration_ms, iterations,
  threads)` works headless on our states: **~269k visits/s/core**.
- Returns per-side `MctsSideResult(move_choice, visits)`; visit counts are
  the AlphaZero policy target; argmax-visits is the test-time search policy.
- Quirks found: returns `"No Move"` when the opponent is fainted (pending
  forced switch — must fall back to heuristic that turn); `switch <name>`
  gloss must be normalized to bare id; sampling proportional to visits is the
  training-mode policy, argmax is eval-mode.
- **Measured (30+30 games): MCTS(500ms, argmax) vs heuristic ≈ 56% avg**
  (53% as p1, 60% as p2; HEUR-vs-HEUR calibrates ~40-50% on this protocol).
  Verdict: search-alone at 500ms is real but NOT a blowout — consistent with
  AmberEye/Jaxcalibur that search compounds a *strong* base policy rather than
  replacing it. So search belongs AFTER the net is past parity: (a) net wins
  search-distilled via visit-count targets once search > heuristic as a
  teacher, (b) test-time MCTS as the final bot's inference mode adds the
  Jaxcalibur ~100-150 Elo on top of a good net.

## Next lever (in order)

1. **Search-distilled BC/warm targets.** Replace heuristic-only actions with
   engine-MCTS visit counts where affordable (fulfills "train on
   search-improved play" without writing our own pUCT). Feasible at warm
   scale via playout-cap randomization: p=0.25 full search per turn, rest
   fast, only full-search turns enter the batch. Expected: the net learns
   moves the heuristic gets wrong (switches! Tera usage), which is exactly
   where our 55% parity is stuck.
2. **Test-time search for M1 eval**: engine MCTS over our net's prior —
   AlphaZero-style search at eval only. Adds ~100-150 Elo per Jaxcalibur;
   also makes evaluator-vs-heuristic measure honest (search is the bot's
   "real" strength).
3. **HP-utility aux head** as value curriculum (AmberEye's learned-helplessness
   fix); anneal to win-prob.
4. **AWS run = AmberEye scaling ladder**: 1.2M-5.4M params × 50M+ games,
   enormous CPU-parallel headless collection (~4k games/s on 16 vCPU), then
   kickstart the big net from the small net's games.

Open question for the user: M1 currently = "beat the built-in heuristic".
With search in the loop, M1 should arguably be "beat the heuristic **while
using search at eval**" (the honest in-domain ruler), since the final bot
(Jaxcalibur-style) will search at ladder time. Proposing we keep both numbers.
