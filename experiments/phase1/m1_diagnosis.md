# M1 diagnosis — why BC plateaus at ~5-8% vs heuristic (Dec 2)

**Verdict: the behavior-cloning approach as implemented is NOT on a path to beat
SimpleHeuristicsPlayer. The plateau is structural, not undertraining.**

## Evidence (all measured)

1. **12x data + 3x params → 5% -> 8% wins.** 2.3M model / 7k samples lost 95%;
   7.4M model / 85k samples lost 92%. Not a trajectory.
2. **Mode collapse in policy logits.** Trained model emits logits = {-61, -69, -inf...}
   on legal actions — maximally confident, maximally degenerate. Softmax ≈ 0 everywhere.
3. **BC class imbalance is fatal.** Sampled 880 actions from the 85k set:
   - moves (0-3): 66% of targets
   - tera+move (4-7): **0.0% — never present in training data**
   - switches (8-11): 34%
   The model collapses toward "always move 1" (action 0/1 hit hard, switches/moves 2-3
   systematically missed) — a majority-class cheat, not tactical play.
4. **Fixed 12-action space with zero tera samples** means the net can never learn
   those dimensions; combined with imbalance it shortcuts to degenerate solutions.

## Why self-play is the fix (not "train longer")

- The known-good recipe (Jaxcalibur) is pure self-play PPO; search adds ~100-150 ELO.
- Self-play generates its own *balanced* action distribution (policy + exploration) —
  no tera-dead-class, no majority-class cheat possible.
- 85k human-replay samples are few and imbalanced; 100M self-play games are balanced
  by construction. The objective and the data distribution both change.

## What we validated that IS sound
- Engine + headless stepping: PASS.
- Install / AWS pipeline / throughput gate (15.95 g/s/core, ~1.5k/s on 96 vCPU): PASS.
- Eval harness now policy-driven (fallback counting + logits verified post-fix).
- Self-play modules (ppo/rollout/league) import and expose coherent APIs — never run yet.

## Pivot
Next: small-model self-play PPO vs the heuristic at fast iteration cadence. If a small
self-play net starts beating the heuristic, architecture+engine are validated and we
scale. If it stalls too, the architecture/tokenizer is the problem and M1 = redesign.

## Second soundness finding (Dec 2): the self-play loop is SERVER-bound, not headless
- `train/rollout.py` + `train/main.py` use `poke-env`'s `battle_against` against the
  Showdown server (grep: zero references to `engine/wrapper` / headless stepping).
- The measured **255.9 games/sec/core headless / ~1.5k/s on 96 vCPU** is NOT what
  training would use. The PPO trainer would loop through the single-threaded Node
  server at ~10-20 games/sec (~20x slower than plan).
- The headless engine (`engine/wrapper.py`) is wired for the BENCHMARK but not for
  TRAINING. Fixing this (headless self-play collector) is a prerequisite for the
  cost model to hold — it's the difference between "18 hr for 100M games" and
  "~7 days for 100M games" on a p4d.

## Action items
1. Rewire the self-play collector to use the headless engine (needed for ANY scale).
2. Re-run BC with class-weighted loss as a fast diagnostic (cheap; may rescue M1).
   If balanced BC still doesn't beat the heuristic -> confirms objective is the
   issue, go full self-play.
3. Verify a TINY self-play PPO run end-to-end (does the machine even run?).
