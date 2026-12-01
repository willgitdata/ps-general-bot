# Bitter Lesson — technical doc: approach, compute, cost

Companion to `BITTER_LESSON_PLAN.md`. This documents *why* the numbers are what
they are and *how* the compute was estimated, so a reader can audit the budget.

## 1. Approach (in one paragraph)

Train the SAME network architecture as the knowledge model, but strip everything
that embeds Pokemon domain knowledge — no warm-start from human replays, no
hand-featurized state, no opponent-item/ability/move/tera prediction heads, no
damage-calc/matchup tokens. The model learns purely from (a) the raw legal-action
observation, (b) a 1/0 win/loss reward, and (c) self-play games at massive scale
plus an exploration signal. Per Sutton's thesis: if compute is the real lever,
this general learner should reach the same ceiling as the knowledge-infused one.

## 2. Why the author's numbers are the right anchor

Jaxcalibur is the strongest relevant precedent and it's already ~90% bitter-lesson:
- Pure PPO self-play from random, **no warm-start** (he validated no prior data was needed).
- 8.5M params, ~100M games, **1 H100 for ~1 week** → 2557/95.3.

Its only baked-in knowledge: matchup/damage-calc input tokens + opponent-prediction
aux heads. **Removing those is precisely the delta we're studying.**

## 3. Compute model (this is the crux — read carefully)

**Bitter-lesson compute = games (environment steps), not GPU.** The expensive
examples (AlphaZero, OpenAI Five) were costly because their game engines were
expensive to simulate. Pokemon comfort is cheap if the engine is cheap.

Our measured engine throughput (Dec 1, `tests/test_throughput.py --runslow`):

- **headless: 255.9 games/sec/core** (Rust poke-engine, in-process, no server)
- on a **p4d.24xlarge spot (96 vCPU, ~$8.60/hr)** ≈ **~24,500 games/sec**
- ≈ **~1.47M games/min** ≈ **~88M games/hr**

Reference: Jaxcalibur's single H100 sustained ≈ **165 games/sec** (100M / 7 days).

So our same-box game throughput is **~150×** the author's single-H100-sequenced
number. The bitter-lesson bet is "more games", and our games are the cheap part.

### Why a 2.5–5× game multiplier (not 10×+)

Removing the aux heads means the net must rediscover type matchups, damage, and
opponent modeling from reward alone. That's real but bounded sample-inefficiency.
Credit assignment is noisier without the opponent-prediction target, but win/loss
is a dense-enough signal in ~50-turn battles that 2.5–5× is the estimated
compensation. We budget headroom to ~10× (the stop-gate caps the loss).

## 4. Cost tables

**Scenario A — reach #1 parity (match 2557):**

| Resource | Games (est) | Time | Cost |
|---|---|---|---|
| our CPU engine (p4d spot, 96 vCPU) | 250–500M | 3–6 h | **$25–50** |
| H100/JAX sims (author-equivalent, spot ~$2/GPU-hr) | 250–500M | 2–3 GPU-weeks | ~$700–1,400 |

**Scenario B — robustly hold #1 vs the knowledge model:**

| Resource | Games (est) | Time | Cost |
|---|---|---|---|
| our CPU engine (p4d spot) | 500M–1.5B | 6–17 h | **$50–150** |
| H100/JAX sims (spot) | 500M–1.5B | 6–9 GPU-weeks | ~$2,400–3,800 |

**Bottom line:** with our CPU-parallel engine the bitter-lesson attempt is
**~$50–150** on spot. It only becomes "bitter lesson costs thousands" if you force
JAX/GPU game simulation at the author's ~165 games/sec, which our CPU engine
renders unnecessary.

## 5. Sensitivities / how the estimate could be wrong

1. **Game multiplier.** If exploration-only needs 10× (not 2.5–5×), cost ~linearly
   rises to ~$150–400 for Scenario B on CPU. Stop-gate after each band bounds the
   *first* false bet at ~$25–50.
2. **Throughput linearity.** 255.9 is per-core. Real multi-process scaling on 96
   vCPUs may see overhead (process spawn, memory). Even at 50% efficiency
   (~12k games/sec) a 1B-game run is still ≤ ~$300. Re-measure at scale on a
   scratch config before the real run (same rule as the knowledge plan).
3. **Convergence risk.** Exploration-only may simply not reach 2557 at 1B games —
   the honest outcome is a documented negative. The stop-gate is designed to make
   that failure cheap, not hidden.

## 6. The research contribution (what makes this worth doing)

This is a clean, controlled test of the bitter lesson in a real, hard domain:
same architecture, same engine, same reward — one model with domain knowledge and
one without — compared at #1. Either outcome is meaningful:
- If BLUE ≥ RED: strong evidence compute+exploration beats baked-in knowledge.
- If RED > BLUE at #1: a concrete, quantified case that domain knowledge still
  matters even near the compute ceiling — the nuance-cut Sutton's addendum
  ("it's about search learned by the system, not human intuition").

## 7. Config summary (locked)

| Field | Value |
|---|---|
| arch | `BattleTransformer`, ~8.5M params (d_model≈256, 8 layers, MoE) |
| reward | undiscounted 1/0 win/loss; PPO + GAE |
| reg | entropy + zero-avoiding KL-to-uniform (BOTH required) |
| opponent pool | 60% self, 40% past checkpoints |
| warm-start | none (random init) |
| aux heads | none |
| test-time search | optional; applied identically to both models for fair compare |
| engine | poke-engine (Rust), ~255.9 games/sec/core headless |
| box | p4d.24xlarge spot (~$8.60/hr), 96 vCPU, checkpoint/resume |

## 8. Files & future home of results
- Plan: `docs/BITTER_LESSON_PLAN.md`
- This doc: `docs/BITTER_LESSON_TECHNICAL.md`
- Config/run (when started): `experiments/bitter_lesson/`
- Comparison verdict: `experiments/bitter_lesson/comparison.md`
