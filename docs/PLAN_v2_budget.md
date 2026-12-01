# PLAN (v2) — Get to #1, beat Jaxcalibur, on a $380 AWS budget spent ONLY on the final run

Reference target: **Jaxcalibur** — peak 2557 Elo / 95.3 GXE, #1 on Gen 9 Random
Battles ladder (Aug 2025), then retired from laddering. "Generally stronger"
= sustained GXE ≥ 95 / Elo > 2557 across a multi-week window.

**Budget rule (hard constraint from the owner):** *$380 AWS credit, currently
pending approval for more. Zero credits are spent until the final training job.*
Everything before that runs free on the local M4 Mac (CPU + MPS).

## 0. The strategic core (why this beats Jaxcalibur, re-verified)

Jaxcalibur's strength is its **base policy**, not its search (author: search adds
only ~100–150 ELO). We don't match that compute-to-beat; we beat it three ways at once:

1. **Warm-start** — train on a decade of free human-replay data (Metamon) + Foul
   Play self-play *before* any self-play. We enter self-play already ~2200;
   Jaxcalibur entered from random. This is the main compute saver and the reason
   $380 can suffice for the final run.
2. **League self-play** (not single-agent) — fixes its listed "becomes
   predictable" weakness directly.
3. **Our engine is already proven**: phase-0 harness (3/3 unit, 99.8% server
   consistency) **plus** headless battle-stepping (`scripts/test_headless_step.py`),
   which is the offline self-play primitive. Real Gen 9 data is built in.

## 1. Why the budget model changed (the insight — revised after re-reading the author's page)

Jaxcalibur's "week on one H100" is NOT a hard floor — it's a ceiling we beat with
commodity vCPUs. The author's own page: the H100 was fast because he wrote a
**pure-JAX engine that runs the battles on the GPU**, not because of the chip per se.

His engine's measured throughput: ~100M games / ~7 days = **~165 games/sec on 1 H100 GPU**
(the H100 was mostly a game-simulator, not a network-trainer — the net is 8.5M params).

Our engine (poke-engine, Rust, CPU) at even ~10 games/sec/core × 96 vCPUs (p4d)
= **~960 games/sec — ~6× his single-H100 throughput, at 2.6× lower price.** We
out-simulate his entire week without writing a JAX engine.

> **But caveat that must be measured, not assumed:** the worker's "~10 games/sec"
> was measured *through the single-threaded Showdown server* (its own bottleneck).
> **RESOLVED — headless throughput measured (Dec 1): 255.9 games/sec/core**
> (`tests/test_throughput.py --runslow`). The server figure was a floor, 25× off.
> Projected on 96 vCPUs (p4d) ≈ **24,500 games/sec — ~150× his single H100.**
> A 100M-game run collapses from ~30h to **~1–2h on one p4d.** This is a real
> multi-process scaling number to re-measure on the target node, but the per-core
> gate clears decisively. Kernel: **run headless throughput as a regression test
> before ever renting a box.**
>
> **If/when we later build a JAX GPU engine (the author's real moat), THEN a p5
> (H100) is the right tool** — that's a v2 decision, not this month's. Hold it
> until we have the headless number.

### Instance choice (verified Dec 1, 2026)

| Instance | vCPU | GPU | On-demand | **Spot (lowest)** | Fit for our workload |
|---|---|---|---|---|---|
| **p4d.24xlarge** | **96** | 8× A100 40GB | $21.96/hr | **~$8.60/hr** (us-east-2) | **BEST**: 96 vCPU sim farm + bundled GPU |
| p5.48xlarge | 192 | 8× H100 80GB | $55.04/hr | ~$20.00/hr | Only if we build a JAX engine (v2) |
| p5.4xlarge | 16 | 1× H100 | $6.88/hr | ~$4.67/hr | Only 16 vCPU — sim-starved for a CPU engine |

### What $380 buys on p4d spot (~$8.60/hr)

- **~96 vCPU-cores** running poke-engine sims in parallel ≈ 700–1,000 games/sec
  (at 10/core; **up to 5× higher if headless is faster** — the pending measurement).
- **100M self-play games ≈ ~24–30 hrs ≈ $200–260** — *beats* Jaxcalibur's week.
- **20–40M warm-started refinement games ≈ ~8–12 hrs ≈ $70–105**.

So the budget covers **either** the full Jaxcalibur-scale run **or** a warm-started
refinement *plus* a second scaled attempt. That is the deciding economics.

## 1b. Model-size strategy — revised to follow the author's own finding

The page says: *"smaller networks trained for longer outperformed larger networks
trained for fewer steps."* This **contradicts our earlier plan to scale 12M→60M**.
Revise: **keep the model ~8.5–12M params and train it the longest** — spend the
same budget on more games/steps, not a wider net. Model size is demoted to a
secondary knob; training duration/games is the primary one.

## 2. Phased plan with zero-spend rule

**Dev & test (WEEK 1–4 — 100% free on local M4, no credits):**

| Phase | Work | Compute |
|---|---|---|
| 0 ✅ DONE | Env, private server, engine harness + throughput, **headless stepping** | local |
| 1 | Dataset build (Metamon human replays + Foul Play self-play), tokenizer, IL→offline-RL base policy | local (CPU/MPS) |
| 2 | League self-play PPO + aux heads, **first complete model** (Day 28–30) | local, small scale |
| 3 | Test-time belief/Nash search (pUCT + worlds) + ablation | local |
| 4a | Benchmark vs Foul Play (open) on private ladder; validate the recipe locally | local |

**Rule:** the local M4 is enough to prove the *pipeline and the policy learning
mechanism* works. Any training that needs 10M+ games or hours of GPU → reserved
for AWS.

**Final funded run (kicked off once recipe validated — the ONLY credit spend):**

- **T1 (primary):** warm-start + ~20–40M league self-play games on p4d.24xlarge
  spot. Est. $70–105. If result beats Foul Play's 2341/88 and approaches 2557 →
  go on to T2.
- **T2 (scale to #1):** full multi-config run + deeper search eval, up to ~100M
  games. Est. $200–260 total budget (spot), if needed.
- Budget envelope: two configs max; **stop and reassess after T1** if it doesn't
  look like it can clear 2557 (don't spend the second run on a dead lane).
- Use **capacity blocks** (guaranteed, p4d $13.57/hr) only if spot is
  unavailable for the final short burst; otherwise spot + checkpoint/resume.

## 3. Milestones (milestone-gated, first model keeps the ~Day-30 date)

| Key | Milestone | When | Credits? |
|---|---|---|---|
| M0 ✅ | Env + engine harness + headless stepping | Wk1 | none |
| M1 | Base offline-RL policy beats `SimpleHeuristicsPlayer` | Wk2 | none |
| M2 | **First complete trained model** (small-scale, local) | ~Day 28 | none |
| M3 | Full model + search ≥ Foul Play 2341/88 (private ladder) | Wk5–8 | T1 (~$70–105) |
| M4 | **Scale → #1**: win on live Gen 9 RandBats, sustain ≥ 2557 / 95 | Wk8–12 | T2 (≤ $260 remaining) |

## 4. Cost worksheet (honest)

| Item | Est. (spot p4d @ ~$8.60) |
|---|---|
| T1 warm-start + 20–40M self-play (one config) | $70–105 |
| T2 full run to #1 (up to ~100M games + eval) | $140–260 |
| **Total if both run** | **$210–365** ✅ within $380 |
| Buffer (interruptions, reruns, storage) | ~$15–60 left, or covered by pending credits |

Cloud storage/transfer during the single AWS run is negligible (EBS + S3 for
checkpoints, maybe a few $).

## 5. Risks & de-risks

1. **Headless engine throughput** — now MEASURED (255.9/s/core, Dec 1). Regression
   test added (`tests/test_throughput.py`). Remaining sub-risk: linearity across
   many processes (GIL/process spawn overhead) — re-measure at scale on the
   target node on a scratch config before committing, but the per-core gate clears
   ~150× the H100 target, so this is de-risked.
2. **Spot interruptions** — checkpoint/resume natively; game-state hashing makes
   resume cheap (already planned).
3. **Warm-start doesn't reach 2200** — fall back to pure self-play (known
   2557-reachable) and accept "match, not beat"; don't spend T2.
4. **Jaxcalibur / meta drift** — scorecard is the live ladder, not a head-to-head.
5. **Local M4 can't prove full-scale throughput** — the smoke test in Phase 4a
   measures games/sec on p4d-equivalent cores via a scratch config *before* the
   real final run, so T1 is never wasted.
6. **Over-scaling the model (author's own trap)** — don't chase 30–60M params.
   Keep ~8.5–12M and train longest; more games beats a wider net.

## 6. The decode: "beat it" = survive past its ceiling, spend when it matters

- The author retired from laddering, so "beating Jaxcalibur" practically means
  **holding the #1 spot ourselves long enough that the ladder rating is ours.**
- Under "$380 final-only", we get exactly **one or two** good AWS shots. So the
  entire month of free local work exists to make those shots count: validated
  recipe, validated tokenizer, validated engine, measured throughput ceiling —
  so the funded run is a *formality of scale*, not an experiment.

## 7. Related track — Bitter Lesson model (plan-only, not started)

A parallel #1 attempt built **without** baked Pokemon knowledge, testing Rich
Sutton's thesis: pure self-play compute + exploration vs the knowledge model.
Follows `docs/BITTER_LESSON_PLAN.md` (phases + comparison) and
`docs/BITTER_LESSON_TECHNICAL.md` (approach, compute, cost — est. ~$50–150 on
our CPU engine). Queued behind the knowledge model reaching #1; no work started.

## Status
- Phase 0 done. Phase 1 + Phase 2 running in parallel now (dispatched).
- Engine headless-stepping verified — this doc lives alongside
  `experiments/phase0/scoping_engine_test.md`.
