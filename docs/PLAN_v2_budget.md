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

## 1. Why the budget model changed (the insight)

Our engine 	is **CPU-bound**, not GPU-bound: poke-engine is Rust, ~10
games/sec/core; the neural net is tiny (8.5M → maybe 30–60M params; fits in
<1GB). So **the game simulation, not the GPU, is the scarce resource.** We need
*a lot of vCPUs*, and only *some* GPU. That inverts the usual "rent the biggest
GPU" instinct — and it's exactly why the AWS instance choice below is right.

### Instance choice (verified Dec 1, 2026)

| Instance | vCPU | GPU | On-demand | **Spot (lowest)** | Fit for our workload |
|---|---|---|---|---|---|
| **p4d.24xlarge** | **96** | 8× A100 40GB | $21.96/hr | **~$8.60/hr** (us-east-2) | **BEST**: 96 vCPU sim farm + bundled GPU |
| p5.48xlarge | 192 | 8× H100 80GB | $55.04/hr | ~$20.00/hr | Overkill GPU; 2× vCPU but 2.3× price |
| p5.4xlarge | 16 | 1× H100 | $6.88/hr | ~$4.67/hr | Only 16 vCPU — sim-starved |

The p5.48xlarge's 8 GPUs are waste for an 8.5M-param net, and the single-H100
p5.4xlarge can't feed enough parallel game sims. **p4d.24xlarge spot is the sweet
spot: 96 cores of game throughput with 8 A100s bundled for the network.** If we
up-scale the model later (60M+), 8 A100s still cover it trivially (transformer
doesn't need H100 at this size).

### What $380 buys on p4d spot (~$8.60/hr)

- **~90 vCPU-cores** running poke-engine sims in parallel (workers) ≈ 700–950
  games/sec.
- 100M self-play games ≈ **~30 hrs ≈ $200–260** (Jaxcalibur's full scale).
- 20–40M warm-started refinement games ≈ **~8–12 hrs ≈ $70–105**.

So the budget covers **either** the full Jaxcalibur-scale run **or** a warm-started
refinement *plus* a second scaled attempt. That is the deciding economics.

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

1. **Python-bound CPU engine is the throughput ceiling.** Mitigate: run many
   parallel p4d vCPU workers; start a JAX-engine port only if T1 underperforms
   on throughput (a v2 effort, not this month's).
2. **Spot interruptions** — checkpoint/resume natively; game-state hashing makes
   resume cheap (already planned).
3. **Warm-start doesn't reach 2200** — fall back to pure self-play (known
   2557-reachable) and accept "match, not beat"; don't spend T2.
4. **Jaxcalibur / meta drift** — scorecard is the live ladder, not a head-to-head.
5. **Local M4 can't prove full-scale throughput** — the smoke test in Phase 4a
   measures games/sec on p4d-equivalent cores via a scratch config *before* the
   real final run, so T1 is never wasted.

## 6. The decode: "beat it" = survive past its ceiling, spend when it matters

- The author retired from laddering, so "beating Jaxcalibur" practically means
  **holding the #1 spot ourselves long enough that the ladder rating is ours.**
- Under "$380 final-only", we get exactly **one or two** good AWS shots. So the
  entire month of free local work exists to make those shots count: validated
  recipe, validated tokenizer, validated engine, measured throughput ceiling —
  so the funded run is a *formality of scale*, not an experiment.

## Status
- Phase 0 done. Phase 1 + Phase 2 running in parallel now (dispatched).
- Engine headless-stepping verified — this doc lives alongside
  `experiments/phase0/scoping_engine_test.md`.
