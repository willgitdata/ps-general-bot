# Bitter Lesson Track — a #1 model from compute + exploration alone

**Status: PLAN ONLY. No work started. Queued behind the knowledge model reaching
#1 (per owner direction, Dec 2026).**

Two parallel, comparable objectives:
- **Knowledge model** = the main plan (`PLAN_v2_budget.md`): warm-start + aux heads + search.
- **Bitter Lesson model** = this track: reach the same #1, built *without* baked
  Pokemon knowledge — purely from vast self-play games, reward, and exploration.

The point is to test Richard Sutton's thesis in this domain: given enough compute,
a general learner that encodes no human domain knowledge reaches the same ceiling
as (or exceeds) a knowledge-infused one.

## What the Bitter Lesson model REMOVES vs the knowledge model

| Component | Knowledge model | Bitter Lesson model |
|---|---|---|
| Warm-start (human-replay BC) | yes | **no** — start from random |
| Hand-featurized state | yes (engine-crafted features) | **minimal** — raw-ish observation |
| Opponent/item/ability/move/tera pred heads | yes | **no** |
| Matchup/damage-calc tokens | yes | **no** |
| Test-time search | pUCT | optional, added identically to both for fair compare |

What it KEEPS (the exploration machinery — this is the "exploration" half):
- PPO + GAE, undiscounted 1/0 win reward
- Entropy regularization **and the zero-avoiding KL-to-uniform term** (prevents
  extinction of rare-but-critical moves like Encore without any domain knowledge)
- **League opponent pool** (self-play vs self + past checkpoints) for diversity
- **Small model, trained longest** (author's finding: ~8.5M params, more games)

The ONLY prior it starts with: the rules of legal moves (from the engine acting
as the environment) — which is the same environment interface any RL agent gets,
not Pokemon-specific knowledge.

---

## Phase 2 — Build the pure exploration model (BLUE)

**Deliverable:** a checkpoint that reaches the #1 bar (2557+/95 GXE) using only
self-play games + win/loss + exploration. No warm-start, no knowledge heads.

**Config (locked, mirrors knowledge model except the removals above):**
- architecture: `BattleTransformer`, **~8.5M params** (d_model≈256, 8 layers)
- reward: undiscounted win/loss; PPO + GAE
- reg: entropy + zero-avoiding KL-to-uniform (both REQUIRED — see risks)
- opponent pool: 60% self, 40% past checkpoints
- No warm-start; policy init = random
- Same data/scoring harness as knowledge model (so comparison is apples-to-apples)

**Run sequence (each step checkpoints + evaluates before spending more):**
1. **Alpha run — 250M games** on p4d spot (96 vCPU ≈ 24.5k games/sec → ~3h).
   Evaluate vs `SimpleHeuristicsPlayer` (M1-style gate). If it beats the heuristic
   decisively → proceed.
2. **Beta run — extend to ~500M games** (total) if Alpha shows monotone Elo growth.
   Compare against Foul Play (2341/88) on the private ladder.
3. **Only if converging toward 2557:** scale toward **1B games** (~12h on p4d).
   If flat/saturating well below target, STOP, evaluate honestly (see risks).

**Budget:** ~$25–50 (Alpha), ~$50–100 (through Beta), up to ~$150 (1B total).
All on the same p4d spot box, existing checkpoint/resume.

**Decision rule:** after each step, plot Elo-vs-games. Positive slope → spend next
band. Saturation < target → do NOT spend further; this is the honest answer on
whether compute+exploration alone reaches #1 in Pokemon.

---

## Phase 3 — Direct comparison (BLUE vs RED)

**Deliverable:** a controlled head-to-head answering "which is stronger, and by
how much — and does the knowledge gap really hold at #1?"

**Controlled protocol (same rules for both models, no confounding):**
1. **Same opponent set**, in this order of weight:
   - `SimpleHeuristicsPlayer` (baseline sanity)
   - Foul Play (open, 2341/88)
   - live Gen 9 Random Battle ladder (final arbiter)
2. **Same eval harness & same game count** per matchup (min 100 battles for a
   stable GXE; more for ladder).
3. **Same test-time search** applied to both identically (both search-free base
   policy, then both + pUCT), so search isn't a confound.
4. **Both from the same checkpoint family** (same arch/config; the ONLY difference
   is warm-start presence + aux heads).

**Outputs:**
- Head-to-head Elo / GXE / Glicko for RED vs BLUE on each opponent.
- Winner margin per opponent; whether BLUE reaches ≥ RED at the #1 threshold.
- A short written verdict: does the bitter-lesson model match/hold #1, or does
  domain knowledge still carry an edge at this game budget? This verdict is the
  actual research contribution.

**Cost:** negligible — eval is cheap (a few hundred battles on the same box,
~minutes). Most cost is in running BLUE through Phase 2.

---

## Milestones

| Key | Milestone | Cost (est) |
|---|---|---|
| BL-A | BLUE beats `SimpleHeuristicsPlayer` (250M games) | ~$25–50 |
| BL-B | BLUE ≥ Foul Play 2341/88 on private ladder (~500M) | ~$50–100 |
| BL-C | BLUE reaches/holds #1 (2557+/95), if converging (≤1B) | ≤ ~$150 |
| BL-D | Phase 3 comparison verdict (RED vs BLUE) | ~$0 |
| BL-E | Full technical write-up (approach, compute, cost, results) | — |

## Risks

1. **Exploration-only doesn't converge** (the real, unknowable risk). Mitigate:
   cost is stop-gated per band, so the loss is bounded at ~$25–50 if it stalls.
2. **Aux-headless credit assignment is noisy early** → need the zero-avoiding KL
   term and entropy; skipping them is the most common silent failure.
3. **Both models reach #1 and are within noise** → the comparison verdict becomes
   "indistinguishable at this compute"; that's still a valid, publishable result.
4. **Meta/ladder drift** → scorecard is live ladder + fixed-opponent set, not a
   single head-to-head.

## References / depends on
- Knowledge model at #1 first (`docs/PLAN_v2_budget.md`, M4).
- `docs/BITTER_LESSON_TECHNICAL.md` — approach, compute, cost, rationale.
