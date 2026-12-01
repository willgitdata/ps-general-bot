# PLAN.md — Build a Generally Stronger Pokémon Bot

**Reference target: Jaxcalibur** — 2557 Elo / 95.3 GXE, #1 on the Gen 9 Random
Battles ladder (Aug 2025). Generally stronger = stable GXE ≥ 95 and Elo > 2557
across a sustained multi-week ladder window.

**Hard timeline: first trained model within ~30 days.** Everything is sequenced
to hit that gate; the scaled mega-run comes after.

## Strategy (why we can win)

Jaxcalibur is strong because its **base policy** is strong (search adds only
~100–150 Elo). Its listed weaknesses: single-agent self-play → predictable play,
imperfect PP stalling, no search in training, small untested model. Our plan
attacks exactly those: warm-start from offline human data, league opponent
sampling, principled belief state + deeper search, and a scaled model.

## Development phases (milestone-gated)

### Phase 0 — Foundation (Week 1)
- Set up repo, Python env, Vast.ai/Modal accounts, poke-env + Foul Play engine
- Stand up a **private Showdown server**; confirm poke-env connects
- **Engine correctness harness**: diff engine behavior vs Showdown server on a
  fixed random-battle corpus (damage ranges, crits, status, hazards, Tera)
- **Throughput smoke test**: measure games/sec on a cheap GPU (A100/4090) before
  spending real compute

**Gate M0: env + engine harness passing; throughput number recorded.**

### Phase 1 — Warm-start base policy via offline RL (Week 2)
- Acquire + preprocess Metamon human replays and Foul Play self-play dumps
- Build tokenizer → transformer input pipeline
- Train IL (behavior cloning) → offline RL policy to a strong base **with zero
  self-play** (entry target ~1900–2200)

**Gate M1: base policy beats Foul Play's `SimpleHeuristicsPlayer` head-to-head.**

### Phase 2 — League self-play refinement (Weeks 3–4)
- PPO + GAE, undiscounted 1/0 reward, entropy + zero-avoiding KL reg
- **League opponent pool** (60% main, 40% past checkpoints) to prevent one
  exploitable policy
- Aux losses: win-prob, opponent next-action, opponent item/ability/move/Tera
  (maintained across turns)
- **FIRST MODEL GATE (M2, ~day 28–30):** first complete trained model =
  offline-RL seed + at least one self-play refinement cycle, searched and
  benchmarked. Clear "first model within a month."

### Phase 3 — Test-time belief/Nash search (Week 5+)
- pUCT adapted: regret-matching over belief, world sampling, HP bins, truncated
  opponent search on surprise (keep Jaxcalibur's proven techniques)
- Search-ablation: measure Elo added; if < ~100, invest elsewhere

**Gate M3: full model + search ≥ Foul Play's 2341, stable, on private ladder.**

### Phase 4 — Scale & sustain (Weeks 6–30)
- Scale model 12M→30–60M; multi-GPU data-parallel self-play
- Longer league training; deeper search (depth 4→6–8)
- Live Gen 9 RandBats ladder benchmark vs 2557/95.3

**Gate M4: sustained GXE ≥ 95, Elo > 2557 over multiple weeks.**

## Compute budget (be realistic)

| Tier | Setup | Est. cost | Reach |
|---|---|---|---|
| T0 first model (this month) | 1× A100/4090 spot + free credits | ~$100–300 | working base + first model |
| T1 beat it | 2–4× H100/A100 spot | ~$2–8k | exceed 2557 |
| T2 confident SOTA | 4–8× H100 reserved | ~$10–30k | reliably #1 |

Stay on spot + checkpoint/resume. Free Modal (~$30/mo) + AWS/Azure (~$200)
first.

## Risks & de-risks

1. **Engine bugs** — highest risk; correctness harness + throughput smoke test
   before any training.
2. **Compute overrun** — milestone gates stop the bleed; reassess every phase.
3. **Warm-start doesn't reach target** — fall back to pure self-play (known
   2557-reachable path) and accept "match," not "beat."
4. **Jaxcalibur gone / meta drift** — scorecard becomes the live ladder, not a
   head-to-head.

## Milestone summary

| Key | Milestone | When |
|---|---|---|
| M0 | Env + engine harness passing | Wk1 |
| M1 | Base policy beats heuristic | Wk2 |
| M2 | **First complete model trained** | ~Day 28 |
| M3 | Full model + search ≥ 2341 | Wk5+ |
| M4 | Sustained ≥ 2557 / 95 | Wk6–30 |
