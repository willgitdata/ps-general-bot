# Metamon Paper Findings — "Human-Level Competitive Pokémon via Scalable Offline RL with Transformers"

Source: Grigsby, Xie, Sasek, Zheng, Zhu (UT Austin). RLJ 2025. https://rlj.cs.umass.edu/2025/papers/RLJ_RLC_2025_340.pdf
Code/models/data: github.com/UT-Austin-RPL/metamon

tl;dr: A search-free Transformer trained mostly on **imitation + offline RL from human replay data** (plus a final stage of **synthetic self-play data with deliberately unrealistic teams**) beats Foul Play's heuristic search engine in Gens 1-2 and matches it in 3-4, and climbs to top-10% (GXE 79.9%, Glicko-1 1761 in Gen1OU; top-50 ladder ranks). Two findings hit our project directly: **(1) battle-history memory is worth ~36 win-rate points; (2) their models are 15-200M params — ours is 886K.**

## 1. Architecture: context/memory is the single biggest lever

- **Fig 13 (Memory vs win rate, SynRL-V1 vs truncated-self):**
  | context | 5 | 10 | 15 | 20 | 25 | 30 | 40 | 50 |
  |---|---|---|---|---|---|---|---|---|
  | win rate % | 12.2 | 18.7 | 25.8 | 29.0 | 32.3 | 42.2 | 46.3 | 48.5 |
- The whole premise: **"rely entirely on memory to infer the opponent's team"** — observations include only the opponent's ACTIVE Pokémon, not their team. The sequence model's job is to accumulate evidence across turns.
- Architecture: per-turn encoder (87 tokenized text words + 48 numerics + prev action + prev reward) → sequence of turn embeddings → **causal Transformer over the full battle** with summary tokens + actor/critic heads (AMAGO-style, multi-γ critics).
- **OUR GAP: our model/network.py is STATELESS** — 13 tokens (12 mons + field) of the current turn only, no temporal axis. We cannot adapt to the opponent, track revealed info, or exploit tendencies. Parity vs a stateless heuristic is the *expected* outcome of a stateless policy. This is the #1 architectural change for Tyramitar: add a causal transformer (or at minimum GRU) over turn encodings.

## 2. Scale: "clear signs of underfitting motivate the starting point of 15M"

- Models: Small 15M, Medium 50M, Large 200M params; trajectory model = Transformer. RNN trajectory models 500k-4M were the baseline floor.
- Their smallest Transformer (15M) is **17× our 886K**. Jaxcalibur used 8.5M. For gen-9 randbats (more species/mechanics than gen 1-4 OU — nearly every Pokémon playable vs ~14-49 OU-restricted) even 8.5M may be thin; 15M+ is the paper's floor.
- Model size effect is "clearer for BC than RL"; RL partially compensates via critic, but size still separated clusters.

## 3. Loss: their "RL" is advantage-weighted BC, not plain PPO

- Actor loss (Eq. 2): `L = E[ -w(h,a)·log π(a|h) − λ·E_a[Q(h,a)] ]` with BC weight w varied:
  - **IL**: w = 1 (pure BC)
  - **Exp/RL**: w = exp(β·A(h,a)) clipped (advantage-weighted BC)
  - **Binary**: w = 1[A(h,a) > 0] (filter to positive-advantage actions only)
  - **Binary+MaxQ**: Binary + λ term pushing toward max Q
- **Findings: RL "significantly outperforms" pure-BC Transformers (Fig 29: IL 47.5-55.5% vs RL 62-71% vs BaseRNN); little difference among RL variants; "BC becomes a lower bound upon which we can improve".**
- Value = binary win/loss dominant + **light shaping** for damage dealt/healed. (We use pure 1/0; light shaping is a bonus, not the fix.)
- **Two-hot / categorical value classification** ("Stop Regressing", Farebrother 2024) for the critic's Q head in their best model (SynRL-V2): "improved critic accuracy leads to an entirely new level of pessimism in the binary BC filter". Critics = **ensemble of 4**.
- **Multi-γ policies**: train critic for several γs in parallel (γ=.1… .999), pick head at test time. Long-horizon heads win: γ=.999 beats γ=.1 by ~20pp in Gen4 (67% vs 50%).

## 4. Data: offline human replays, then SYNTHETIC self-play with deliberately unrealistic teams

- **Stage 1 (offline)**: 475k reconstructed battles (950k POV trajectories, 38M timesteps) from 10+ years of PS spectator logs, Gen 1-4 OU (title says 3.5M trajectories after expanding to Gen 9 OU). Reconstruction: simulate spectator state, infer hidden team info via usage stats, backfill POV, discard ambiguous trajectories.
- **Stage 2 (synthetic self-play, the big jump)**: deploy own agents on a local PS ladder against each other with **1k intentionally diverse "Variety Set" teams**. Emphasis: **unambiguously OOD (unrealistic teams, IL opponents)** so the model doesn't mis-estimate human opponents.
- **Critical negative result**: SynRL-V1+SelfPlay (self-play with *realistic* Replay-team rosters) got **worse against humans** — "the model believes it is playing SynRL-V1" — OOD confusion. They backtracked to V1++ (same realistic-vs-unrealistic mix? no — the V1++ recipe: expand to 5M with unrealistic teams + IL opponents; then fine-tune with 50k new human replays).
- The ladder of improvement (vs Large-IL in Gen1OU): IL 54.5 → RL 69.5-71.5 → SynRL-V0 (2M synth) 82.5 → SynRL-V1 (3M synth) 84.5 → **SynRL-V2 (3M synth + two-hot critic) 87**.
- This is direct evidence for **Jaxcalibur-style headless self-play data with strong opponent diversity** — but with the crucial caveat: keep teams deliberately diverse/varied, and mix in non-self opponents (ours: heuristic 50% — good).

## 5. Heuristics: RL models saturate ~80% vs their 6-heuristic composite

- Heuristic composite (their 6 heuristics): Random 12%, MaxBP 35, PokeEnv heuristic 62%, BaseRNN 71%..., **RL models ~78-80%**, near-saturated. Heuristics are a *fixed target* / sanity check, not the goal; ladder (Fig 12) was the real evaluation.
- Learning curves (Fig 28): converge quickly (~0.5-1.0 arbitrary gradient-step scale), "no sign of degrading over long training runs"; **BC and RL form two clear clusters**. Model size and loss variant have little effect within cluster for my policy — the cluster jump (BC→RL) + data (synth) + context are the levers.
- Our M1 gate (50% vs heuristic) is consistent with "RL must clear BC"; our parity suggests not yet a cluster jump (or underpowered net/memory).

## 6. Practical notes

- **Unrevealed/masked actions**: when a player's choice has no observable impact, mask the label (BC) or skip Q-backup — do not train on it. (Our headless sim always reveals actions, so this affects us only if we later train on PS replay data.)
- **PP counts excluded** from observations (unreliable in replays). We don't use them — fine.
- Long battles: sequence policies degrade vs rare teams/strategies ("accumulating errors, nonsensical decisions"); memory (Fig 13) is the mitigation.
- They always request PS timer; add random delay at high ELO to hide inference speed. Fun/foresight for our ladder phase.
- Huge practical payoff: reconstruction pipeline is open source (metamon.tech, UT-Austin-RPL/metamon) — with our random-battles format, team inference is trivial (teams ARE random), so the hardest part of their pipeline disappears if we want human replay data.

## 7. Scorecard: paper vs our Tyramitar pipeline

| Paper (Metamon) | Ours | Verdict |
|---|---|---|
| Causal Transformer over full battle (turn sequence) | Stateless per-turn encoder (13 tokens) | **BIG GAP — likely parity-wall root cause** |
| 15/50/200M params | 886K | **Big gap (Jaxcalibur used 8.5M)** |
| Offline IL → advantage-weighted BC (binary/exp) | BC warm-start → PPO + KL-ref + BC-replay | Compatible; our anchors ≈ "BC as lower bound". Paper says variant choice matters little within RL |
| Two-hot categorical critic, 4-critic ensemble, multi-γ heads | Sigmoid scalar value head | Upgrade candidate |
| Human replay offline data (950k traj) + synthetic OOD self-play | Heuristic BC (+ value pretrain) → PPO self-play vs 50% heuristic | Synthetic stage aligned; we lack the human-replay base |
| ~80% vs heuristics, top-10% ladder, beats Foul Play in Gen 1-2 | 47.5-55.5% vs our heuristic at 100k games/epoch | Their trajectory shows the levers; we have not pulled the two biggest (memory, scale) |

## 8. Recommended next steps for Tyramitar (priority order)

1. **Temporal context in the network** — wrap the per-turn encoder in a causal transformer (or GRU) over the battle history; eval with truncated-context ablation like Fig 13 to confirm the effect. This is the single strongest lever the paper identifies, and we have all the turn histories already in our records (StepRecords per game).
2. **Scale the model** — target ≥8.5M (Jaxcalibur) and ideally 15M+ (paper floor). We have the CPU farm; the net is small.
3. **Two-hot/classification value head** (Farebrother "Stop Regressing") + multi-γ critic; keeps parity-checking cheap. Ensemble of critics can come later.
4. **Consider switching the PPO objective toward advantage-weighted BC** (binary A>0 filter with BC anchor) — the paper's variants with the BC lower bound are the strongest evidence for this family online.
5. **Human replay data for gen-9 randbats** — much easier to reconstruct than their early-gen OU (random teams remove the team-inference step); metamon's pipeline is open source. Could replace/augment heuristic BC as the warm-start base.
6. Keep synthetic self-play but with **maximum team diversity** and mixed (non-self) opponents — our 50% heuristic opponents already follow the paper's "avoid OOD self-play confusion" lesson.
