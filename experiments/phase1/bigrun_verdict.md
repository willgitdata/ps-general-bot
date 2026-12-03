# Big Run Verdict — "Does raw scale break the parity wall?" — ANSWERED: NO

Run: `ppo_bigrun_v7` — 100k games/epoch, 32 workers, KL-ref 0.05 + BC-replay 0.05,
seed 12, resume from warm v6 (BC acc 0.873). On-demand m7i.8xlarge (survived two
spot interruptions; third failure triggered the on-demand fallback, which ran clean).

## Results (temp-0 eval, 500 games per direction, our M1 protocol)

| checkpoint | transitions | p1 | p2 | avg vs heur |
|---|---|---|---|---|
| epoch 3 | 5.4M | 50% | 45% | **47.5%** |
| epoch 7 | 13.0M | 51% | 40% | **45.5%** |

Compare, identical protocol:
- PPO v5 (500 games/epoch): 55.5% avg
- PPO v5b (500 games/epoch, same KL-ref+BC-replay recipe): 54.5% avg
- warm v5 (BC only): 53% avg

The run's own in-loop eval (temp 0.3) read 48% at e3 → 54.5% at e7, but the
temperature-matched eval shows the truth: FLAT and slightly BELOW the small-run
baselines. In-loop eval is inflated (sampling temperature vs a deterministic
heuristic opponent).

Self-play winrate climbed monotonically 0.476 → 0.51 (no collapse) — the PP
updates were healthy; the policy just wasn't improving against the fixed ruler.

## Diagnosis

1. **Sample starvation was NOT the wall.** 13M transitions ≈ 200× the small-run
   data budget lands at parity-or-worse. Parity band 42-55% is a property of the
   stateless architecture, not the data amount. (Metamon Fig 28/29 predicted this:
   learning curves converge to a cluster; data alone doesn't move the cluster.)
2. **Per-epoch update scale matters more than games.** 100k games/epoch →
   6250 minibatches × 2 ppo-epochs ≈ 12.5k optimizer steps per epoch, vs ~35 for
   the 500-game runs, at the same lr 1e-4. 12 epochs of bigrun ≈ the cumulative
   update budget of a 500-game run in <1 epoch. KL-ref 0.05 tether can't hold the
   policy near the warm base under that update pressure → drift off the BC skills.
   (A smaller lr, e.g. 3e-5, or stronger tether would mitigate; but see 1: the
   ceiling is architectural.)
3. **The architectural ceiling is exactly what the paper identified: no battle
   memory + 886K params.** A stateless policy cannot adapt to the opponent — the
   core skill of CPS. Epoch 7's monotonically rising self-play (0.51) vs flat
   eval says it learned *something* about the self-play mixture, not about
   beating the ruler.

## Action taken

- Run stopped at epoch 7 (checkpoint + 8-epoch history synced locally:
  `checkpoints/bigrun_synced/`).
- Compute redeployed to the temporal v2 pipeline (Metamon architecture:
  48-turn causal history + 9.6M params) — warm collected 158k samples on the box,
  BC training now (~6 epochs), then PPO + same-protocol eval.
- Next lever if temporal PPO also plateaus: two-hot value head (wired, untested
  at scale), advantage-weighted BC objective (paper Eq. 2 family), and
  human-replay data for the warm start (M3 in the project spec).

## Cost ledger (bigrun only)

- Spot m7i.8xlarge: 2 launches, ~2.5h total before interruptions (~$6)
- On-demand m7i.8xlarge: ~3h @ $2.70 ⇒ ~$8 for epochs 0-7 + evals
- Total bigrun ≈ $14 of the $1,300 budget. Temporal phases to follow.
