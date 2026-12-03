# RL pretraining best-practices audit (Dec 2)

Result: our pipeline follows the core practices; two high-value ones were
MISSING and are now implemented (need verification run).

## Literature checked
- "Fine-tuning RL Models is Secretly a Forgetting Mitigation Problem"
  (NetHack): BC-replay + kickstarting prevent loss of pretrained skills during
  fine-tuning; **pretrain the critic/baseline head** by freezing the rest.
- morim3 (Kaggle RL competition writeup): "We used initial imitation learning
  to establish a starting policy for self-play, PRE-TRAINED THE VALUE HEAD,
  then improved with PPO... we turn off the entropy bonus and instead tether
  the policy to the IL policy with a KL penalty — that tether is what stops
  exploration from running away."
- ANCHOR (KL-anchored offline-to-online RL) + Self-Play Anchoring (centralized
  reference model): KL against a reference/past policy stabilizes online
  fine-tuning and prevents early collapse.
- Residual Off-Policy RL / Uni-O4 / PORL: offline(BC)-pretrained base + online
  RL increase: keep demos in the buffer throughout RL (symmetric sampling),
  initialize the critic from the pretrained phase, avoid early distribution shift.

## What we already did (conforms)
| Practice | Status |
|---|---|
| Warm-start via imitation (BC on heuristic self-play) | ✅ warm_start.py |
| Pretrain the VALUE head during warm-start | ✅ BCE to terminal outcomes (added this session) |
| Small model trained long | ✅ 128d/3L/885k |
| Undiscounted 1/0 reward, GAE | ✅ ppo.py |
| Entropy + anti-extinction reg | ✅ kl-to-uniform |
| Best-response vs fixed target (M1) | ✅ heur-opp-frac=1.0 |

## What we were MISSING (now implemented, off by default)
1. **KL-to-warm-reference tether** (morim3/ANCHOR/NetHack core): a frozen copy
   of the warm-start policy is kept and the RL loss adds
   `kl_ref_coef * KL(pi_theta || pi_ref)` per minibatch, so fine-tuning can't
   destroy the base skills. `--kl-ref-coef 0.05` in headless_trainer.py.
2. **BC data kept in the online batch** (Residual Off-Policy RL): warm_start
   now persists bc_dataset.pt (pids/pcont/field/mask/actions); the trainer
   samples from it each minibatch and adds `bc_replay_coef * CE(policy, bc_act)`.
   `--bc-replay-coef 0.05`.

Both default to 0.0 (no behavior change) until verified they help.

## Proposed verification run (A/B)
- Baseline: PPO v5 (no practices) greedy = 55.5% avg vs heuristic (500+500 games).
- Treatment: warm v5b (same seed) -> PPO with --kl-ref-coef 0.05
  --bc-replay-coef 0.05 -> greedy eval, same protocol.
- Accept if treatment >= baseline (practices don't regress) AND ideally improves
  training stability (lower variance / fewer low epochs).
- If validated, bake into the big AWS run.

## AWS reality check (for the big job)
- p4d P-spot quota = **8 vCPU** (not 96). "100M games/18h on one p4d" needs a
  quota bump (CASE_OPENED, pending). With $1,300 credits:
    - feasible now: m5/m7i/c7i CPU farms (e.g. 16 vCPU instance) at headless
      255 games/s/core -> ~4k games/s on 16 cores; 50M games ~3.5h.
    - cost check at m7i.4xlarge (16 vCPU ~$1.5/h spot): ~$6-12 per large run.
  Recommend CPU farm for the big run until/unless p4d quota clears.
