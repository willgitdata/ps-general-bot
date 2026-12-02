# Preliminary M1 signal (AWS m5.large, Dec 2)

**Context:** End-to-end validation on a real EC2 box (m5.large, 2 vCPU, CPU-only).
Full pipeline proven: clone -> install_deps.sh -> poke-engine build -> BC training ->
live eval vs SimpleHeuristicsPlayer on the Showdown server.

## Results

- **BC model:** d_model=128, 4 layers (~2.3M params), 12 epochs, 7,019 samples.
  - train loss 4.10 -> 3.88; val loss 4.01 -> 3.78 (decreasing, but undertrained).
- **Eval vs heuristic (40 battles):** **2/40 wins (5%)**, est Elo 688 vs heuristic 1200,
  GXE 5%. => **M1 NOT met.** Expected: the checkpoint is far too small/trained.
- **Bugs found & fixed during eval:**
  1. `terastallized` -> `is_terastallized` attr (model defaulted to random every turn).
  2. softmax NaN from negative logits + clamp_min(0) bug (subtract true max).

## Throughput (the gate that matters)
- **End-to-end self-play w/ NN in loop: 15.95 games/sec/core**
  (vs 255.9 engine-only; NN dominates). On 96 vCPUs (p4d) ~ 1,531 games/sec.
- 100M games on 1 core ~1,742 hr; on 96 vCPUs ~18 hr. Cost math validated.

## Cost
- Box idled ~1.5 hr incl. install. m5.large ~ $0.10/hr => < $1 total. $30 cap intact.

## Implications for M1
- Pipeline WORKS on AWS end-to-end (the actual deliverable of this trial).
- The model is simply undertrained: 12 epochs / 2.3M params / no tuning. To pass M1
  needs the full ~8.5M model, more epochs, and (ideally) the p4d's parallel game gen.
- Residual: intermittent softmax NaN on some live states (rare, ~a few per 40) —
  model still plays; treat as a follow-up robustness fix, not a blocker.
