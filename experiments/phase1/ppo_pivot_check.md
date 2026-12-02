# M1 pivot check: self-play PPO (Dec 2) — server-bound trainer hangs

**Status: mechanical PPO works; M1 still unanswered; server-bound loop is confirmed
unusable for iteration.**

## What ran
`python -m train.main --epochs 15 --games-per-epoch 120 --server ws://localhost:8000`
- Epoch 0 COMPLETED: 120 games, 5,645 steps, avg 42 turns, **win_rate 0.433**,
  90s/epoch (self-play ×/÷).
- Checkpoint saved (phase2/best_model.pt, epoch 1 present in training_state).
- **Hung on epoch 1**: sampler shows main thread blocked in `kevent` (asyncio
  websocket wait) — never completed a second epoch in 8+ min.

## Honest read
1. **The 43.3% win_rate is NOT the M1 signal.** League config = 60% self-play /
   30% past checkpoint / 10% heuristic. 90% of games are model-vs-model, so ~43%
   is the expected random-mirror rate, not "beats heuristic." It measures the
   machinery, not the goal.
2. **The server-bound trainer hangs.** poke-env + Node websocket can deadlock on
   concurrent battles. This makes it unusable for quick iteration, and it confirms
   the earlier finding: the training loop is NOT the headless engine, so even the
   cost model doesn't hold for real training runs.
3. **BC remains the only measured answer to date: 3-8% vs heuristic.** Self-play
   PPO is *unvalidated*, not validated — it ran one epoch and broke.

## What this means
- The **next required engineering step** is the headless self-play collector
  (engine/wrapper.py → PPO), which (a) won't hang, (b) runs at ~256 g/s/core not
  ~2.5, (c) is the only version whose cost numbers hold. Until it exists, every
  self-play experiment is uninterpretable and every server run risks hanging.
- After that: small PPO vs heuristic to answer "does RL beat BC at all" (M1), then
  decide scale.

## Benchmarks (all measured to date, for the record)
| Approach | vs heuristic | Verdict |
|---|---|---|
| BC small (2.3M) | 5% | mode collapse |
| BC big (7.4M, 85k data) | 8% | plateau |
| BC class-weighted | 8% (logits fixed: -61→-19.6, hit 62%) | mechanism ok, policy weak |
| Self-play PPO (1 epoch) | ? (hung) | **unvalidated — trainer hangs** |
