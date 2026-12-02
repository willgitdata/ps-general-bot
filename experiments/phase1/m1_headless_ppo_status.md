# M1 headless PPO — honest status (Dec 2)

## What we built (the previously-missing piece)
A complete headless self-play stack on poke_engine, no Showdown server:
- `engine/game_data.py` — move attrs + type chart, from Showdown data (with poke_env's
  GenData chart so the heuristic port matches the server's exactly)
- `engine/state_bridge.py` — poke_engine.State -> PolicyValueNetwork tensors
- `engine/selfplay.py` — headless game loop + faithful SimpleHeuristicsPlayer port
  (heuristic vs random = 100%, vs self = balanced => port is sound)
- `train/warm_start.py` — BC warm-start on heuristic self-play: policy CE **+ value BCE**
- `train/headless_trainer.py` — PPO self-play, league best-response config, headless eval
- `train/headless_eval.py` — honest greedy-vs-heuristic ruler

## What did and didn't work (all measured)

| checkpoint | vs-heuristic (stochastic) | status |
|---|---|---|
| BC human replays (old) | 3–8% | dead end, mode collapse |
| warm-start BC (99.7% clone) | ~40% | strong base |
| PPO, random value head | collapsed to 8% (any batch size) | **root cause: value untrained** |
| PPO, value-pretrained warm | ~52% stochastic / ~43–55% greedy | **collapse fixed** |

Root-cause chain fixed:
1. engine UPPERCASES ids after apply -> case-normalize all lookups
2. switch encoding = bare pokemon id (not "switch X")
3. invalid species aliases (clod/garg/glowking -> clodsire/garganacl/slowkinggalar)
4. nn_policy hardcoded turn=0 while BC used real turns -> off-distribution features
5. **value head never warm-started -> PPO advantages = value noise -> collapse**
6. temperature ignored in nn_policy -> "greedy" evals were actually stochastic

## Honest verdict: M1 NOT locked
- Greedy eval (temp=0, argmax) on the converged policy: **~42% (as p1) / ~55% (as p2)**
  -> hovering AT parity with the heuristic, not reliably above 50%.
- The in-training "52%" figures were inflated by the temperature bug (untempered sampling).
- The stochastic numbers (52%) vs greedy numbers (43-55%) differ, and there is a
  side-asymmetry confound (team pool assignment favors one side) that makes the single
  "is it above 50%?" number genuinely ambiguous.

## Main remaining limitations (why we're at parity, not past it)
1. **Compute.** Jaxcalibur: ~100M self-play games. We ran ~12k (600/epoch x 22 epochs).
   Parity is what near-random-initialized PPO reaches early; breakthrough needs scale.
2. **Team pool = 4 hand-built teams.** `sample_team_pair` picks from TEAM_POOL (4 sets).
   The policy overfits these specific teams; the "win vs heuristic" is on a tiny,
   non-representative metagame. Real randbats team generation is the honest upgrade.
3. **No search at test time.** Jaxcalibur: search adds 100-150 Elo. Out of M1 scope.

## What unblocks M1 for real
- Real random-team sampler (legal randbats sets) so the eval measures actual battling.
- More self-play games (the headless stack is exactly the scaling vehicle the p4d
  purchase buys: 255 g/s/core -> ~1.5k/s on 96 vCPU).
- Optionally greedy-at-eval in the trainer so the number it reports is honest (add
  temp=0 lossless change to the eval call) — currently temp=0.3 inflates it.

## Artifacts
- Warm checkpoints: checkpoints/headless_warm_v2/best_model.pt (policy+value pretrained)
- PPO converged: checkpoints/headless_ppo_v2/latest.pt (epoch 22)
- Full history: checkpoints/headless_ppo_v2/history.json