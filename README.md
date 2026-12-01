# Tyramitar — Pokémon Showdown Battle Bot

**Codename: Tyramitar.** The project, model, and (eventually) the Showdown
ladder username use this name — the pseudo-legendary that sets the field and
holds ground (or, name-flavored: the tyrant of the ladder).

Goal: build a **generally stronger** Gen 9 Random Battles bot than Jaxcalibur
(reference: peak 2557 Elo / 95.3 GXE, #1 on the ladder Aug 2025).

Jaxcalibur's recipe: 8.5M-param transformer, PPO+GAE self-play (~100M games, 1
week / 1 H100), no search in training, test-time pUCT search. Our edge is not
more brute force — it's a better base policy via a warm-start from offline data
+ league self-play + a principled belief/Nash search.

Primary constraint: **first trained model within ~1 month.** That drives an
incremental, milestone-gated build — the first model is a real, trainable
offline-RL base policy tuned and benchmarked, NOT the final scaled monster.

## Repository layout

```
data/         datasets (human replays, Foul Play self-play dumps, tokenized cache)
engine/       battle engine + correctness harness (JAX reimplementation, or open-engine wrapper)
model/        network architecture + multi-head transformer
train/        offline-RL warm start + PPO/league self-play training
search/       test-time pUCT / regret-matching belief search
eval/         private ladder, head-to-head vs Foul Play, benchmark harness
scripts/      data pipeline, runner, eval entrypoints
experiments/  config + logs per run, grid runs
docs/         this plan + phase milestones
```

## Stack (all free/open source)

- `poke-env` + `poke-engine` (Foul Play's engine) for engine parity + connection
- JAX engine reimplementation for GPU-vectorized self-play throughput
- Metamon offline human-replay dataset (free, decade of Showdown battles)
- pkmn.ai ecosystem references, Foul Play (GPL-3.0) as benchmark opponent
- Compute: Modal/Together starter credits + Vast.ai spot (A100/4090), H100 later

See `docs/PLAN.md` for the phased plan and milestone gates.
