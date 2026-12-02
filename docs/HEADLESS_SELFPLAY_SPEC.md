# M1 headless self-play: build spec (Dec 2)

Goal: a *training* loop that runs entirely on poke_engine (no Showdown server,
no hang, ~255 g/s/core ceiling) feeding the existing Jaxcalibur-recipe PPO
trainer, so we can finally get a clean "does RL beat the heuristic" M1 signal.

## Why this is the right move (grounding)

- Jaxcalibur: "The bottleneck in reinforcement learning is often the environment
  ... I reimplemented battling in JAX so games can run fast on a GPU." We have
  poke-engine (Rust), the same idea on CPU; the bench measured **255.9 g/s/core
  headless** (skill: measure HEADLESS, never through the server).
- Jaxcalibur: "I do not use search during self-play. Training only the base
  policy is much faster, and search appears to be less valuable for Pokémon."
  -> M1 needs ONLY the base policy trainer; pUCT is a later phase.
- Jaxcalibur: "smaller networks trained for longer outperformed larger" -> keep
  small model, long games budget.
- Jaxcalibur recipe that our ppo.py ALREADY implements: PPO + GAE, undiscounted
  1/0 reward, entropy bonus, KL-to-uniform zero-avoiding term, value head,
  opponent-action head, opponent-tera head. -> The ONLY missing piece is the
  game loop feeding it. Do not touch the trainer; build the collector.
- Skill lessons driving the design:
  - Move metadata (BP/type/category/acc/priority) is NOT on engine Move
    (only id/pp/disabled) -> backfill from repo's pokemon-showdown/dist/data/moves.js.
  - Switch encoding = bare lowercase pokemon id (verified on 0.0.48).
  - State has no turn counter / winner field -> track ourselves; winner =
    all-fainted on one side.
  - active_index is a STRING ('0'), per-pokemon boosts live on Side
    (side.attack_boost etc), HP is read-only (engine-managed).

## Files to build

1. `engine/game_data.py` — build-time parse of pokemon-showdown/dist/data/moves.js
   (and if needed pokedex.js) into {move_id: {bp, type, category, accuracy,
   priority}} + type-name -> index using data/vocabs/types.json. Cached to
   `data/cache/move_attrs.json`.
2. `engine/selfplay.py` — the headless game loop:
   - `RandomTeamSampler`: sample 6 legal mons per side from real randbats data.
     - Source of legal sets: `pokemon-showdown/dist/data/random-teams.js` is the
       real randbats generator; simpler fallback: hand-built pool (like
       bench_e2e_selfplay) rotated/shuffled, later upgraded to server-generated
       teams (one-time cache). REAL sets are Phase-2 polish; M1 needs *legal
       and varied* teams now.
     - Validate moves pass `generate_instructions` (no crash) -> if a move
       errors, drop it.
   - `play_game(model, featurizer, team_sampler, ...) -> GameRecord`:
     loop turns: featurize engine State (bridge below) for our side,
     policy forward (sample softmax temp), pick opponent move (same policy or
     heuristic), `generate_instructions`, choose branch by percentage (weighted
     random), `apply_branch`, detect winner, cap turns (e.g. 100) on no-winner.
   - Rewards: 1/0 undiscounted; aux targets: opponent's action id, opp tera.
3. `engine/state_bridge.py` — poke_engine.State -> the SAME tensor layout the
   PolicyValueNetwork expects (model/features.py semantics):
   - slots [2,6]: active = slot 0 (engine side.active_index), bench = rest.
   - ids [2,6,7]: species/ability/item/moves via our vocabs (verified matching).
   - cont [2,6,173]: hp frac, status, types, stats, boosts (from Side fields),
     tera, flags (active/terastallized/fainted/revealed), move attrs via
     game_data backfill.
   - field [73]: weather/terrain/trick_room/side-conditions/turn.
   - action_mask [13]: 4 moves (+4 tera if not terastallized) + 5 switches
     (bench alive). NOTE: features.py NUM_ACTIONS=13 (5 switches) — the PPO
     network uses 13; keep consistent THERE, not the 12-action BC path.
4. `train/headless_trainer.py` — orchestrate:
   - epoch: play N headless games (self-play or vs heuristic) -> GameRecords
   - reuse `records_to_batch` (rollout.py) + `PPOTrainer` (ppo.py) as-is
   - checkpoint every K epochs; every K epochs run the REAL server-heuristic
     eval (evaluate.py) as the honest M1 ruler (24-40 battles).
   - log per-epoch: self-play win-rate, steps, loss metrics, elapsed.

## M1 gate (unchanged, honest)
Beat SimpleHeuristicsPlayer on the private server (>=50% over 40+ games).

## Explicit non-goals for now
- pUCT/search (Phase 3; Jaxcalibur: base policy is the strength)
- Real randbats set generation (legal+varied is enough; upgrade later)
- Distributed/parallel engine (later; single-core loop first to prove learning)
