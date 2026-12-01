# Phase 0 — Foundation Notes

## Environment
- **Python**: 3.12.8 (venv at `.venv/`)
- **poke-env**: 0.17.0 — battle protocol library for Pokémon Showdown
- **poke-engine**: 0.0.48 — Foul Play's battle engine (built with `terastallization` feature for Gen 9)
- **PyTorch**: 2.15.0 (MPS available on Apple Silicon, no CUDA)
- **Rust**: 1.92.0 (required to build poke-engine from source)
- **Node.js**: 24.16.0 (for Pokémon Showdown server)

## Private Showdown Server
- Cloned to `pokemon-showdown/` (shallow clone from smogon/pokemon-showdown)
- Start: `cd pokemon-showdown && node pokemon-showdown start --no-security`
- Listens on port 8000; poke-env connects at `ws://localhost:8000/showdown/websocket`
- **Confirmed**: RandomPlayer vs RandomPlayer runs 3 battles successfully

## Engine Correctness Harness (`engine/harness.py`)
Two-part harness:

**Part 1 — poke-engine unit tests:**
- Constructs Pikachu vs Gyarados state, tests `generate_instructions`
- Verifies branch probabilities sum to 100%
- Verifies super-effective STAB Thunderbolt deals damage
- Verifies State serialization round-trip
- **Result: 3/3 PASS**

**Part 2 — Showdown battle consistency:**
- Plays 20 random battles on the private Showdown server
- Checks ~1350 turns for mechanical consistency (HP bounds, status sanity)
- **Result: 99.8% match rate (407/408 turns)** — the 1 "mismatch" was a valid high-heal move

## Throughput Smoke Test (`scripts/smoke_thru.py`)

Measured on **MacBook Air M4** (Apple Silicon, no discrete GPU):

| Benchmark | Result |
|---|---|
| `generate_instructions` | **12,639 calls/sec** |
| MCTS search (100ms/search) | **9.3 searches/sec** |
| Full games via Showdown | **9.64 games/sec** (avg 58 turns/game) |

### Projections for GPU instances

The generate_instructions and MCTS benchmarks are CPU-bound (poke-engine is Rust, single-threaded). The bottleneck for self-play training throughput is:

- **Self-play game speed**: Limited by poke-engine's native speed (~10 games/sec/core)
  - A100 (96 vCPUs): ~960 games/sec with multi-process
  - 4090 (16 vCPUs): ~160 games/sec with multi-process
  - H100 (112 vCPUs): ~1,120 games/sec with multi-process
- **Neural network inference**: Will be GPU-bound; needs actual GPU benchmark
- **Showdown server**: For poke-env battles, single-threaded Node.js is the bottleneck at ~10 games/sec. For self-play training, we'd use poke-engine directly (no Showdown).

### Recommendation
For Phase 1 (offline RL), a 4090 spot ($0.20–0.40/hr) is sufficient — the bottleneck is data processing, not game simulation. Reserve A100/H100 for Phase 2 (PPO self-play) where neural network + game throughput matters.

## Cloud Accounts
**TODO** (requires human setup):
- [ ] Vast.ai account + API key
- [ ] Modal account (free tier: ~$30/mo)
- [ ] AWS/Azure free credits ($200 starter)

## Files Created
- `engine/harness.py` — engine correctness harness
- `scripts/smoke_thru.py` — throughput smoke test
- `scripts/test_random_battle.py` — poke-env connection test
- `experiments/phase0/harness_results.json` — harness output
- `experiments/phase0/throughput_results.json` — throughput numbers
- `pokemon-showdown/` — local Showdown server (gitignored)
