# Testing & guardrails

Failure history that this suite exists to prevent, and how to use it.

## Run the tests

```bash
# fast correctness tests (no server, no GPU) — default
.venv/bin/python -m pytest -v

# slow benchmarks (the real numbers we make AWS decisions on)
.venv/bin/python -m pytest -v --runslow
```

## What the suite protects

| Test | File | Guards against |
|---|---|---|
| branch probabilities sum to 100 | `test_engine_core.py` | rooting a search tree on broken outcome dists |
| `apply_instructions` advances state | `test_engine_core.py` | the API trap (list vs `StateInstructions`) |
| super-effective STAB damage | `test_engine_core.py` | silently-wrong damage model in the game-loop |
| real Gen 9 species/moves resolve | `test_engine_core.py` | engine breaking on real data |
| full headless battle completes | `test_engine_core.py` | self-play loop never terminating |
| headless games/sec/core (slow) | `test_throughput.py` | budgeting the AWS run on a bogus throughput number |
| `--runslow` gating | `pytest.ini` + `conftest.py` | long benches running in routine CI |

## Rules (learned from failures this session)

1. **Measure engine throughput HEADLESS, never through the Showdown server.**
   The server is single-threaded Node and caps at ~10 games/sec — that figure is
   the *server's* bottleneck, not the engine's. True headless (Rust engine,
   in-process) measured **255.9 games/sec/core** (Dec 1). Always use the slow
   throughput test, not `smoke_thru.py`'s server bound, to size compute.
2. **Use `engine/wrapper.py` for all poke-engine calls.** The bindings are
   version-fragile (`apply_instructions` takes a `StateInstructions` object, not
   a list; `.stop()` was removed in poke-env 0.17). The wrapper is the single
   seam; callers never fight the raw API.
3. **Don't hardcode a server port.** Use a free-port probe or the shared
   `server_config` helper; multiple servers on 8000 caused `EADDRINUSE` crashes.
4. **Background long jobs with `terminal(background=true)`, never shell `&` or
   `nohup`** (Hermes rejects those and can't track them).
5. **Give every run a timeout** (`pytest.ini` sets 120s; thread-based so a Rust
   call can't hang the suite forever).
6. **Watch for the model-size trap**: Jaxcalibur's own write-up says smaller-train-
   longer beats bigger-train-shorter. Prefer more games over a wider net.

## Decision gate (from PLAN v2)

Before spending any AWS credit: `--runslow` throughput test must clear the
per-core floor (it does: 255.9 > 1.0), and ideally re-measure at many-process
scale on the target node on a scratch config. See `docs/PLAN_v2_budget.md`.
