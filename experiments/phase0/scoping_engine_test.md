# Post-Phase-0 engine testing & scoping notes

What we tested *beyond* the Phase 0 harness (which only verified static
`generate_instructions` + server battles via poke-env):

## Results

1. **Headless battle stepping works** (`scripts/test_headless_step.py`, PASS).
   `poke_engine.State` can be constructed fully offline, then driven through
   `generate_instructions(state, m1, m2)` -> `State.apply_instructions(state, si)`
   -> next State, loop until a winner. This is the exact primitive self-play
   needs and was NOT covered by the Phase 0 harness.
   - Verified on a Pikachu vs Gyarados matchup: super-effective Thunderbolt
     dropped Gyarados 150->28; Waterfall KO'd Pikachu. Correct mechanics.
2. **Real Gen 9 data is built into poke-engine** (~2MB pkg). `Pokemon(id="ironvaliant",
   moves=[Move(id="moonblast")])` constructs fine — no external Showdown data
   files required to build states.
3. **Revised API shape** (poke-engine 0.0.48):
   - `generate_instructions(state, side_one_move, side_two_move)` -> iterator of
     `StateInstructions` with `.instruction_list`, `.percentage` (sums to 100).
   - `State.apply_instructions(state, StateInstructions)` -> new State. NOTE it
     takes a `StateInstructions` object, NOT a raw list (took some probing).
   - `calculate_damage(state, m1, m2, side_one_moves_first)`.
   - `monte_carlo_tree_search(state, duration_ms, iterations, threads)` -> MctsResult.
   - **No headless `mcts`-as-training** — the training lane must sample from
     `generate_instructions` (or build MCTS on top) ourselves.

## Improvement surface (gaps to close for self-play)

1. **Need a policy->move encoder for both sides** — our engine considers a
   player's move a plain string id; we need the transformer's action encoding
   to map 1:1 onto these.
2. **`apply_instructions` API is error-prone** (silent type confusion between
   list vs StateInstructions) — wrap it behind a small typed helper before the
   training loop depends on it.
3. **No built-in state-vector input** for the neural net — we must write the
   tokenizer from the `State`/`Pokemon` object graph (battlefield/active/move/
   team/matchup tokens per Jaxcalibur's design). The engine gives us the fields;
   the embedding layer is ours.
4. **Heuristic `simple_policy` is intentionally naive** — only proof-of-life;
   Phase 1 replaces it with the offline-trained policy.
5. **Team/random-battle generation** — `build_state` here is hand-built; self-play
   needs a random-team sampler (RandBats) to produce training games.
6. **Throughput**: single-state stepping is fast (12.6k gen-instructions/sec on
   M4) but the loop is Python-bound; for Phase 2, a vectorized/JAX engine is
   still the eventual answer (Jaxcalibur's moat). Start CPU-loop for correctness.

## Files

- `scripts/test_headless_step.py` — PASS, offline battle-stepping proof.
- `scripts/test_damage_parity.py` — WIP placeholder, superseded by headless test.
- `engine/harness.py` — Phase 0 harness (server+static checks), still valid.
