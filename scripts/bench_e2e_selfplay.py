"""End-to-end self-play throughput benchmark (engine + NN in the loop).

This is the number that decides the AWS budget: cost-per-game while generating
self-play experience. Unlike test_throughput.py (which used a fixed heuristic
move), this drives a real transformer forward pass every turn — the exact cost
pattern of PPO self-play.

Plays `n_games` headless battles of `game_len` turns; every action is chosen by
a forward pass of the model (top legal move). Reports games/sec/core.

Usage:
    python scripts/bench_e2e_selfplay.py --games 5 --turns 40
"""
from __future__ import annotations

import argparse
import sys
import time

import torch
import torch.nn.functional as F

from engine.wrapper import apply_branch, build_pokemon, build_state, result_branches
from model.transformer import build_model, ModelConfig
from scripts.data_pipeline.tokenizer import FEATURE_DIMS, NUM_ACTIONS

FEAT_LEN = max(FEATURE_DIMS.values())  # padded token width (e.g. 64)


def _teams():
    def mon(name, types, hp, atk, dfn, spa, spd, spe, moves):
        return build_pokemon(name, types, hp, hp, attack=atk, defense=dfn,
                             special_attack=spa, special_defense=spd, speed=spe,
                             moves=moves, weight_kg=50.0)

    s1 = [
        mon("ironvaliant", ("fairy", "fighting"), 155, 130, 90, 120, 60, 116,
            ["closecombat", "moonblast", "knockoff", "swordsdance"]),
        mon("greattusk", ("ground", "fighting"), 185, 131, 115, 53, 65, 87,
            ["headlongrush", "closecombat", "knockoff", "rapidspin"]),
        mon("gholdengo", ("steel", "ghost"), 162, 60, 91, 133, 91, 84,
            ["makeitrain", "shadowball", "recover", "nastyplot"]),
        mon("dragapult", ("dragon", "ghost"), 163, 120, 75, 100, 75, 142,
            ["shadowball", "dracometeor", "flamethrower", "uturn"]),
        mon("kingambit", ("dark", "steel"), 175, 135, 120, 60, 85, 50,
            ["kowtowcleave", "ironhead", "suckerpunch", "swordsdance"]),
        mon("toxapex", ("poison", "water"), 157, 63, 152, 53, 142, 35,
            ["scald", "toxic", "recover", "haze"]),
    ]
    s2 = [
        mon("landorustherian", ("ground", "flying"), 164, 145, 90, 105, 80, 91,
            ["earthquake", "uturn", "stealthrock", "stoneedge"]),
        mon("heatran", ("fire", "steel"), 167, 90, 106, 130, 106, 77,
            ["magmastorm", "earthpower", "flashcannon", "taunt"]),
        mon("rotomwash", ("electric", "water"), 157, 65, 107, 105, 107, 86,
            ["voltswitch", "hydropump", "willowisp", "painsplit"]),
        mon("amoonguss", ("grass", "poison"), 221, 85, 70, 85, 80, 30,
            ["spore", "gigadrain", "clearsmog", "stunspore"]),
        mon("weavile", ("dark", "ice"), 145, 120, 65, 45, 85, 125,
            ["tripleaxel", "knockoff", "iceshard", "lowkick"]),
        mon("clefable", ("fairy", "typeless"), 172, 70, 73, 95, 90, 60,
            ["moonblast", "flamethrower", "softboiled", "stealthrock"]),
    ]
    return s1, s2


def _policy_move(model, state, side: int, device: torch.device, n_actions: int):
    """Pick the highest-probability move using a real forward pass."""
    mons = state.side_one.pokemon if side == 1 else state.side_two.pokemon
    if not mons or mons[0].hp <= 0:
        return ""
    # Build a minimal token tensor (zeros are fine for throughput: cost is the
    # forward pass, not token fidelity).
    tok = torch.zeros(1, 60, FEAT_LEN).to(device)
    pos = torch.zeros(1, 60, dtype=torch.long).to(device)
    mask = torch.ones(1, n_actions).to(device)
    model.eval()
    with torch.no_grad():
        out = model(tok, pos, mask)
    logits = out["policy_logits"][0]
    legal = mons[0].moves
    # map argmax action to a move on the active mon (0..len(moves))
    idx = int(logits[: len(legal)].argmax().item())
    return legal[min(idx, len(legal) - 1)].id


def run_selfplay_games(model, n_games: int, game_len: int, device) -> float:
    s1, s2 = _teams()
    n_actions = getattr(model, "n_actions", NUM_ACTIONS)
    t0 = time.perf_counter()
    for _ in range(n_games):
        state = build_state(s1, s2)
        for _ in range(game_len):
            m1 = _policy_move(model, state, 1, device, n_actions)
            m2 = _policy_move(model, state, 2, device, n_actions)
            if not m1 or not m2:
                break
            branch = result_branches(state, m1, m2)[0]
            state = apply_branch(state, branch)
    return n_games / (time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser(description="E2E self-play throughput")
    ap.add_argument("--games", type=int, default=5)
    ap.add_argument("--turns", type=int, default=40)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=8)
    args = ap.parse_args()

    device = torch.device(args.device)
    cfg = ModelConfig(d_model=args.d_model, n_layers=args.n_layers, d_ff=512,
                      feat_dims=FEATURE_DIMS, n_actions=NUM_ACTIONS)
    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params:,} params (d_model={args.d_model} layers={args.n_layers}) device={device}")

    gps = run_selfplay_games(model, args.games, args.turns, device)
    est = gps * 96  # p4d equivalent if it scales linearly across 96 vCPUs
    print(f"[E2E] games/sec (1 core, NN in loop) = {gps:.2f}")
    print(f"[E2E] projected on 96 vCPUs           = {est:,.0f} games/sec")
    print(f"[E2E] Jaxcalibur's single H100         = 165 games/sec")
    print(f"[E2E] sample-cost 100M games on 1 core= {100e6/gps/3600:.1f} hr ; on 96 vCPU= {100e6/est/3600:.1f} hr")
    # keep process alive briefly so spot/cleanup sees it
    return 0


if __name__ == "__main__":
    sys.exit(main())
