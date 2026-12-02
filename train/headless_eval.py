"""Headless eval: warm-started policy vs SimpleHeuristicsPlayer port.

M1 gate check without any server. Run with --ckpt <warm model>.
"""
from __future__ import annotations

import argparse
import torch

from engine.selfplay import heuristic_policy, nn_policy, play_game
from engine.state_bridge import build_featurizer
from engine.wrapper import build_state
from model.network import PolicyValueNetwork
from model.vocab import VocabSet
from train.headless_trainer import sample_team_pair


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--temperature", type=float, default=0.3)
    args = ap.parse_args()

    device = torch.device(args.device)
    vocabs = VocabSet.build(gen=9)
    featurizer = build_featurizer(vocabs)

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = PolicyValueNetwork(
        species_vocab_size=len(vocabs.species),
        move_vocab_size=len(vocabs.moves),
        ability_vocab_size=len(vocabs.abilities),
        item_vocab_size=len(vocabs.items),
        embed_dim=ck["config"].get("embed_dim", 48),
        pokemon_dim=ck["config"].get("d_model", 128),
        n_layers=ck["config"].get("n_layers", 3),
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    n_params = model.count_parameters()
    print(f"loaded {args.ckpt}: {n_params:,} params, BC acc {ck.get('bc_acc', '?')}")

    pnn = nn_policy(model, featurizer, device, temperature=args.temperature)
    pheur = heuristic_policy()

    for label, p1, p2 in [
        ("NN vs HEUR (p1)", pnn, pheur),
        ("HEUR vs NN (p2 is NN)", pheur, pnn),
    ]:
        wins = 0
        turns = 0
        for g in range(args.games):
            team1, team2 = sample_team_pair(100000 + g)
            state = build_state(team1, team2)
            rec = play_game(state, p1, p2, collect_from_p1=True,
                            tag=f"{label}-{g}", max_turns=200, record_steps=False)
            wins += 1 if rec.won else 0
            turns += rec.n_turns
        wr = wins / args.games
        print(f"{label}: {wins}/{args.games} ({100*wr:.0f}%) avg {turns/args.games:.0f} turns")


if __name__ == "__main__":
    main()
