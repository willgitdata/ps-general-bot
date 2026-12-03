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

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    # warm-start checkpoints and per-epoch saves lack "config"; infer arch
    # from the state_dict like headless_trainer does.
    cfgd = ck.get("config", {}) if isinstance(ck, dict) else {}
    if not cfgd and isinstance(ck, dict) and "model" in ck:
        import re as _re
        _sd = ck["model"]
        _layer_ids = sorted({int(_re.match(
            r"transformer\.layers\.(\d+)\.self_attn\.in_proj_weight", k).group(1))
            for k in _sd if _re.match(
            r"transformer\.layers\.(\d+)\.self_attn\.in_proj_weight", k)})
        if _layer_ids:
            cfgd["n_layers"] = _layer_ids[-1] + 1
        if "transformer.layers.0.self_attn.in_proj_weight" in _sd:
            cfgd["d_model"] = _sd["transformer.layers.0.self_attn.in_proj_weight"].shape[0] // 3
            cfgd["embed_dim"] = ck["model"]["embedding.embed.weight"].shape[1] \
                if "embedding.embed.weight" in ck["model"] else 48
    if cfgd.get("temporal"):
        from model.network import TemporalPolicyValueNetwork
        model = TemporalPolicyValueNetwork(
            species_vocab_size=len(vocabs.species),
            move_vocab_size=len(vocabs.moves),
            ability_vocab_size=len(vocabs.abilities),
            item_vocab_size=len(vocabs.items),
            embed_dim=cfgd.get("embed_dim", 48),
            pokemon_dim=cfgd.get("d_model", 192),
            n_layers=cfgd.get("n_layers", 4),
            temp_dim=cfgd.get("temp_dim", 320),
            temp_layers=cfgd.get("temp_layers", 6),
            context_len=cfgd.get("context_len", 48),
            twohot_value_bins=cfgd.get("twohot_bins", 0),
        ).to(device)
    else:
        model = PolicyValueNetwork(
            species_vocab_size=len(vocabs.species),
            move_vocab_size=len(vocabs.moves),
            ability_vocab_size=len(vocabs.abilities),
            item_vocab_size=len(vocabs.items),
            embed_dim=cfgd.get("embed_dim", 48),
            pokemon_dim=cfgd.get("d_model", 128),
            n_layers=cfgd.get("n_layers", 3),
        ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    n_params = model.count_parameters()
    print(f"loaded {args.ckpt}: {n_params:,} params, BC acc {ck.get('bc_acc', '?')}")

    pnn = nn_policy(model, featurizer, device, temperature=args.temperature,
                    temporal=bool(cfgd.get("temporal")),
                    context_len=cfgd.get("context_len", 48))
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
