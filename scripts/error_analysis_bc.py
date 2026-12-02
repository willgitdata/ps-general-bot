"""ERROR ANALYSIS: why does BC plateau at ~82% on real teams (vs 99.7% on pool)?

The hypothesis: the 82% ceiling is a representation/feature gap, not a capacity
issue — and if the NN can't represent the heuristic's decisions, PPO can never
beat it. Diagnose by confusion per action-type and per move-attribute feature:

  1. Confusion matrix by action class (move[0-3] / tera[4-7] / switch[8-12])
     - if errors concentrate on switches -> the featurizer's team-slot/order
       doesn't tell the net WHICH switch is which.
     - if concentrate on tera -> tera state not represented.
  2. Feature-importance proxy: prediction accuracy vs a handful of analytic
     features the heuristic actually uses (type matchup, stat ratio).
  3. Gather misclassified samples and dump the state to eyeball what's missing.
"""
import sys
sys.path.insert(0, ".")
import torch
from collections import Counter

from engine.selfplay import heuristic_policy, play_game
from engine.teams import sample_team_pair
from engine.wrapper import build_state
from engine.state_bridge import build_featurizer
from model.network import PolicyValueNetwork
from model.vocab import VocabSet
from train.headless_trainer import records_to_batch_dict  # noqa


def collect(n_games, seed=0):
    """Replay heuristic self-play, collect (feat, action) per decision step."""
    from engine.selfplay import (active_mon, game_over, _sample_branch,
                                 force_switch_move, heuristic_action)
    from engine.wrapper import result_branches, apply_branch
    fz = build_featurizer(VocabSet.build(gen=9))
    feats, acts = [], []
    for g in range(n_games):
        t1, t2 = sample_team_pair(seed * 100000 + g)
        state = build_state(t1, t2)
        for turn in range(200):
            over = game_over(state)
            if over is not None:
                break
            s1a, s2a = active_mon(state.side_one), active_mon(state.side_two)
            m1 = heuristic_action(state, 1) if s1a.hp > 0 else force_switch_move(state, 1)
            m2 = heuristic_action(state, 2) if s2a.hp > 0 else force_switch_move(state, 2)
            if not m1 or not m2:
                break
            for side, mv in ((1, m1), (2, m2)):
                f = fz.featurize(state, side, turn=turn)
                a = _move_to_action(fz, state, side, mv)
                if a is not None:
                    feats.append(f); acts.append(a)
            try:
                branches = result_branches(state, m1, m2)
            except ValueError:
                break
            state = apply_branch(state, _sample_branch(branches))
    return feats, acts


def _move_to_action(fz, state, side, move_str):
    for a in range(13):
        if fz.action_to_move_string(state, side, a) == move_str:
            return a
    return None


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--games", type=int, default=200)
    args = ap.parse_args()

    device = torch.device("cpu")
    vocabs = VocabSet.build(gen=9)
    fz = build_featurizer(vocabs)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = PolicyValueNetwork(
        species_vocab_size=len(vocabs.species), move_vocab_size=len(vocabs.moves),
        ability_vocab_size=len(vocabs.abilities), item_vocab_size=len(vocabs.items),
        embed_dim=ck["config"].get("embed_dim", 48),
        pokemon_dim=ck["config"].get("d_model", 128),
        n_layers=ck["config"].get("n_layers", 3)).to(device)
    model.load_state_dict(ck["model"]); model.eval()

    feats, acts = collect(args.games, seed=77)
    print(f"collected {len(acts)} decisions from {args.games} games")

    # ---- confusion by action class ----
    cls = {"move": range(4), "tera": range(4, 8), "switch": range(8, 13)}
    conf = {c: Counter() for c in cls}
    total = {c: Counter() for c in cls}
    preds = []
    B = 256
    for i in range(0, len(feats), B):
        fb = feats[i:i+B]
        pids = torch.stack([f["pokemon_ids"] for f in fb])
        pc = torch.stack([f["pokemon_cont"] for f in fb])
        fl = torch.stack([f["field"] for f in fb])
        am = torch.stack([f["action_mask"] for f in fb])
        ac = torch.tensor(acts[i:i+B], dtype=torch.long)
        with torch.no_grad():
            out = model(pids, pc, fl, am)
            pr = out.policy_logits.argmax(1)
        preds.extend(pr.tolist())
        for j, (true, pred) in enumerate(zip(ac.tolist(), pr.tolist())):
            for name, rng in cls.items():
                if true in rng:
                    total[name]["n"] += 1
                    conf[name]["correct"] += 1 if pred == true else 0
                    # what did it predict instead?
                    if pred != true:
                        conf[name][f"pred-{pred}"] += 1
    print("\n== accuracy by action class ==")
    for name in cls:
        n = total[name]["n"]
        corr = conf[name]["correct"]
        acc = corr / max(n, 1)
        print(f"  {name:7s} n={n:6d} acc={acc:.3f}  wrong-dist: {dict(conf[name]-Counter({'correct':corr}))}")
    overall = sum(corr for name in cls for corr in [conf[name]["correct"]]) / len(acts)
    print(f"  overall acc = {overall:.3f}")
    # per-exact-action
    print("\n== accuracy by exact action idx ==")
    from collections import defaultdict
    stat = defaultdict(lambda: [0, 0])
    for t, p in zip(acts, preds):
        stat[t][0] += 1; stat[t][1] += 1 if t == p else 0
    for a in range(13):
        n, c = stat[a]
        if n:
            bar = "#" * int(40 * c / n)
            print(f"  a={a:2d} n={n:5d} acc={c/max(n,1):.3f} {bar}")


if __name__ == "__main__":
    main()