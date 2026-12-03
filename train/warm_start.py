"""Warm-start: behavior-clone the headless SimpleHeuristicsPlayer into the
policy network, then save a checkpoint for PPO self-play to continue from.

Why (grounded in the plan + skill):
- Random-init self-play RL stalls: games drag to the turn cap with a ~50%
  mirror win rate and no real signal (measured: 15 epochs, heur 5-23%).
- Jaxcalibur's recipe + bitter-lesson plan: bootstrap from a strong-enough
  base policy, then let self-play refine. The ported heuristic is our teacher
  — it beats random 100% headless, so imitating it gives PPO a policy that
  already plays plausible battles (decisive games, real reward signal).
- This is the IL step of "IL -> PPO" our architecture always assumed; the
  earlier attempt used human replays (which were imbalanced/noisy). The
  heuristic's own self-play is balanced by construction.

Generates games headless at ~15+/s/core, extracts (state-features, action)
supervision for both sides, trains cross-entropy on the policy head only.
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from engine.selfplay import heuristic_policy, play_game  # noqa: F401  (doc)
from engine.state_bridge import build_featurizer
from engine.wrapper import build_state
from model.features import NUM_ACTIONS
from model.network import PolicyValueNetwork
from model.vocab import VocabSet
from train.headless_trainer import sample_team_pair

logger = logging.getLogger(__name__)


def collect_heuristic_games(
    n_games: int, seed: int = 0
) -> tuple[list, list, list]:
    """Play n_games heuristic-vs-heuristic headless; return (features_list,
    actions_list, values_list). Features/actions from BOTH sides (so the policy
    learns to be the heuristic from either side); value targets = the terminal
    win outcome of each side's own perspective (1.0 if that side won, else 0.0),
    so the warm-start also bootstraps the VALUE head that PPO needs — a random
    value prior is why self-play PPO destroyed the warm policy."""
    from engine.selfplay import active_mon, game_over, _sample_branch
    from engine.selfplay import force_switch_move, heuristic_action
    from engine.wrapper import result_branches, apply_branch
    from model.vocab import VocabSet
    from engine.state_bridge import build_featurizer

    fz = build_featurizer(VocabSet.build(gen=9))
    out_feats, out_acts, out_vals = [], [], []
    for g in range(n_games):
        team1, team2 = sample_team_pair(seed * 100000 + g)
        state = build_state(team1, team2)
        # stash (feat, action, side) per decision so value can be tagged after
        game_samples = []  # (feat, action, side)
        for turn in range(200):
            over = game_over(state)
            if over is not None:
                break
            s1a, s2a = active_mon(state.side_one), active_mon(state.side_two)
            m1 = heuristic_action(state, 1) if s1a.hp > 0 else force_switch_move(state, 1)
            m2 = heuristic_action(state, 2) if s2a.hp > 0 else force_switch_move(state, 2)
            if not m1 or not m2:
                break
            for side, move in ((1, m1), (2, m2)):
                f = fz.featurize(state, side, turn=turn)
                a = move_str_to_action(fz, state, side, move)
                if a is not None:
                    game_samples.append((f, a, side))
            try:
                branches = result_branches(state, m1, m2)
            except ValueError:
                break
            state = apply_branch(state, _sample_branch(branches))
        # Determine outcome: 1 = side_one won, 2 = side_two won, 0 = draw
        over = game_over(state)
        if over is None:
            # hit turn cap or broken mid-game
            s1_alive = any(m.hp > 0 for m in state.side_one.pokemon)
            s2_alive = any(m.hp > 0 for m in state.side_two.pokemon)
            over = 1 if (s1_alive and not s2_alive) else 2 if (s2_alive and not s1_alive) else 0
        for f, a, side in game_samples:
            out_feats.append(f)
            out_acts.append(a)
            out_vals.append(1.0 if (side == 1 and over == 1) or (side == 2 and over == 2) else 0.0)
    return out_feats, out_acts, out_vals


def move_str_to_action(fz, state, side, move_str: str):
    """Map a move-string (id or switch id) back to the action index the
    featurizer's action_to_move_string would produce, by scanning legal
    actions for the one matching the string."""
    s1a_idx = None
    # Try all actions; first whose engine string == move_str wins.
    side_obj = state.side_one if side == 1 else state.side_two
    act_idx = int(side_obj.active_index)
    # legal candidates: moves 0..3, switches 8..12
    moves = []
    active = side_obj.pokemon[act_idx]
    for a in range(NUM_ACTIONS):
        s = fz.action_to_move_string(state, side, a)
        if s and s == move_str:
            return a
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc-games", type=int, default=2000,
                    help="heuristic self-play games to imitate")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--embed-dim", type=int, default=48)
    ap.add_argument("--out-ckpt", default="checkpoints/headless_warm/best_model.pt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps-per-epoch", type=int, default=4000)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    device = torch.device(args.device)
    Path(args.out_ckpt).parent.mkdir(parents=True, exist_ok=True)
    vocabs = VocabSet.build(gen=9)
    featurizer = build_featurizer(vocabs)

    model = PolicyValueNetwork(
        species_vocab_size=len(vocabs.species),
        move_vocab_size=len(vocabs.moves),
        ability_vocab_size=len(vocabs.abilities),
        item_vocab_size=len(vocabs.items),
        embed_dim=args.embed_dim, pokemon_dim=args.d_model, n_layers=args.n_layers,
    ).to(device)
    logger.info(f"model params: {model.count_parameters():,}")

    # 1) collect supervision
    t0 = time.time()
    logger.info(f"collecting {args.bc_games} heuristic self-play games (headless)...")
    feats, acts, vals = [], [], []
    # chunk to bound memory: 4 chunks of bc_games/4
    chunk = max(1, args.bc_games // 4)
    for c in range(0, args.bc_games, chunk):
        n = min(chunk, args.bc_games - c)
        f, a, v = collect_heuristic_games(n, seed=args.seed + c)
        feats.extend(f); acts.extend(a); vals.extend(v)
        logger.info(f"  chunk {c // chunk}: {len(f)} samples (total {len(acts)})")
    elapsed = time.time() - t0
    logger.info(f"collected {len(acts)} supervision samples in {elapsed:.0f}s "
                f"({len(acts)/max(elapsed,1):.0f} samples/s)")
    if not acts:
        logger.error("NO SAMPLES — supervision empty, aborting")
        return

    pids = torch.stack([f["pokemon_ids"] for f in feats])
    pcont = torch.stack([f["pokemon_cont"] for f in feats])
    fld = torch.stack([f["field"] for f in feats])
    amask = torch.stack([f["action_mask"] for f in feats])
    acts_t = torch.tensor(acts, dtype=torch.long)
    vals_t = torch.tensor(vals, dtype=torch.float32)
    logger.info(f"pids {tuple(pids.shape)} pcont {tuple(pcont.shape)} "
                f"field {tuple(fld.shape)} mask {tuple(amask.shape)} acts {acts_t.shape}")
    # Persist the BC dataset so online RL can keep it in the batch
    # (best practice: demos remain in the buffer throughout RL — Residual
    #  Off-Policy RL; prevents forgetting base skills during fine-tuning).
    bc_path = Path(args.out_ckpt).parent / "bc_dataset.pt"
    torch.save({"pids": pids, "pcont": pcont, "field": fld,
                "amask": amask, "acts": acts_t, "vals": vals_t}, bc_path)
    logger.info(f"saved BC dataset ({len(acts)} samples) -> {bc_path}")

    ds = TensorDataset(pids, pcont, fld, amask, acts_t, vals_t)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5)

    # 2) BC train (policy CE + value BCE so PPO starts with a real value prior)
    import torch.nn.functional as F
    best_acc = 0.0
    for ep in range(args.epochs):
        model.train()
        tot_loss = 0.0; tot = 0; hits = 0
        n_batches = 0
        for p, pc, fl, am, ac, vl in dl:
            p, pc, fl, am, ac, vl = (p.to(device), pc.to(device), fl.to(device),
                                     am.to(device), ac.to(device), vl.to(device))
            out = model(p, pc, fl, am)
            lg = out.policy_logits
            pol_loss = F.cross_entropy(lg, ac)
            val_loss = F.binary_cross_entropy(out.value.squeeze(-1), vl)
            loss = pol_loss + 0.5 * val_loss
            opt.zero_grad(); loss.backward(); opt.step()
            tot_loss += pol_loss.item(); n_batches += 1
            with torch.no_grad():
                hits += (lg.argmax(1) == ac).sum().item()
            tot += ac.shape[0]
        acc = hits / max(tot, 1)
        logger.info(f"BC epoch {ep}: policy_loss {tot_loss/max(n_batches,1):.4f} acc {acc:.3f}")
        if acc > best_acc:
            best_acc = acc
            torch.save({"model": model.state_dict(), "epoch": ep, "bc_acc": acc,
                        "config": args.__dict__}, args.out_ckpt)
            logger.info(f"  saved {args.out_ckpt} (acc {acc:.3f})")

    logger.info("WARM-START COMPLETE")


if __name__ == "__main__":
    main()
