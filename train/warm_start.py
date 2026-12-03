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
    n_games: int, seed: int = 0, context_len: int = 48
) -> tuple[list, list, list, list, list]:
    """Play n_games heuristic-vs-heuristic headless; return (games, actions,
    values, prev_actions, prev_rewards) where `games` is a list of per-game
    feature lists (game boundaries preserved for history reconstruction),
    `actions`/`values` likewise per-game; prev_* track each side's previous
    decision within the game (-1 = first turn). Features/actions from BOTH
    sides (so the policy learns to be the heuristic from either side); value
    targets = the terminal win outcome of each side's own perspective (1.0 if
    that side won, else 0.0), so the warm-start also bootstraps the VALUE head
    that PPO needs — a random value prior is why self-play PPO destroyed the
    warm policy."""
    from engine.selfplay import active_mon, game_over, _sample_branch
    from engine.selfplay import force_switch_move, heuristic_action
    from engine.wrapper import result_branches, apply_branch
    from model.vocab import VocabSet
    from engine.state_bridge import build_featurizer

    fz = build_featurizer(VocabSet.build(gen=9))
    out_games, out_acts, out_vals = [], [], []
    out_prev_acts, out_prev_rews = [], []
    for g in range(n_games):
        team1, team2 = sample_team_pair(seed * 100000 + g)
        state = build_state(team1, team2)
        # stash (feat, action, side, prev_action) per decision so value can be
        # tagged after; prev actions tracked per side within the game.
        game_samples = []  # (feat, action, side, prev_action)
        prev_by_side = {1: -1, 2: -1}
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
                    game_samples.append((f, a, side, prev_by_side[side]))
                    prev_by_side[side] = a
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
        g_feats, g_acts, g_vals, g_pa, g_pr = [], [], [], [], []
        for f, a, side, pa in game_samples:
            g_feats.append(f)
            g_acts.append(a)
            g_vals.append(1.0 if (side == 1 and over == 1) or (side == 2 and over == 2) else 0.0)
            g_pa.append(pa)
            g_pr.append(0)  # no mid-game reward signal in warm start
        out_games.append(g_feats); out_acts.append(g_acts); out_vals.append(g_vals)
        out_prev_acts.append(g_pa); out_prev_rews.append(g_pr)
    return out_games, out_acts, out_vals, out_prev_acts, out_prev_rews


def _encode_all_turns(model, pids, pcont, fld, batch=4096, device=None):
    """Encode every sample's turn embedding in one pass (no_grad, batched).

    Used for history-window conditioning during temporal BC: the history of a
    sample is gathered from this cache, so we encode N turns ONCE per epoch
    instead of ~K×N times (48× redundancy). The CURRENT turn of each sample is
    still encoded in-batch with gradients (encoder learns via the decision
    path); history is conditioning and its embeddings are recomputed fresh at
    the start of every epoch.
    """
    with torch.no_grad():
        embs = []
        for i in range(0, pids.shape[0], batch):
            ids = pids[i:i+batch].to(device)
            cont = pcont[i:i+batch].to(device)
            fld_b = fld[i:i+batch].to(device)
            embs.append(model.encode_turn(ids, cont, fld_b).cpu())
        return torch.cat(embs, dim=0)  # (N, temp_dim)


def _temporal_bc_forward(model, pids, pcont, fld, amask, hist_idx,
                         prev_acts, prev_rews, device, context_len, mb,
                         emb_cache=None):
    """Temporal BC forward for a minibatch of dataset indices.

    History (K raw-feature turns per sample) is gathered from `emb_cache`
    (per-epoch precomputed turn embeddings, recomputed fresh each epoch so the
    encoder's drift from the previous epoch is respected) — see
    _encode_all_turns. The current turn is encoded in-batch so gradients flow
    through the decision path; the temporal stack sees both.
    """
    B = mb.shape[0]
    K = context_len
    dev = device

    h = hist_idx[mb].to(dev)                    # (B, K) with -1 = pad
    valid = h >= 0
    safe = h.clamp(min=0)

    if emb_cache is not None:
        hist_emb = emb_cache[safe].to(dev)      # (B, K, temp_dim) — padded
        # rows are 0-embeddings (row 0 is the pad embedding) — masked below
    else:
        # Fallback: gather raw features and encode (slow; used only if no cache)
        hp_ids = pids[safe].to(dev)
        hp_cont = pcont[safe].to(dev)
        hp_fld = fld[safe].to(dev)
        v = valid.to(dev).unsqueeze(-1)
        hp_ids = hp_ids * v.unsqueeze(-1).unsqueeze(-1)
        hp_cont = hp_cont * v.unsqueeze(-1).unsqueeze(-1)
        hp_fld = hp_fld * v
        all_ids = torch.cat([hp_ids.reshape(B * K, 2, 6, 7)], dim=0)
        all_cont = torch.cat([hp_cont.reshape(B * K, 2, 6, -1)], dim=0)
        all_fld = torch.cat([hp_fld.reshape(B * K, -1)], dim=0)
        all_emb = model.encode_turn(all_ids, all_cont, all_fld)
        hist_emb = all_emb.reshape(B, K, -1)

    cur_emb = model.encode_turn(pids[mb].to(dev), pcont[mb].to(dev),
                                fld[mb].to(dev))       # (B, temp_dim) w/ grad

    # Per-position prev-action/reward for history (gathered like features)
    hpa = prev_acts[safe].to(dev)
    hpa = torch.where(valid.to(dev), hpa, torch.full_like(hpa, NUM_ACTIONS))
    hpr = prev_rews[safe].to(dev)
    hpr = torch.where(valid.to(dev), hpr, torch.zeros_like(hpr))
    pa = prev_acts[mb].to(dev)
    pr = prev_rews[mb].to(dev)
    # padded history rows attend only to themselves (finite); zero their embs
    hist_emb = hist_emb * valid.to(dev).unsqueeze(-1)

    return model.forward(
        pids[mb].to(dev), pcont[mb].to(dev), fld[mb].to(dev), amask[mb].to(dev),
        history_embs=hist_emb, history_mask=valid.to(dev),
        prev_action=pa, prev_reward=pr, cur_emb=cur_emb,
        hist_prev_actions=hpa, hist_prev_rewards=hpr,
    )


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
    ap.add_argument("--temporal", action="store_true",
                    help="train TemporalPolicyValueNetwork (BC over battle history)")
    ap.add_argument("--temp-dim", type=int, default=320)
    ap.add_argument("--temp-layers", type=int, default=6)
    ap.add_argument("--context-len", type=int, default=48)
    ap.add_argument("--twohot-bins", type=int, default=0)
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

    if args.temporal:
        from model.network import TemporalPolicyValueNetwork
        model = TemporalPolicyValueNetwork(
            species_vocab_size=len(vocabs.species),
            move_vocab_size=len(vocabs.moves),
            ability_vocab_size=len(vocabs.abilities),
            item_vocab_size=len(vocabs.items),
            embed_dim=args.embed_dim, pokemon_dim=args.d_model, n_layers=args.n_layers,
            temp_dim=args.temp_dim, temp_layers=args.temp_layers,
            context_len=args.context_len, twohot_value_bins=args.twohot_bins,
        ).to(device)
    else:
        model = PolicyValueNetwork(
            species_vocab_size=len(vocabs.species),
            move_vocab_size=len(vocabs.moves),
            ability_vocab_size=len(vocabs.abilities),
            item_vocab_size=len(vocabs.items),
            embed_dim=args.embed_dim, pokemon_dim=args.d_model, n_layers=args.n_layers,
        ).to(device)
    logger.info(f"model params: {model.count_parameters():,}")

    # 1) collect supervision (per-game lists so history windows are valid)
    t0 = time.time()
    logger.info(f"collecting {args.bc_games} heuristic self-play games (headless)...")
    games, acts, vals, prev_acts, prev_rews = [], [], [], [], []
    # chunk to bound memory: 4 chunks of bc_games/4
    chunk = max(1, args.bc_games // 4)
    for c in range(0, args.bc_games, chunk):
        n = min(chunk, args.bc_games - c)
        g, a, v, pa, pr = collect_heuristic_games(n, seed=args.seed + c)
        games.extend(g); acts.extend(a); vals.extend(v)
        prev_acts.extend(pa); prev_rews.extend(pr)
        n_samples = sum(len(x) for x in games)
        logger.info(f"  chunk {c // chunk}: {n_samples} samples")
    elapsed = time.time() - t0
    if not acts or not any(acts):
        logger.error("NO SAMPLES — supervision empty, aborting")
        return
    n_total = sum(len(g) for g in games)
    logger.info(f"collected {n_total} supervision samples in {elapsed:.0f}s "
                f"({n_total/max(elapsed,1):.0f} samples/s)")

    # Flatten per-game lists into arrays, keeping boundaries for history.
    flat_feats = [f for g in games for f in g]
    flat_acts = [a for g in acts for a in g]
    flat_vals = [v for g in vals for v in g]
    flat_pa = [p for g in prev_acts for p in g]
    flat_pr = [r for g in prev_rews for r in g]
    pids = torch.stack([f["pokemon_ids"] for f in flat_feats])
    pcont = torch.stack([f["pokemon_cont"] for f in flat_feats])
    fld = torch.stack([f["field"] for f in flat_feats])
    amask = torch.stack([f["action_mask"] for f in flat_feats])
    acts_t = torch.tensor(flat_acts, dtype=torch.long)
    vals_t = torch.tensor(flat_vals, dtype=torch.float32)
    logger.info(f"pids {tuple(pids.shape)} pcont {tuple(pcont.shape)} "
                f"field {tuple(fld.shape)} mask {tuple(amask.shape)} acts {acts_t.shape}")

    # Temporal dataset extras: per-game history indices + prev-action/reward
    if args.temporal:
        dummy_records = []  # rebuild GameRecord-like step counts
        from engine.selfplay import StepRecord, GameRecord
        for g_feats in games:
            dummy_records.append(GameRecord(steps=[
                StepRecord(features={}, action=0, log_prob=0.0, value=0.0)
                for _ in g_feats
            ]))
        from train.ppo import build_history_indices
        hist_idx = build_history_indices(dummy_records, args.context_len)
        prev_acts_t = torch.tensor(
            [p if p >= 0 else NUM_ACTIONS for p in flat_pa], dtype=torch.long
        )
        prev_rews_t = torch.tensor(flat_pr, dtype=torch.long)
        logger.info("temporal BC: hist_idx %s ctx %d", tuple(hist_idx.shape),
                    args.context_len)

    # Persist the BC dataset so online RL can keep it in the batch
    # (best practice: demos remain in the buffer throughout RL — Residual
    #  Off-Policy RL; prevents forgetting base skills during fine-tuning).
    bc_path = Path(args.out_ckpt).parent / "bc_dataset.pt"
    bc_dict = {"pids": pids, "pcont": pcont, "field": fld,
               "amask": amask, "acts": acts_t, "vals": vals_t}
    if args.temporal:
        bc_dict["hist_idx"] = hist_idx
        bc_dict["prev_acts"] = prev_acts_t
        bc_dict["prev_rews"] = prev_rews_t
        bc_dict["context_len"] = args.context_len
    torch.save(bc_dict, bc_path)
    logger.info(f"saved BC dataset ({n_total} samples) -> {bc_path}")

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
        if args.temporal:
            # Manual batching: we need dataset indices (row i -> hist_idx[i])
            # to gather the K-turn history; the shuffled DataLoader destroys them.
            # History embeddings recomputed once per epoch (48× redundancy cut;
            # current turn still encoded in-batch with gradients).
            emb_cache = _encode_all_turns(model, pids, pcont, fld,
                                          batch=4096, device=device)
            order = torch.randperm(n_total)
            for start in range(0, n_total, args.batch_size):
                mb = order[start:start + args.batch_size]
                out = _temporal_bc_forward(
                    model, pids, pcont, fld, amask, hist_idx,
                    prev_acts_t, prev_rews_t, device, args.context_len, mb,
                    emb_cache=emb_cache,
                )
                lg = out.policy_logits
                pol_loss = F.cross_entropy(lg, acts_t[mb])
                val_loss = F.binary_cross_entropy(out.value.squeeze(-1), vals_t[mb])
                loss = pol_loss + 0.5 * val_loss
                opt.zero_grad(); loss.backward(); opt.step()
                tot_loss += pol_loss.item(); n_batches += 1
                with torch.no_grad():
                    hits += (lg.argmax(1) == acts_t[mb]).sum().item()
                tot += mb.shape[0]
        else:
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
