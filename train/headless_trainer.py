"""Headless self-play PPO trainer — the M1 signal generator.

Runs games entirely on poke_engine (no Showdown server, no hangs):
  epoch loop:
    1. play N self-play games (both sides = current policy, temp exploration)
    2. records_to_batch (headless; dict-shaped features)
    3. PPOTrainer.train_on_batch
    4. every eval_freq epochs: eval vs headless SimpleHeuristicsPlayer port
       (same algorithm + type chart as the server heuristic = honest M1 ruler)
    5. checkpoint (+ optional server-eval later for final gate)

Jaxcalibur lessons honored (article + our ppo.py already implements):
  - PPO + GAE, undiscounted 1/0 reward  [ppo.py]
  - entropy + KL-to-uniform          [ppo.py]
  - small network, trained long       [PolicyValueNetwork small by default]
  - no search during self-play        [search is Phase-3]
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import logging
import random
import time
from pathlib import Path
from typing import Optional

import torch

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))

from engine.selfplay import (
    GameRecord, StepRecord, heuristic_policy, nn_policy, play_game,
)
from engine.state_bridge import build_featurizer
from engine.wrapper import build_state
from model.features import NUM_ACTIONS
from model.network import PolicyValueNetwork
from model.vocab import VocabSet
from train.ppo import PPOConfig, PPOTrainer, RolloutBatch

logger = logging.getLogger(__name__)

import multiprocessing as mp


# ---------------------------------------------------------------------------
# Parallel game-collection workers (multiprocessing; fork on Linux)
# ---------------------------------------------------------------------------

_W_INIT = {}


def _worker_init(resume_ckpt, device, d_model, n_layers, embed_dim,
                 temporal=False, temp_dim=320, temp_layers=6, context_len=48,
                 twohot_bins=0):
    """Per-worker: build featurizer, load model, build nn policy. The heavy
    objects (model + featurizer) are constructed once per worker process."""
    from engine.state_bridge import build_featurizer
    from model.vocab import VocabSet
    vocabs = VocabSet.build(gen=9)
    featurizer = build_featurizer(vocabs)
    if temporal:
        from model.network import TemporalPolicyValueNetwork
        model = TemporalPolicyValueNetwork(
            species_vocab_size=len(vocabs.species),
            move_vocab_size=len(vocabs.moves),
            ability_vocab_size=len(vocabs.abilities),
            item_vocab_size=len(vocabs.items),
            embed_dim=embed_dim, pokemon_dim=d_model, n_layers=n_layers,
            temp_dim=temp_dim, temp_layers=temp_layers, context_len=context_len,
            twohot_value_bins=twohot_bins,
        ).to(device)
    else:
        model = PolicyValueNetwork(
            species_vocab_size=len(vocabs.species),
            move_vocab_size=len(vocabs.moves),
            ability_vocab_size=len(vocabs.abilities),
            item_vocab_size=len(vocabs.items),
            embed_dim=embed_dim, pokemon_dim=d_model, n_layers=n_layers,
        ).to(device)
    if resume_ckpt and Path(resume_ckpt).exists():
        ck = torch.load(resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck.get("model", ck))
    model.eval()
    _W_INIT["model"] = model
    _W_INIT["featurizer"] = featurizer
    _W_INIT["device"] = device
    _W_INIT["temporal"] = temporal
    _W_INIT["context_len"] = context_len


def _collect_slice(args_dict, step_games, worker_seed):
    """Play `step_games` games from a given range; return list[GameRecord].

    Feature tensors are converted to numpy before returning: torch's shared-
    memory FD-passing (`rebuild_storage_fd`) fails under spawn with
    'received 0 items of ancdata'; numpy pickles by copy and works everywhere.
    """
    from engine.teams import sample_team_pair
    from engine.wrapper import build_state
    from engine.selfplay import heuristic_policy
    model = _W_INIT["model"]
    featurizer = _W_INIT["featurizer"]
    device = _W_INIT["device"]
    temporal = _W_INIT.get("temporal", False)
    context_len = _W_INIT.get("context_len", 48)
    heur = heuristic_policy()
    p1 = nn_policy(model, featurizer, device, temperature=args_dict["temperature"],
                   temporal=temporal, context_len=context_len)
    p2 = nn_policy(model, featurizer, device, temperature=args_dict["temperature"],
                   temporal=temporal, context_len=context_len)
    heur_opp_frac = args_dict["heur_opp_frac"]
    rng = random.Random(worker_seed)  # deterministic: mirror-vs-heur is a
    # pure function of the worker seed, not the process-global RNG state
    # (spawn workers were seeded from OS entropy -> runs were unreproducible).
    records: list[GameRecord] = []
    for g in range(step_games):
        seed = worker_seed + g
        team1, team2 = sample_team_pair(seed)
        state = build_state(team1, team2)
        use_heur = (rng.random() < heur_opp_frac)
        p2_opp = heur if use_heur else p2
        rec = play_game(state, p1, p2_opp, collect_from_p1=True,
                        tag=f"w{worker_seed + g}", max_turns=200, record_steps=True)
        for step in rec.steps:
            step.features = {k: v.numpy() for k, v in step.features.items()}
        records.append(rec)
    return records


def _eval_slice(seed_start, n):
    """Play n NN(temp=0.3)-vs-heuristic games from seed_start; return (wins, n)."""
    from engine.teams import sample_team_pair
    from engine.wrapper import build_state
    from engine.selfplay import heuristic_policy
    model = _W_INIT["model"]
    featurizer = _W_INIT["featurizer"]
    device = _W_INIT["device"]
    pnn = nn_policy(model, featurizer, device, temperature=0.3,
                    temporal=_W_INIT.get("temporal", False),
                    context_len=_W_INIT.get("context_len", 48))
    pheur = heuristic_policy()
    wins = 0
    for g in range(n):
        team1, team2 = sample_team_pair(seed_start + g)
        state = build_state(team1, team2)
        rec = play_game(state, pnn, pheur, collect_from_p1=True,
                        tag=f"ev{seed_start + g}", max_turns=200,
                        record_steps=False)
        wins += 1 if rec.won else 0
    return wins, n


def _collect_parallel(games, args, epoch, model_ckpt_path, device):
    """Collect `games` self-play games across args.workers worker processes."""
    args_dict = {"temperature": args.temperature,
                 "heur_opp_frac": args.heur_opp_frac}
    base = args.seed * 100000 + epoch * 1000
    if args.workers <= 1:
        # serial fallback: collect inside the main process (requires the
        # caller to have set _W_INIT via _worker_init, or monkeypatch below)
        return _collect_slice(args_dict, games, base)
    ctx = mp.get_context("spawn")
    chunk = max(1, games // args.workers)
    slices = []
    remaining = games
    for w in range(args.workers):
        n = min(chunk, remaining)
        if n <= 0:
            break
        slices.append((n, base + w * chunk))
        remaining -= n
    with ctx.Pool(args.workers, initializer=_worker_init,
                  initargs=(model_ckpt_path, device, args.d_model, args.n_layers,
                            args.embed_dim, args.temporal, args.temp_dim,
                            args.temp_layers, args.context_len, args.twohot_bins)) as pool:
        results = pool.starmap(_collect_slice,
                               [(args_dict, n, st) for n, st in slices])
    records: list[GameRecord] = []
    for rs in results:
        records.extend(rs)
    return records


# ---------------------------------------------------------------------------
# Team pool (M1: legal + varied; real randbats sets are Phase-2 polish)
# ---------------------------------------------------------------------------

def _mon(id_, types, hp, atk, dfn, spa, spd, spe, moves, tera):
    from engine.wrapper import build_pokemon
    return build_pokemon(id_, types, hp, hp, ability="static", item="",
                         attack=atk, defense=dfn, special_attack=spa,
                         special_defense=spd, speed=spe, moves=moves,
                         weight_kg=50.0, tera=tera)


TEAM_POOL = [
    # OU-ish set A
    [
        _mon("ironvaliant", ("fairy", "fighting"), 155, 130, 90, 120, 60, 116,
             ["closecombat", "moonblast", "knockoff", "swordsdance"], "fairy"),
        _mon("greattusk", ("ground", "fighting"), 185, 131, 115, 53, 65, 87,
             ["headlongrush", "closecombat", "knockoff", "rapidspin"], "ground"),
        _mon("gholdengo", ("steel", "ghost"), 162, 60, 91, 133, 91, 84,
             ["makeitrain", "shadowball", "recover", "nastyplot"], "steel"),
        _mon("dragapult", ("dragon", "ghost"), 163, 120, 75, 100, 75, 142,
             ["shadowball", "dracometeor", "flamethrower", "uturn"], "dragon"),
        _mon("kingambit", ("dark", "steel"), 175, 135, 120, 60, 85, 50,
             ["kowtowcleave", "ironhead", "suckerpunch", "swordsdance"], "dark"),
        _mon("toxapex", ("poison", "water"), 157, 63, 152, 53, 142, 35,
             ["scald", "toxic", "recover", "haze"], "poison"),
    ],
    # set B (balance)
    [
        _mon("landorustherian", ("ground", "flying"), 164, 145, 90, 105, 80, 91,
             ["earthquake", "uturn", "stealthrock", "stoneedge"], "ground"),
        _mon("heatran", ("fire", "steel"), 167, 90, 106, 130, 106, 77,
             ["magmastorm", "earthpower", "flashcannon", "taunt"], "fire"),
        _mon("rotomwash", ("electric", "water"), 157, 65, 107, 105, 107, 86,
             ["voltswitch", "hydropump", "willowisp", "painsplit"], "electric"),
        _mon("amoonguss", ("grass", "poison"), 221, 85, 70, 85, 80, 30,
             ["spore", "gigadrain", "clearsmog", "stunspore"], "grass"),
        _mon("weavile", ("dark", "ice"), 145, 120, 65, 45, 85, 125,
             ["tripleaxel", "knockoff", "iceshard", "lowkick"], "dark"),
        _mon("clefable", ("fairy", "normal"), 172, 70, 73, 95, 90, 60,
             ["moonblast", "flamethrower", "softboiled", "stealthrock"], "fairy"),
    ],
    # set C (offense)
    [
        _mon("baxcalibur", ("dragon", "ice"), 195, 145, 92, 70, 86, 87,
             ["glaiverush", "iceshard", "earthquake", "dragondance"], "dragon"),
        _mon("chiyu", ("dark", "fire"), 151, 84, 78, 130, 100, 100,
             ["overheat", "darkpulse", "flamethrower", "willowisp"], "dark"),
        _mon("garchomp", ("dragon", "ground"), 216, 130, 95, 80, 85, 102,
             ["earthquake", "outrage", "stealthrock", "firefang"], "dragon"),
        _mon("sylveon", ("fairy", "typeless"), 172, 65, 65, 110, 130, 60,
             ["hypervoice", "mysticalfire", "wish", "protect"], "fairy"),
        _mon("skarmory", ("steel", "flying"), 151, 80, 140, 40, 70, 70,
             ["bravebird", "whirlwind", "roost", "stealthrock"], "steel"),
        _mon("slowkinggalar", ("poison", "psychic"), 181, 65, 80, 130, 110, 30,
             ["sludgebomb", "future sight", "flipturn", "recover"], "poison"),
    ],
    # set D (stall-ish)
    [
        _mon("tinglu", ("dark", "ground"), 229, 85, 145, 80, 105, 45,
             ["earthquake", "ruination", "stealthrock", "whirlwind"], "dark"),
        _mon("garganacl", ("rock", "typeless"), 211, 90, 160, 60, 110, 35,
             ["bodypress", "saltcure", "recover", "stealthrock"], "rock"),
        _mon("clodsire", ("poison", "ground"), 241, 65, 100, 55, 110, 30,
             ["earthquake", "toxic", "recover", "stealthrock"], "poison"),
        _mon("corviknight", ("steel", "flying"), 212, 120, 135, 60, 105, 67,
             ["bravebird", "bulkup", "roost", "ironhead"], "steel"),
        _mon("dondozo", ("water", "typeless"), 242, 100, 115, 55, 75, 45,
             ["orderup", "wavecrash", "rest", "sleeptalk"], "water"),
        _mon("dragonite", ("dragon", "flying"), 213, 134, 95, 100, 100, 80,
             ["outrage", "firepunch", "earthquake", "roost"], "dragon"),
    ],
]


def sample_team_pair(seed: Optional[int] = None) -> tuple[list, list]:
    """Draw real, legal Gen-9 randbats teams from the harvested cache.

    REPLACED the 4-team hand-built pool (TEAM_POOL kept only as legacy below):
    the pool's team-draw imbalance confounded every "win vs heuristic" number
    (measured ~17pt fake side-bias that collapses to balanced on same-team
    mirrors). engine.teams samples 600 real teams, mirror-balanced. warm_start,
    headless_eval, and this trainer all import this function, so one change
    routes all three to the real metagame.
    """
    from engine.teams import sample_team_pair as _engine_sample
    return _engine_sample(seed)


# ---------------------------------------------------------------------------
# Headless batch conversion (dict-shaped features)
# ---------------------------------------------------------------------------

def records_to_batch_dict(
    records: list[GameRecord],
    config: PPOConfig,
    device: Optional[torch.device] = None,
    context_len: int = 0,
) -> Optional[RolloutBatch]:
    """Like rollout.records_to_batch but for dict-shaped features.

    When context_len > 0 (temporal net), also builds the flat turn-embedding
    array and per-step history index matrix for the causal history stack.
    """
    all_pids, all_pcont, all_field, all_amask = [], [], [], []
    all_actions, all_logprobs, all_values = [], [], []
    all_rewards, all_dones = [], []
    all_opp_actions, all_opp_tera = [], []
    all_turn_embs, all_prev_acts, all_prev_rews = [], [], []

    for rec in records:
        if not rec.steps:
            continue
        for step in rec.steps:
            f = step.features
            # features may arrive as numpy (multiprocess workers) or torch
            # (serial path); normalize once here.
            all_pids.append(torch.as_tensor(f["pokemon_ids"]))
            all_pcont.append(torch.as_tensor(f["pokemon_cont"]))
            all_field.append(torch.as_tensor(f["field"]))
            all_amask.append(torch.as_tensor(f["action_mask"]))
            all_actions.append(step.action)
            all_logprobs.append(step.log_prob)
            all_values.append(step.value)
            all_rewards.append(step.reward)
            all_dones.append(1.0 if step.done else 0.0)
            all_opp_actions.append(step.opp_action)
            all_opp_tera.append(step.opp_tera)
            if context_len > 0:
                all_turn_embs.append(torch.as_tensor(step.turn_emb))
                all_prev_acts.append(step.prev_action)   # -1 sentinel fixed below
                all_prev_rews.append(step.prev_reward)

    if not all_actions:
        return None

    N = len(all_actions)
    pids = torch.stack(all_pids)
    pcont = torch.stack(all_pcont)
    fld = torch.stack(all_field)
    amask = torch.stack(all_amask)
    actions = torch.tensor(all_actions, dtype=torch.long)
    old_log_probs = torch.tensor(all_logprobs)
    values = torch.tensor(all_values)
    rewards = torch.tensor(all_rewards)
    dones = torch.tensor(all_dones)
    opp_actions = torch.tensor(all_opp_actions, dtype=torch.long)
    opp_tera = torch.tensor(all_opp_tera, dtype=torch.long)

    all_adv = torch.zeros(N)
    all_ret = torch.zeros(N)
    offset = 0
    for rec in records:
        L = len(rec.steps)
        if L == 0:
            continue
        adv, ret = compute_gae_local(rewards[offset:offset+L],
                                     values[offset:offset+L],
                                     dones[offset:offset+L],
                                     config.gamma, config.gae_lambda)
        all_adv[offset:offset+L] = adv
        all_ret[offset:offset+L] = ret
        offset += L

    if context_len > 0:
        from train.ppo import build_history_indices
        turn_embs = torch.stack(all_turn_embs)          # (N, temp_dim)
        hist_idx = build_history_indices(records, context_len)
        # prev_action values: use NO_PREV_ACTION sentinel (= NUM_ACTIONS) for -1
        prev_acts = torch.tensor(
            [a if a >= 0 else NUM_ACTIONS for a in all_prev_acts], dtype=torch.long
        )
        prev_rews = torch.tensor(all_prev_rews, dtype=torch.long)
    else:
        turn_embs = hist_idx = prev_acts = prev_rews = None

    return RolloutBatch(
        pokemon_ids=pids, pokemon_cont=pcont, field=fld, action_mask=amask,
        actions=actions, old_log_probs=old_log_probs, returns=all_ret,
        advantages=all_adv, old_values=values,
        opp_actions=opp_actions, opp_tera_types=opp_tera,
        turn_embs=turn_embs, hist_indices=hist_idx,
        prev_actions=prev_acts, prev_rewards=prev_rews,
    )


def compute_gae_local(rewards, values, dones, gamma, gae_lambda):
    from train.ppo import compute_gae
    return compute_gae(rewards, values, dones, gamma, gae_lambda)


# ---------------------------------------------------------------------------
# Atomic checkpointing
# ---------------------------------------------------------------------------

def _atomic_torch_save(obj, path: Path):
    """Write a torch checkpoint atomically (tmp file + rename).

    A direct torch.save to latest.pt can leave a truncated file on kill
    mid-write (observed: killed runs left an unloadable latest.pt and
    silently lost the whole run on the next resume attempt). Rename is
    atomic on POSIX, so a crash leaves either the old or the new file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--games", type=int, default=64,
                    help="self-play games per epoch")
    ap.add_argument("--eval-games", type=int, default=24,
                    help="vs-heuristic eval games per eval_freq epochs")
    ap.add_argument("--eval-freq", type=int, default=1)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--eval-temperature", type=float, default=0.0,
                    help="temperature for in-loop vs-heuristic eval. Default 0.0 "
                         "= greedy argmax (the honest ruler; the skill says "
                         "stochastic-temp evals overstate win rate by ~10pp). "
                         "Set >0 only for a progress hint.")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--embed-dim", type=int, default=48)
    # Temporal (Metamon-style) architecture
    ap.add_argument("--temporal", action="store_true",
                    help="use TemporalPolicyValueNetwork (causal transformer "
                         "over battle history) instead of stateless v1")
    ap.add_argument("--temp-dim", type=int, default=320)
    ap.add_argument("--temp-layers", type=int, default=6)
    ap.add_argument("--context-len", type=int, default=48,
                    help="history window (turns) for temporal net")
    ap.add_argument("--twohot-bins", type=int, default=0,
                    help=">0: train value head as classification (Farebrother "
                         "two-hot) with this many bins; 0 = scalar sigmoid")
    ap.add_argument("--ckpt-dir", default="checkpoints/headless")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--resume-ckpt", default=None,
                    help="warm-start checkpoint from train/warm_start.py")
    ap.add_argument("--heur-opp-frac", type=float, default=0.4,
                    help="fraction of self-play games that train against the "
                         "heuristic instead of a mirror (best-response to M1)")
    ap.add_argument("--kl-ref-coef", type=float, default=0.0,
                    help="KL-to-warm-reference-policy reg coefficient (best "
                         "practice: tether RL to the pretrained base policy)")
    ap.add_argument("--bc-replay-coef", type=float, default=0.0,
                    help="aux BC loss coef on warm-start data kept in the "
                         "online batch (demo replay throughout RL)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel game-collection workers (multiprocessing); "
                         "each worker loads its own model copy and plays a slice")
    ap.add_argument("--log-file", default=None)
    args = ap.parse_args()

    # Parent process: training benefits from threading; spawn workers are
    # deliberately pinned to 1 thread at module import (OMP_NUM_THREADS=1).
    if args.workers > 1:
        torch.set_num_threads(min(8, os.cpu_count() or 8))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(message)s",
        filename=args.log_file,
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logging.getLogger("").addHandler(console)

    device = torch.device(args.device)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    vocabs = VocabSet.build(gen=9)
    featurizer = build_featurizer(vocabs)

    # Infer model architecture so flags can't drift from the config that
    # actually produced the resumed weights. Order: latest.pt's own config
    # (resume) > warm state_dict shape (fresh warm start) > CLI defaults.
    resume_path = Path(args.resume_ckpt) if args.resume_ckpt else None
    latest_path = ckpt_dir / "latest.pt"
    if latest_path.exists():
        _rck = torch.load(latest_path, map_location="cpu", weights_only=False)
        _cfg = _rck.get("config", {}) or {}
        args.d_model = _cfg.get("d_model", args.d_model)
        args.n_layers = _cfg.get("n_layers", args.n_layers)
        args.embed_dim = _cfg.get("embed_dim", args.embed_dim)
        # Restore ALL arch flags from the saved config so a resume does not
        # depend on the user re-passing every flag correctly. A resumed
        # temporal run must rebuild the SAME architecture (previous bug:
        # only the three stateless dims were restored; omitting --temporal/
        # --temp-layers/--twohot-bins on the resume command built a wrong
        # model and crashed loading weights).
        args.temporal = bool(_cfg.get("temporal", args.temporal))
        args.temp_dim = _cfg.get("temp_dim", args.temp_dim)
        args.temp_layers = _cfg.get("temp_layers", args.temp_layers)
        args.context_len = _cfg.get("context_len", args.context_len)
        args.twohot_bins = _cfg.get("twohot_bins", args.twohot_bins)
        logger.info(f"resume arch from latest.pt config: d_model={args.d_model} "
                    f"n_layers={args.n_layers} embed_dim={args.embed_dim} "
                    f"temporal={args.temporal} temp_dim={args.temp_dim} "
                    f"temp_layers={args.temp_layers} context_len={args.context_len} "
                    f"twohot_bins={args.twohot_bins}")
    elif resume_path is not None and resume_path.exists():
        import re as _re
        _rck = torch.load(resume_path, map_location="cpu", weights_only=False)
        _sd = _rck.get("model", _rck)
        if isinstance(_sd, dict):
            _layer_ids = sorted({int(_re.match(
                r"transformer\.layers\.(\d+)\.self_attn\.in_proj_weight", k).group(1))
                for k in _sd if _re.match(
                r"transformer\.layers\.(\d+)\.self_attn\.in_proj_weight", k)})
            if _layer_ids:
                args.n_layers = _layer_ids[-1] + 1
            if "transformer.layers.0.self_attn.in_proj_weight" in _sd:
                args.embed_dim = _sd["embedding.embed.weight"].shape[1] \
                    if "embedding.embed.weight" in _sd else args.embed_dim
                args.d_model = _sd["transformer.layers.0.self_attn.in_proj_weight"].shape[0] // 3
            logger.info(f"resume arch inferred: d_model={args.d_model} n_layers={args.n_layers} "
                        f"embed_dim={args.embed_dim}")

    if args.temporal:
        from model.network import TemporalPolicyValueNetwork
        model = TemporalPolicyValueNetwork(
            species_vocab_size=len(vocabs.species),
            move_vocab_size=len(vocabs.moves),
            ability_vocab_size=len(vocabs.abilities),
            item_vocab_size=len(vocabs.items),
            embed_dim=args.embed_dim,
            pokemon_dim=args.d_model,
            n_layers=args.n_layers,
            temp_dim=args.temp_dim,
            temp_layers=args.temp_layers,
            context_len=args.context_len,
            twohot_value_bins=args.twohot_bins,
        ).to(device)
    else:
        model = PolicyValueNetwork(
            species_vocab_size=len(vocabs.species),
            move_vocab_size=len(vocabs.moves),
            ability_vocab_size=len(vocabs.abilities),
            item_vocab_size=len(vocabs.items),
            embed_dim=args.embed_dim,
            pokemon_dim=args.d_model,
            n_layers=args.n_layers,
        ).to(device)
    n_params = model.count_parameters()
    logger.info(f"model params: {n_params:,} (temporal={args.temporal}, "
                f"ctx={args.context_len if args.temporal else 0})")

    cfg = PPOConfig(
        lr=args.lr,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch,
        kl_ref_coef=args.kl_ref_coef,
        bc_replay_coef=args.bc_replay_coef,
    )
    # Frozen reference model for KL tethering (best practice: keep RL policy
    # near the warm-start base so fine-tuning doesn't destroy its skills).
    ref_model = None
    if args.kl_ref_coef > 0 and args.resume_ckpt and Path(args.resume_ckpt).exists():
        if args.temporal:
            from model.network import TemporalPolicyValueNetwork
            ref_model = TemporalPolicyValueNetwork(
                species_vocab_size=len(vocabs.species),
                move_vocab_size=len(vocabs.moves),
                ability_vocab_size=len(vocabs.abilities),
                item_vocab_size=len(vocabs.items),
                embed_dim=args.embed_dim,
                pokemon_dim=args.d_model,
                n_layers=args.n_layers,
                temp_dim=args.temp_dim,
                temp_layers=args.temp_layers,
                context_len=args.context_len,
                twohot_value_bins=args.twohot_bins,
            ).to(device)
        else:
            ref_model = PolicyValueNetwork(
                species_vocab_size=len(vocabs.species),
                move_vocab_size=len(vocabs.moves),
                ability_vocab_size=len(vocabs.abilities),
                item_vocab_size=len(vocabs.items),
                embed_dim=args.embed_dim,
                pokemon_dim=args.d_model,
                n_layers=args.n_layers,
            ).to(device)
        rck = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
        ref_model.load_state_dict(rck.get("model", rck))
        logger.info(f"KL reference loaded from {args.resume_ckpt}")
    trainer = PPOTrainer(model, cfg, device, ref_model=ref_model)


    # Resume warm-start checkpoint (BC'd heuristic policy) or previous run
    warm_ckpt = Path(args.resume_ckpt) if args.resume_ckpt else None
    latest = ckpt_dir / "latest.pt"
    start_epoch = 0
    history: list = []
    if latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        start_epoch = ck["epoch"] + 1
        # Exact continuation: restore AdamW moments + LR schedule + RNG state
        # so a resumed run is not effectively a restart with different
        # optimizer state (previous bug: only model weights were loaded).
        if "trainer" in ck:
            try:
                trainer.load_state_dict(ck["trainer"])
            except Exception as e:  # noqa: BLE001 — old checkpoints without
                logger.warning(f"trainer state not restored ({e}); "
                               "continuing with fresh optimizer")
        else:
            logger.warning("checkpoint has no 'trainer' state — resuming with "
                           "a fresh optimizer (AdamW moments lost)")
        if "history" in ck:
            history = ck["history"]
        logger.info(f"resumed from epoch {start_epoch - 1}")
    elif warm_ckpt is not None and warm_ckpt.exists():
        ck = torch.load(warm_ckpt, map_location=device, weights_only=False)
        # warm ckpt keyed by "model"; may have been saved by warm_start.py
        state = ck.get("model", ck)
        model.load_state_dict(state)
        logger.info(f"warm-started from {warm_ckpt} (bc_acc={ck.get('bc_acc', '?')})")

    trainer.set_seed(args.seed + start_epoch * 1000)

    # BC-replay dataset: warm-start demos kept in the online batch (best
    # practice: demos remain in the buffer throughout RL).
    bc_dataset = None
    if args.bc_replay_coef > 0 and args.resume_ckpt:
        bc_path = Path(args.resume_ckpt).parent / "bc_dataset.pt"
        if bc_path.exists():
            bc_dataset = torch.load(bc_path, map_location="cpu", weights_only=False)
            logger.info(f"BC-replay dataset loaded: {bc_dataset['acts'].shape[0]} samples")
        else:
            logger.warning(f"--bc-replay-coef >0 but no {bc_path}; skipping replay")

    heur = heuristic_policy()

    # Shared checkpoint path for worker/eval weight handoff (set once here so
    # both the collect and eval branches reference the same file).
    cur_path = ckpt_dir / "collect_model.pt"

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        model.eval()
        p1 = nn_policy(model, featurizer, device, temperature=args.temperature,
                       temporal=args.temporal, context_len=args.context_len)
        p2 = nn_policy(model, featurizer, device, temperature=args.temperature,
                       temporal=args.temporal, context_len=args.context_len)

        # Parallel collection: workers load the current model from a temp file
        # (fork context inherits code; weights synced per-epoch via disk).
        if args.workers > 1:
            cur_path = ckpt_dir / "collect_model.pt"
            cur_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict()}, cur_path)
            t_collect0 = time.time()
            records = _collect_parallel(args.games, args, epoch, str(cur_path),
                                        device)
            t_collect = time.time() - t_collect0
        else:
            records: list[GameRecord] = []
            t_collect0 = time.time()
            for g in range(args.games):
                seed = args.seed * 100000 + epoch * 1000 + g
                team1, team2 = sample_team_pair(seed)
                state = build_state(team1, team2)
                use_heur = (random.random() < args.heur_opp_frac)
                p2_opp = heur if use_heur else p2
                rec = play_game(state, p1, p2_opp, collect_from_p1=True,
                                tag=f"e{epoch}g{g}", max_turns=200,
                                record_steps=True)
                records.append(rec)
            t_collect = time.time() - t_collect0

        batch = records_to_batch_dict(records, cfg,
                                      context_len=args.context_len if args.temporal else 0)
        sp_wins = sum(1 for r in records if r.won)
        ep = {
            "epoch": epoch,
            "selfplay_wins": sp_wins,
            "selfplay_games": len(records),
            "selfplay_win_rate": sp_wins / max(len(records), 1),
            "avg_turns": sum(r.n_turns for r in records) / max(len(records), 1),
            "steps": sum(len(r.steps) for r in records),
        }

        if batch is not None:
            model.train()
            t_train0 = time.time()
            metrics = trainer.train_on_batch(batch, bc_dataset=bc_dataset,
                                             bc_coef=args.bc_replay_coef)
            ep["train_s"] = round(time.time() - t_train0, 1)
            ep.update({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        ep["collect_s"] = round(t_collect, 1)

        # Per-epoch: precompute BC-dataset history embeddings for temporal BC
        # replay (48x redundancy cut vs encoding per minibatch). The embed is a
        # conditioning feature — recomputed once per epoch with the current
        # encoder so it tracks training drift.
        if bc_dataset is not None and args.temporal and bc_dataset.get("hist_idx") is not None:
            from train.warm_start import _encode_all_turns
            t_bc = time.time()
            bc_dataset["hist_embs"] = _encode_all_turns(
                model, bc_dataset["pids"], bc_dataset["pcont"],
                bc_dataset["field"], batch=4096, device=device)
            logger.info(f"BC history embeddings cached ({bc_dataset['hist_embs'].shape[0]} "
                        f"turns, {time.time()-t_bc:.0f}s)")

        # vs-heuristic eval (headless, honest M1 ruler: same algorithm + chart)
        if (epoch + 1) % args.eval_freq == 0:
            model.eval()
            pnn = nn_policy(model, featurizer, device, temperature=args.eval_temperature,
                            temporal=args.temporal, context_len=args.context_len)
            pheur = heuristic_policy()
            wins = 0
            if args.workers > 1:
                # IMPORTANT: the eval pool loads weights from collect_model.pt —
                # re-save the model AFTER training so the eval measures the
                # just-updated policy, not the pre-training snapshot. (Off-by-
                # one-epoch skew: the old code evaluated the pre-training model.)
                _atomic_torch_save({"model": model.state_dict()}, cur_path)
                ev_slices = []
                base = args.seed * 100000 + epoch * 1000 + 99999
                chunk = max(1, args.eval_games // args.workers)
                remaining = args.eval_games
                w = 0
                while remaining > 0:
                    n = min(chunk, remaining)
                    ev_slices.append((base + w * chunk, n))
                    remaining -= n
                    w += 1
                ctx = mp.get_context("spawn")
                t_eval0 = time.time()
                with ctx.Pool(min(args.workers, len(ev_slices)),
                              initializer=_worker_init,
                              initargs=(str(cur_path), device, args.d_model,
                                        args.n_layers, args.embed_dim, args.temporal,
                                        args.temp_dim, args.temp_layers,
                                        args.context_len, args.twohot_bins)) as pool:
                    results = pool.starmap(_eval_slice, ev_slices)
                ep["eval_s"] = round(time.time() - t_eval0, 1)
                wins = sum(r[0] for r in results)
                eval_games_run = sum(r[1] for r in results)
            else:
                eval_games_run = 0
                t_eval0 = time.time()
                for g in range(args.eval_games):
                    seed = args.seed * 100000 + epoch * 1000 + 99999 + g
                    team1, team2 = sample_team_pair(seed)
                    state = build_state(team1, team2)
                    rec = play_game(state, pnn, pheur, collect_from_p1=True,
                                    tag=f"ev{g}", max_turns=200, record_steps=False)
                    wins += 1 if rec.won else 0
                    eval_games_run += 1
                ep["eval_s"] = round(time.time() - t_eval0, 1)
            ep["heur_wins"] = wins
            ep["heur_games"] = eval_games_run
            ep["heur_win_rate"] = wins / max(eval_games_run, 1)
            logger.info(
                f"epoch {epoch}: sp_winrate={ep['selfplay_win_rate']:.2f} "
                f"steps={ep['steps']} turns={ep['avg_turns']:.0f} "
                f"vs_heuristic={wins}/{eval_games_run} ({100*wins/max(eval_games_run,1):.0f}%) "
                f"collect={ep['collect_s']:.0f}s train={ep.get('train_s', 0):.0f}s "
                f"eval={ep.get('eval_s', 0):.0f}s elapsed={time.time()-t0:.0f}s")
        else:
            logger.info(
                f"epoch {epoch}: sp_winrate={ep['selfplay_win_rate']:.2f} "
                f"steps={ep['steps']} turns={ep['avg_turns']:.0f} "
                f"collect={ep['collect_s']:.0f}s train={ep.get('train_s', 0):.0f}s "
                f"eval={ep.get('eval_s', 0):.0f}s elapsed={time.time()-t0:.0f}s")

        history.append(ep)
        ckpt_payload = {
            "model": model.state_dict(),
            "epoch": epoch,
            "config": args.__dict__,
            "history": history,
            "trainer": trainer.state_dict(),
        }
        _atomic_torch_save(ckpt_payload, latest)
        if (epoch + 1) % 5 == 0:
            _atomic_torch_save(
                {"model": model.state_dict(), "epoch": epoch},
                ckpt_dir / f"epoch_{epoch:04d}.pt")

        with open(ckpt_dir / "history.json", "w") as f:
            json.dump(history, f, indent=1)

    logger.info("TRAINING COMPLETE")


if __name__ == "__main__":
    main()
