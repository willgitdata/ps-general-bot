"""Headless random-battle game loop + a faithful port of poke-env's
SimpleHeuristicsPlayer, both running directly on poke_engine (no Showdown server).

Why this matters (M1 ruler):
- poke-env's SimpleHeuristicsPlayer is the M1 gate. It is a pure function of
  battle state (stats, types, moves, field), so it ports 1:1 to engine state —
  using the SAME type chart (poke_env GenData) and the same formulas, so the
  headless version plays the exact same opponent we measure against on the
  server.
- The game loop feeds the PPO trainer with (state-features, action, logprob,
  value, reward) records at engine speed — the step that unblocks a clean M1
  signal.

Moves in generate_instructions are: move-id strings, OR bare lowercase pokemon
id to switch (verified on poke_engine 0.0.48).

Policy protocol: a policy is a callable (state, our_side:int) -> (move_string,
StepRecord|None). The StepRecord (with features/action/log_prob/value) is
returned by NN policies at decision time; heuristic policies may return None
(their decisions aren't training data — only used as opponents/eval).
"""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

import poke_engine

from engine.game_data import load_move_attrs, load_type_chart
from engine.wrapper import apply_branch, result_branches
from model.features import NUM_ACTIONS

logger = logging.getLogger(__name__)

MAX_TURNS = 200

# Sentinel prev-action id: NUM_ACTIONS means "no previous action" (first turn).
# The temporal net's prev_action_embed has NUM_ACTIONS + 1 rows.
NO_PREV_ACTION = NUM_ACTIONS


# ---------------------------------------------------------------------------
# Game state helpers
# ---------------------------------------------------------------------------

def side_alive(side: poke_engine.Side) -> bool:
    return any(m.hp > 0 for m in side.pokemon)


def game_over(state: poke_engine.State) -> Optional[int]:
    """None ongoing, 1 = side_one won, 2 = side_two won, 0 = draw."""
    a1, a2 = side_alive(state.side_one), side_alive(state.side_two)
    if a1 and not a2:
        return 1
    if a2 and not a1:
        return 2
    if not a1 and not a2:
        return 0
    return None


def active_mon(side: poke_engine.Side) -> poke_engine.Pokemon:
    return side.pokemon[int(side.active_index)]


def bench_mons(side: poke_engine.Side) -> list[poke_engine.Pokemon]:
    ai = int(side.active_index)
    return [m for i, m in enumerate(side.pokemon) if i != ai and m.hp > 0]


# ---------------------------------------------------------------------------
# SimpleHeuristicsPlayer faithful port (one decision; no poke-env objects)
# ---------------------------------------------------------------------------

_MOVE_ATTRS = load_move_attrs()
_TYPE_CHART = load_type_chart()

# The engine UPPERCASES all ids after the first apply_instructions, so every
# lookup must normalize to lowercase (dicts are keyed lowercase).
def _norm(s: str) -> str:
    return s.lower()


# Showdown move id -> SideConditions field name
_HAZARD_FIELD = {
    "spikes": "spikes",
    "stealthrock": "stealth_rock",
    "stickyweb": "sticky_web",
    "toxicspikes": "toxic_spikes",
}
_SETUP_MOVES = {
    "swordsdance", "dragondance", "nastyplot", "calmmind", "quiverdance",
    "bulkup", "agility", "rockpolish", "irondefense", "amnesia",
    "cosmicpower", "stockpile", "tailglow", "shellsmash", "sheltershell",
}
ANTI_HAZARDS_MOVES = {"rapidspin", "defog"}
SPEED_TIER_COEF = 0.1
HP_FRACTION_COEF = 0.4
SWITCH_OUT_MATCHUP_THRESHOLD = -2


def _types(mon: poke_engine.Pokemon) -> list[str]:
    return [t.upper() for t in mon.types if t and t.lower() != "typeless"]


def _damage_multiplier(attacking_type: str, defender: poke_engine.Pokemon) -> float:
    mult = 1.0
    for t in _types(defender):
        mult *= _TYPE_CHART.get(t, {}).get(attacking_type.upper(), 1.0)
    return mult


def _stat_estimation(mon: poke_engine.Pokemon, side: poke_engine.Side, stat: str) -> float:
    base = {
        "atk": mon.attack, "spa": mon.special_attack, "def": mon.defense,
        "spd": mon.special_defense, "spe": mon.speed,
    }.get(stat, mon.attack)
    boost = {
        "atk": side.attack_boost, "spa": side.special_attack_boost,
        "def": side.defense_boost, "spd": side.special_defense_boost,
        "spe": side.speed_boost,
    }.get(stat, 0)
    if boost > 1:
        b = (2 + boost) / 2
    else:
        b = 2 / (2 - boost)
    return ((2 * base + 31) + 5) * b


def _estimate_matchup(mon, side, opponent, opp_side) -> float:
    score = 0.0
    my_types = _types(mon)
    opp_types = _types(opponent)
    if my_types:
        score = max(_damage_multiplier(t, opponent) for t in my_types)
    if opp_types:
        score -= max(_damage_multiplier(t, mon) for t in opp_types)
    if mon.speed > opponent.speed:
        score += SPEED_TIER_COEF
    elif opponent.speed > mon.speed:
        score -= SPEED_TIER_COEF
    score += (mon.hp / max(mon.maxhp, 1)) * HP_FRACTION_COEF
    score -= (opponent.hp / max(opponent.maxhp, 1)) * HP_FRACTION_COEF
    return score


def _has_hazards(sc) -> bool:
    return any([sc.spikes > 0, sc.stealth_rock > 0,
                sc.toxic_spikes > 0, sc.sticky_web > 0])


def heuristic_action(state: poke_engine.State, our_side: int) -> str:
    """Faithful port of SimpleHeuristicsPlayer.choose_singles_move.

    Returns an engine move-string (move id or bare pokemon id for a switch).
    """
    side = state.side_one if our_side == 1 else state.side_two
    opp_side = state.side_two if our_side == 1 else state.side_one
    active = active_mon(side)
    opponent = active_mon(opp_side)

    if active.hp <= 0:
        bench = bench_mons(side)
        return bench[0].id if bench else ""

    switches = bench_mons(side)
    physical_ratio = _stat_estimation(active, side, "atk") / max(
        _stat_estimation(opponent, opp_side, "def"), 1)
    special_ratio = _stat_estimation(active, side, "spa") / max(
        _stat_estimation(opponent, opp_side, "spd"), 1)

    available_moves = [m for m in active.moves if m.pp > 0 and not m.disabled]

    if available_moves and (
        not _should_switch_out(active, side, opponent, opp_side, switches)
        or not switches
    ):
        n_remaining = sum(1 for m in side.pokemon if m.hp > 0)
        n_opp_remaining = sum(1 for m in opp_side.pokemon if m.hp > 0)
        opp_sc = opp_side.side_conditions
        our_sc = side.side_conditions

        for move in available_moves:
            field_name = _HAZARD_FIELD.get(_norm(move.id))
            if (
                n_opp_remaining >= 3 and field_name
                and not getattr(opp_sc, field_name, False)
            ):
                return move.id

        if _has_hazards(our_sc) and n_remaining >= 2:
            for move in available_moves:
                if _norm(move.id) in ANTI_HAZARDS_MOVES:
                    return move.id

        if (
            active.hp >= active.maxhp
            and _estimate_matchup(active, side, opponent, opp_side) > 0
        ):
            for move in available_moves:
                if _norm(move.id) in _SETUP_MOVES:
                    return move.id

        best_move, best_score = None, -1.0
        for move in available_moves:
            attrs = _MOVE_ATTRS.get(_norm(move.id), {})
            bp = attrs.get("bp", 0) or 0
            mtype = (attrs.get("type") or "Normal").upper()
            acc = attrs.get("accuracy", 100)
            if acc is True or acc is None:
                acc = 100
            cat = attrs.get("category", "Status")
            ratio = physical_ratio if cat == "Physical" else (
                special_ratio if cat == "Special" else 1.0)
            stab = 1.5 if mtype in _types(active) else 1.0
            score = bp * stab * ratio * acc * _damage_multiplier(mtype, opponent)
            if score > best_score:
                best_score, best_move = score, move
        if best_move is not None and best_score > 0:
            return best_move.id

    if switches:
        return max(
            switches,
            key=lambda s: _estimate_matchup(s, side, opponent, opp_side),
        ).id

    if available_moves:
        return available_moves[0].id
    bench = bench_mons(side)
    return bench[0].id if bench else ""


def _should_switch_out(active, side, opponent, opp_side, switches) -> bool:
    if any(_estimate_matchup(m, side, opponent, opp_side) > 0 for m in switches):
        if side.defense_boost <= -3 or side.special_defense_boost <= -3:
            return True
        if side.attack_boost <= -3 and active.attack >= active.special_attack:
            return True
        if side.special_attack_boost <= -3 and active.attack <= active.special_attack:
            return True
        if _estimate_matchup(active, side, opponent, opp_side) < SWITCH_OUT_MATCHUP_THRESHOLD:
            return True
    return False


def force_switch_move(state: poke_engine.State, our_side: int) -> str:
    side = state.side_one if our_side == 1 else state.side_two
    bench = bench_mons(side)
    if not bench:
        return ""
    bench.sort(key=lambda m: m.id)
    return bench[0].id


# ---------------------------------------------------------------------------
# NN policy wrapper (returns move string + StepRecord for PPO training)
# ---------------------------------------------------------------------------

@dataclass
class StepRecord:
    features: dict
    action: int
    log_prob: float
    value: float
    reward: float = 0.0
    done: bool = False
    opp_action: int = -1
    opp_tera: int = -1
    # Temporal-net fields (v2): the per-turn embedding computed by the worker
    # (used to rebuild each sample's K-turn history at batch time), plus the
    # previous action / reward classes for the current turn's token.
    turn_emb: Optional[object] = None   # np.ndarray (temp_dim,) float32
    prev_action: int = -1               # -1 = first turn (no prev action)
    prev_reward: int = 0                # 0/1 win class of the PREVIOUS turn


@dataclass
class GameRecord:
    steps: list[StepRecord] = field(default_factory=list)
    won: Optional[bool] = None
    n_turns: int = 0
    tag: str = ""


def nn_policy(model, featurizer, device, temperature: float = 1.0, noise: float = 0.0,
              temporal: bool = False, context_len: int = 48):
    """Build an NN policy closure: (state, side, turn) -> (move_string, StepRecord).

    With temporal=True (TemporalPolicyValueNetwork), the closure keeps a
    per-game deque of turn embeddings (the encoder output), feeds it to the
    temporal stack, and records turn_emb/prev_action/prev_reward on the step.
    play_game() calls policy.reset() at the start of each game (attribute-based
    hook; plain stateless policies have no reset() and are unaffected).
    """
    import math
    import numpy as np
    from collections import deque

    _state = {
        "hist": None,        # deque of np arrays (temp_dim,) — PREVIOUS turns
        "prev_action": -1,   # action taken on the previous turn (ours)
        "prev_reward": 0,    # 0 (neutral) — win class arrives only at game end
        "n_turns": 0,
    }

    def _reset():
        _state["hist"] = deque(maxlen=context_len)
        _state["prev_action"] = -1
        _state["prev_reward"] = 0
        _state["n_turns"] = 0

    def _policy(state, side, turn=0):
        feat = featurizer.featurize(state, side, turn=turn)
        with torch.no_grad():
            pids = feat["pokemon_ids"].unsqueeze(0).to(device)
            pcont = feat["pokemon_cont"].unsqueeze(0).to(device)
            fld = feat["field"].unsqueeze(0).to(device)
            amask = feat["action_mask"].unsqueeze(0).to(device)

            if temporal:
                # Rebuild the fixed-size history window from the deque
                # (oldest left). Pad any missing turns with zeros.
                K = context_len
                hist = list(_state["hist"])                       # newest last
                hist = hist[-(K - 1):] if K > 1 else []
                n_missing = K - len(hist)
                hist_feats = [np.zeros((model.temp_dim,), dtype=np.float32)] * n_missing + hist
                hist_t = torch.from_numpy(np.stack(hist_feats)).unsqueeze(0).to(device)
                bmask = np.zeros(K, dtype=bool)
                bmask[n_missing:] = True
                hist_mask = torch.from_numpy(bmask).unsqueeze(0).to(device)

                pa = _state["prev_action"] if _state["prev_action"] >= 0 else NO_PREV_ACTION
                pr = _state["prev_reward"]
                cur_emb = model.encode_turn(pids, pcont, fld)  # (1, temp_dim)
                out = model.forward(
                    pids, pcont, fld, amask,
                    history_embs=hist_t, history_mask=hist_mask,
                    prev_action=torch.tensor([pa], device=device),
                    prev_reward=torch.tensor([pr], device=device),
                    cur_emb=cur_emb,
                )
                # Append this turn's embedding AFTER the forward (it becomes
                # part of the NEXT turn's history).
                _state["hist"].append(cur_emb[0].cpu().numpy().astype(np.float32))
            else:
                out = model.forward(pids, pcont, fld, amask)

            logits = out.policy_logits
            if temperature is not None and temperature > 0:
                logits = logits / max(temperature, 1e-3)
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
                log_prob = dist.log_prob(action)
            else:
                action = logits.argmax(dim=-1)
                log_prob = torch.zeros_like(action, dtype=torch.float32)
            value = out.value.squeeze(-1)
        a = int(action.item())
        move_str = featurizer.action_to_move_string(state, side, a)

        step = StepRecord(
            features=feat, action=a,
            log_prob=float(log_prob.item()),
            value=float(value.item()),
            turn_emb=(_state["hist"][-1].copy() if temporal else None),
            prev_action=_state["prev_action"],
            prev_reward=_state["prev_reward"],
        )
        # Track for the NEXT turn
        _state["prev_action"] = a
        _state["prev_reward"] = 0
        _state["n_turns"] += 1
        return move_str, step

    if temporal:
        _policy.reset = _reset
    return _policy


def heuristic_policy():
    """Build a heuristic policy closure (opponent/eval; no training data)."""
    def _policy(state, side, turn=0):
        move = heuristic_action(state, side)
        return move, None
    return _policy


def forced_policy():
    """Fallback when side must switch (active fainted) — mechanical, no data."""
    def _policy(state, side, turn=0):
        move = force_switch_move(state, side)
        return move, None
    return _policy


# ---------------------------------------------------------------------------
# Game loop
# ---------------------------------------------------------------------------

def _sample_branch(branches) -> poke_engine.StateInstructions:
    total = sum(b.percentage for b in branches)
    r = random.uniform(0, total)
    acc = 0.0
    for b in branches:
        acc += b.percentage
        if r <= acc:
            return b
    return branches[-1]


def play_game(
    state: poke_engine.State,
    p1_policy: Callable,
    p2_policy: Callable,
    collect_from_p1: bool = True,
    tag: str = "",
    max_turns: int = MAX_TURNS,
    record_steps: bool = True,
) -> GameRecord:
    """Play one full headless game. Policies: (state, side) -> (move, StepRecord|None).

    When collect_from_p1 is True, p1's StepRecords are appended to the game
    record (used for PPO training); p2's records are only used for the aux
    opponent-action targets and are NOT appended (self-play symmetry: we train
    one policy from one perspective per game).
    """
    rec = GameRecord(tag=tag)
    turn = 0
    # Per-game state reset for stateful (temporal) policies
    for pol in (p1_policy, p2_policy):
        reset = getattr(pol, "reset", None)
        if callable(reset):
            reset()
    while turn < max_turns:
        over = game_over(state)
        if over is not None:
            rec.won = (over == 1)
            break

        s1a = active_mon(state.side_one)
        s2a = active_mon(state.side_two)

        # If a side's active fainted, it MUST switch — force it to a bench mon.
        # (The engine needs a valid switch move-string; the policy is bypassed
        #  only on this forced turn, mirroring Showdown's forced-switch prompt.)
        if s1a.hp <= 0:
            m1, s1rec = force_switch_move(state, 1), None
        else:
            m1, s1rec = p1_policy(state, 1, turn)
        if s2a.hp <= 0:
            m2, s2rec = force_switch_move(state, 2), None
        else:
            m2, s2rec = p2_policy(state, 2, turn)

        if not m1 or not m2:
            break  # degenerate; draw

        try:
            branches = result_branches(state, m1, m2)
        except ValueError as e:
            logger.warning("engine reject (%s, %s): %s", m1, m2, e)
            m1 = force_switch_move(state, 1)
            m2 = force_switch_move(state, 2)
            try:
                branches = result_branches(state, m1, m2)
            except ValueError:
                break

        state = apply_branch(state, _sample_branch(branches))
        turn += 1

        # Append our step record (the decision we just made, whose outcome we
        # now know). Reward gets attached at game end.
        if record_steps and collect_from_p1 and s1rec is not None:
            rec.steps.append(s1rec)
        elif record_steps and not collect_from_p1 and s2rec is not None:
            rec.steps.append(s2rec)

    if rec.won is None:
        rec.won = False
    rec.n_turns = turn

    # Attach terminal reward to the last step
    if rec.steps:
        rec.steps[-1].reward = 1.0 if rec.won else 0.0
        rec.steps[-1].done = True
    return rec
