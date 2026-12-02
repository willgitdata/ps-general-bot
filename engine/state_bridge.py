"""Bridge: poke_engine.State -> the PolicyValueNetwork's expected tensor layout.

This mirrors model/features.py (the poke-env BattleFeaturizer) semantics but
reads from a headless poke_engine.State, so self-play training and server eval
feed the network nearly-identical inputs.

Known, accepted divergence for M1: poke-env features use *base* stats (35kern
/255), poke_engine exposes *computed level stats* (/255 here). ~20% scale shift
on 6 of 173 features; RL learns on win/loss so this is tolerable, and a unified
evaluator is a later phase.

Action space (13, per model/features.py):
  0-3   : use move 0-3
  4-7   : use move 0-3 + Terastallize
  8-12  : switch to bench slot 0-4
"""
from __future__ import annotations

from typing import Optional

import torch

import poke_engine

from model.features import (
    NUM_ACTIONS,
    NUM_POKEMON_SLOTS,
    POKEMON_ID_DIM,
    POKEMON_TOTAL_CONT,
    FIELD_DIM,
    NUM_TYPES,
    NUM_STATUS,
    STAT_DIM,
    BOOST_DIM,
    MOVE_CONT_DIM,
)
from model.vocab import VocabSet

# Showdown/PokemonType enum ordering: value-1 == index (Normal=1 -> idx 0)
_TYPE_INDEX = {
    "normal": 0, "fighting": 1, "flying": 2, "poison": 3, "ground": 4,
    "rock": 5, "bug": 6, "ghost": 7, "steel": 8, "fire": 9, "water": 10,
    "grass": 11, "electric": 12, "psychic": 13, "ice": 14, "dragon": 15,
    "dark": 16, "fairy": 17,
}
_STATUS_INDEX = {"brn": 0, "fnt": 1, "frz": 2, "par": 3, "psn": 4, "slp": 5, "tox": 6}

# poke_engine Move has no category/type/bp — backfill from Showdown data
_MOVE_ATTRS: dict = {}


def _load_move_attrs() -> dict:
    global _MOVE_ATTRS
    if _MOVE_ATTRS:
        return _MOVE_ATTRS
    from engine.game_data import load_move_attrs
    _MOVE_ATTRS = load_move_attrs()
    return _MOVE_ATTRS


def _type_idx(name: str) -> int:
    return _TYPE_INDEX.get(name.lower(), -1)


class HeadlessFeaturizer:
    """Stateful? No — stateless converter, mirrors BattleFeaturizer."""

    def __init__(self, vocabs: VocabSet):
        self.v = vocabs
        self.move_attrs = _load_move_attrs()

    # ------------------------------------------------------------------
    def featurize(
        self,
        state: poke_engine.State,
        our_side: int,          # 1 = side_one (we are side one), 2 = side_two
        turn: int,
        opp_revealed_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """Return dict with keys matching RolloutBatch needs:
        pokemon_ids (2,6,7), pokemon_cont (2,6,173), field (FIELD_DIM,),
        action_mask (13,). Our side = index 0.
        """
        side_self = state.side_one if our_side == 1 else state.side_two
        side_opp = state.side_two if our_side == 1 else state.side_one

        pids = torch.zeros(2, NUM_POKEMON_SLOTS, POKEMON_ID_DIM, dtype=torch.long)
        pcont = torch.zeros(2, NUM_POKEMON_SLOTS, POKEMON_TOTAL_CONT)

        # The opponent's ACTIVE mon (may be None/fainted) — needed for each
        # active mon's per-move matchup-damage features (Jaxcalibur matchup).
        def _active_mon(side):
            idx = int(side.active_index)
            if 0 <= idx < len(side.pokemon) and side.pokemon[idx].hp > 0:
                return side.pokemon[idx]
            return None

        for i, (side, known) in enumerate([(side_self, True), (side_opp, False)]):
            slots = self._order_team(side)
            other_active = _active_mon(side_opp if i == 0 else side_self)
            for j, mon in enumerate(slots):
                if mon is None:
                    continue
                if not known and not self._revealed(side, mon):
                    # Unrevealed: leave zeros (network learns "unknown")
                    continue
                # matchup features only meaningful for the active mon vs the
                # other side's active; bench mons get zeros (their damage comes
                # later after a switch).
                opp_for_matchup = other_active if j == 0 else None
                ids, cont = self._encode_pokemon(mon, side, opp_for_matchup)
                pids[i, j] = ids
                pcont[i, j] = cont

        field = self._encode_field(state, turn)
        action_mask = self._build_action_mask(state, side_self, our_side)

        return {
            "pokemon_ids": pids,
            "pokemon_cont": pcont,
            "field": field,
            "action_mask": action_mask,
        }

    # ------------------------------------------------------------------
    def _order_team(self, side: poke_engine.Side) -> list:
        """[active, bench_0..bench_4], padded with None. Active = slot 0."""
        slots: list = [None] * NUM_POKEMON_SLOTS
        active_idx = int(side.active_index)
        bench = [m for i, m in enumerate(side.pokemon) if i != active_idx]
        if 0 <= active_idx < len(side.pokemon):
            slots[0] = side.pokemon[active_idx]
        # bench sorted by id for determinism
        bench.sort(key=lambda m: m.id)
        for i, mon in enumerate(bench[: NUM_POKEMON_SLOTS - 1]):
            slots[i + 1] = mon
        return slots

    def _revealed(self, side: poke_engine.Side, mon) -> bool:
        """For opponent: active + anything that has taken/spread info is
        'revealed'. M1 simplification: only the active is revealed."""
        return int(side.active_index) < len(side.pokemon) and (
            side.pokemon[int(side.active_index)].id == mon.id
        )

    # ------------------------------------------------------------------
    def _enc_id(self, vocab, token: str) -> int:
        """Vocab lookup with unk fallback (Vocab has __getitem__, not .get).

        Engine UpperCases ids after the first apply_instructions; vocabs are
        lowercase, so normalize."""
        for t in (token, token.lower(), token.upper()):
            try:
                return vocab[t]
            except KeyError:
                continue
        return vocab.unk_idx()

    def _encode_pokemon(self, mon: poke_engine.Pokemon, side,
                        opp_active: Optional[poke_engine.Pokemon] = None) -> tuple:
        ids = torch.zeros(POKEMON_ID_DIM, dtype=torch.long)
        cont = torch.zeros(POKEMON_TOTAL_CONT)

        ids[0] = self._enc_id(self.v.species, mon.id)
        if mon.ability:
            ids[1] = self._enc_id(self.v.abilities, mon.ability.lower())
        if mon.item:
            ids[2] = self._enc_id(self.v.items, mon.item.lower())
        for j, mv in enumerate(mon.moves[:4]):
            ids[3 + j] = self._enc_id(self.v.moves, mv.id)

        off = 0
        cont[off] = min(1.0, mon.hp / max(mon.maxhp, 1))
        off += 1

        status = (mon.status or "").lower()
        if status in _STATUS_INDEX:
            cont[off + _STATUS_INDEX[status]] = 1.0
        off += NUM_STATUS

        for tname in mon.types:
            ti = _type_idx(tname)
            if ti >= 0:
                cont[off + ti] = 1.0
        off += NUM_TYPES

        stats = [mon.maxhp, mon.attack, mon.defense,
                 mon.special_attack, mon.special_defense, mon.speed]
        for si, v in enumerate(stats):
            cont[off + si] = min(1.0, v / 255.0)
        off += STAT_DIM

        boosts = [side.attack_boost, side.defense_boost, side.special_attack_boost,
                  side.special_defense_boost, side.speed_boost,
                  side.accuracy_boost, side.evasion_boost]
        for bi, b in enumerate(boosts):
            cont[off + bi] = b / 6.0
        off += BOOST_DIM

        ti = _type_idx(mon.tera_type or "normal")
        if ti >= 0:
            cont[off + ti] = 1.0
        off += NUM_TYPES

        # flags: is_active, is_terastallized, fainted, revealed
        cont[off] = 1.0 if side.pokemon[int(side.active_index)].id == mon.id else 0.0
        cont[off + 1] = 1.0 if mon.terastallized else 0.0
        cont[off + 2] = 1.0 if mon.hp <= 0 else 0.0
        cont[off + 3] = 1.0  # we know our own team
        off += 4

        for j in range(4):
            moff = off + j * MOVE_CONT_DIM
            if j < len(mon.moves):
                mv = mon.moves[j]
                attrs = self.move_attrs.get(mv.id.lower(), {})
                bp = attrs.get("bp", 0) or 0
                acc = attrs.get("accuracy", 100)
                if acc is True:
                    acc = 100
                cont[moff] = bp / 250.0
                cont[moff + 1] = (acc or 0) / 100.0
                pp_frac = (mv.pp / 100.0) if mv.pp else 1.0  # engine pp = actual count
                # NOTE: engine move pp is current-count; normalize vs usual 100?
                cont[moff + 2] = min(1.0, pp_frac)
                cat = attrs.get("category", "Status")
                if cat == "Physical":
                    cont[moff + 3] = 1.0
                elif cat == "Special":
                    cont[moff + 4] = 1.0
                else:
                    cont[moff + 5] = 1.0
                ti = _type_idx(attrs.get("type", "Normal"))
                if ti >= 0:
                    cont[moff + 6 + ti] = 1.0
                cont[moff + 6 + NUM_TYPES] = (attrs.get("priority", 0) or 0) / 7.0
                # --- matchup-damage features (off at 6+NUM_TYPES+1, +2) ---
                # Give the net the move-quality signal the heuristic optimizes:
                #   type_mult vs opp active, and estimated damage vs opp active.
                # This unblocks move-selection BC (was ~70%; the net couldn't
                # rediscover the damage formula from static features).
                if opp_active is not None and opp_active.hp > 0:
                    from engine.game_data import (damage_multiplier,
                                                  estimate_move_damage)
                    md = attrs.get("type", "Normal").upper()
                    cont[moff + 6 + NUM_TYPES + 1] = damage_multiplier(md, opp_active) / 4.0
                    est = estimate_move_damage(mv.id, mon, opp_active)
                    cont[moff + 6 + NUM_TYPES + 2] = min(1.0, est / 2000.0)

        return ids, cont

    # ------------------------------------------------------------------
    def _encode_field(self, state: poke_engine.State, turn: int) -> torch.Tensor:
        import math
        field = torch.zeros(FIELD_DIM)
        off = 0
        # weather (8 kinds + NONE)
        w_map = list(poke_engine.Weather)
        try:
            field[off + w_map.index(state.weather)] = 1.0
        except ValueError:
            pass
        off += 9  # match features.py NUM_WEATHER=9

        # terrain (5)
        t_map = list(poke_engine.Terrain)
        try:
            field[off + t_map.index(state.terrain)] = 1.0
        except ValueError:
            pass
        off += 5

        # trick room
        if state.trick_room:
            field[off] = 1.0
        off += 1

        # side conditions (19 per side) - naive: turn>0 marker in place of
        # full SC encoding; M1 keeps this coarse (hazards do matter later).
        off += 0
        # our side conditions coarse: count nonzero side_conditions of each side
        for si, side in enumerate((state.side_one, state.side_two)):
            sc = side.side_conditions
            flags = [
                sc.spikes > 0, sc.stealth_rock > 0, sc.toxic_spikes > 0,
                sc.sticky_web > 0, sc.reflect > 0, sc.light_screen > 0,
                sc.tailwind > 0,
            ]
            for k, v in enumerate(flags):
                field[off + k] = 1.0 if v else 0.0
            off += 7
        # turn placeholder (log1p)
        field[off] = math.log1p(turn) / 5.0
        return field

    # ------------------------------------------------------------------
    def _build_action_mask(
        self, state: poke_engine.State, side_self: poke_engine.Side, our_side: int
    ) -> torch.Tensor:
        mask = torch.zeros(NUM_ACTIONS)
        active = side_self.pokemon[int(side_self.active_index)]
        if active.hp > 0:
            for i, mv in enumerate(active.moves[:4]):
                mask[i] = 1.0
                if not active.terastallized and mv.pp > 0:
                    mask[4 + i] = 1.0
        # switches: bench alive
        bench_idx = 0
        for i, mon in enumerate(side_self.pokemon):
            if i == int(side_self.active_index):
                continue
            if mon.hp > 0 and bench_idx < 5:
                mask[8 + bench_idx] = 1.0
                bench_idx += 1
        if mask.sum() == 0:
            mask[0] = 1.0  # forced fallback (shouldn't happen)
        return mask

    # ------------------------------------------------------------------
    def action_to_move_string(
        self,
        state: poke_engine.State,
        our_side: int,
        action_idx: int,
    ) -> str:
        """Convert a model action index to the engine move-string (move id or
        bare pokemon id for switches)."""
        side = state.side_one if our_side == 1 else state.side_two
        active = side.pokemon[int(side.active_index)]
        if action_idx < 4:
            if action_idx < len(active.moves):
                return active.moves[action_idx].id
            return active.moves[0].id
        if action_idx < 8:
            mi = action_idx - 4
            if mi < len(active.moves):
                return active.moves[mi].id
            return active.moves[0].id
        # switch
        si = action_idx - 8
        bench = [m for i, m in enumerate(side.pokemon)
                 if i != int(side.active_index) and m.hp > 0]
        bench.sort(key=lambda m: m.id)
        if si < len(bench):
            return bench[si].id
        if bench:
            return bench[0].id
        return active.moves[0].id if active.moves else ""


def build_featurizer(vocabs: VocabSet) -> HeadlessFeaturizer:
    return HeadlessFeaturizer(vocabs)
