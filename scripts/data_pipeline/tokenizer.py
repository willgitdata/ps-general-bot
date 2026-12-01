#!/usr/bin/env python3
"""Tokenizer: convert parsed battle states into transformer input tensors.

Follows Jaxcalibur's design:
  - 1 battlefield token (weather, terrain, hazards, etc.)
  - 2 active Pokémon tokens (our active + opponent's active)
  - 5 move tokens (4 moves + Struggle)
  - 6 our team tokens
  - 6 opponent team tokens
  - 16 event history tokens
  - 24 matchup tokens (6 of ours × 4 of theirs)
  Total: 60 tokens

Each token is a fixed-size feature vector that gets linearly projected
into the transformer's d_model dimension.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger("tokenizer")


# ─── Vocabulary tables ─────────────────────────────────────────────────
# We use embedding indices for categorical features.
# These are populated from gen9randombattle data.

# For efficiency, we use a simple hash-to-index approach for species/moves/etc.
# In production, you'd build a full vocabulary from the Showdown data files.

MAX_SPECIES = 1500   # Gen 9 has ~1200 species forms
MAX_MOVES = 1000     # Gen 9 has ~900 moves  
MAX_ABILITIES = 400
MAX_ITEMS = 400
MAX_TYPES = 20

TYPE_LIST = [
    "normal", "fire", "water", "electric", "grass", "ice",
    "fighting", "poison", "ground", "flying", "psychic",
    "bug", "rock", "ghost", "dragon", "dark", "steel", "fairy",
    "stellar", "typeless"
]
TYPE_TO_IDX = {t: i + 1 for i, t in enumerate(TYPE_LIST)}  # 0 = unknown

WEATHER_LIST = ["none", "sunnyday", "raindance", "sandstorm", "snow", "hail",
                "desolateland", "primordialsea", "deltastream"]
WEATHER_TO_IDX = {w: i for i, w in enumerate(WEATHER_LIST)}

TERRAIN_LIST = ["none", "electric", "grassy", "misty", "psychic"]
TERRAIN_TO_IDX = {t: i for i, t in enumerate(TERRAIN_LIST)}

STATUS_LIST = ["none", "brn", "par", "slp", "frz", "psn", "tox", "fnt"]
STATUS_TO_IDX = {s: i for i, s in enumerate(STATUS_LIST)}

# Simple hash function for names → indices
def _name_hash(name: str, max_idx: int) -> int:
    """Hash a name to an index. 0 = unknown/empty."""
    if not name:
        return 0
    import re
    clean = re.sub(r'[^a-z0-9]', '', name.lower())
    if not clean:
        return 0
    h = hash(clean) % (max_idx - 1) + 1
    return h


# ─── Feature dimensions ───────────────────────────────────────────────

# Battlefield token features
BATTLEFIELD_DIM = 32  # weather, terrain, trick_room, turn, hazards for both sides

# Pokemon token features (used for active + team tokens)
POKEMON_DIM = 64  # species_emb, level, hp_frac, status, types, boosts, ability, item, tera

# Move token features
MOVE_DIM = 32  # move_emb, type, power_bucket, accuracy, pp, category

# Event history token features
EVENT_DIM = 32  # event_type, player, pokemon, move

# Matchup token features
MATCHUP_DIM = 24  # pokemon pair info, type effectiveness hints


@dataclass
class TokenizedState:
    """Tokenized representation of a battle state.
    
    All tensors are float32 feature vectors (not yet projected to d_model).
    """
    battlefield: torch.Tensor     # [1, BATTLEFIELD_DIM]
    active_pokemon: torch.Tensor  # [2, POKEMON_DIM] - our active, opp active
    moves: torch.Tensor           # [5, MOVE_DIM] - 4 moves + struggle
    our_team: torch.Tensor        # [6, POKEMON_DIM]
    opp_team: torch.Tensor        # [6, POKEMON_DIM]
    event_history: torch.Tensor   # [16, EVENT_DIM]
    matchups: torch.Tensor        # [24, MATCHUP_DIM]
    
    # Action mask: which actions are legal
    action_mask: torch.Tensor     # [12] - 4 moves + 4 tera+move + 4 switches (simplified)
    
    # Position type IDs for MoE routing
    position_types: torch.Tensor  # [60] - int, which MoE expert to use per position

    def to_flat(self) -> torch.Tensor:
        """Concatenate all tokens into a single sequence."""
        return torch.cat([
            self.battlefield,
            self.active_pokemon,
            self.moves,
            self.our_team,
            self.opp_team,
            self.event_history,
            self.matchups,
        ], dim=0)  # [60, max_dim]


# Position type constants for MoE routing
POS_BATTLEFIELD = 0
POS_ACTIVE = 1
POS_MOVE = 2
POS_OUR_TEAM = 3
POS_OPP_TEAM = 4
POS_EVENT = 5
POS_MATCHUP = 6
NUM_POS_TYPES = 7


def _encode_pokemon(mon_dict: Optional[dict], dim: int = POKEMON_DIM) -> torch.Tensor:
    """Encode a PokemonState dict into a feature vector."""
    feat = torch.zeros(dim)
    if mon_dict is None:
        return feat

    species = mon_dict.get("species", "")
    feat[0] = _name_hash(species, MAX_SPECIES) / MAX_SPECIES  # normalized species hash
    feat[1] = mon_dict.get("level", 100) / 100.0
    feat[2] = mon_dict.get("hp_frac", 1.0)
    feat[3] = mon_dict.get("hp", 100) / max(mon_dict.get("max_hp", 100), 1)

    # Status one-hot (8 slots)
    status = mon_dict.get("status", "")
    status_idx = STATUS_TO_IDX.get(status.lower(), 0)
    if 4 <= 4 + status_idx < dim:
        feat[4 + status_idx] = 1.0

    # Boosts (7 stats × value/6)
    boosts = mon_dict.get("boosts", {})
    for i, stat in enumerate(["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]):
        if 12 + i < dim:
            feat[12 + i] = boosts.get(stat, 0) / 6.0

    # Type encoding
    types = mon_dict.get("types", [])
    for i, t in enumerate(types[:2]):
        idx = TYPE_TO_IDX.get(t.lower(), 0)
        if 19 + i < dim:
            feat[19 + i] = idx / len(TYPE_LIST)

    # Ability/item hashes
    feat[21] = _name_hash(mon_dict.get("ability", ""), MAX_ABILITIES) / MAX_ABILITIES
    feat[22] = _name_hash(mon_dict.get("item", ""), MAX_ITEMS) / MAX_ITEMS

    # Tera
    tera = mon_dict.get("terastallized", "")
    feat[23] = 1.0 if tera else 0.0
    feat[24] = TYPE_TO_IDX.get(tera.lower(), 0) / len(TYPE_LIST) if tera else 0.0

    # Is active
    feat[25] = 1.0 if mon_dict.get("is_active", False) else 0.0

    # Is alive
    feat[26] = 1.0 if mon_dict.get("hp_frac", 0) > 0 else 0.0

    # Move hashes (up to 4)
    moves = mon_dict.get("moves", [])
    for i, m in enumerate(moves[:4]):
        if 27 + i < dim:
            feat[27 + i] = _name_hash(m, MAX_MOVES) / MAX_MOVES

    return feat


def _encode_battlefield(state_dict: dict, dim: int = BATTLEFIELD_DIM) -> torch.Tensor:
    """Encode battlefield (weather, terrain, hazards, turn) into features."""
    feat = torch.zeros(dim)

    # Turn (normalized)
    feat[0] = min(state_dict.get("turn", 0) / 100.0, 1.0)

    # Weather one-hot
    weather = state_dict.get("weather", "")
    w_idx = WEATHER_TO_IDX.get(weather.lower(), 0)
    if 1 + w_idx < dim:
        feat[1 + w_idx] = 1.0

    # Terrain one-hot
    terrain = state_dict.get("terrain", "")
    t_idx = TERRAIN_TO_IDX.get(terrain.lower(), 0)
    if 10 + t_idx < dim:
        feat[10 + t_idx] = 1.0

    # Trick room
    feat[15] = min(state_dict.get("trick_room", 0) / 5.0, 1.0)

    # P1 side conditions
    p1 = state_dict.get("p1", {})
    feat[16] = 1.0 if p1.get("stealth_rock", False) else 0.0
    feat[17] = p1.get("spikes", 0) / 3.0
    feat[18] = p1.get("toxic_spikes", 0) / 2.0
    feat[19] = 1.0 if p1.get("sticky_web", False) else 0.0
    feat[20] = min(p1.get("reflect", 0) / 5.0, 1.0)
    feat[21] = min(p1.get("light_screen", 0) / 5.0, 1.0)

    # P2 side conditions
    p2 = state_dict.get("p2", {})
    feat[22] = 1.0 if p2.get("stealth_rock", False) else 0.0
    feat[23] = p2.get("spikes", 0) / 3.0
    feat[24] = p2.get("toxic_spikes", 0) / 2.0
    feat[25] = 1.0 if p2.get("sticky_web", False) else 0.0
    feat[26] = min(p2.get("reflect", 0) / 5.0, 1.0)
    feat[27] = min(p2.get("light_screen", 0) / 5.0, 1.0)

    return feat


def _encode_move(move_name: str, dim: int = MOVE_DIM) -> torch.Tensor:
    """Encode a move name into features."""
    feat = torch.zeros(dim)
    if not move_name:
        return feat
    feat[0] = _name_hash(move_name, MAX_MOVES) / MAX_MOVES
    feat[1] = 1.0  # move exists
    return feat


def _encode_event(event: dict, dim: int = EVENT_DIM) -> torch.Tensor:
    """Encode a game event into features."""
    feat = torch.zeros(dim)
    if not event:
        return feat

    # Event type
    etype = event.get("type", "")
    event_types = ["move", "switch", "faint", "damage", "heal", "boost",
                   "weather", "status", "other"]
    for i, et in enumerate(event_types):
        if etype == et and i < dim:
            feat[i] = 1.0
            break

    # Player
    player = event.get("player", "")
    feat[9] = 1.0 if player == "p1" else 0.0
    feat[10] = 1.0 if player == "p2" else 0.0

    # Pokemon hash
    feat[11] = _name_hash(event.get("pokemon", ""), MAX_SPECIES) / MAX_SPECIES

    # Detail (move name, etc.)
    feat[12] = _name_hash(event.get("detail", ""), MAX_MOVES) / MAX_MOVES

    return feat


def _encode_matchup(our_mon: Optional[dict], opp_mon: Optional[dict],
                     dim: int = MATCHUP_DIM) -> torch.Tensor:
    """Encode a matchup token between two Pokémon."""
    feat = torch.zeros(dim)
    if our_mon is None or opp_mon is None:
        return feat

    # Species hashes
    feat[0] = _name_hash(our_mon.get("species", ""), MAX_SPECIES) / MAX_SPECIES
    feat[1] = _name_hash(opp_mon.get("species", ""), MAX_SPECIES) / MAX_SPECIES

    # HP fracs
    feat[2] = our_mon.get("hp_frac", 0.0)
    feat[3] = opp_mon.get("hp_frac", 0.0)

    # Type info (simple encoding)
    our_types = our_mon.get("types", [])
    opp_types = opp_mon.get("types", [])
    for i, t in enumerate(our_types[:2]):
        if 4 + i < dim:
            feat[4 + i] = TYPE_TO_IDX.get(t.lower(), 0) / len(TYPE_LIST)
    for i, t in enumerate(opp_types[:2]):
        if 6 + i < dim:
            feat[6 + i] = TYPE_TO_IDX.get(t.lower(), 0) / len(TYPE_LIST)

    # Alive flags
    feat[8] = 1.0 if our_mon.get("hp_frac", 0) > 0 else 0.0
    feat[9] = 1.0 if opp_mon.get("hp_frac", 0) > 0 else 0.0

    return feat


def tokenize_state(state_dict: dict, pov: str = "p1",
                   event_history: list[dict] = None) -> TokenizedState:
    """Tokenize a battle state dict from one player's perspective.
    
    Args:
        state_dict: Serialized BattleState dict
        pov: "p1" or "p2" - which player's perspective
        event_history: Last 16 events (most recent first)
    
    Returns:
        TokenizedState with all feature tensors
    """
    if event_history is None:
        event_history = []

    # Determine our side vs opponent side
    our_side = state_dict.get(pov, {})
    opp_key = "p2" if pov == "p1" else "p1"
    opp_side = state_dict.get(opp_key, {})

    our_pokemon = our_side.get("pokemon", [])
    opp_pokemon = opp_side.get("pokemon", [])

    # 1. Battlefield token [1, BATTLEFIELD_DIM]
    battlefield = _encode_battlefield(state_dict).unsqueeze(0)

    # 2. Active Pokémon tokens [2, POKEMON_DIM]
    our_active_idx = our_side.get("active_index", 0)
    opp_active_idx = opp_side.get("active_index", 0)
    our_active = _encode_pokemon(
        our_pokemon[our_active_idx] if our_active_idx < len(our_pokemon) else None
    )
    opp_active = _encode_pokemon(
        opp_pokemon[opp_active_idx] if opp_active_idx < len(opp_pokemon) else None
    )
    active_pokemon = torch.stack([our_active, opp_active])

    # 3. Move tokens [5, MOVE_DIM] (4 moves + Struggle)
    active_mon = our_pokemon[our_active_idx] if our_active_idx < len(our_pokemon) else {}
    active_moves = active_mon.get("moves", [])
    move_tensors = []
    for i in range(4):
        move_name = active_moves[i] if i < len(active_moves) else ""
        move_tensors.append(_encode_move(move_name))
    move_tensors.append(_encode_move("struggle"))  # Always have Struggle
    moves = torch.stack(move_tensors)

    # 4. Our team tokens [6, POKEMON_DIM]
    our_team_tensors = []
    for i in range(6):
        mon = our_pokemon[i] if i < len(our_pokemon) else None
        our_team_tensors.append(_encode_pokemon(mon))
    our_team = torch.stack(our_team_tensors)

    # 5. Opponent team tokens [6, POKEMON_DIM]
    opp_team_tensors = []
    for i in range(6):
        mon = opp_pokemon[i] if i < len(opp_pokemon) else None
        opp_team_tensors.append(_encode_pokemon(mon))
    opp_team = torch.stack(opp_team_tensors)

    # 6. Event history tokens [16, EVENT_DIM]
    event_tensors = []
    for i in range(16):
        event = event_history[i] if i < len(event_history) else {}
        event_tensors.append(_encode_event(event))
    event_hist = torch.stack(event_tensors)

    # 7. Matchup tokens [24, MATCHUP_DIM] - each of our 6 × top 4 opponents
    # Pick top 4 opponent Pokémon (alive, highest HP, or most recently seen)
    alive_opp = [(i, mon) for i, mon in enumerate(opp_pokemon) if mon.get("hp_frac", 0) > 0]
    alive_opp.sort(key=lambda x: x[1].get("hp_frac", 0), reverse=True)
    top_opp = alive_opp[:4]
    # Pad to 4 if fewer alive
    while len(top_opp) < 4:
        top_opp.append((len(top_opp), None))

    matchup_tensors = []
    for i in range(6):
        our_mon = our_pokemon[i] if i < len(our_pokemon) else None
        for j, (_, opp_mon) in enumerate(top_opp):
            matchup_tensors.append(_encode_matchup(our_mon, opp_mon))
    matchups = torch.stack(matchup_tensors)

    # Action mask [12]: 4 moves + 4 tera+moves + 4 switches
    # (simplified — full implementation would check move PP, fainted mons, etc.)
    action_mask = torch.zeros(12)
    # Available moves
    for i in range(min(len(active_moves), 4)):
        action_mask[i] = 1.0  # move i
        action_mask[4 + i] = 1.0  # tera + move i (if tera available)
    if not active_moves:
        action_mask[0] = 1.0  # Struggle
    # Available switches
    for i, mon in enumerate(our_pokemon):
        if i != our_active_idx and mon.get("hp_frac", 0) > 0 and i < 4:
            action_mask[8 + i] = 1.0

    # Position type IDs for MoE routing
    pos_types = torch.tensor(
        [POS_BATTLEFIELD] * 1 +
        [POS_ACTIVE] * 2 +
        [POS_MOVE] * 5 +
        [POS_OUR_TEAM] * 6 +
        [POS_OPP_TEAM] * 6 +
        [POS_EVENT] * 16 +
        [POS_MATCHUP] * 24,
        dtype=torch.long
    )

    return TokenizedState(
        battlefield=battlefield,
        active_pokemon=active_pokemon,
        moves=moves,
        our_team=our_team,
        opp_team=opp_team,
        event_history=event_hist,
        matchups=matchups,
        action_mask=action_mask,
        position_types=pos_types,
    )


# ─── Dataset ──────────────────────────────────────────────────────────

# Feature dimensions per position type (for linear projection to d_model)
FEATURE_DIMS = {
    POS_BATTLEFIELD: BATTLEFIELD_DIM,
    POS_ACTIVE: POKEMON_DIM,
    POS_MOVE: MOVE_DIM,
    POS_OUR_TEAM: POKEMON_DIM,
    POS_OPP_TEAM: POKEMON_DIM,
    POS_EVENT: EVENT_DIM,
    POS_MATCHUP: MATCHUP_DIM,
}

# Max feature dim (for padding)
MAX_FEAT_DIM = max(FEATURE_DIMS.values())
NUM_TOKENS = 60  # 1 + 2 + 5 + 6 + 6 + 16 + 24
NUM_ACTIONS = 12  # 4 moves + 4 tera+move + 4 switches (simplified from full 11)


class BattleDataset(torch.utils.data.Dataset):
    """PyTorch dataset of tokenized battle states from parsed replays.
    
    Each item: (tokens, position_types, action_mask, action, won)
    """

    def __init__(self, data_dir: str | Path, min_rating: int = 0):
        self.samples: list[dict] = []
        data_dir = Path(data_dir)

        # Load preprocessed data
        for path in sorted(data_dir.glob("*.jsonl")):
            with open(path) as f:
                for line in f:
                    try:
                        sample = json.loads(line)
                        if (sample.get("rating") or 0) >= min_rating:
                            self.samples.append(sample)
                    except json.JSONDecodeError:
                        continue

        logger.info(f"Loaded {len(self.samples)} samples from {data_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        state = sample["state"]
        pov = sample.get("pov", "p1")
        events = sample.get("events", [])
        action = sample["action"]
        won = sample.get("won", False)

        tok = tokenize_state(state, pov=pov, event_history=events)
        
        # Pad all tokens to MAX_FEAT_DIM and stack
        padded_tokens = []
        for tensor_name in ["battlefield", "active_pokemon", "moves",
                           "our_team", "opp_team", "event_history", "matchups"]:
            t = getattr(tok, tensor_name)
            if t.dim() == 1:
                t = t.unsqueeze(0)
            # Pad feature dim
            if t.shape[-1] < MAX_FEAT_DIM:
                t = F.pad(t, (0, MAX_FEAT_DIM - t.shape[-1]))
            padded_tokens.append(t)

        tokens = torch.cat(padded_tokens, dim=0)  # [60, MAX_FEAT_DIM]

        return {
            "tokens": tokens,
            "position_types": tok.position_types,
            "action_mask": tok.action_mask,
            "action": torch.tensor(action, dtype=torch.long),
            "won": torch.tensor(1.0 if won else 0.0),
        }
