#!/usr/bin/env python3
"""Evaluation: play the trained policy against SimpleHeuristicsPlayer.

Usage:
    # Start Showdown server first:
    #   cd pokemon-showdown && node pokemon-showdown start --no-security
    
    python -m train.evaluate --checkpoint checkpoints/phase1/best_model.pt --battles 100
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Optional

import torch
import numpy as np

from poke_env import AccountConfiguration, ServerConfiguration
from poke_env.player import Player, SimpleHeuristicsPlayer
from poke_env.battle import Battle

from model.transformer import BattleTransformer, ModelConfig, build_model
from model.config import ladder_username, ladder_password
from scripts.data_pipeline.tokenizer import (
    tokenize_state, POS_BATTLEFIELD, POS_ACTIVE, POS_MOVE,
    POS_OUR_TEAM, POS_OPP_TEAM, POS_EVENT, POS_MATCHUP,
    MAX_FEAT_DIM, _name_hash, MAX_MOVES, STATUS_TO_IDX
)

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("evaluate")
logger.setLevel(logging.INFO)


def battle_to_state_dict(battle: Battle, pov: str = "p1") -> dict:
    """Convert a poke-env Battle object into our state dict format."""
    state = {
        "turn": battle.turn,
        "weather": "",
        "terrain": "",
        "trick_room": 0,
    }

    # Weather
    if battle.weather:
        for w in battle.weather:
            state["weather"] = str(w).split(".")[-1].lower()

    # Terrain  
    if battle.fields:
        for f in battle.fields:
            fname = str(f).split(".")[-1].lower()
            if "terrain" in fname:
                state["terrain"] = fname.replace("terrain", "").strip()
            elif "trickroom" in fname or "trick_room" in fname:
                state["trick_room"] = 5

    # Our side
    our_side = {"pokemon": [], "active_index": 0,
                "stealth_rock": False, "spikes": 0, "toxic_spikes": 0,
                "sticky_web": False, "reflect": 0, "light_screen": 0,
                "aurora_veil": 0, "tailwind": 0}

    # Side conditions
    for sc in battle.side_conditions:
        sc_name = str(sc).split(".")[-1].lower()
        if "stealthrock" in sc_name:
            our_side["stealth_rock"] = True
        elif "spikes" in sc_name and "toxic" not in sc_name:
            our_side["spikes"] = battle.side_conditions[sc]
        elif "toxicspikes" in sc_name:
            our_side["toxic_spikes"] = battle.side_conditions[sc]
        elif "stickyweb" in sc_name:
            our_side["sticky_web"] = True
        elif "reflect" in sc_name:
            our_side["reflect"] = 5
        elif "lightscreen" in sc_name:
            our_side["light_screen"] = 5
        elif "auroraveil" in sc_name:
            our_side["aurora_veil"] = 5
        elif "tailwind" in sc_name:
            our_side["tailwind"] = 4

    # Our team
    active_species = battle.active_pokemon.species if battle.active_pokemon else ""
    team_list = list(battle.team.values())
    for i, mon in enumerate(team_list):
        mon_dict = {
            "species": mon.species,
            "level": mon.level,
            "hp": int(mon.current_hp) if mon.current_hp else 0,
            "max_hp": int(mon.max_hp) if mon.max_hp else 100,
            "hp_frac": mon.current_hp_fraction if mon.current_hp_fraction else 0.0,
            "status": str(mon.status).split(".")[-1].lower() if mon.status else "",
            "moves": [str(m) for m in mon.moves.keys()],
            "item": mon.item if mon.item else "",
            "ability": mon.ability if mon.ability else "",
            "types": [str(t).split(".")[-1].lower() for t in mon.types if t],
            "boosts": dict(mon.boosts) if mon.boosts else {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0},
            "terastallized": str(mon.tera_type).split(".")[-1].lower() if getattr(mon, "is_terastallized", False) else "",
            "is_active": mon.species == active_species,
            "slot": i,
        }
        our_side["pokemon"].append(mon_dict)
        if mon.species == active_species:
            our_side["active_index"] = i

    # Opponent side (similar structure)
    opp_side = {"pokemon": [], "active_index": 0,
                "stealth_rock": False, "spikes": 0, "toxic_spikes": 0,
                "sticky_web": False, "reflect": 0, "light_screen": 0,
                "aurora_veil": 0, "tailwind": 0}

    for sc in battle.opponent_side_conditions:
        sc_name = str(sc).split(".")[-1].lower()
        if "stealthrock" in sc_name:
            opp_side["stealth_rock"] = True
        elif "spikes" in sc_name and "toxic" not in sc_name:
            opp_side["spikes"] = battle.opponent_side_conditions[sc]
        elif "toxicspikes" in sc_name:
            opp_side["toxic_spikes"] = battle.opponent_side_conditions[sc]
        elif "stickyweb" in sc_name:
            opp_side["sticky_web"] = True

    opp_active = battle.opponent_active_pokemon
    opp_active_species = opp_active.species if opp_active else ""
    opp_team = list(battle.opponent_team.values())
    for i, mon in enumerate(opp_team):
        mon_dict = {
            "species": mon.species,
            "level": mon.level,
            "hp": int(mon.current_hp) if mon.current_hp else 0,
            "max_hp": int(mon.max_hp) if mon.max_hp else 100,
            "hp_frac": mon.current_hp_fraction if mon.current_hp_fraction else 0.0,
            "status": str(mon.status).split(".")[-1].lower() if mon.status else "",
            "moves": [str(m) for m in mon.moves.keys()],
            "item": mon.item if mon.item else "",
            "ability": mon.ability if mon.ability else "",
            "types": [str(t).split(".")[-1].lower() for t in mon.types if t],
            "boosts": dict(mon.boosts) if mon.boosts else {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0},
            "terastallized": "",
            "is_active": mon.species == opp_active_species,
            "slot": i,
        }
        opp_side["pokemon"].append(mon_dict)
        if mon.species == opp_active_species:
            opp_side["active_index"] = i

    state[pov] = our_side
    opp_key = "p2" if pov == "p1" else "p1"
    state[opp_key] = opp_side

    return state


class TransformerPlayer(Player):
    """poke-env player that uses the trained transformer for action selection."""

    def __init__(self, model: BattleTransformer, device: torch.device,
                 temperature: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.device = device
        self.temperature = temperature
        self.event_history: list[dict] = []

    def choose_move(self, battle: Battle):
        """Choose an action using the trained model."""
        try:
            return self._choose_move_model(battle)
        except Exception as e:
            logger.warning(f"Model inference failed: {e}, using random")
            return self.choose_random_move(battle)

    def _choose_move_model(self, battle: Battle):
        """Model-based action selection."""
        # Convert battle to state dict
        state_dict = battle_to_state_dict(battle, pov="p1")

        # Tokenize
        tok = tokenize_state(state_dict, pov="p1", event_history=self.event_history[-16:])

        # Pad and stack tokens
        import torch.nn.functional as Fpad
        padded_tokens = []
        for tensor_name in ["battlefield", "active_pokemon", "moves",
                           "our_team", "opp_team", "event_history", "matchups"]:
            t = getattr(tok, tensor_name)
            if t.dim() == 1:
                t = t.unsqueeze(0)
            if t.shape[-1] < MAX_FEAT_DIM:
                t = Fpad.pad(t, (0, MAX_FEAT_DIM - t.shape[-1]))
            padded_tokens.append(t)

        tokens = torch.cat(padded_tokens, dim=0).unsqueeze(0).to(self.device)
        pos_types = tok.position_types.unsqueeze(0).to(self.device)

        # Build action mask from actual available moves
        action_mask = torch.zeros(1, 12)
        available_moves = battle.available_moves
        available_switches = battle.available_switches

        for i, move in enumerate(available_moves[:4]):
            action_mask[0, i] = 1.0  # normal move
            if battle.can_tera:
                action_mask[0, 4 + i] = 1.0  # tera + move

        team_list = list(battle.team.values())
        # Switch actions in training labels + the model's switch head use TEAM
        # slot index (preprocess: action = 8 + team_slot). So mask 8+j for each
        # bench mon at team slot j, and execution below must map the model's
        # action 8+j back to that same mon by slot identity, NOT by
        # available_switches[] position (different index space -> phantom
        # actions that fell to random).
        slot_of = {}
        for j, tmon in enumerate(team_list):
            slot_of[id(tmon)] = j
        for i, mon in enumerate(available_switches):
            j = slot_of.get(id(mon))
            if j is None:
                # fallback: match by species (rare duplicates ambiguous, ok)
                j = next((k for k, t in enumerate(team_list) if t.species == mon.species
                         and id(t) != id(battle.active_pokemon)), i)
            if j is not None and j < 4:
                action_mask[0, 8 + j] = 1.0

        action_mask = action_mask.to(self.device)

        # Forward pass
        with torch.no_grad():
            outputs = self.model(tokens, pos_types, action_mask)

        logits = outputs["policy_logits"][0]

        # Numerical stability: subtract max and mask illegal actions before
        # softmax, so -inf masked logits and large magnitudes can't produce NaN.
        logits = logits.masked_fill(action_mask[0] == 0, float("-inf"))
        logits = logits.float()

        # If everything is -inf (rare: fully-masked position), fall back to
        # random legal play instead of NaN-ing softmax.
        if not torch.isfinite(logits).any():
            legal = (action_mask[0] == 1).nonzero(as_tuple=True)[0]
            if legal.numel():
                logger.warning("all logits -inf; uniform over legal actions")
                return self._choose_uniform_legal(battle, action_mask)
            logger.warning("no legal actions in mask; pure random")
            return self.choose_random_move(battle)

        # subtract the true max (NOT clamp_min(0), which breaks when legal
        # logits are negative) for numerically-stable softmax.
        logits = logits - logits.max()

        # Apply temperature
        if self.temperature > 0:
            probs = torch.softmax(logits / max(self.temperature, 1e-6), dim=-1)
            probs = probs.clamp_min(1e-8)
            probs = probs / probs.sum()
            action = torch.multinomial(probs, 1).item()
        else:
            action = logits.argmax().item()

        # Convert action to poke-env order
        if action < 4:
            # Normal move
            if action < len(available_moves):
                return self.create_order(available_moves[action])
        elif action < 8:
            # Tera + move
            move_idx = action - 4
            if move_idx < len(available_moves) and battle.can_tera:
                return self.create_order(available_moves[move_idx], terastallize=True)
        else:
            # Switch: action 8+j -> bench mon at TEAM slot j (matches mask and
            # training labels). Map back to the available_switches entry whose
            # team slot is j; do NOT index available_switches by (action-8).
            switch_j = action - 8
            if 0 <= switch_j < 4:
                for sw in available_switches:
                    # find team slot of this bench mon
                    slot = next((k for k, t in enumerate(team_list) if id(t) == id(sw)), None)
                    if slot == switch_j:
                        return self.create_order(sw)
            # fallback: if team-slot mapping missed, try index-if-valid
            if switch_j < len(available_switches):
                return self.create_order(available_switches[switch_j])

        # Fallback
        return self.choose_random_move(battle)

    def _choose_uniform_legal(self, battle, action_mask):
        """Pick uniformly among legal actions (no policy needed), mirroring how
        legal actions are ordered in _choose_move_model: moves 0-3, tera 4-7,
        switches 8-11."""
        legal = (action_mask[0] == 1).nonzero(as_tuple=True)[0].tolist()
        moves = battle.available_moves
        switches = battle.available_switches
        from random import randint
        a = legal[randint(0, len(legal) - 1)]
        if a < min(4, len(moves)):
            return self.create_order(moves[a])
        if a < 8:
            mi = a - 4
            if mi < len(moves) and battle.can_tera:
                return self.create_order(moves[mi], terastallize=True)
        si = a - 8
        if si < len(switches):
            return self.create_order(switches[si])
        return self.choose_random_move(battle)


async def evaluate(checkpoint_path: str, n_battles: int = 100,
                   server_uri: str = "ws://localhost:8000/showdown/websocket",
                   temperature: float = 0.3):
    """Evaluate the model against SimpleHeuristicsPlayer."""
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Load model
    logger.info(f"Loading model from {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ModelConfig(**ckpt["config"])
    model = BattleTransformer(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    logger.info(f"Model loaded: {model.count_parameters():,} params")

    server_config = ServerConfiguration(
        server_uri,
        "https://play.pokemonshowdown.com/action.php?",
    )

    # Create players
    policy_player = TransformerPlayer(
        model=model, device=device, temperature=temperature,
        account_configuration=AccountConfiguration(
            ladder_username(), ladder_password()),
        server_configuration=server_config,
        battle_format="gen9randombattle",
    )
    heuristic_player = SimpleHeuristicsPlayer(
        account_configuration=AccountConfiguration("HeuristicBot", None),
        server_configuration=server_config,
        battle_format="gen9randombattle",
    )

    # Run battles
    logger.info(f"Starting {n_battles} battles: PolicyBot vs HeuristicBot")
    t0 = time.time()
    await policy_player.battle_against(heuristic_player, n_battles=n_battles)
    elapsed = time.time() - t0

    # Compute results
    wins = sum(1 for b in policy_player.battles.values() if b.won)
    losses = sum(1 for b in policy_player.battles.values() if b.won is False)
    draws = n_battles - wins - losses

    win_rate = wins / n_battles if n_battles > 0 else 0
    # Simple Elo estimate (assuming heuristic is ~1200)
    heuristic_elo = 1200
    if win_rate > 0 and win_rate < 1:
        elo_diff = -400 * np.log10(1 / win_rate - 1)
        estimated_elo = heuristic_elo + elo_diff
    elif win_rate == 1:
        estimated_elo = heuristic_elo + 400
    else:
        estimated_elo = heuristic_elo - 400

    gxe = win_rate * 100

    results = {
        "battles": n_battles,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": win_rate,
        "estimated_elo": round(estimated_elo),
        "gxe_vs_heuristic": round(gxe, 1),
        "elapsed_seconds": round(elapsed, 1),
        "battles_per_second": round(n_battles / elapsed, 2),
        "checkpoint": checkpoint_path,
        "temperature": temperature,
    }

    logger.info("\n=== Evaluation Results ===")
    logger.info(f"Wins: {wins}/{n_battles} ({win_rate:.1%})")
    logger.info(f"Losses: {losses}/{n_battles}")
    logger.info(f"Estimated Elo: {estimated_elo:.0f} (vs heuristic @ {heuristic_elo})")
    logger.info(f"GXE vs heuristic: {gxe:.1f}%")
    logger.info(f"Time: {elapsed:.1f}s ({n_battles/elapsed:.2f} games/s)")

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate policy vs heuristic")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--battles", type=int, default=100)
    parser.add_argument("--server", default="ws://localhost:8000/showdown/websocket")
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--output", default="experiments/phase1/eval_results.json")
    args = parser.parse_args()

    results = asyncio.run(evaluate(
        args.checkpoint, n_battles=args.battles,
        server_uri=args.server, temperature=args.temperature
    ))

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
