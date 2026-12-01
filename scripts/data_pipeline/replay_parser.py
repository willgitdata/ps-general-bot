#!/usr/bin/env python3
"""Parse Pokémon Showdown protocol logs into structured battle states + actions.

Converts the raw replay log (PS protocol) into a sequence of (state, action) pairs
from each player's perspective.

The PS protocol format:
  |move|p1a: Pikachu|Thunderbolt|p2a: Gyarados
  |-damage|p2a: Gyarados|45/100
  |switch|p2a: Gyarados|Blissey, L84, F|100/100
  etc.

We reconstruct:
  - Team composition (species, level, gender, HP, status, moves, item, ability)
  - Active Pokémon and their state
  - Field conditions (weather, terrain, hazards, screens)
  - Turn-by-turn actions taken
  - Game outcome
"""
from __future__ import annotations

import json
import re
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

logger = logging.getLogger("replay_parser")


# ─── Data structures ───────────────────────────────────────────────────

@dataclass
class PokemonState:
    species: str = ""
    level: int = 100
    gender: str = ""
    hp: int = 100
    max_hp: int = 100
    hp_frac: float = 1.0
    status: str = ""  # brn, par, slp, frz, psn, tox, fnt
    moves: list[str] = field(default_factory=list)
    item: str = ""
    ability: str = ""
    types: list[str] = field(default_factory=list)
    boosts: dict[str, int] = field(default_factory=lambda: {
        "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0,
        "accuracy": 0, "evasion": 0
    })
    terastallized: str = ""  # tera type if active
    is_active: bool = False
    slot: int = 0  # 0-5 position in team

    def alive(self) -> bool:
        return self.hp > 0 and self.status != "fnt"


@dataclass
class SideState:
    pokemon: list[PokemonState] = field(default_factory=list)
    active_index: int = 0
    # Side conditions
    stealth_rock: bool = False
    spikes: int = 0
    toxic_spikes: int = 0
    sticky_web: bool = False
    reflect: int = 0  # turns remaining
    light_screen: int = 0
    aurora_veil: int = 0
    tailwind: int = 0

    @property
    def active(self) -> Optional[PokemonState]:
        if self.pokemon and 0 <= self.active_index < len(self.pokemon):
            return self.pokemon[self.active_index]
        return None


@dataclass
class BattleState:
    turn: int = 0
    weather: str = ""  # none, sun, rain, sand, snow, hail
    weather_turns: int = 0
    terrain: str = ""  # electric, grassy, misty, psychic
    terrain_turns: int = 0
    trick_room: int = 0
    p1: SideState = field(default_factory=SideState)
    p2: SideState = field(default_factory=SideState)


@dataclass
class GameEvent:
    """A single event in the battle history."""
    type: str  # move, switch, faint, damage, heal, boost, weather, etc.
    player: str  # p1 or p2
    pokemon: str = ""
    detail: str = ""  # move name, switch target, etc.
    target: str = ""
    extra: dict = field(default_factory=dict)


@dataclass
class TurnData:
    """State + action for one turn from one player's perspective."""
    turn: int = 0
    state: dict = field(default_factory=dict)  # serialized BattleState
    action: int = -1  # 0-3 = moves, 4-8 = switch to slot 1-5
    action_name: str = ""  # human-readable
    events: list[dict] = field(default_factory=list)  # events that happened this turn
    won: Optional[bool] = None  # filled at game end


@dataclass
class ParsedReplay:
    """Complete parsed replay from one player's perspective."""
    replay_id: str = ""
    format: str = ""
    rating: int = 0
    player: str = ""  # p1 or p2
    opponent: str = ""
    won: bool = False
    turns: list[TurnData] = field(default_factory=list)
    team_size: int = 6


# ─── Parser ────────────────────────────────────────────────────────────

def _parse_pokemon_detail(detail: str) -> dict:
    """Parse 'Species, L50, M' or 'Species, L84, F' format."""
    parts = [p.strip() for p in detail.split(",")]
    result = {"species": parts[0] if parts else "", "level": 100, "gender": ""}
    for p in parts[1:]:
        if p.startswith("L"):
            try:
                result["level"] = int(p[1:])
            except ValueError:
                pass
        elif p in ("M", "F"):
            result["gender"] = p
    return result


def _parse_hp(hp_str: str) -> tuple[int, int, str]:
    """Parse '90/100 par' → (90, 100, 'par')."""
    status = ""
    parts = hp_str.split()
    hp_part = parts[0]
    if len(parts) > 1:
        status = parts[1]

    if hp_part == "0 fnt" or hp_part == "0":
        return 0, 100, "fnt"

    if "/" in hp_part:
        cur, maxhp = hp_part.split("/")
        try:
            return int(cur), int(maxhp), status
        except ValueError:
            # Percentage format
            try:
                return int(float(cur)), int(float(maxhp)), status
            except ValueError:
                return 0, 100, status

    # Sometimes just "0 fnt"
    try:
        return int(hp_part), 100, status if status else ""
    except ValueError:
        return 0, 100, status


def _normalize_name(name: str) -> str:
    """Normalize a Pokémon/move/item name for consistency."""
    return re.sub(r'[^a-z0-9]', '', name.lower())


def _get_pokemon_ident(text: str) -> tuple[str, str]:
    """Parse 'p1a: Pikachu' → ('p1', 'Pikachu')."""
    # Could be 'p1a: Pikachu' or 'p1: Pikachu'
    match = re.match(r'(p[12])[a-z]?: (.+)', text.strip())
    if match:
        return match.group(1), match.group(2).strip()
    return "", text.strip()


class ReplayParser:
    """Parse a single PS replay log into structured data."""

    def __init__(self):
        self.state = BattleState()
        self.p1_name = ""
        self.p2_name = ""
        self.p1_team: dict[str, PokemonState] = {}  # species → state
        self.p2_team: dict[str, PokemonState] = {}
        self.turn_actions: dict[str, list] = {"p1": [], "p2": []}
        self.turn_events: list[GameEvent] = []
        self.p1_turns: list[TurnData] = []
        self.p2_turns: list[TurnData] = []
        self.winner = ""
        self.current_turn = 0
        self.p1_current_action: Optional[tuple[int, str]] = None
        self.p2_current_action: Optional[tuple[int, str]] = None

    def _get_side(self, player: str) -> SideState:
        return self.state.p1 if player == "p1" else self.state.p2

    def _get_team(self, player: str) -> dict[str, PokemonState]:
        return self.p1_team if player == "p1" else self.p2_team

    def _find_pokemon(self, player: str, species: str) -> Optional[PokemonState]:
        team = self._get_team(player)
        # Exact match
        if species in team:
            return team[species]
        # Normalized match
        norm = _normalize_name(species)
        for name, mon in team.items():
            if _normalize_name(name) == norm:
                return mon
        return None

    def _get_or_create_pokemon(self, player: str, species: str) -> PokemonState:
        mon = self._find_pokemon(player, species)
        if mon is not None:
            return mon
        team = self._get_team(player)
        slot = len(team)
        mon = PokemonState(species=species, slot=slot)
        team[species] = mon
        return mon

    def _get_active_mon(self, player: str) -> Optional[PokemonState]:
        side = self._get_side(player)
        return side.active

    def _record_turn(self):
        """Record the current turn state and actions for both players."""
        if self.current_turn == 0:
            return

        state_dict = asdict(self.state)
        events_list = [asdict(e) for e in self.turn_events]

        # Record for p1
        if self.p1_current_action:
            action_idx, action_name = self.p1_current_action
            td = TurnData(
                turn=self.current_turn,
                state=state_dict,
                action=action_idx,
                action_name=action_name,
                events=events_list,
            )
            self.p1_turns.append(td)

        # Record for p2
        if self.p2_current_action:
            action_idx, action_name = self.p2_current_action
            td = TurnData(
                turn=self.current_turn,
                state=state_dict,
                action=action_idx,
                action_name=action_name,
                events=events_list,
            )
            self.p2_turns.append(td)

        # Reset for next turn
        self.p1_current_action = None
        self.p2_current_action = None
        self.turn_events = []

    def _process_move(self, parts: list[str]):
        """Process |move|p1a: Pikachu|Thunderbolt|p2a: Gyarados"""
        if len(parts) < 3:
            return
        player, pokemon = _get_pokemon_ident(parts[1])
        move_name = parts[2].strip()
        target = parts[3].strip() if len(parts) > 3 else ""

        # Record the action
        mon = self._find_pokemon(player, pokemon)
        if mon is not None:
            # Find move index
            norm_move = _normalize_name(move_name)
            if norm_move not in [_normalize_name(m) for m in mon.moves]:
                mon.moves.append(move_name)
            move_idx = next(
                (i for i, m in enumerate(mon.moves) if _normalize_name(m) == norm_move),
                0
            )
            # Clamp to 0-3
            move_idx = min(move_idx, 3)

            if player == "p1":
                self.p1_current_action = (move_idx, move_name)
            else:
                self.p2_current_action = (move_idx, move_name)

        self.turn_events.append(GameEvent(
            type="move", player=player, pokemon=pokemon,
            detail=move_name, target=target
        ))

    def _process_switch(self, parts: list[str]):
        """Process |switch|p1a: Blissey|Blissey, L84, F|100/100"""
        if len(parts) < 4:
            return
        player, nickname = _get_pokemon_ident(parts[1])
        detail = _parse_pokemon_detail(parts[2])
        species = detail["species"]
        hp, maxhp, status = _parse_hp(parts[3])

        team = self._get_team(player)
        side = self._get_side(player)

        # Deactivate current active
        if side.active:
            side.active.is_active = False
            side.active.boosts = {k: 0 for k in side.active.boosts}

        # Get or create the Pokemon
        mon = self._get_or_create_pokemon(player, species)
        mon.level = detail["level"]
        mon.gender = detail["gender"]
        mon.hp = hp
        mon.max_hp = maxhp
        mon.hp_frac = hp / maxhp if maxhp > 0 else 0
        if status:
            mon.status = status
        mon.is_active = True
        mon.boosts = {k: 0 for k in mon.boosts}

        # Update active index
        side.active_index = mon.slot
        # Sync side.pokemon list
        side.pokemon = list(team.values())

        # Record switch action (slots 4-8)
        switch_slot = mon.slot  # 0-based slot → action 4+slot
        action_idx = 4 + switch_slot
        if player == "p1":
            self.p1_current_action = (action_idx, f"switch {species}")
        else:
            self.p2_current_action = (action_idx, f"switch {species}")

        self.turn_events.append(GameEvent(
            type="switch", player=player, pokemon=species,
            detail=f"L{mon.level}", extra={"hp": hp, "maxhp": maxhp}
        ))

    def _process_damage(self, parts: list[str]):
        """Process |-damage|p2a: Gyarados|45/100"""
        if len(parts) < 3:
            return
        player, pokemon = _get_pokemon_ident(parts[1])
        hp, maxhp, status = _parse_hp(parts[2])

        mon = self._find_pokemon(player, pokemon)
        if mon:
            mon.hp = hp
            mon.max_hp = maxhp
            mon.hp_frac = hp / maxhp if maxhp > 0 else 0
            if status:
                mon.status = status

    def _process_heal(self, parts: list[str]):
        """Process |-heal|p1a: Blissey|90/100"""
        if len(parts) < 3:
            return
        player, pokemon = _get_pokemon_ident(parts[1])
        hp, maxhp, status = _parse_hp(parts[2])

        mon = self._find_pokemon(player, pokemon)
        if mon:
            mon.hp = hp
            mon.max_hp = maxhp
            mon.hp_frac = hp / maxhp if maxhp > 0 else 0
            if status:
                mon.status = status

    def _process_boost(self, parts: list[str]):
        """Process |-boost|p1a: Dragapult|spe|1"""
        if len(parts) < 4:
            return
        player, pokemon = _get_pokemon_ident(parts[1])
        stat = parts[2].strip().lower()
        try:
            amount = int(parts[3])
        except (ValueError, IndexError):
            amount = 1

        mon = self._find_pokemon(player, pokemon)
        if mon and stat in mon.boosts:
            mon.boosts[stat] = min(6, mon.boosts[stat] + amount)

    def _process_unboost(self, parts: list[str]):
        if len(parts) < 4:
            return
        player, pokemon = _get_pokemon_ident(parts[1])
        stat = parts[2].strip().lower()
        try:
            amount = int(parts[3])
        except (ValueError, IndexError):
            amount = 1

        mon = self._find_pokemon(player, pokemon)
        if mon and stat in mon.boosts:
            mon.boosts[stat] = max(-6, mon.boosts[stat] - amount)

    def _process_status(self, parts: list[str]):
        """Process |-status|p2a: Pikachu|par"""
        if len(parts) < 3:
            return
        player, pokemon = _get_pokemon_ident(parts[1])
        status = parts[2].strip().lower()

        mon = self._find_pokemon(player, pokemon)
        if mon:
            mon.status = status

    def _process_curestatus(self, parts: list[str]):
        if len(parts) < 3:
            return
        player, pokemon = _get_pokemon_ident(parts[1])
        mon = self._find_pokemon(player, pokemon)
        if mon:
            mon.status = ""

    def _process_faint(self, parts: list[str]):
        if len(parts) < 2:
            return
        player, pokemon = _get_pokemon_ident(parts[1])
        mon = self._find_pokemon(player, pokemon)
        if mon:
            mon.hp = 0
            mon.hp_frac = 0.0
            mon.status = "fnt"

    def _process_weather(self, parts: list[str]):
        if len(parts) < 2:
            return
        weather = parts[1].strip().lower()
        if weather == "none":
            self.state.weather = ""
            self.state.weather_turns = 0
        else:
            if weather != self.state.weather:
                self.state.weather = weather
                self.state.weather_turns = 0
            self.state.weather_turns += 1

    def _process_fieldstart(self, parts: list[str]):
        if len(parts) < 2:
            return
        field_name = parts[1].strip().lower()
        if "electric" in field_name:
            self.state.terrain = "electric"
        elif "grassy" in field_name:
            self.state.terrain = "grassy"
        elif "misty" in field_name:
            self.state.terrain = "misty"
        elif "psychic" in field_name:
            self.state.terrain = "psychic"
        elif "trick room" in field_name:
            self.state.trick_room = 5

    def _process_fieldend(self, parts: list[str]):
        if len(parts) < 2:
            return
        field_name = parts[1].strip().lower()
        if "terrain" in field_name:
            self.state.terrain = ""
        elif "trick room" in field_name:
            self.state.trick_room = 0

    def _process_sidestart(self, parts: list[str]):
        if len(parts) < 3:
            return
        player = parts[1].strip()[:2]  # "p1" or "p2"
        condition = parts[2].strip().lower()
        side = self._get_side(player)

        if "stealth rock" in condition:
            side.stealth_rock = True
        elif "spikes" in condition and "toxic" not in condition:
            side.spikes = min(3, side.spikes + 1)
        elif "toxic spikes" in condition:
            side.toxic_spikes = min(2, side.toxic_spikes + 1)
        elif "sticky web" in condition:
            side.sticky_web = True
        elif "reflect" in condition:
            side.reflect = 5
        elif "light screen" in condition:
            side.light_screen = 5
        elif "aurora veil" in condition:
            side.aurora_veil = 5
        elif "tailwind" in condition:
            side.tailwind = 4

    def _process_sideend(self, parts: list[str]):
        if len(parts) < 3:
            return
        player = parts[1].strip()[:2]
        condition = parts[2].strip().lower()
        side = self._get_side(player)

        if "stealth rock" in condition:
            side.stealth_rock = False
        elif "spikes" in condition and "toxic" not in condition:
            side.spikes = 0
        elif "toxic spikes" in condition:
            side.toxic_spikes = 0
        elif "sticky web" in condition:
            side.sticky_web = False
        elif "reflect" in condition:
            side.reflect = 0
        elif "light screen" in condition:
            side.light_screen = 0
        elif "aurora veil" in condition:
            side.aurora_veil = 0
        elif "tailwind" in condition:
            side.tailwind = 0

    def _process_ability(self, parts: list[str]):
        if len(parts) < 3:
            return
        player, pokemon = _get_pokemon_ident(parts[1])
        ability = parts[2].strip()
        mon = self._find_pokemon(player, pokemon)
        if mon:
            mon.ability = ability

    def _process_item(self, parts: list[str]):
        if len(parts) < 3:
            return
        player, pokemon = _get_pokemon_ident(parts[1])
        item = parts[2].strip()
        mon = self._find_pokemon(player, pokemon)
        if mon:
            mon.item = item

    def _process_enditem(self, parts: list[str]):
        if len(parts) < 3:
            return
        player, pokemon = _get_pokemon_ident(parts[1])
        mon = self._find_pokemon(player, pokemon)
        if mon:
            mon.item = ""

    def _process_terastallize(self, parts: list[str]):
        if len(parts) < 3:
            return
        player, pokemon = _get_pokemon_ident(parts[1])
        tera_type = parts[2].strip()
        mon = self._find_pokemon(player, pokemon)
        if mon:
            mon.terastallized = tera_type

    def _process_formechange(self, parts: list[str]):
        """Handle forme changes (Mega evolution, etc.)."""
        if len(parts) < 3:
            return
        player, pokemon = _get_pokemon_ident(parts[1])
        new_species = parts[2].strip().split(",")[0]
        mon = self._find_pokemon(player, pokemon)
        if mon:
            mon.species = new_species

    def parse(self, log: str, replay_id: str = "", rating: int = 0) -> tuple[ParsedReplay, ParsedReplay]:
        """Parse a replay log and return (p1_replay, p2_replay)."""
        lines = log.strip().split("\n")

        for line in lines:
            line = line.strip()
            if not line or not line.startswith("|"):
                continue

            parts = line.split("|")
            # First element is empty (before the first |)
            if len(parts) < 2:
                continue

            cmd = parts[1].strip().lower()

            # Dispatch to handlers
            if cmd == "player":
                # |player|p1|Username|avatar|rating
                if len(parts) >= 4:
                    if parts[2].strip() == "p1":
                        self.p1_name = parts[3].strip()
                    elif parts[2].strip() == "p2":
                        self.p2_name = parts[3].strip()

            elif cmd == "turn":
                # Record previous turn data before starting new turn
                self._record_turn()
                try:
                    self.current_turn = int(parts[2])
                except (ValueError, IndexError):
                    self.current_turn += 1
                self.state.turn = self.current_turn

            elif cmd == "move":
                self._process_move(parts[1:])
            elif cmd in ("switch", "drag"):
                self._process_switch(parts[1:])
            elif cmd == "-damage":
                self._process_damage(parts[1:])
            elif cmd == "-heal":
                self._process_heal(parts[1:])
            elif cmd == "-boost":
                self._process_boost(parts[1:])
            elif cmd == "-unboost":
                self._process_unboost(parts[1:])
            elif cmd == "-status":
                self._process_status(parts[1:])
            elif cmd in ("-curestatus", "-cureteam"):
                self._process_curestatus(parts[1:])
            elif cmd == "faint":
                self._process_faint(parts[1:])
            elif cmd == "-weather":
                self._process_weather(parts[1:])
            elif cmd == "-fieldstart":
                self._process_fieldstart(parts[1:])
            elif cmd == "-fieldend":
                self._process_fieldend(parts[1:])
            elif cmd == "-sidestart":
                self._process_sidestart(parts[1:])
            elif cmd == "-sideend":
                self._process_sideend(parts[1:])
            elif cmd in ("-ability", "-endability"):
                if cmd == "-ability":
                    self._process_ability(parts[1:])
            elif cmd in ("-item", "-enditem"):
                if cmd == "-item":
                    self._process_item(parts[1:])
                else:
                    self._process_enditem(parts[1:])
            elif cmd == "-terastallize":
                self._process_terastallize(parts[1:])
            elif cmd in ("detailschange", "-formechange"):
                self._process_formechange(parts[1:])
            elif cmd == "win":
                if len(parts) >= 3:
                    self.winner = parts[2].strip()
                # Record final turn
                self._record_turn()

        # Build ParsedReplay for each player
        p1_won = (self.winner == self.p1_name)
        p2_won = (self.winner == self.p2_name)

        # Set won flag on all turns
        for td in self.p1_turns:
            td.won = p1_won
        for td in self.p2_turns:
            td.won = p2_won

        p1_replay = ParsedReplay(
            replay_id=replay_id, format="gen9randombattle", rating=rating,
            player="p1", opponent="p2", won=p1_won,
            turns=self.p1_turns, team_size=len(self.p1_team)
        )
        p2_replay = ParsedReplay(
            replay_id=replay_id, format="gen9randombattle", rating=rating,
            player="p2", opponent="p1", won=p2_won,
            turns=self.p2_turns, team_size=len(self.p2_team)
        )

        return p1_replay, p2_replay


def parse_replay_file(path: Path) -> tuple[Optional[ParsedReplay], Optional[ParsedReplay]]:
    """Parse a replay JSON file."""
    try:
        with open(path) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"Failed to load {path}: {e}")
        return None, None

    log = data.get("log", "")
    if not log:
        return None, None

    replay_id = data.get("id", path.stem)
    rating = data.get("rating", 0)

    parser = ReplayParser()
    try:
        return parser.parse(log, replay_id=replay_id, rating=rating)
    except Exception as e:
        logger.warning(f"Failed to parse {path}: {e}")
        return None, None


def parse_replay_log(log: str, replay_id: str = "", rating: int = 0) -> tuple[ParsedReplay, ParsedReplay]:
    """Parse a raw replay log string."""
    parser = ReplayParser()
    return parser.parse(log, replay_id=replay_id, rating=rating)
