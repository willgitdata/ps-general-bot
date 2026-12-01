"""Vocabulary mappings for species, moves, abilities, items, types.

Built lazily from poke-env GenData on first use; cached as JSON for
deterministic reloading across training restarts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from poke_env.data import GenData


_SPECIAL_TOKENS = ["<pad>", "<unk>"]


class Vocab:
    """Token → int mapping with <pad>=0, <unk>=1."""

    def __init__(self, name: str, tokens: list[str]):
        self.name = name
        self._tok2idx: Dict[str, int] = {}
        for i, t in enumerate(_SPECIAL_TOKENS):
            self._tok2idx[t] = i
        for t in tokens:
            if t not in self._tok2idx:
                self._tok2idx[t] = len(self._tok2idx)
        self._idx2tok = {v: k for k, v in self._tok2idx.items()}

    # ---- public API ----
    @property
    def pad_idx(self) -> int:
        return 0

    @property
    def unk_idx(self) -> int:
        return 1

    def __len__(self) -> int:
        return len(self._tok2idx)

    def __getitem__(self, token: str) -> int:
        return self._tok2idx.get(_normalise(token), self.unk_idx)

    def decode(self, idx: int) -> str:
        return self._idx2tok.get(idx, "<unk>")

    # ---- persistence ----
    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"name": self.name, "tokens": list(self._tok2idx.keys())}, f)

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        with open(path) as f:
            d = json.load(f)
        v = cls.__new__(cls)
        v.name = d["name"]
        v._tok2idx = {t: i for i, t in enumerate(d["tokens"])}
        v._idx2tok = {v: k for k, v in v._tok2idx.items()}
        return v


def _normalise(s: str) -> str:
    """poke-env IDs are lowercase, no spaces/hyphens."""
    return s.lower().replace(" ", "").replace("-", "").replace("'", "").replace(".", "")


# ---------------------------------------------------------------------------
# Factory: build all vocabs from Gen 9 data
# ---------------------------------------------------------------------------

class VocabSet:
    """Container for all vocabularies needed by the model."""

    def __init__(self, species: Vocab, moves: Vocab, abilities: Vocab,
                 items: Vocab, types: Vocab):
        self.species = species
        self.moves = moves
        self.abilities = abilities
        self.items = items
        self.types = types

    @classmethod
    def build(cls, gen: int = 9) -> "VocabSet":
        gd = GenData.from_gen(gen)

        # Species
        species_tokens = sorted(gd.pokedex.keys())

        # Moves
        move_tokens = sorted(gd.moves.keys())

        # Abilities
        ability_set: set[str] = set()
        for mon in gd.pokedex.values():
            if "abilities" in mon:
                for a in mon["abilities"].values():
                    ability_set.add(_normalise(a))
        ability_tokens = sorted(ability_set)

        # Items — poke-env doesn't expose a full item list; use a generous
        # static set of competitive items. Unknown items map to <unk>.
        item_tokens = sorted(_COMPETITIVE_ITEMS)

        # Types (from PokemonType enum)
        from poke_env.battle import PokemonType
        type_tokens = [_normalise(t.name) for t in PokemonType]

        return cls(
            species=Vocab("species", species_tokens),
            moves=Vocab("moves", move_tokens),
            abilities=Vocab("abilities", ability_tokens),
            items=Vocab("items", item_tokens),
            types=Vocab("types", type_tokens),
        )

    def save(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.species.save(directory / "species.json")
        self.moves.save(directory / "moves.json")
        self.abilities.save(directory / "abilities.json")
        self.items.save(directory / "items.json")
        self.types.save(directory / "types.json")

    @classmethod
    def load(cls, directory: Path) -> "VocabSet":
        return cls(
            species=Vocab.load(directory / "species.json"),
            moves=Vocab.load(directory / "moves.json"),
            abilities=Vocab.load(directory / "abilities.json"),
            items=Vocab.load(directory / "items.json"),
            types=Vocab.load(directory / "types.json"),
        )


# Common competitive items (superset; unknown items → <unk>)
_COMPETITIVE_ITEMS = {
    "leftovers", "choiceband", "choicescarf", "choicespecs",
    "lifeorb", "focussash", "heavydutyboots", "rockyhelmet",
    "assaultvest", "eviolite", "blacksludge", "lightclay",
    "expertbelt", "lumberry", "sitrusberry", "weaknesspolicy",
    "airballoon", "redcard", "shedshell", "mentalherb",
    "powerherb", "whiteherb", "mirrorherb", "covertcloak",
    "loadeddice", "clearamulet", "protectivepads", "safetygoggles",
    "throatspray", "blunderpolicy", "roomservice", "ejectbutton",
    "ejectpack", "lightball", "thickclub", "souldev",
    "boosterenergy", "choicescarf", "muscleband", "wiseglasses",
    "scopelens", "razorclaw", "kingsrock", "metronome",
    "shellbell", "bigroot", "grippedclaw", "bindingband",
    "stickybarb", "flameorb", "toxicorb", "ironball",
    "ringtarget", "laggingtail", "fullincense", "zoomlens",
    "widelens", "brightpowder", "laxincense", "destinyknot",
    "smokeball", "adrenalineorb", "terrainextender", "electricseed",
    "grassyseed", "mistyseed", "psychicseed", "utilityumbrella",
    "absorbbulb", "cellbattery", "snowball", "luminousmoss",
    "jabocaberry", "rowapberry", "custapberry", "liechiberry",
    "petayaberry", "salacberry", "ganlonberry", "apicotberry",
    "starfberry", "lansatberry", "micleberry", "aguavberry",
    "figyberry", "iapapaberry", "magoberry", "wikiberry",
    "chestoberry", "rawstberry", "pechaberry", "aspearberry",
    "persimberry", "leppaberry", "oranberry", "none",
}
