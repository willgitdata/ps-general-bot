"""Build-time parse of Showdown move data -> attribute lookup for the state bridge.

poke_engine's Move objects expose ONLY id/pp/disabled; the network's feature
layout needs base_power, type, category, accuracy, priority per move
(BattleFeaturizer semantics). Showdown ships full data in
pokemon-showdown/dist/data/moves.js (and pokedex.js for species stats) — parse
it once into a cached JSON.

Output: data/cache/move_attrs.json = {move_id: {"bp": int, "type": str,
        "category": "Physical|Special|Status", "accuracy": int|None,
        "priority": int, "pp": int}}
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MOVES_JS = REPO / "pokemon-showdown" / "dist" / "data" / "moves.js"
TYPECHART_JS = REPO / "pokemon-showdown" / "dist" / "data" / "typechart.js"
CACHE = REPO / "data" / "cache" / "move_attrs.json"
TYPECHART_CACHE = REPO / "data" / "cache" / "type_chart.json"


def _parse_js_entries(text: str) -> dict[str, dict]:
    """Parse `key: { ... }` top-level entries from a Showdown data .js file.

    Handles nested braces by depth tracking per line. Returns {key: raw_block}.
    """
    entries: dict[str, dict] = {}
    # We iterate line by line; a top-level entry starts at depth 0 with
    # `key: {` and ends when depth returns to 0 after its own open-brace.
    depth = 0
    cur_key: str | None = None
    buf: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if cur_key is None:
            # Look for a top-level key: {
            m = re.match(r"^([a-zA-Z0-9]+):\s*\{.*$", stripped)
            if m:
                cur_key = m.group(1)
                buf = [line]
                depth = line.count("{") - line.count("}")
                if depth <= 0:
                    entries[cur_key] = _parse_block(buf)
                    cur_key = None
            continue
        buf.append(line)
        depth += line.count("{") - line.count("}")
        if depth <= 0:
            assert cur_key is not None
            entries[cur_key] = _parse_block(buf)
            cur_key = None
    return entries


def _parse_block(lines: list[str]) -> dict:
    """Parse `key: value,` lines inside one entry block (values may be quoted
    strings, ints, bools, or nested {..} which we drop for our fields)."""
    out: dict = {}
    for line in lines:
        m = re.match(r"^\s*([a-zA-Z0-9_]+):\s*(.+?),\s*$", line)
        if not m:
            continue
        key, raw = m.group(1), m.group(2).strip()
        if raw.startswith("{"):
            continue  # nested object (flags, secondary, etc.) — not needed
        if raw.startswith('"') or raw.startswith("'"):
            out[key] = raw[1:-1]
        elif raw in ("true", "false"):
            out[key] = raw == "true"
        else:
            try:
                out[key] = int(raw)
            except ValueError:
                out[key] = raw
    return out


def build_move_attrs() -> dict[str, dict]:
    text = MOVES_JS.read_text(encoding="utf-8")
    entries = _parse_js_entries(text)
    attrs: dict[str, dict] = {}
    for move_id, block in entries.items():
        attrs[move_id] = {
            "bp": block.get("basePower", 0),
            "type": block.get("type", "Normal"),
            "category": block.get("category", "Status"),
            "accuracy": block.get("accuracy", None),
            "priority": block.get("priority", 0),
            "pp": block.get("pp", 0),
        }
    return attrs


def build_type_chart() -> dict[str, dict[str, float]]:
    """Type-effectiveness chart matching poke-env exactly.

    This is THE source of truth for the SimpleHeuristicsPlayer port: the server
    heuristic uses poke_env's GenData(type_chart), so using the same table
    guarantees the headless heuristic makes identical damage-multiplier calls.
    Indexing: chart[DEFENDER_UPPER][ATTACKER_UPPER] = real multiplier.
    """
    from poke_env.data import GenData
    return GenData.from_gen(9).type_chart


# --- species -> type tuple lookup (for building engine teams from cache) ---
_SPECIES_TYPES: dict[str, tuple[str, str]] | None = None


def load_species_types() -> dict[str, tuple[str, str]]:
    """Species id -> (type1, type2), from Showdown's pokedex.js."""
    global _SPECIES_TYPES
    if _SPECIES_TYPES is not None:
        return _SPECIES_TYPES
    out: dict[str, tuple[str, str]] = {}
    text = (REPO / "pokemon-showdown" / "dist" / "data" / "pokedex.js").read_text()
    for mm in re.finditer(r"([a-z0-9]+):\s*\{[^{}]*?types:\s*\[([^\]]*)\]", text):
        spec = mm.group(1)
        types = [t.strip().strip('"') for t in mm.group(2).split(",") if t.strip()]
        if not types:
            continue
        t = tuple(types[:2])
        out[spec] = ("typeless",) + t if len(t) < 2 else t
    _SPECIES_TYPES = out
    return out


def load_move_attrs() -> dict[str, dict]:
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    attrs = build_move_attrs()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(attrs, indent=1))
    return attrs


def load_type_chart() -> dict[str, dict[str, float]]:
    if TYPECHART_CACHE.exists():
        return json.loads(TYPECHART_CACHE.read_text())
    chart = build_type_chart()
    TYPECHART_CACHE.parent.mkdir(parents=True, exist_ok=True)
    TYPECHART_CACHE.write_text(json.dumps(chart, indent=1))
    return chart


def main() -> None:
    attrs = build_move_attrs()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(attrs, indent=1))
    print(f"Parsed {len(attrs)} moves -> {CACHE}")
    for probe in ["thunderbolt", "earthquake", "recover", "protect", "moonblast"]:
        if probe in attrs:
            print(f"  {probe}: {attrs[probe]}")
        else:
            print(f"  {probe}: MISSING")
    chart = build_type_chart()
    print(f"Type chart: {len(chart)} attacking types")
    # sanity: electric vs water = 2x, fire vs water = 0.5x, ground vs flying = 0x
    for a, d in [("Electric", "Water"), ("Fire", "Water"), ("Ground", "Flying")]:
        print(f"  {a} vs {d}: {chart.get(a, {}).get(d, 'MISSING')}")


if __name__ == "__main__":
    main()
