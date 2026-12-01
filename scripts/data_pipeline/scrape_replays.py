#!/usr/bin/env python3
"""Scrape gen9randombattle replays from Pokémon Showdown's public API.

Usage:
    python -m scripts.data_pipeline.scrape_replays --max-replays 5000 --min-rating 1500
    python -m scripts.data_pipeline.scrape_replays --all --min-rating 1600

Replays are saved as JSON files in data/replays/raw/.
A manifest (data/replays/manifest.json) tracks progress for resumability.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Optional
import urllib.request
import urllib.error

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("scrape_replays")

BASE_URL = "https://replay.pokemonshowdown.com"
SEARCH_URL = f"{BASE_URL}/search.json"
FORMAT = "gen9randombattle"
RAW_DIR = Path("data/replays/raw")
MANIFEST_PATH = Path("data/replays/manifest.json")

# Rate limit: be polite to the Showdown API
REQUEST_DELAY = 1.0  # seconds between requests


def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH) as f:
            return json.load(f)
    return {"downloaded": [], "cursor": None, "total": 0}


def save_manifest(manifest: dict):
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)


def fetch_json(url: str, retries: int = 3) -> Optional[dict]:
    """Fetch JSON from URL with retries."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ps-general-bot/0.1"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode())
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
            logger.warning(f"Attempt {attempt+1}/{retries} failed for {url}: {e}")
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    return None


def search_replays(before: Optional[int] = None) -> Optional[list[dict]]:
    """Search for replays, optionally paginating with 'before' timestamp."""
    url = f"{SEARCH_URL}?format={FORMAT}"
    if before is not None:
        url += f"&before={before}"
    data = fetch_json(url)
    if data is None:
        return None
    # API returns a list of replay summaries
    if isinstance(data, list):
        return data
    return None


def download_replay(replay_id: str) -> Optional[dict]:
    """Download a single replay's full data."""
    url = f"{BASE_URL}/{replay_id}.json"
    return fetch_json(url)


def scrape(max_replays: int = 5000, min_rating: int = 1200, delay: float = REQUEST_DELAY):
    """Main scraping loop."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    downloaded_set = set(manifest["downloaded"])
    cursor = manifest.get("cursor")

    total_downloaded = manifest["total"]
    consecutive_empty = 0

    logger.info(f"Starting scrape: target={max_replays}, min_rating={min_rating}, "
                f"already have {total_downloaded} replays")

    while total_downloaded < max_replays:
        # Search for replays
        results = search_replays(before=cursor)
        if not results:
            consecutive_empty += 1
            if consecutive_empty > 3:
                logger.info("No more results available, stopping")
                break
            time.sleep(delay * 2)
            continue

        consecutive_empty = 0

        for replay_info in results:
            if total_downloaded >= max_replays:
                break

            replay_id = replay_info.get("id", "")
            rating = replay_info.get("rating", 0)

            # Skip low-rated games
            if rating and rating < min_rating:
                continue

            # Skip already downloaded
            if replay_id in downloaded_set:
                continue

            # Download full replay
            time.sleep(delay)
            full_replay = download_replay(replay_id)
            if full_replay is None:
                logger.warning(f"Failed to download {replay_id}")
                continue

            # Save replay
            safe_name = replay_id.replace("/", "_")
            out_path = RAW_DIR / f"{safe_name}.json"
            with open(out_path, "w") as f:
                json.dump(full_replay, f)

            downloaded_set.add(replay_id)
            manifest["downloaded"].append(replay_id)
            total_downloaded += 1

            if total_downloaded % 50 == 0:
                logger.info(f"Downloaded {total_downloaded}/{max_replays} replays")
                manifest["total"] = total_downloaded
                save_manifest(manifest)

        # Update cursor for pagination (use uploadtime of last result)
        if results:
            last = results[-1]
            cursor = last.get("uploadtime", cursor)
            manifest["cursor"] = cursor

        time.sleep(delay)

    manifest["total"] = total_downloaded
    save_manifest(manifest)
    logger.info(f"Scraping complete: {total_downloaded} replays saved to {RAW_DIR}")


def main():
    parser = argparse.ArgumentParser(description="Scrape gen9randombattle replays")
    parser.add_argument("--max-replays", type=int, default=5000)
    parser.add_argument("--min-rating", type=int, default=1200,
                        help="Minimum Elo rating to include")
    parser.add_argument("--delay", type=float, default=REQUEST_DELAY)
    parser.add_argument("--all", action="store_true",
                        help="Scrape all available (overrides --max-replays)")
    args = parser.parse_args()

    if args.all:
        args.max_replays = 999_999_999

    scrape(max_replays=args.max_replays, min_rating=args.min_rating, delay=args.delay)


if __name__ == "__main__":
    main()
