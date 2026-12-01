"""Runtime account/credential config for live Showdown play.

The intended Phase 1 ladder account is the registered username `Tyramitar`.
The username lives here (safe to commit); the PASSWORD must NEVER be committed
or pasted into a repo/chat — it is supplied at runtime via the environment.

Expected env vars (see .env.example):
    TYRAMITAR_USERNAME   -> default "Tyramitar"
    TYRAMITAR_PASSWORD   -> the account password (no default; keep private)

Usage (evaluate.py / any live-ladder entrypoint):
    from model.config import ladder_username, ladder_password
    ... AccountConfiguration(ladder_username(), ladder_password())
"""
from __future__ import annotations

import os

DEFAULT_USERNAME = "Tyramitar"


def ladder_username() -> str:
    return os.environ.get("TYRAMITAR_USERNAME", DEFAULT_USERNAME)


def ladder_password() -> str:
    """Password for the live ladder account. Never commit; load at runtime."""
    return os.environ.get("TYRAMITAR_PASSWORD", "")


def signed_up() -> bool:
    """True iff we have a registered account + password to sign in with."""
    return os.environ.get("TYRAMITAR_PASSWORD", "") != ""
