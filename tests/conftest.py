"""Shared fixtures for the engine test suite."""
from __future__ import annotations

import pytest
from pytest import Config

from engine.wrapper import build_pokemon, build_state


def pytest_addoption(parser):
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="run slow/benchmark tests (throughput measurements)",
    )


def pytest_configure(config: Config):
    config.addinivalue_line("markers", "slow: long-running benchmark/throughput tests")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        # --runslow given in cli: do not skip slow-marked tests
        return
    skip_slow = pytest.mark.skip(reason="[--runslow]")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture
def pikachu_gyarados():
    """Classic counter-matchup used across tests: STAB super-effective Thunderbolt."""
    pika = build_pokemon(
        "pikachu", ("electric", "normal"), 100, 100,
        attack=55, defense=40, special_attack=50, special_defense=50, speed=90,
        moves=["thunderbolt", "quickattack"], weight_kg=6.0,
    )
    gyar = build_pokemon(
        "gyarados", ("water", "flying"), 150, 150,
        attack=125, defense=79, special_attack=60, special_defense=100, speed=81,
        moves=["waterfall", "earthquake"], weight_kg=235.0,
    )
    state = build_state([pika], [gyar])
    return state, pika, gyar
