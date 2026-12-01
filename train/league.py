"""League opponent pool for diverse self-play.

Per card: ~60% games vs main policy, 40% vs past checkpoints / frozen adversaries.
This is the fix for Jaxcalibur's "predictable in some situations" weakness.
"""
from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch

from poke_env import AccountConfiguration, ServerConfiguration
from poke_env.player import Player, RandomPlayer, SimpleHeuristicsPlayer

from model.network import PolicyValueNetwork
from model.features import BattleFeaturizer
from train.rollout import NNPlayer

logger = logging.getLogger(__name__)


@dataclass
class LeagueConfig:
    """League sampling configuration."""
    main_prob: float = 0.60      # probability of self-play vs current main
    checkpoint_prob: float = 0.30  # vs random past checkpoint
    heuristic_prob: float = 0.10   # vs SimpleHeuristicsPlayer (anchor)
    max_checkpoints: int = 20     # keep this many past checkpoints


@dataclass
class CheckpointEntry:
    """A frozen opponent in the league."""
    path: Path
    epoch: int
    win_rate: float = 0.5  # estimated strength (updated lazily)
    games_played: int = 0


class League:
    """Manages the opponent pool for league training."""

    def __init__(
        self,
        config: LeagueConfig,
        vocabs,  # VocabSet
        checkpoint_dir: Path,
        server_uri: str = "ws://localhost:8000/showdown/websocket",
        device: torch.device = torch.device("cpu"),
    ):
        self.config = config
        self.vocabs = vocabs
        self.checkpoint_dir = checkpoint_dir
        self.server_uri = server_uri
        self.device = device
        self.checkpoints: list[CheckpointEntry] = []
        self.featurizer = BattleFeaturizer(vocabs)

        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def add_checkpoint(self, model: PolicyValueNetwork, epoch: int):
        """Save a frozen snapshot of the current model to the pool."""
        path = self.checkpoint_dir / f"league_epoch_{epoch:04d}.pt"
        torch.save(model.state_dict(), path)
        entry = CheckpointEntry(path=path, epoch=epoch)
        self.checkpoints.append(entry)

        # Prune old checkpoints if over limit
        if len(self.checkpoints) > self.config.max_checkpoints:
            # Keep first (oldest), last few, and evenly spaced
            keep = set()
            keep.add(0)  # oldest
            # Keep last 5
            for i in range(max(0, len(self.checkpoints) - 5), len(self.checkpoints)):
                keep.add(i)
            # Keep evenly spaced
            step = max(1, len(self.checkpoints) // self.config.max_checkpoints)
            for i in range(0, len(self.checkpoints), step):
                keep.add(i)

            to_remove = []
            for i, cp in enumerate(self.checkpoints):
                if i not in keep:
                    to_remove.append(i)
                    if cp.path.exists():
                        cp.path.unlink()

            self.checkpoints = [
                cp for i, cp in enumerate(self.checkpoints) if i not in set(to_remove)
            ]

        logger.info(f"League: added checkpoint epoch {epoch}, pool size: {len(self.checkpoints)}")

    def sample_opponent(
        self,
        main_model: PolicyValueNetwork,
    ) -> tuple[str, Player]:
        """Sample an opponent from the league distribution.

        Returns (opponent_type, Player instance).
        """
        server_config = ServerConfiguration(
            self.server_uri,
            "https://play.pokemonshowdown.com/action.php?",
        )

        r = random.random()

        if r < self.config.main_prob or not self.checkpoints:
            # Self-play vs current model
            player = NNPlayer(
                model=main_model,
                featurizer=self.featurizer,
                device=self.device,
                temperature=1.0,
                account_configuration=AccountConfiguration("LeagueOpp", None),
                server_configuration=server_config,
                battle_format="gen9randombattle",
                max_concurrent_battles=5,
            )
            return "self", player

        elif r < self.config.main_prob + self.config.checkpoint_prob:
            # Play vs a random past checkpoint
            cp = random.choice(self.checkpoints)
            opp_model = PolicyValueNetwork(
                species_vocab_size=len(self.vocabs.species),
                move_vocab_size=len(self.vocabs.moves),
                ability_vocab_size=len(self.vocabs.abilities),
                item_vocab_size=len(self.vocabs.items),
            ).to(self.device)
            opp_model.load_state_dict(torch.load(cp.path, map_location=self.device, weights_only=True))
            opp_model.eval()

            player = NNPlayer(
                model=opp_model,
                featurizer=self.featurizer,
                device=self.device,
                temperature=0.5,  # slightly greedy
                account_configuration=AccountConfiguration("LeagueOpp", None),
                server_configuration=server_config,
                battle_format="gen9randombattle",
                max_concurrent_battles=5,
            )
            return f"checkpoint_e{cp.epoch}", player

        else:
            # Heuristic anchor
            player = SimpleHeuristicsPlayer(
                account_configuration=AccountConfiguration("HeuristicOpp", None),
                server_configuration=server_config,
                battle_format="gen9randombattle",
                max_concurrent_battles=5,
            )
            return "heuristic", player

    def get_stats(self) -> dict:
        return {
            "pool_size": len(self.checkpoints),
            "config": {
                "main_prob": self.config.main_prob,
                "checkpoint_prob": self.config.checkpoint_prob,
                "heuristic_prob": self.config.heuristic_prob,
            },
        }
