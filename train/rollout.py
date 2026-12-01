"""Self-play rollout collection via poke-env.

Runs games on the private Showdown server using the current policy and
collects (state, action, reward, done) tuples for PPO training.

The NNPlayer wraps our PolicyValueNetwork so it can play real Showdown
games through poke-env.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from poke_env import AccountConfiguration, ServerConfiguration
from poke_env.battle import AbstractBattle
from poke_env.player import Player, BattleOrder, RandomPlayer

from model.features import BattleFeaturizer, BattleFeatures, NUM_ACTIONS
from model.network import PolicyValueNetwork, NetworkOutput
from train.ppo import RolloutBatch, compute_gae, PPOConfig

logger = logging.getLogger(__name__)


@dataclass
class StepRecord:
    """One decision point in a game."""
    features: BattleFeatures
    action: int
    log_prob: float
    value: float
    # Filled after game ends
    reward: float = 0.0
    done: bool = False
    # Aux targets
    opp_action: int = -1       # opponent's action (if observable)
    opp_tera_type: int = -1    # opponent's tera type


@dataclass
class GameRecord:
    """Full record of one game."""
    steps: list[StepRecord] = field(default_factory=list)
    won: Optional[bool] = None
    battle_tag: str = ""
    n_turns: int = 0


class NNPlayer(Player):
    """poke-env Player that uses our neural network for decisions."""

    def __init__(
        self,
        model: PolicyValueNetwork,
        featurizer: BattleFeaturizer,
        device: torch.device = torch.device("cpu"),
        temperature: float = 1.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model = model
        self.featurizer = featurizer
        self.device = device
        self.temperature = temperature
        # Per-game records (reset between collection runs)
        self.game_records: dict[str, GameRecord] = {}

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        tag = battle.battle_tag
        if tag not in self.game_records:
            self.game_records[tag] = GameRecord(battle_tag=tag)

        # Featurize
        features = self.featurizer.featurize(battle)

        # Forward pass (no grad during rollout)
        with torch.no_grad():
            pids = features.pokemon_ids.unsqueeze(0).to(self.device)
            pcont = features.pokemon_cont.unsqueeze(0).to(self.device)
            fld = features.field.unsqueeze(0).to(self.device)
            amask = features.action_mask.unsqueeze(0).to(self.device)

            # Apply temperature to exploration
            out = self.model.forward(pids, pcont, fld, amask)
            logits = out.policy_logits / max(self.temperature, 0.01)

            # Sample action
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            value = out.value.squeeze()

        action_idx = action.item()
        step = StepRecord(
            features=features,
            action=action_idx,
            log_prob=log_prob.item(),
            value=value.item(),
        )
        self.game_records[tag].steps.append(step)

        return self.featurizer.action_to_order(battle, action_idx)

    def _battle_finished_callback(self, battle: AbstractBattle):
        super()._battle_finished_callback(battle)
        tag = battle.battle_tag
        if tag in self.game_records:
            rec = self.game_records[tag]
            rec.won = battle.won
            rec.n_turns = battle.turn
            # Assign terminal reward: 1.0 for win, 0.0 for loss
            if rec.steps:
                rec.steps[-1].reward = 1.0 if battle.won else 0.0
                rec.steps[-1].done = True


class RolloutCollector:
    """Collect self-play rollouts by running games on Showdown."""

    def __init__(
        self,
        model: PolicyValueNetwork,
        featurizer: BattleFeaturizer,
        server_uri: str = "ws://localhost:8000/showdown/websocket",
        device: torch.device = torch.device("cpu"),
        temperature: float = 1.0,
    ):
        self.model = model
        self.featurizer = featurizer
        self.server_uri = server_uri
        self.device = device
        self.temperature = temperature

    def collect_self_play(
        self,
        n_games: int,
        player_name: str = "TrainBot",
    ) -> list[GameRecord]:
        """Play n_games of self-play and return game records.

        Both players use the same model (self-play). We collect from
        player 1's perspective.
        """
        server_config = ServerConfiguration(
            self.server_uri,
            "https://play.pokemonshowdown.com/action.php?",
        )

        self.model.eval()

        p1 = NNPlayer(
            model=self.model,
            featurizer=self.featurizer,
            device=self.device,
            temperature=self.temperature,
            account_configuration=AccountConfiguration(f"{player_name}1", None),
            server_configuration=server_config,
            battle_format="gen9randombattle",
            max_concurrent_battles=5,
        )
        p2 = NNPlayer(
            model=self.model,
            featurizer=self.featurizer,
            device=self.device,
            temperature=self.temperature,
            account_configuration=AccountConfiguration(f"{player_name}2", None),
            server_configuration=server_config,
            battle_format="gen9randombattle",
            max_concurrent_battles=5,
        )

        t0 = time.time()
        asyncio.get_event_loop().run_until_complete(
            p1.battle_against(p2, n_battles=n_games)
        )
        elapsed = time.time() - t0

        records = list(p1.game_records.values())
        wins = sum(1 for r in records if r.won)
        logger.info(
            f"Self-play: {n_games} games in {elapsed:.1f}s "
            f"({n_games/elapsed:.1f} g/s), p1 wins: {wins}/{n_games}"
        )

        return records

    def collect_vs_opponent(
        self,
        opponent: Player,
        n_games: int,
        player_name: str = "TrainBot",
    ) -> list[GameRecord]:
        """Play n_games against a specific opponent."""
        server_config = ServerConfiguration(
            self.server_uri,
            "https://play.pokemonshowdown.com/action.php?",
        )

        self.model.eval()

        p1 = NNPlayer(
            model=self.model,
            featurizer=self.featurizer,
            device=self.device,
            temperature=self.temperature,
            account_configuration=AccountConfiguration(f"{player_name}1", None),
            server_configuration=server_config,
            battle_format="gen9randombattle",
            max_concurrent_battles=5,
        )

        t0 = time.time()
        asyncio.get_event_loop().run_until_complete(
            p1.battle_against(opponent, n_battles=n_games)
        )
        elapsed = time.time() - t0

        records = list(p1.game_records.values())
        wins = sum(1 for r in records if r.won)
        logger.info(
            f"vs {opponent.__class__.__name__}: {n_games} games in {elapsed:.1f}s, "
            f"wins: {wins}/{n_games} ({100*wins/max(n_games,1):.1f}%)"
        )

        return records


def records_to_batch(
    records: list[GameRecord],
    config: PPOConfig,
) -> Optional[RolloutBatch]:
    """Convert game records into a PPO-compatible RolloutBatch."""
    all_pids = []
    all_pcont = []
    all_field = []
    all_amask = []
    all_actions = []
    all_logprobs = []
    all_values = []
    all_rewards = []
    all_dones = []
    all_opp_actions = []
    all_opp_tera = []

    for rec in records:
        if not rec.steps:
            continue
        for step in rec.steps:
            f = step.features
            all_pids.append(f.pokemon_ids)
            all_pcont.append(f.pokemon_cont)
            all_field.append(f.field)
            all_amask.append(f.action_mask)
            all_actions.append(step.action)
            all_logprobs.append(step.log_prob)
            all_values.append(step.value)
            all_rewards.append(step.reward)
            all_dones.append(1.0 if step.done else 0.0)
            all_opp_actions.append(step.opp_action)
            all_opp_tera.append(step.opp_tera_type)

    if not all_actions:
        return None

    N = len(all_actions)
    pids = torch.stack(all_pids)
    pcont = torch.stack(all_pcont)
    fld = torch.stack(all_field)
    amask = torch.stack(all_amask)
    actions = torch.tensor(all_actions, dtype=torch.long)
    old_log_probs = torch.tensor(all_logprobs)
    values = torch.tensor(all_values)
    rewards = torch.tensor(all_rewards)
    dones = torch.tensor(all_dones)
    opp_actions = torch.tensor(all_opp_actions, dtype=torch.long)
    opp_tera = torch.tensor(all_opp_tera, dtype=torch.long)

    # Compute GAE per game
    all_advantages = torch.zeros(N)
    all_returns = torch.zeros(N)
    offset = 0
    for rec in records:
        L = len(rec.steps)
        if L == 0:
            continue
        game_rewards = rewards[offset:offset+L]
        game_values = values[offset:offset+L]
        game_dones = dones[offset:offset+L]
        adv, ret = compute_gae(game_rewards, game_values, game_dones,
                               config.gamma, config.gae_lambda)
        all_advantages[offset:offset+L] = adv
        all_returns[offset:offset+L] = ret
        offset += L

    return RolloutBatch(
        pokemon_ids=pids,
        pokemon_cont=pcont,
        field=fld,
        action_mask=amask,
        actions=actions,
        old_log_probs=old_log_probs,
        returns=all_returns,
        advantages=all_advantages,
        old_values=values,
        opp_actions=opp_actions,
        opp_tera_types=opp_tera,
    )
