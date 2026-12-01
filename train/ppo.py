"""PPO + GAE training with KL-to-uniform regularization.

Key design choices (per card):
  - Undiscounted 1/0 win reward (gamma=1 for the terminal reward; no per-step reward)
  - Entropy bonus + KL-to-uniform regularization (prevents situational-move extinction)
  - Auxiliary loss heads: opponent action, opponent tera type
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from model.network import PolicyValueNetwork, NetworkOutput, NUM_ACTIONS


@dataclass
class PPOConfig:
    """PPO hyperparameters."""
    lr: float = 3e-4
    gamma: float = 1.0           # undiscounted (card spec)
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_clip_eps: float = 0.2
    max_grad_norm: float = 0.5
    entropy_coef: float = 0.01
    kl_uniform_coef: float = 0.005  # KL-to-uniform reg
    value_coef: float = 0.5
    opp_action_coef: float = 0.1    # aux: opponent action prediction
    opp_type_coef: float = 0.05     # aux: opponent tera type prediction
    ppo_epochs: int = 4
    minibatch_size: int = 256
    target_kl: Optional[float] = 0.03  # early-stop if KL exceeds this


@dataclass
class RolloutBatch:
    """A batch of experience from self-play rollouts."""
    # Observations
    pokemon_ids: torch.Tensor      # (N, 2, 6, 7)
    pokemon_cont: torch.Tensor     # (N, 2, 6, CONT)
    field: torch.Tensor            # (N, FIELD_DIM)
    action_mask: torch.Tensor      # (N, NUM_ACTIONS)
    # Actions and old policy
    actions: torch.Tensor          # (N,) int
    old_log_probs: torch.Tensor    # (N,)
    # Returns and advantages
    returns: torch.Tensor          # (N,)
    advantages: torch.Tensor       # (N,)
    old_values: torch.Tensor       # (N,)
    # Aux targets (may be -1 for "no label")
    opp_actions: torch.Tensor      # (N,) int — opponent's chosen action
    opp_tera_types: torch.Tensor   # (N,) int — opponent's tera type


def compute_gae(
    rewards: torch.Tensor,     # (T,) per game
    values: torch.Tensor,      # (T,)
    dones: torch.Tensor,       # (T,) 1.0 at game end
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE advantages and returns.

    With gamma=1 and 1/0 terminal reward, the value target for every step
    in a won game is 1.0 and for a lost game is 0.0.
    """
    T = len(rewards)
    advantages = torch.zeros(T)
    last_gae = 0.0

    for t in reversed(range(T)):
        if t == T - 1 or dones[t] == 1.0:
            next_value = 0.0
        else:
            next_value = values[t + 1].item()

        delta = rewards[t] + gamma * next_value * (1.0 - dones[t]) - values[t]
        advantages[t] = last_gae = delta + gamma * gae_lambda * (1.0 - dones[t]) * last_gae

    returns = advantages + values
    return advantages, returns


def kl_to_uniform(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """KL(policy || uniform) over legal actions.

    Prevents situational-move extinction (Jaxcalibur lesson): penalises
    the policy for concentrating too much mass on one move.
    """
    # Count legal actions per sample
    n_legal = mask.sum(dim=-1, keepdim=True).clamp(min=1)
    # Uniform distribution over legal actions
    uniform = mask / n_legal
    # Policy distribution (masked softmax)
    masked_logits = logits.masked_fill(mask == 0, -1e9)
    policy = F.softmax(masked_logits, dim=-1)
    # KL(policy || uniform) = sum p * log(p / u) over legal actions
    # Avoid log(0) by clamping
    log_policy = torch.log(policy.clamp(min=1e-8))
    log_uniform = torch.log(uniform.clamp(min=1e-8))
    kl = (policy * (log_policy - log_uniform) * mask).sum(dim=-1)
    return kl.mean()


class PPOTrainer:
    """PPO trainer for the policy-value network."""

    def __init__(self, model: PolicyValueNetwork, config: PPOConfig,
                 device: torch.device = torch.device("cpu")):
        self.model = model
        self.config = config
        self.device = device
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.lr,
            eps=1e-5,
            weight_decay=1e-4,
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=1000, T_mult=2
        )

    def train_on_batch(self, batch: RolloutBatch) -> dict:
        """Run PPO_EPOCHS of minibatch updates on the rollout batch.

        Returns a dict of loss metrics for logging.
        """
        cfg = self.config
        N = batch.actions.shape[0]

        # Move to device
        pids = batch.pokemon_ids.to(self.device)
        pcont = batch.pokemon_cont.to(self.device)
        field = batch.field.to(self.device)
        amask = batch.action_mask.to(self.device)
        actions = batch.actions.to(self.device)
        old_log_probs = batch.old_log_probs.to(self.device)
        returns = batch.returns.to(self.device)
        advantages = batch.advantages.to(self.device)
        old_values = batch.old_values.to(self.device)
        opp_actions = batch.opp_actions.to(self.device)
        opp_tera = batch.opp_tera_types.to(self.device)

        # Normalise advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        metrics = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "kl_uniform": 0.0,
            "opp_action_loss": 0.0,
            "opp_type_loss": 0.0,
            "total_loss": 0.0,
            "approx_kl": 0.0,
            "clip_frac": 0.0,
        }
        n_updates = 0

        indices = torch.arange(N)

        for epoch in range(cfg.ppo_epochs):
            # Shuffle
            perm = torch.randperm(N)

            for start in range(0, N, cfg.minibatch_size):
                end = min(start + cfg.minibatch_size, N)
                mb_idx = perm[start:end]

                _, new_log_prob, entropy, new_value, net_out = \
                    self.model.get_action_and_value(
                        pids[mb_idx], pcont[mb_idx], field[mb_idx],
                        amask[mb_idx], actions[mb_idx],
                    )

                # --- Policy loss (clipped) ---
                ratio = torch.exp(new_log_prob - old_log_probs[mb_idx])
                mb_adv = advantages[mb_idx]
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # --- Value loss (clipped) ---
                value_pred = new_value
                value_target = returns[mb_idx]
                value_clipped = old_values[mb_idx] + torch.clamp(
                    value_pred - old_values[mb_idx],
                    -cfg.value_clip_eps, cfg.value_clip_eps
                )
                vf_loss1 = (value_pred - value_target) ** 2
                vf_loss2 = (value_clipped - value_target) ** 2
                value_loss = 0.5 * torch.max(vf_loss1, vf_loss2).mean()

                # --- Entropy bonus ---
                entropy_loss = -entropy.mean()

                # --- KL-to-uniform regularization ---
                kl_unif = kl_to_uniform(net_out.policy_logits, amask[mb_idx])

                # --- Aux: opponent action prediction ---
                valid_opp = opp_actions[mb_idx] >= 0
                if valid_opp.any():
                    opp_act_loss = F.cross_entropy(
                        net_out.opp_action_logits[valid_opp],
                        opp_actions[mb_idx][valid_opp],
                    )
                else:
                    opp_act_loss = torch.tensor(0.0, device=self.device)

                # --- Aux: opponent tera type prediction ---
                valid_tera = opp_tera[mb_idx] >= 0
                if valid_tera.any():
                    opp_type_loss = F.cross_entropy(
                        net_out.opp_type_logits[valid_tera],
                        opp_tera[mb_idx][valid_tera],
                    )
                else:
                    opp_type_loss = torch.tensor(0.0, device=self.device)

                # --- Total loss ---
                loss = (
                    policy_loss
                    + cfg.value_coef * value_loss
                    + cfg.entropy_coef * entropy_loss
                    + cfg.kl_uniform_coef * kl_unif
                    + cfg.opp_action_coef * opp_act_loss
                    + cfg.opp_type_coef * opp_type_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                # Track metrics
                with torch.no_grad():
                    approx_kl = (old_log_probs[mb_idx] - new_log_prob).mean().item()
                    clip_frac = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item()

                metrics["policy_loss"] += policy_loss.item()
                metrics["value_loss"] += value_loss.item()
                metrics["entropy"] += -entropy_loss.item()
                metrics["kl_uniform"] += kl_unif.item()
                metrics["opp_action_loss"] += opp_act_loss.item()
                metrics["opp_type_loss"] += opp_type_loss.item()
                metrics["total_loss"] += loss.item()
                metrics["approx_kl"] += approx_kl
                metrics["clip_frac"] += clip_frac
                n_updates += 1

            # Early stopping on KL
            if cfg.target_kl is not None and n_updates > 0:
                avg_kl = metrics["approx_kl"] / n_updates
                if avg_kl > cfg.target_kl:
                    break

        # Average metrics
        if n_updates > 0:
            for k in metrics:
                metrics[k] /= n_updates
        metrics["n_updates"] = n_updates

        self.scheduler.step()
        metrics["lr"] = self.optimizer.param_groups[0]["lr"]

        return metrics
