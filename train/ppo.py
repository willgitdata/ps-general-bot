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
    kl_ref_coef: float = 0.0        # KL-to-warm-reference-policy reg (best practice:
                                    # tether RL to the pretrained policy, morim3/ANCHOR)
    value_coef: float = 0.5
    bc_replay_coef: float = 0.0     # auxiliary BC loss on warm-start data kept in the
                                    # online batch (Residual Off-Policy RL: demo data
                                    # remains in the buffer throughout RL)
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

    # Temporal-net (v2) fields — None for stateless v1 batches.
    turn_embs: Optional[torch.Tensor] = None    # (N, temp_dim) per-step encodings
    hist_indices: Optional[torch.Tensor] = None # (N, K) — row i is the K-step
                                                # history ending before i; -1 = pad
    prev_actions: Optional[torch.Tensor] = None # (N,) action of PREVIOUS turn; NUM_ACTIONS = none
    prev_rewards: Optional[torch.Tensor] = None # (N,) 0/1 win class of PREVIOUS turn


def build_history_indices(records: list, context_len: int, n_steps_so_far: int = 0) -> torch.Tensor:
    """(N, K) index matrix for temporal batches. Row i: the K turn-embs that
    PRECEDE step i (same game), oldest left; -1 = pad (zeros embedding).

    Steps are visited in game order (records in order, steps in order), so the
    previous K turns of step i are simply steps i-K..i-1, clamped to the
    current game's start.

    Vectorized per record (was: per-step loop with a fresh np.full row and an
    inner range loop — O(N*K) Python ops; at 300k steps x 48 context that is
    tens of millions of interpreter iterations every epoch).
    """
    import numpy as np
    rows: list[np.ndarray] = []
    base = n_steps_so_far
    for rec in records:
        L = len(rec.steps)
        if L == 0:
            continue
        rec_rows = np.full((L, context_len), -1, dtype=np.int64)
        for i in range(L):
            w = min(i, context_len)          # window length actually available
            if w > 0:
                # right-align the w preceding flat indices: base+i-w .. base+i-1
                lo = i - w
                rec_rows[i, context_len - w:] = np.arange(base + lo, base + i)
        rows.append(rec_rows)
        base += L
    return torch.tensor(np.concatenate(rows) if rows else np.zeros((0, context_len), dtype=np.int64),
                        dtype=torch.long)


def gather_history(embs: torch.Tensor, hist_indices: torch.Tensor,
                   device) -> tuple[torch.Tensor, torch.Tensor]:
    """embs: (N, D) flat. hist_indices: (B, K). Returns (history_embs (B,K,D),
    history_mask (B,K) bool — True where real). -1 rows -> zero embedding + False."""
    B, K = hist_indices.shape
    flat = hist_indices.reshape(-1).to(device)
    valid = flat >= 0
    safe = flat.clamp(min=0)
    gathered = embs[safe].to(device)              # (B*K, D)
    gathered = gathered.masked_fill(~valid.unsqueeze(-1), 0.0)
    history_embs = gathered.view(B, K, -1)
    history_mask = valid.view(B, K)
    return history_embs, history_mask


def build_history_indices_v2(records, context_len):
    """Rebuilds per-sample histories that include the CURRENT turn too.

    NOTE: for the PPO batch we only need history up to (not including) the
    current step; the current embedding is fed separately (cur_emb). This
    helper is kept for warm_start (BC) where we need the window INCLUDING the
    current turn (the turn embedding is the current step's own).
    """
    return build_history_indices(records, context_len)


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


def kl_to_ref(logits: torch.Tensor, ref_logits: torch.Tensor,
              mask: torch.Tensor) -> torch.Tensor:
    """KL(current policy || reference policy) over legal actions.

    Best practice for warm-start RL (morim3, ANCHOR, NetHack): tether the
    online policy to the pretrained reference so fine-tuning doesn't destroy
    the base skills ("that tether is what stops exploration from running
    away"). Direction: current || ref (we penalize the current model for
    deviating from the reference distribution).
    """
    masked = logits.masked_fill(mask == 0, -1e9)
    policy = F.softmax(masked, dim=-1)
    ref_masked = ref_logits.masked_fill(mask == 0, -1e9)
    ref = F.softmax(ref_masked, dim=-1).detach()
    log_ratio = torch.log((policy / ref.clamp(min=1e-8)).clamp(min=1e-8))
    return (policy * log_ratio * mask).sum(dim=-1).mean()


class PPOTrainer:
    """PPO trainer for the policy-value network."""

    def __init__(self, model: PolicyValueNetwork, config: PPOConfig,
                 device: torch.device = torch.device("cpu"),
                 ref_model: Optional[PolicyValueNetwork] = None):
        self.model = model
        self.config = config
        self.device = device
        # Frozen pretrained reference (warm-start policy) — KL-anchor target.
        self.ref_model = ref_model
        if self.ref_model is not None:
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad = False
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.lr,
            eps=1e-5,
            weight_decay=1e-4,
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=1000, T_mult=2
        )
        self._rng = torch.Generator()
        self._rng.manual_seed(0)

    # ------------------------------------------------------------------
    # Exact-resume state (production: a resumed run must be a true
    # continuation — AdamW moments + LR schedule + RNG, not a restart).
    # ------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "rng": self._rng.get_state().clone(),
        }

    def load_state_dict(self, sd: dict):
        if "optimizer" in sd:
            self.optimizer.load_state_dict(sd["optimizer"])
        if "scheduler" in sd:
            self.scheduler.load_state_dict(sd["scheduler"])
        if "rng" in sd:
            self._rng.set_state(torch.ByteTensor(sd["rng"]).clone())

    def set_seed(self, seed: int):
        """Deterministic minibatch shuffling (called with the run seed)."""
        self._rng.manual_seed(seed)

    def _shuffle_indices(self, n: int) -> torch.Tensor:
        return torch.randperm(n, generator=self._rng)

    def train_on_batch(self, batch: RolloutBatch,
                       bc_dataset: Optional[dict] = None,
                       bc_coef: float = 0.0) -> dict:
        """Run PPO_EPOCHS of minibatch updates on the rollout batch.

        `bc_dataset` (optional): warm-start data kept in the online batch —
        {'pids','pcont','field','amask','acts'} tensors. When given, each
        minibatch also samples from it and adds bc_coef * CE(policy, bc_action),
        the "demos remain in the buffer throughout RL" best practice
        (Residual Off-Policy RL). Prevents the RL phase from forgetting the
        base skills while it learns the exploit.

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
        temporal = batch.turn_embs is not None
        if temporal:
            turn_embs = batch.turn_embs.to(self.device)
            hist_idx = batch.hist_indices.to(self.device)
            prev_acts = batch.prev_actions.to(self.device)
            prev_rews = batch.prev_rewards.to(self.device)

        # Normalise advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        metrics = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "kl_uniform": 0.0,
            "kl_ref": 0.0,
            "bc_loss": 0.0,
            "opp_action_loss": 0.0,
            "opp_type_loss": 0.0,
            "total_loss": 0.0,
            "approx_kl": 0.0,
            "clip_frac": 0.0,
        }
        n_updates = 0

        indices = torch.arange(N)

        # KL-ref target: the reference model is FROZEN and the batch is FIXED
        # within this epoch, so precompute ref logits ONCE (vectorized over the
        # full batch in chunks) instead of re-running the temporal stack per
        # minibatch — a ~2x wall-clock cut for temporal runs with kl_ref>0.
        ref_logits = None
        if self.ref_model is not None and cfg.kl_ref_coef > 0:
            chunk = cfg.minibatch_size * 4
            with torch.no_grad():
                ref_parts = []
                for s in range(0, N, chunk):
                    e = min(s + chunk, N)
                    if temporal and hasattr(self.ref_model, "temp_dim"):
                        h_embs, h_mask = gather_history(turn_embs, hist_idx[s:e], self.device)
                        r_out = self.ref_model.forward(
                            pids[s:e], pcont[s:e], field[s:e], amask[s:e],
                            history_embs=h_embs, history_mask=h_mask,
                            prev_action=prev_acts[s:e], prev_reward=prev_rews[s:e],
                        )
                    else:
                        r_out = self.ref_model.forward(
                            pids[s:e], pcont[s:e], field[s:e], amask[s:e]
                        )
                    ref_parts.append(r_out.policy_logits.detach())
                ref_logits = torch.cat(ref_parts, dim=0)
                del ref_parts
        ref_out_logits = None  # stateless fallback kept for the loss branch

        for epoch in range(cfg.ppo_epochs):
            # Shuffle (seeded: deterministic across runs with the same seed)
            perm = self._shuffle_indices(N)

            for start in range(0, N, cfg.minibatch_size):
                end = min(start + cfg.minibatch_size, N)
                mb_idx = perm[start:end]

                if temporal:
                    hist_embs, hist_mask = gather_history(turn_embs, hist_idx[mb_idx], self.device)
                    _, new_log_prob, entropy, new_value, net_out = \
                        self.model.get_action_and_value(
                            pids[mb_idx], pcont[mb_idx], field[mb_idx],
                            amask[mb_idx], action=actions[mb_idx],
                            history_embs=hist_embs, history_mask=hist_mask,
                            prev_action=prev_acts[mb_idx], prev_reward=prev_rews[mb_idx],
                        )
                else:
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

                # --- KL-to-warm-reference regularization (best practice:
                #     tether the online policy to the pretrained base so RL
                #     doesn't destroy the warm-start skills) ---
                # ref model is FROZEN and the batch is FIXED within an epoch:
                # its logits are precomputed once per epoch (below the loop)
                # and gathered per minibatch — no per-step temporal forward.
                kl_ref = torch.tensor(0.0, device=self.device)
                if self.ref_model is not None and cfg.kl_ref_coef > 0:
                    kl_ref = kl_to_ref(
                        net_out.policy_logits,
                        ref_logits[mb_idx] if ref_logits is not None
                        else ref_out_logits,  # fallback (stateless path)
                        amask[mb_idx],
                    )

                # --- BC replay: warm-start demos kept in the online batch ---
                bc_loss = torch.tensor(0.0, device=self.device)
                if bc_dataset is not None and bc_coef > 0 and bc_dataset["acts"].shape[0] > 0:
                    bsz = mb_idx.shape[0]
                    bc_perm = torch.randint(0, bc_dataset["acts"].shape[0], (bsz,))
                    bc_pids = bc_dataset["pids"][bc_perm].to(self.device)
                    bc_pcont = bc_dataset["pcont"][bc_perm].to(self.device)
                    bc_fld = bc_dataset["field"][bc_perm].to(self.device)
                    bc_amask = bc_dataset["amask"][bc_perm].to(self.device)
                    bc_act = bc_dataset["acts"][bc_perm].to(self.device)
                    if temporal and "hist_idx" in bc_dataset and bc_dataset["hist_idx"] is not None:
                        hi = bc_dataset["hist_idx"][bc_perm].to(self.device)
                        valid = hi >= 0
                        safe = hi.clamp(min=0)
                        K = bc_dataset.get("context_len", 48)
                        if bc_dataset.get("hist_embs") is not None:
                            # Precomputed once per epoch by the trainer (48x
                            # redundancy cut — current turn still encoded live).
                            hist_emb = bc_dataset["hist_embs"][safe].to(self.device)
                        else:
                            # Fallback: gather raw features and encode.
                            hp_ids = bc_dataset["pids"][safe].to(self.device)
                            hp_cont = bc_dataset["pcont"][safe].to(self.device)
                            hp_fld = bc_dataset["field"][safe].to(self.device)
                            v = valid.to(self.device).unsqueeze(-1)
                            hp_ids = hp_ids * v.unsqueeze(-1).unsqueeze(-1)
                            hp_cont = hp_cont * v.unsqueeze(-1).unsqueeze(-1)
                            hp_fld = hp_fld * v
                            B = bsz
                            all_ids = torch.cat(
                                [hp_ids.reshape(B * K, 2, 6, 7), bc_pids], dim=0)
                            all_cont = torch.cat(
                                [hp_cont.reshape(B * K, 2, 6, -1), bc_pcont], dim=0)
                            all_fld = torch.cat(
                                [hp_fld.reshape(B * K, -1), bc_fld], dim=0)
                            all_emb = self.model.encode_turn(all_ids, all_cont, all_fld)
                            hist_emb = all_emb[:B * K].reshape(B, K, -1)
                            cur_emb = all_emb[B * K:]
                        hist_emb = hist_emb * valid.to(self.device).unsqueeze(-1)
                        hpa = bc_dataset["prev_acts"][safe].to(self.device)
                        hpa = torch.where(valid.to(self.device), hpa,
                                          torch.full_like(hpa, NUM_ACTIONS))
                        hpr = bc_dataset["prev_rews"][safe].to(self.device)
                        hpr = torch.where(valid.to(self.device), hpr,
                                          torch.zeros_like(hpr))
                        bc_pa = bc_dataset["prev_acts"][bc_perm].to(self.device)
                        bc_pr = bc_dataset["prev_rews"][bc_perm].to(self.device)
                        if bc_dataset.get("hist_embs") is not None:
                            cur_emb = self.model.encode_turn(
                                bc_pids, bc_pcont, bc_fld)
                        bc_out = self.model.forward(
                            bc_pids, bc_pcont, bc_fld, bc_amask,
                            history_embs=hist_emb, history_mask=valid.to(self.device),
                            prev_action=bc_pa, prev_reward=bc_pr, cur_emb=cur_emb,
                            hist_prev_actions=hpa, hist_prev_rewards=hpr,
                        )
                    else:
                        bc_out = self.model.forward(bc_pids, bc_pcont, bc_fld, bc_amask)
                    # Masked CE over legal actions only
                    bc_masked = bc_out.policy_logits.masked_fill(bc_amask == 0, -1e9)
                    bc_loss = F.cross_entropy(bc_masked, bc_act)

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
                    + cfg.kl_ref_coef * kl_ref
                    + bc_coef * bc_loss
                    + cfg.opp_action_coef * opp_act_loss
                    + cfg.opp_type_coef * opp_type_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                # Production guard: a NaN gradient means the run is already
                # poisoned (NaN policy logits, corrupted embeddings, or a
                # structural mask bug). Abort loudly instead of writing a
                # silently-broken checkpoint that looks healthy in the log.
                finite = all(torch.isfinite(p.grad).all() for p in self.model.parameters()
                             if p.grad is not None) and torch.isfinite(loss)
                if not finite:
                    raise FloatingPointError(
                        f"NaN/Inf in loss or gradients (loss={loss.item()}); "
                        "aborting to avoid writing a corrupt checkpoint. "
                        "Check masks, embeddings, and history padding."
                    )
                self.optimizer.step()

                # Track metrics
                with torch.no_grad():
                    approx_kl = (old_log_probs[mb_idx] - new_log_prob).mean().item()
                    clip_frac = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item()

                metrics["policy_loss"] += policy_loss.item()
                metrics["value_loss"] += value_loss.item()
                metrics["entropy"] += -entropy_loss.item()
                metrics["kl_uniform"] += kl_unif.item()
                metrics["kl_ref"] += kl_ref.item()
                metrics["bc_loss"] += bc_loss.item()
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
