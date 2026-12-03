"""Policy-value network with auxiliary prediction heads.

Architecture (per the card):
  - Embedding layer for categorical IDs (species, moves, abilities, items)
  - Per-pokemon encoder: embed IDs + concat continuous → MLP → pokemon repr
  - Set transformer over our 6 + opponent 6 pokemon
  - Concat field features
  - Heads:
      policy  — action logits (13-dim, masked)
      value   — win probability (scalar sigmoid)
      opp_action — opponent next-action prediction (13-dim softmax)
      opp_pokemon — opponent unrevealed pokemon/item/ability/move/tera
"""
from __future__ import annotations

import math
from typing import Dict, NamedTuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.features import (
    NUM_ACTIONS,
    NUM_POKEMON_SLOTS,
    POKEMON_ID_DIM,
    POKEMON_TOTAL_CONT,
    FIELD_DIM,
    NUM_TYPES,
)


class NetworkOutput(NamedTuple):
    """All head outputs in one struct."""
    policy_logits: torch.Tensor   # (B, NUM_ACTIONS)
    value: torch.Tensor           # (B, 1) — win probability
    opp_action_logits: torch.Tensor  # (B, NUM_ACTIONS) — opponent action pred
    opp_type_logits: torch.Tensor    # (B, NUM_TYPES) — opponent tera-type pred


class PolicyValueNetwork(nn.Module):
    """Transformer-based policy-value network with aux heads."""

    def __init__(
        self,
        species_vocab_size: int = 1700,
        move_vocab_size: int = 1100,
        ability_vocab_size: int = 400,
        item_vocab_size: int = 200,
        embed_dim: int = 64,
        pokemon_dim: int = 256,
        n_heads: int = 4,
        n_layers: int = 3,
        ff_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pokemon_dim = pokemon_dim

        # --- Embeddings ---
        self.species_embed = nn.Embedding(species_vocab_size, embed_dim, padding_idx=0)
        self.move_embed = nn.Embedding(move_vocab_size, embed_dim, padding_idx=0)
        self.ability_embed = nn.Embedding(ability_vocab_size, embed_dim, padding_idx=0)
        self.item_embed = nn.Embedding(item_vocab_size, embed_dim, padding_idx=0)

        # Per-pokemon encoder: (embed_dim * 7 + POKEMON_TOTAL_CONT) → pokemon_dim
        total_embed = embed_dim * POKEMON_ID_DIM  # 7 embeddings
        pokemon_input_dim = total_embed + POKEMON_TOTAL_CONT

        self.pokemon_encoder = nn.Sequential(
            nn.Linear(pokemon_input_dim, pokemon_dim),
            nn.LayerNorm(pokemon_dim),
            nn.GELU(),
            nn.Linear(pokemon_dim, pokemon_dim),
            nn.LayerNorm(pokemon_dim),
            nn.GELU(),
        )

        # Side token (learned): 0 = ours, 1 = opponent
        self.side_embed = nn.Embedding(2, pokemon_dim)
        # Slot positional embedding: 0-5 per side
        self.slot_embed = nn.Embedding(NUM_POKEMON_SLOTS, pokemon_dim)

        # Transformer encoder over 12 pokemon tokens + 1 field token
        self.field_proj = nn.Sequential(
            nn.Linear(FIELD_DIM, pokemon_dim),
            nn.LayerNorm(pokemon_dim),
            nn.GELU(),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=pokemon_dim,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers
        )

        # --- Heads ---
        # Policy head
        self.policy_head = nn.Sequential(
            nn.Linear(pokemon_dim, pokemon_dim),
            nn.GELU(),
            nn.Linear(pokemon_dim, NUM_ACTIONS),
        )

        # Value head (win probability)
        self.value_head = nn.Sequential(
            nn.Linear(pokemon_dim, pokemon_dim // 2),
            nn.GELU(),
            nn.Linear(pokemon_dim // 2, 1),
        )

        # Aux: opponent next-action prediction
        self.opp_action_head = nn.Sequential(
            nn.Linear(pokemon_dim, pokemon_dim),
            nn.GELU(),
            nn.Linear(pokemon_dim, NUM_ACTIONS),
        )

        # Aux: opponent tera-type prediction
        self.opp_type_head = nn.Sequential(
            nn.Linear(pokemon_dim, pokemon_dim // 2),
            nn.GELU(),
            nn.Linear(pokemon_dim // 2, NUM_TYPES),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
                if m.padding_idx is not None:
                    nn.init.zeros_(m.weight[m.padding_idx])

    def forward(
        self,
        pokemon_ids: torch.Tensor,     # (B, 2, 6, 7) long
        pokemon_cont: torch.Tensor,    # (B, 2, 6, POKEMON_TOTAL_CONT)
        field: torch.Tensor,           # (B, FIELD_DIM)
        action_mask: Optional[torch.Tensor] = None,  # (B, NUM_ACTIONS)
    ) -> NetworkOutput:
        B = pokemon_ids.shape[0]

        # Encode each pokemon
        # Reshape to (B, 12, ...)
        pids = pokemon_ids.view(B, 12, POKEMON_ID_DIM)
        pcont = pokemon_cont.view(B, 12, POKEMON_TOTAL_CONT)

        # Embed IDs: species(0), ability(1), item(2), moves(3-6)
        species_e = self.species_embed(pids[:, :, 0])  # (B, 12, E)
        ability_e = self.ability_embed(pids[:, :, 1])
        item_e = self.item_embed(pids[:, :, 2])
        move_e = [self.move_embed(pids[:, :, 3 + j]) for j in range(4)]

        all_embeds = torch.cat([species_e, ability_e, item_e] + move_e, dim=-1)
        # (B, 12, 7*E)

        pokemon_input = torch.cat([all_embeds, pcont], dim=-1)
        pokemon_repr = self.pokemon_encoder(pokemon_input)  # (B, 12, D)

        # Add side + slot embeddings
        side_ids = torch.tensor([0]*6 + [1]*6, device=pokemon_ids.device).unsqueeze(0).expand(B, -1)
        slot_ids = torch.tensor(list(range(6))*2, device=pokemon_ids.device).unsqueeze(0).expand(B, -1)
        pokemon_repr = pokemon_repr + self.side_embed(side_ids) + self.slot_embed(slot_ids)

        # Field token
        field_token = self.field_proj(field).unsqueeze(1)  # (B, 1, D)

        # Concat: 12 pokemon + 1 field = 13 tokens
        tokens = torch.cat([pokemon_repr, field_token], dim=1)  # (B, 13, D)

        # Transformer
        tokens = self.transformer(tokens)  # (B, 13, D)

        # Pool: use the field token (last) as global summary
        global_repr = tokens[:, -1, :]  # (B, D)

        # Also get our active pokemon repr for policy
        our_active_repr = tokens[:, 0, :]  # (B, D) — slot 0 = our active

        # Policy from active pokemon context
        policy_logits = self.policy_head(our_active_repr)  # (B, NUM_ACTIONS)

        # Apply action mask
        if action_mask is not None:
            # Set illegal actions to -inf
            policy_logits = policy_logits.masked_fill(action_mask == 0, -1e9)

        # Value from global repr
        value = torch.sigmoid(self.value_head(global_repr))  # (B, 1)

        # Aux heads from global repr
        opp_action_logits = self.opp_action_head(global_repr)
        opp_type_logits = self.opp_type_head(global_repr)

        return NetworkOutput(
            policy_logits=policy_logits,
            value=value,
            opp_action_logits=opp_action_logits,
            opp_type_logits=opp_type_logits,
        )

    def get_action_and_value(
        self,
        pokemon_ids: torch.Tensor,
        pokemon_cont: torch.Tensor,
        field: torch.Tensor,
        action_mask: torch.Tensor,
        action: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, NetworkOutput]:
        """PPO-compatible: returns action, log_prob, entropy, value, full output."""
        out = self.forward(pokemon_ids, pokemon_cont, field, action_mask)

        # Masked categorical
        dist = torch.distributions.Categorical(logits=out.policy_logits)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action, log_prob, entropy, out.value.squeeze(-1), out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ===========================================================================
# TemporalPolicyValueNetwork (Metamon-style, v2)
#
# Per-turn encoder (shared, runs at collect time inside the worker, producing
# a D-dim turn embedding) -> causal Transformer over a fixed window of past
# turn embeddings (+ prev-action / prev-reward tokens, Metamon Fig 4) -> heads.
#
# Why: Metamon (RLJ 2025) Fig 13 shows battle memory is worth ~36 win-rate
# points (12% at 5-timestep context -> 48.5% at 50). The stateless v1 network
# cannot adapt to the opponent; this adds the temporal axis.
#
# Memory/compute notes:
# - Workers return a per-step turn_emb (D floats) + prev_action + prev_reward;
#   the trainer reconstructs each sample's K-turn history from per-game arrays,
#   so raw per-turn features are NEVER duplicated along the time axis.
# - Window K=48 fits gen-9 randbats battles (avg ~21 turns) with room to spare;
#   padded (left) with zeros, causal-masked, key-padding-masked.
# - Per-turn encoder stays the fast path: 13-token pass per decision; the
#   temporal stack is 48+1 token embeddings — cheap on top.
# ===========================================================================


class TemporalNetworkOutput(NamedTuple):
    policy_logits: torch.Tensor   # (B, NUM_ACTIONS)
    value: torch.Tensor           # (B, 1)
    opp_action_logits: torch.Tensor
    opp_type_logits: torch.Tensor
    turn_emb: torch.Tensor        # (B, TEMP_D) — encoder output for storage


class TemporalPolicyValueNetwork(nn.Module):
    """Per-turn encoder + causal transformer over battle history."""

    def __init__(
        self,
        species_vocab_size: int = 1700,
        move_vocab_size: int = 1100,
        ability_vocab_size: int = 400,
        item_vocab_size: int = 200,
        embed_dim: int = 64,          # vocab embedding size (small)
        pokemon_dim: int = 192,       # per-turn encoder width
        n_heads: int = 6,
        n_layers: int = 4,            # per-turn encoder depth
        ff_dim: int = 512,
        dropout: float = 0.0,
        temp_dim: int = 320,          # temporal stack width
        temp_heads: int = 8,
        temp_layers: int = 6,
        temp_ff: int = 1280,
        context_len: int = 48,        # history window (padded left)
        twohot_value_bins: int = 0,   # >0: value as classification (Farebrother)
    ):
        super().__init__()
        self.context_len = context_len
        self.temp_dim = temp_dim
        self.twohot_value_bins = twohot_value_bins

        # --- per-turn encoder (same body as PolicyValueNetwork) ---
        self.species_embed = nn.Embedding(species_vocab_size, embed_dim, padding_idx=0)
        self.move_embed = nn.Embedding(move_vocab_size, embed_dim, padding_idx=0)
        self.ability_embed = nn.Embedding(ability_vocab_size, embed_dim, padding_idx=0)
        self.item_embed = nn.Embedding(item_vocab_size, embed_dim, padding_idx=0)

        total_embed = embed_dim * POKEMON_ID_DIM
        pokemon_input_dim = total_embed + POKEMON_TOTAL_CONT
        self.pokemon_encoder = nn.Sequential(
            nn.Linear(pokemon_input_dim, pokemon_dim),
            nn.LayerNorm(pokemon_dim),
            nn.GELU(),
            nn.Linear(pokemon_dim, pokemon_dim),
            nn.LayerNorm(pokemon_dim),
            nn.GELU(),
        )
        self.side_embed = nn.Embedding(2, pokemon_dim)
        self.slot_embed = nn.Embedding(NUM_POKEMON_SLOTS, pokemon_dim)
        self.field_proj = nn.Sequential(
            nn.Linear(FIELD_DIM, pokemon_dim),
            nn.LayerNorm(pokemon_dim),
            nn.GELU(),
        )
        self.turn_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=pokemon_dim, nhead=n_heads, dim_feedforward=ff_dim,
                dropout=dropout, activation="gelu", batch_first=True,
                norm_first=True,
            ),
            num_layers=n_layers,
        )

        # Project per-turn encoder output -> temporal dim
        self.turn_proj = nn.Linear(pokemon_dim, temp_dim)
        # Prev-action token (13 + pad) and prev-reward token (win/loss)
        self.prev_action_embed = nn.Embedding(NUM_ACTIONS + 1, temp_dim)
        self.prev_reward_embed = nn.Embedding(2, temp_dim)
        # Position embedding for the window (learned)
        self.pos_embed = nn.Embedding(context_len + 1, temp_dim)

        self.temporal = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=temp_dim, nhead=temp_heads, dim_feedforward=temp_ff,
                dropout=dropout, activation="gelu", batch_first=True,
                norm_first=True,
            ),
            num_layers=temp_layers,
        )

        # --- heads (on last temporal position, like an EOS/summary token) ---
        self.policy_head = nn.Sequential(
            nn.Linear(temp_dim, temp_dim), nn.GELU(),
            nn.Linear(temp_dim, NUM_ACTIONS),
        )
        if twohot_value_bins > 0:
            self.value_head = nn.Sequential(
                nn.Linear(temp_dim, temp_dim // 2), nn.GELU(),
                nn.Linear(temp_dim // 2, twohot_value_bins),
            )
        else:
            self.value_head = nn.Sequential(
                nn.Linear(temp_dim, temp_dim // 2), nn.GELU(),
                nn.Linear(temp_dim // 2, 1),
            )
        self.opp_action_head = nn.Sequential(
            nn.Linear(temp_dim, temp_dim), nn.GELU(),
            nn.Linear(temp_dim, NUM_ACTIONS),
        )
        self.opp_type_head = nn.Sequential(
            nn.Linear(temp_dim, temp_dim // 2), nn.GELU(),
            nn.Linear(temp_dim // 2, NUM_TYPES),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
                if m.padding_idx is not None:
                    nn.init.zeros_(m.weight[m.padding_idx])

    # ------------------------------------------------------------------
    def encode_turn(self, pokemon_ids, pokemon_cont, field):
        """Per-turn encoder -> (B, temp_dim) turn embedding.

        Same input signature as PolicyValueNetwork (minus action_mask).
        """
        B = pokemon_ids.shape[0]
        pids = pokemon_ids.view(B, 12, POKEMON_ID_DIM)
        pcont = pokemon_cont.view(B, 12, POKEMON_TOTAL_CONT)
        species_e = self.species_embed(pids[:, :, 0])
        ability_e = self.ability_embed(pids[:, :, 1])
        item_e = self.item_embed(pids[:, :, 2])
        move_e = [self.move_embed(pids[:, :, 3 + j]) for j in range(4)]
        all_embeds = torch.cat([species_e, ability_e, item_e] + move_e, dim=-1)
        pokemon_input = torch.cat([all_embeds, pcont], dim=-1)
        pokemon_repr = self.pokemon_encoder(pokemon_input)
        side_ids = torch.tensor(
            [0] * 6 + [1] * 6, device=pokemon_ids.device
        ).unsqueeze(0).expand(B, -1)
        slot_ids = torch.tensor(
            list(range(6)) * 2, device=pokemon_ids.device
        ).unsqueeze(0).expand(B, -1)
        pokemon_repr = pokemon_repr + self.side_embed(side_ids) + self.slot_embed(slot_ids)
        field_token = self.field_proj(field).unsqueeze(1)
        tokens = torch.cat([pokemon_repr, field_token], dim=1)
        tokens = self.turn_transformer(tokens)
        global_repr = tokens[:, -1, :]  # field token
        return self.turn_proj(global_repr)  # (B, temp_dim)

    # ------------------------------------------------------------------
    def _causal_mask(self, seq_len: int, device) -> torch.Tensor:
        """Additive causal mask (batch_first=True)."""
        return torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device),
            diagonal=1,
        )

    def forward(
        self,
        pokemon_ids,        # (B, 2, 6, 7)
        pokemon_cont,       # (B, 2, 6, POKEMON_TOTAL_CONT)
        field,              # (B, FIELD_DIM)
        action_mask,        # (B, NUM_ACTIONS)
        history_embs: Optional[torch.Tensor] = None,   # (B, K, temp_dim) padded left
        history_mask: Optional[torch.Tensor] = None,   # (B, K) 1 = real turn
        prev_action: Optional[torch.Tensor] = None,    # (B,) long, NUM_ACTIONS = none
        prev_reward: Optional[torch.Tensor] = None,    # (B,) long {0,1}
        cur_emb: Optional[torch.Tensor] = None,        # precomputed (B, temp_dim)
        return_turn_emb: bool = True,
        **kwargs,
    ) -> TemporalNetworkOutput:
        B = pokemon_ids.shape[0]
        K = self.context_len
        dev = pokemon_ids.device

        if cur_emb is None:
            cur_emb = self.encode_turn(pokemon_ids, pokemon_cont, field)  # (B, D)
        else:
            # trust caller (worker pre-computed it); keep dtype/device consistent
            cur_emb = cur_emb.to(device=dev)

        if history_embs is None:
            # Stateless path (eval of truncated context / first-turn): zeros
            history_embs = torch.zeros(B, K, self.temp_dim, device=dev)
            history_mask = torch.zeros(B, K, dtype=torch.bool, device=dev)

        # Token list: K history turn-token embeddings + current turn token.
        # Each turn token = turn_emb + prev_action_emb + prev_reward_emb + pos.
        pos_ids = torch.arange(K, device=dev).unsqueeze(0).expand(B, -1)
        if prev_action is None:
            prev_action = torch.full((B,), NUM_ACTIONS, device=dev, dtype=torch.long)
        if prev_reward is None:
            prev_reward = torch.zeros(B, device=dev, dtype=torch.long)
        hist_acts = torch.full((B, K), NUM_ACTIONS, device=dev, dtype=torch.long)
        hist_rews = torch.zeros(B, K, device=dev, dtype=torch.long)
        # Optional per-position history prev-action/reward (Metamon feeds per-turn
        # prev inputs; when None, pad tokens are used instead).
        hist_pa = kwargs.get("hist_prev_actions")
        hist_pr = kwargs.get("hist_prev_rewards")
        if hist_pa is not None:
            hist_acts = hist_pa.to(device=dev)
        if hist_pr is not None:
            hist_rews = hist_pr.to(device=dev)

        hist_tokens = (
            history_embs
            + self.pos_embed(pos_ids)
            + self.prev_action_embed(hist_acts)
            + self.prev_reward_embed(hist_rews)
        )  # (B, K, D)  (prev-action/reward of PAST turns are unknown -> pad tokens)

        cur_token = (
            cur_emb
            + self.pos_embed(torch.full((B,), K, device=dev, dtype=torch.long))
            + self.prev_action_embed(prev_action)
            + self.prev_reward_embed(prev_reward)
        ).unsqueeze(1)  # (B, 1, D)

        seq = torch.cat([hist_tokens, cur_token], dim=1)  # (B, L, D), L = K+1
        L = K + 1

        # Additive 3D attention mask (B, L, L): for each query row i, key j is
        # masked if j > i (causal) OR j is a padded history position. CRITICAL:
        # a padded query row keeps its own diagonal (self) unmasked — a fully
        # masked row yields NaN softmax outputs in layer 0 that then poison
        # keys in layer 1 (NaN keys corrupt scores even under the mask).
        not_pad = torch.cat(
            [history_mask, torch.ones(B, 1, dtype=torch.bool, device=dev)],
            dim=1,
        )  # (B, L) — 1 = valid key
        causal_b = torch.triu(
            torch.ones(L, L, dtype=torch.bool, device=dev), diagonal=1
        )  # 1 = masked (future)
        padded_key = ~not_pad.unsqueeze(1)  # (B, 1, L) — 1 = padded key
        padded_row = ~not_pad.unsqueeze(-1)  # (B, L, 1) — 1 = padded query
        diag = torch.eye(L, dtype=torch.bool, device=dev).unsqueeze(0)  # (1,L,L)
        # Explicit exception: a padded query row attends ONLY to itself (its
        # own diagonal stays open even though it is a padded key) so that no
        # row ever softmaxes over an all--inf mask -> NaN output -> NaN keys
        # that corrupt later layers. Its output is garbage but finite and is
        # masked away as a key everywhere else.
        blocked = causal_b.unsqueeze(0) | (padded_key & ~(padded_row & diag))
        combined = torch.where(blocked, float("-inf"), 0.0)  # (B, L, L)
        # MHA with 3D additive mask expects (B*num_heads, L, L)
        combined = (
            combined.unsqueeze(1)
            .expand(B, self.temporal.layers[0].self_attn.num_heads, L, L)
            .reshape(B * self.temporal.layers[0].self_attn.num_heads, L, L)
        )
        out = self.temporal(seq, mask=combined)
        last = out[:, -1, :]  # (B, D)

        policy_logits = self.policy_head(last)
        if action_mask is not None:
            policy_logits = policy_logits.masked_fill(action_mask == 0, -1e9)
        if self.twohot_value_bins > 0:
            value = self.value_head(last)  # logits over bins
        else:
            value = torch.sigmoid(self.value_head(last))
        opp_action_logits = self.opp_action_head(last)
        opp_type_logits = self.opp_type_head(last)

        return TemporalNetworkOutput(
            policy_logits=policy_logits,
            value=value,
            opp_action_logits=opp_action_logits,
            opp_type_logits=opp_type_logits,
            turn_emb=cur_emb,
        )

    def get_action_and_value(
        self,
        pokemon_ids, pokemon_cont, field, action_mask,
        history_embs=None, history_mask=None, prev_action=None, prev_reward=None,
        cur_emb=None,
        action: Optional[torch.Tensor] = None,
    ):
        out = self.forward(
            pokemon_ids, pokemon_cont, field, action_mask,
            history_embs=history_embs, history_mask=history_mask,
            prev_action=prev_action, prev_reward=prev_reward,
            cur_emb=cur_emb,
        )
        # Two-hot value: softmax over bins -> expected win prob (mid bin)
        if self.twohot_value_bins > 0:
            probs = torch.softmax(out.value, dim=-1)
            bins = torch.linspace(0.0, 1.0, self.twohot_value_bins, device=out.value.device)
            value = (probs * bins.unsqueeze(0)).sum(-1, keepdim=True)
        else:
            value = out.value
        dist = torch.distributions.Categorical(logits=out.policy_logits)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value.squeeze(-1), out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
