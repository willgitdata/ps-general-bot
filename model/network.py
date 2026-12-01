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
