#!/usr/bin/env python3
"""Non-causal transformer with position-based MoE for Pokémon battle policy.

Architecture follows Jaxcalibur's design:
- Pre-RMSNorm transformer blocks
- Position-based Mixture of Experts (different MLP weights per position type)
- Multiple output heads: policy, value, opponent prediction
- Matchup tokens injected mid-network

Target: ~12M parameters.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    """Configuration for the battle transformer."""
    d_model: int = 256           # Hidden dimension
    n_heads: int = 8             # Attention heads
    n_layers: int = 8            # Total transformer layers
    matchup_inject_layer: int = 4  # Layer at which matchup tokens are injected
    d_ff: int = 512              # FFN hidden dim (per expert)
    dropout: float = 0.1
    max_seq_len: int = 60        # Total tokens
    n_position_types: int = 7    # Number of MoE expert types
    n_actions: int = 12          # 4 move + 4 tera+move + 4 switch

    # Input feature dimensions per position type
    # Must match tokenizer's FEATURE_DIMS
    feat_dims: dict = None

    def __post_init__(self):
        if self.feat_dims is None:
            self.feat_dims = {
                0: 32,   # battlefield
                1: 64,   # active pokemon
                2: 32,   # moves
                3: 64,   # our team
                4: 64,   # opp team
                5: 32,   # events
                6: 24,   # matchups
            }


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class PositionBasedMoE(nn.Module):
    """Position-based Mixture of Experts FFN.
    
    Different position types (pokemon, moves, events, etc.) use different
    MLP weights. This is Jaxcalibur's key architectural insight: positions
    representing different entity types should use specialized weights.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_types = config.n_position_types
        self.d_model = config.d_model
        self.d_ff = config.d_ff

        # One MLP per position type
        self.up_projs = nn.ModuleList([
            nn.Linear(config.d_model, config.d_ff) for _ in range(self.n_types)
        ])
        self.down_projs = nn.ModuleList([
            nn.Linear(config.d_ff, config.d_model) for _ in range(self.n_types)
        ])
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, position_types: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, d_model]
            position_types: [batch, seq_len] - int tensor of position type IDs
        """
        batch, seq_len, d = x.shape
        output = torch.zeros_like(x)

        for t in range(self.n_types):
            # Mask for positions of this type
            mask = (position_types == t)  # [batch, seq_len]
            if not mask.any():
                continue

            # Gather positions of this type
            # We process all positions of same type together for efficiency
            indices = mask.nonzero(as_tuple=False)  # [N, 2] - (batch_idx, seq_idx)
            if indices.shape[0] == 0:
                continue

            selected = x[indices[:, 0], indices[:, 1]]  # [N, d_model]

            # Apply this type's MLP with SiLU activation
            h = self.up_projs[t](selected)
            h = F.silu(h)
            h = self.dropout(h)
            h = self.down_projs[t](h)

            # Scatter back
            output[indices[:, 0], indices[:, 1]] = h

        return output


class TransformerBlock(nn.Module):
    """Pre-RMSNorm transformer block with position-based MoE FFN."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = nn.MultiheadAttention(
            config.d_model, config.n_heads,
            dropout=config.dropout, batch_first=True,
        )
        self.norm2 = RMSNorm(config.d_model)
        self.moe_ffn = PositionBasedMoE(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, position_types: torch.Tensor,
                attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Pre-norm attention
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + self.dropout(h)

        # Pre-norm MoE FFN
        h = self.norm2(x)
        h = self.moe_ffn(h, position_types)
        x = x + self.dropout(h)

        return x


class BattleTransformer(nn.Module):
    """Jaxcalibur-inspired battle policy network.
    
    Input: tokenized battle state (60 tokens of varying feature dimensions)
    Output: 
        - policy logits over actions
        - value estimate (win probability)
        - opponent action prediction (auxiliary)
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Input projection: one linear layer per position type
        # Maps raw features → d_model
        self.input_projs = nn.ModuleDict({
            str(t): nn.Linear(dim, config.d_model)
            for t, dim in config.feat_dims.items()
        })

        # Learnable position embeddings
        self.pos_embedding = nn.Embedding(config.max_seq_len, config.d_model)

        # Transformer layers (split at matchup injection point)
        self.pre_matchup_layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.matchup_inject_layer)
        ])
        self.post_matchup_layers = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.n_layers - config.matchup_inject_layer)
        ])

        # Matchup projection (injected mid-network)
        self.matchup_proj = nn.Linear(config.feat_dims.get(6, 24), config.d_model)

        # Final norm
        self.final_norm = RMSNorm(config.d_model)

        # ─── Output heads ───

        # Policy head: move positions → move logits, team positions → switch logits
        # Moves: positions 3-7 (5 move tokens) → 2 logits each (normal + tera)
        self.move_head = nn.Linear(config.d_model, 2)  # [move, tera+move]
        # Switches: positions 8-13 (6 our team tokens) → 1 logit each
        self.switch_head = nn.Linear(config.d_model, 1)

        # Value head (win probability)
        self.value_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 2),
            nn.SiLU(),
            nn.Linear(config.d_model // 2, 1),
        )

        # Opponent prediction heads (auxiliary losses)
        self.opp_action_head = nn.Linear(config.d_model, config.n_actions)
        self.opp_item_head = nn.Linear(config.d_model, 400)
        self.opp_ability_head = nn.Linear(config.d_model, 400)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with scaled normal distribution."""
        for name, p in self.named_parameters():
            if p.dim() > 1:
                nn.init.normal_(p, std=0.02)
            elif 'bias' in name:
                nn.init.zeros_(p)

    def _project_inputs(self, tokens: torch.Tensor,
                        position_types: torch.Tensor) -> torch.Tensor:
        """Project heterogeneous input features to d_model.
        
        Args:
            tokens: [batch, seq_len, max_feat_dim] - padded features
            position_types: [batch, seq_len] - which projection to use
        """
        batch, seq_len, feat_dim = tokens.shape
        output = torch.zeros(batch, seq_len, self.config.d_model,
                           device=tokens.device, dtype=tokens.dtype)

        for t, dim in self.config.feat_dims.items():
            mask = (position_types == t)
            if not mask.any():
                continue

            indices = mask.nonzero(as_tuple=False)
            if indices.shape[0] == 0:
                continue

            # Extract features for this type (truncate to actual dim)
            selected = tokens[indices[:, 0], indices[:, 1], :dim]
            projected = self.input_projs[str(t)](selected)
            output[indices[:, 0], indices[:, 1]] = projected

        return output

    def forward(self, tokens: torch.Tensor, position_types: torch.Tensor,
                action_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            tokens: [batch, 60, max_feat_dim] - padded feature vectors
            position_types: [batch, 60] - position type IDs
            action_mask: [batch, 12] - legal action mask
        
        Returns:
            dict with keys: policy_logits, value, opp_action_logits, etc.
        """
        batch = tokens.shape[0]
        device = tokens.device

        # Separate matchup tokens (positions 36-59) from pre-matchup tokens (0-35)
        pre_matchup_len = 36  # 1 + 2 + 5 + 6 + 6 + 16
        matchup_start = 36
        matchup_end = 60

        pre_tokens = tokens[:, :pre_matchup_len]
        pre_pos_types = position_types[:, :pre_matchup_len]
        matchup_tokens = tokens[:, matchup_start:matchup_end]

        # Project pre-matchup inputs
        x = self._project_inputs(pre_tokens, pre_pos_types)

        # Add position embeddings
        positions = torch.arange(pre_matchup_len, device=device)
        x = x + self.pos_embedding(positions)

        # Run pre-matchup transformer layers
        for layer in self.pre_matchup_layers:
            x = layer(x, pre_pos_types)

        # Inject matchup tokens
        matchup_dim = self.config.feat_dims.get(6, 24)
        matchup_projected = self.matchup_proj(matchup_tokens[:, :, :matchup_dim])
        matchup_positions = torch.arange(pre_matchup_len, pre_matchup_len + 24, device=device)
        matchup_projected = matchup_projected + self.pos_embedding(matchup_positions)

        # Concatenate
        x = torch.cat([x, matchup_projected], dim=1)
        full_pos_types = position_types  # All 60 positions

        # Run post-matchup transformer layers
        for layer in self.post_matchup_layers:
            x = layer(x, full_pos_types)

        x = self.final_norm(x)

        # ─── Output heads ───

        # Policy: extract from move positions (3-7) and team positions (8-13)
        # Move positions: indices 3-7 in the sequence
        move_positions = x[:, 3:8]  # [batch, 5, d_model]
        move_logits = self.move_head(move_positions)  # [batch, 5, 2]
        # Flatten: [move0, tera_move0, move1, tera_move1, ...]
        # But our action space is [move0-3, tera_move0-3, switch0-3]
        # So rearrange:
        normal_moves = move_logits[:, :4, 0]  # [batch, 4] - normal moves
        tera_moves = move_logits[:, :4, 1]    # [batch, 4] - tera moves

        # Switch positions: indices 8-13 (our team)
        team_positions = x[:, 8:14]  # [batch, 6, d_model]
        switch_logits = self.switch_head(team_positions).squeeze(-1)  # [batch, 6]
        # Only 4 switch slots (simplified)
        switch_logits = switch_logits[:, :4]

        # Combine into 12-action policy
        policy_logits = torch.cat([normal_moves, tera_moves, switch_logits], dim=-1)  # [batch, 12]

        # Mask illegal actions
        policy_logits = policy_logits.masked_fill(action_mask == 0, float('-inf'))

        # Value head: use battlefield token (position 0) as summary
        value = torch.sigmoid(self.value_head(x[:, 0]))  # [batch, 1]

        # Opponent action prediction (from opponent active position, index 2)
        opp_action_logits = self.opp_action_head(x[:, 2])  # [batch, n_actions]

        return {
            "policy_logits": policy_logits,  # [batch, 12]
            "value": value.squeeze(-1),      # [batch]
            "opp_action_logits": opp_action_logits,  # [batch, n_actions]
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(config: Optional[ModelConfig] = None) -> BattleTransformer:
    """Build the battle transformer with default or custom config."""
    if config is None:
        config = ModelConfig()
    model = BattleTransformer(config)
    n_params = model.count_parameters()
    print(f"Model built: {n_params:,} parameters ({n_params/1e6:.1f}M)")
    return model


# ─── Quick param count check ──────────────────────────────────────────

if __name__ == "__main__":
    # Default config targets ~12M params
    # Adjust d_model and n_layers to hit target
    for d_model in [192, 224, 256, 288, 320]:
        for n_layers in [6, 8, 10, 12]:
            cfg = ModelConfig(d_model=d_model, n_heads=8, n_layers=n_layers,
                            d_ff=d_model * 2)
            model = BattleTransformer(cfg)
            n = model.count_parameters()
            print(f"d_model={d_model}, n_layers={n_layers}, d_ff={d_model*2}: "
                  f"{n:,} params ({n/1e6:.1f}M)")
