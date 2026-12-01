"""Tokenizer -> model forward pass integration (the real training/eval path).

Guards against the failure where training "runs" but the model can't consume the
tokenized state (e.g. wrong forward signature, tokenizer/model dim mismatch).
Fast: uses 1 processed sample + a tiny model.
"""
from __future__ import annotations

import os

import pytest
import torch

from model.transformer import build_model, ModelConfig
from scripts.data_pipeline.tokenizer import BattleDataset, FEATURE_DIMS, NUM_ACTIONS


def test_forward_pass_consumes_tokenizer_output(tmp_path):
    if not os.path.exists("data/processed"):
        pytest.skip("no processed data locally (regenerable via scrape/preprocess)")
    ds = BattleDataset("data/processed", min_rating=0)
    b = ds[0]
    assert set(b) >= {"tokens", "position_types", "action_mask"}

    cfg = ModelConfig(d_model=32, n_layers=2, d_ff=64, feat_dims=FEATURE_DIMS,
                      n_actions=NUM_ACTIONS)
    model = build_model(cfg)
    model.eval()
    with torch.no_grad():
        out = model(b["tokens"].unsqueeze(0),
                    b["position_types"].unsqueeze(0),
                    b["action_mask"].unsqueeze(0))
    assert out["policy_logits"].shape == (1, NUM_ACTIONS)
