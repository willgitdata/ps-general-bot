"""records_to_batch_dict: GameRecord -> RolloutBatch correctness.

Guards the exact data path the headless trainer feeds PPO: numpy-vs-torch
feature normalization, per-game GAE, action/value/reward tensors, and the
temporal turn-emb/history-index plumbing.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from engine.selfplay import GameRecord, StepRecord
from model.features import NUM_ACTIONS, POKEMON_TOTAL_CONT, FIELD_DIM
from train.headless_trainer import records_to_batch_dict
from train.ppo import PPOConfig

POKEMON_ID_DIM = 7


def _fake_step(i, done=False, reward=0.0, temporal=False, temp_dim=8):
    """A StepRecord with plausible feature tensors (torch or numpy)."""
    cont_dim = POKEMON_TOTAL_CONT
    step = StepRecord(
        features={
            "pokemon_ids": torch.randint(0, 100, (2, 6, POKEMON_ID_DIM)),
            "pokemon_cont": torch.rand(2, 6, cont_dim),
            "field": torch.rand(FIELD_DIM),
            "action_mask": torch.ones(NUM_ACTIONS),
        },
        action=i % NUM_ACTIONS,
        log_prob=-0.5, value=0.5, reward=reward, done=done,
        opp_action=(i % NUM_ACTIONS), opp_tera=(i % 18),
    )
    if temporal:
        step.turn_emb = np.random.randn(temp_dim).astype(np.float32)
        step.prev_action = i - 1 if i > 0 else -1
        step.prev_reward = 0
    return step


def _fake_records(n_games, len_per_game, temporal=False):
    recs = []
    for g in range(n_games):
        steps = [_fake_step(i, temporal=temporal) for i in range(len_per_game)]
        steps[-1].reward = 0.0  # not terminal until we mark done
        recs.append(GameRecord(steps=steps, won=(g % 2 == 0), n_turns=len_per_game))
    return recs


def test_batch_shapes_and_action_pairing(temporal=True):
    recs = _fake_records(2, 3, temporal=True)
    cfg = PPOConfig(gamma=1.0, gae_lambda=0.95)
    batch = records_to_batch_dict(recs, cfg, context_len=4)
    assert batch is not None
    N = 6
    assert batch.pokemon_ids.shape == (N, 2, 6, POKEMON_ID_DIM)
    assert batch.pokemon_cont.shape == (N, 2, 6, POKEMON_TOTAL_CONT)
    assert batch.field.shape == (N, FIELD_DIM)
    assert batch.action_mask.shape == (N, NUM_ACTIONS)
    assert batch.actions.shape == (N,)
    assert batch.old_log_probs.shape == (N,)
    assert batch.returns.shape == (N,)
    assert batch.advantages.shape == (N,)
    assert batch.old_values.shape == (N,)
    assert batch.turn_embs.shape == (N, 8)
    assert batch.hist_indices.shape == (N, 4)
    assert batch.prev_actions.shape == (N,)
    assert batch.prev_rewards.shape == (N,)


def test_turn_emb_and_prev_action_recorded():
    recs = _fake_records(1, 3, temporal=True)
    cfg = PPOConfig()
    batch = records_to_batch_dict(recs, cfg, context_len=4)
    # first turn: NO_PREV_ACTION sentinel == NUM_ACTIONS
    assert batch.prev_actions[0].item() == NUM_ACTIONS
    # later turns: previous action recorded
    assert batch.prev_actions[1].item() == 0 % NUM_ACTIONS


def test_numpy_features_normalized():
    """Workers return numpy features; serial path returns torch. Both must
    produce identical batches."""
    cfg = PPOConfig()
    torch.manual_seed(3)
    recs_np = _fake_records(1, 2, temporal=True)
    for st in recs_np[0].steps:
        st.features = {k: v.numpy() for k, v in st.features.items()}
    b_np = records_to_batch_dict(recs_np, cfg, context_len=4)
    torch.manual_seed(3)
    b_t = records_to_batch_dict(_fake_records(1, 2, temporal=True), cfg,
                                context_len=4)
    assert torch.equal(b_np.pokemon_ids, b_t.pokemon_ids)
    assert torch.allclose(b_np.pokemon_cont, b_t.pokemon_cont)
    assert torch.allclose(b_np.field, b_t.field)


def test_returns_reflect_win_loss(temporal=False):
    """gamma=1: the terminal step of a won game targets 1.0, a lost one 0.0."""
    recs = _fake_records(2, 3, temporal=temporal)
    for st in recs[0].steps:
        st.reward = 0.0
    recs[0].steps[-1].reward = 1.0
    recs[0].steps[-1].done = True
    for st in recs[1].steps:
        st.reward = 0.0
    recs[1].steps[-1].reward = 0.0
    recs[1].steps[-1].done = True
    cfg = PPOConfig(gamma=1.0, gae_lambda=0.0)
    batch = records_to_batch_dict(recs, cfg, context_len=0)
    # terminal return of the won game == 1.0; of the lost game == 0.0
    assert batch.returns[2].item() == pytest.approx(1.0, abs=1e-6)
    assert batch.returns[5].item() == pytest.approx(0.0, abs=1e-6)


def test_empty_records_returns_none():
    cfg = PPOConfig()
    assert records_to_batch_dict([], cfg, context_len=0) is None
    assert records_to_batch_dict([GameRecord(steps=[], won=True)], cfg,
                                 context_len=0) is None
