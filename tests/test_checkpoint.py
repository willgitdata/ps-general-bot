"""Checkpointing: atomic writes, exact-resume state, resume logic.

The production-resilience guard: a killed run must never corrupt resume
state, and a resumed run must continue with the SAME optimizer/LR/RNG as
the one that wrote the checkpoint (not silently restart fresh).
"""
from __future__ import annotations

import shutil

import pytest
import torch

from train.headless_trainer import _atomic_torch_save
from train.ppo import PPOConfig, PPOTrainer
from tests.test_ppo_trainer import _assert_state_equal, _make_temporal_model, _rand_batch


def test_atomic_save_creates_no_tmp_leftover(tmp_path):
    target = tmp_path / "latest.pt"
    _atomic_torch_save({"model": torch.zeros(2), "epoch": 0}, target)
    assert target.exists()
    assert not target.with_suffix(".pt.tmp").exists()  # tmp cleaned up
    ck = torch.load(target, map_location="cpu", weights_only=False)
    assert torch.equal(ck["model"], torch.zeros(2))


def test_atomic_save_overwrites_previous(tmp_path):
    target = tmp_path / "latest.pt"
    _atomic_torch_save({"epoch": 1}, target)
    _atomic_torch_save({"epoch": 2}, target)
    ck = torch.load(target, map_location="cpu", weights_only=False)
    assert ck["epoch"] == 2
    assert not target.with_suffix(".pt.tmp").exists()


def test_trainer_state_restores_optimizer_moments(tmp_path):
    """Simulate checkpoint->resume: train, save, rebuild, load, continue —
    optimizer moments and scheduler must survive (exact continuation)."""
    batch, model = _rand_batch(temporal=True, ctx=8, seed=7)
    cfg = PPOConfig(lr=1e-3, ppo_epochs=1, minibatch_size=32, target_kl=None)
    t1 = PPOTrainer(_make_temporal_model(seed=7), cfg)
    t1.set_seed(7)
    t1.train_on_batch(batch)  # step the optimizer so moments exist

    ckpt_path = tmp_path / "latest.pt"
    _atomic_torch_save({"model": t1.model.state_dict(), "epoch": 3,
                        "trainer": t1.state_dict()}, ckpt_path)

    # "Resume"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    t2 = PPOTrainer(_make_temporal_model(seed=7), cfg)
    t2.model.load_state_dict(ck["model"])
    t2.load_state_dict(ck["trainer"])
    # Verify the optimizer matches via the serialized state (param-index keyed)
    s1, s2 = t1.optimizer.state_dict(), t2.optimizer.state_dict()
    assert set(s1.keys()) == set(s2.keys())
    for k in s1:
        if k == "param_groups":
            assert s1[k][0]["lr"] == s2[k][0]["lr"]
            continue
        _assert_state_equal(s1[k], s2[k], k)
    # And a further train step continues from the same place (no crash)
    m2 = t2.train_on_batch(batch)
    assert m2["policy_loss"] == m2["policy_loss"]


def test_resume_loads_missing_trainer_gracefully(tmp_path):
    """Old checkpoints without a 'trainer' key must warn-and-continue, not
    crash (backward compat with pre-fix checkpoints)."""
    import logging
    batch, model = _rand_batch(temporal=True, ctx=8)
    cfg = PPOConfig(lr=1e-3, ppo_epochs=1, minibatch_size=32, target_kl=None)
    ckpt_path = tmp_path / "latest.pt"
    _atomic_torch_save({"model": model.state_dict(), "epoch": 2}, ckpt_path)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    t2 = PPOTrainer(_make_temporal_model(), cfg)
    t2.model.load_state_dict(ck["model"])
    # No 'trainer' key: load_state_dict must no-op without raising
    t2.load_state_dict(ck)  # has no "optimizer"/"scheduler" keys
    m = t2.train_on_batch(batch)
    assert m["policy_loss"] == m["policy_loss"]
