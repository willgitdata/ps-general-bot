"""End-to-end PPOTrainer tests: real model, real batch, real optimizer.

The "does the training loop actually train" guard — runs a full
train_on_batch on tiny models (stateless + temporal), with KL-ref and
BC-replay enabled, and asserts loss stays finite, gradients flow, and
NaN never slips through. Tiny dims keep it fast (<5s each).
"""
from __future__ import annotations

import pytest
import torch

from model.network import PolicyValueNetwork, TemporalPolicyValueNetwork
from train.ppo import PPOConfig, PPOTrainer, RolloutBatch


def _make_model(seed=0):
    torch.manual_seed(seed)
    return PolicyValueNetwork(
        species_vocab_size=250, move_vocab_size=300, ability_vocab_size=60,
        item_vocab_size=40, embed_dim=16, pokemon_dim=32, n_heads=2,
        n_layers=2, ff_dim=64, dropout=0.0,
    )


def _make_temporal_model(seed=0, twohot_bins=0):
    torch.manual_seed(seed)
    return TemporalPolicyValueNetwork(
        species_vocab_size=250, move_vocab_size=300, ability_vocab_size=60,
        item_vocab_size=40, embed_dim=16, pokemon_dim=32, n_heads=2,
        n_layers=2, ff_dim=64, dropout=0.0, temp_dim=48, temp_heads=4,
        temp_layers=2, temp_ff=96, context_len=8,
        twohot_value_bins=twohot_bins,
    )


def _rand_batch(n=64, temporal=False, ctx=8, device="cpu", twohot_bins=0,
                seed=0):
    """Synthesize a RolloutBatch with plausible shapes for a tiny model."""
    g = torch.Generator().manual_seed(seed)
    m = _make_temporal_model(seed, twohot_bins) if temporal else _make_model(seed)
    # probe real dims from the model's input expectations
    # keep ids within the SMALLEST vocab (abilities=60, items=40) so all
    # embedding lookups are in range
    ids = torch.randint(1, 39, (n, 2, 6, 7), generator=g)
    cont_dim = 65 + 4 * (1 + 1 + 1 + 3 + 20 + 1 + 2)  # see features.py
    cont = torch.rand(n, 2, 6, cont_dim, generator=g)
    fld = torch.rand(n, 73, generator=g)
    amask = torch.ones(n, 13)
    act = torch.randint(0, 13, (n,), generator=g)
    batch = RolloutBatch(
        pokemon_ids=ids, pokemon_cont=cont, field=fld, action_mask=amask,
        actions=act,
        old_log_probs=torch.randn(n, generator=g) * 0.5 - 1.0,
        returns=torch.randint(0, 2, (n,), generator=g).float(),
        advantages=torch.randn(n, generator=g),
        old_values=torch.rand(n, generator=g),
        opp_actions=torch.randint(0, 13, (n,), generator=g),
        opp_tera_types=torch.randint(0, 18, (n,), generator=g),
    )
    if temporal:
        k = ctx
        # history indices: row i references the previous min(i, K) rows
        hist = torch.full((n, k), -1, dtype=torch.long)
        for i in range(n):
            w = min(i, k)
            if w > 0:
                hist[i, k - w:] = torch.arange(i - w, i)
        turn_embs = torch.randn(n, m.temp_dim, generator=g)
        batch.turn_embs = turn_embs
        batch.hist_indices = hist
        batch.prev_actions = torch.randint(0, 14, (n,), generator=g)
        batch.prev_rewards = torch.randint(0, 2, (n,), generator=g)
    return batch, m


def _assert_state_equal(a, b, path="state"):
    """Recursively compare optimizer state dicts (deep nested dicts)."""
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a.keys()) == set(b.keys()), f"{path}: keys differ"
        for k in a:
            _assert_state_equal(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (int, float)):
        assert a == b, f"{path}: scalar differs"
    else:
        assert torch.equal(a, b), f"{path}: tensor differs"


@pytest.mark.parametrize("temporal", [False, True])
def test_train_on_batch_runs_and_changes_weights(temporal):
    batch, model = _rand_batch(temporal=temporal, ctx=8 if temporal else 0)
    cfg = PPOConfig(lr=1e-3, ppo_epochs=2, minibatch_size=32, target_kl=None)
    trainer = PPOTrainer(model, cfg)
    before = torch.cat([p.detach().flatten() for p in model.parameters()])
    metrics = trainer.train_on_batch(batch)
    after = torch.cat([p.detach().flatten() for p in model.parameters()])
    assert not torch.equal(before, after), "weights unchanged — training no-op"
    for k in ["policy_loss", "value_loss", "entropy", "kl_uniform", "total_loss"]:
        assert k in metrics and metrics[k] == metrics[k], f"{k} became NaN"
    assert metrics["n_updates"] == 2 * (64 // 32)  # ppo_epochs * minibatches
    assert metrics["lr"] == pytest.approx(1e-3, abs=1e-6)


def test_train_on_batch_with_kl_ref_and_bc_replay(temporal=True):
    """KL-ref tether + BC replay must both run and stay finite together."""
    batch, model = _rand_batch(temporal=True, ctx=8)
    ref_model = _make_temporal_model(seed=1)
    cfg = PPOConfig(lr=1e-3, ppo_epochs=1, minibatch_size=32,
                    kl_ref_coef=0.05, bc_replay_coef=0.1, target_kl=None)
    trainer = PPOTrainer(model, cfg, ref_model=ref_model)
    bc_dataset = {
        "pids": torch.randint(1, 39, (32, 2, 6, 7)),
        "pcont": torch.rand(32, 2, 6, batch.pokemon_cont.shape[-1]),
        "field": torch.rand(32, 73), "amask": torch.ones(32, 13),
        "acts": torch.randint(0, 13, (32,)),
        "hist_idx": torch.full((32, 8), -1, dtype=torch.long),
        "prev_acts": torch.zeros(32, dtype=torch.long),
        "prev_rews": torch.zeros(32, dtype=torch.long),
        "context_len": 8,
    }
    metrics = trainer.train_on_batch(batch, bc_dataset=bc_dataset, bc_coef=0.1)
    assert metrics["kl_ref"] == metrics["kl_ref"]  # not NaN
    assert metrics["bc_loss"] == metrics["bc_loss"]
    assert metrics["bc_loss"] > 0  # BC on random actions of a random net
    assert metrics["kl_ref"] > 0  # random ref vs random policy diverge


def test_nan_loss_raises(temporal=False):
    """A NaN loss must abort loudly, never write a corrupt checkpoint."""
    batch, model = _rand_batch(temporal=temporal)
    cfg = PPOConfig(lr=1e-3, ppo_epochs=1, minibatch_size=32, target_kl=None)
    trainer = PPOTrainer(model, cfg)
    batch.advantages = torch.full((64,), float("nan"))
    with pytest.raises(FloatingPointError):
        trainer.train_on_batch(batch)


def test_optimizer_state_roundtrip(temporal=True):
    """state_dict/load_state_dict must restore AdamW moments exactly."""
    batch, model = _rand_batch(temporal=True, ctx=8)
    cfg = PPOConfig(lr=1e-3, ppo_epochs=1, minibatch_size=32, target_kl=None)
    t1 = PPOTrainer(model, cfg)
    t1.train_on_batch(batch)

    t2 = PPOTrainer(_make_temporal_model(seed=0), cfg)
    t2.model.load_state_dict(model.state_dict())
    t2.load_state_dict(t1.state_dict())
    # moments equal after restoring — compare the SERIALIZED optimizer state
    # (keyed by param index, stable across instances) rather than the
    # Parameter-object keys (different instances never compare equal).
    s1, s2 = t1.optimizer.state_dict(), t2.optimizer.state_dict()
    assert set(s1.keys()) == set(s2.keys())
    for k in s1:
        if k == "param_groups":
            assert s1[k][0]["lr"] == s2[k][0]["lr"]
            continue
        _assert_state_equal(s1[k], s2[k], k)


def test_twohot_value_head_trains(temporal=True):
    """twohot_bins>0: value head is classification; must train without NaN."""
    batch, model = _rand_batch(temporal=True, ctx=8, twohot_bins=64)
    assert model.twohot_value_bins == 64
    cfg = PPOConfig(lr=1e-3, ppo_epochs=1, minibatch_size=32, target_kl=None)
    trainer = PPOTrainer(model, cfg)
    metrics = trainer.train_on_batch(batch)
    assert metrics["value_loss"] == metrics["value_loss"]


def test_seeded_shuffle_deterministic():
    batch, model = _rand_batch(temporal=False)
    cfg = PPOConfig(lr=1e-3, ppo_epochs=2, minibatch_size=32, target_kl=None)
    a = PPOTrainer(model, cfg).set_seed(42)
    b = PPOTrainer(_make_model(seed=0), cfg).set_seed(42)
    ta = PPOTrainer(_make_model(seed=0), cfg); ta.set_seed(42)
    tb = PPOTrainer(_make_model(seed=0), cfg); tb.set_seed(42)
    ma = ta.train_on_batch(batch)
    mb = tb.train_on_batch(batch)
    assert ma["policy_loss"] == pytest.approx(mb["policy_loss"], abs=1e-12)
