"""PPO math correctness: GAE, KL regularizers, history-index builder.

These are pure-function tests (no engine, no model) — the cheapest, highest-
confidence guard on the RL math the whole pipeline depends on.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from train.ppo import (
    build_history_indices,
    compute_gae,
    gather_history,
    kl_to_ref,
    kl_to_uniform,
)

# ---------------------------------------------------------------------------
# compute_gae
# ---------------------------------------------------------------------------


def test_compute_gae_single_game_won():
    """gamma=1, terminal reward 1/0: every value target in a won game is 1.0."""
    rewards = torch.tensor([0.0, 0.0, 1.0])
    values = torch.tensor([0.4, 0.5, 0.6])
    dones = torch.tensor([0.0, 0.0, 1.0])
    adv, ret = compute_gae(rewards, values, dones, gamma=1.0, gae_lambda=0.95)
    # Returns: last step = adv + value, advantage recursion with gae_lambda
    assert ret[2].item() == pytest.approx(1.0, abs=1e-6)
    assert adv[2].item() == pytest.approx(1.0 - 0.6, abs=1e-6)
    # t=1: delta = 0 + 1*0.6*1 - 0.5 = 0.1; adv = delta + 0.95*adv_2
    # where adv_2 = (1.0 - 0.6) = 0.4  -> 0.1 + 0.95*0.4 = 0.48
    assert adv[1].item() == pytest.approx(0.1 + 0.95 * 0.4, abs=1e-6)
    assert ret[1].item() == pytest.approx(adv[1].item() + values[1].item(), abs=1e-6)


def test_compute_gae_zero_lambda_is_td():
    """gae_lambda=0 collapses GAE to plain TD deltas."""
    rewards = torch.tensor([0.0, 0.0, 1.0])
    values = torch.tensor([0.4, 0.5, 0.6])
    dones = torch.tensor([0.0, 0.0, 1.0])
    adv, ret = compute_gae(rewards, values, dones, gamma=1.0, gae_lambda=0.0)
    assert adv[2] == pytest.approx(1.0 - 0.6, abs=1e-6)
    assert adv[1] == pytest.approx(0.0 + 1.0 * 0.6 * 1.0 - 0.5, abs=1e-6)
    assert adv[0] == pytest.approx(0.0 + 1.0 * 0.5 * 1.0 - 0.4, abs=1e-6)
    assert torch.allclose(ret, (adv + values), atol=1e-6)


def test_compute_gae_game_boundary_resets():
    """dones[]=1 must stop value bootstrap at the boundary (multi-game batch)."""
    rewards = torch.tensor([0.0, 1.0, 0.0, 1.0])  # two games: [0,1] then [0,1]
    values = torch.tensor([0.5, 0.5, 0.5, 0.5])
    dones = torch.tensor([0.0, 1.0, 0.0, 1.0])
    _, ret = compute_gae(rewards, values, dones, gamma=1.0, gae_lambda=0.0)
    # Each game's last step is its own value target (no bootstrap across).
    assert ret[1] == pytest.approx(1.0, abs=1e-6)
    assert ret[3] == pytest.approx(1.0, abs=1e-6)
    # Step 0 bootstraps to step 1's VALUE (not reward) when not done.
    assert ret[0] == pytest.approx(0.5, abs=1e-6)


# ---------------------------------------------------------------------------
# KL regularizers
# ---------------------------------------------------------------------------


def test_kl_to_uniform_zero_for_uniform_policy():
    """KL(policy||uniform) = 0 when the policy IS uniform over legal actions."""
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    logits = torch.tensor([[0.0, 0.0, 0.0, 99.0]])  # uniform over first 3
    kl = kl_to_uniform(logits, mask)
    assert kl.item() == pytest.approx(0.0, abs=1e-5)


def test_kl_to_uniform_positive_for_peak():
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    logits = torch.tensor([[10.0, 0.0, 0.0, -99.0]])  # peaked on one action
    kl = kl_to_uniform(logits, mask)
    assert kl.item() > 0.1


def test_kl_to_ref_zero_for_identical():
    mask = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    kl = kl_to_ref(logits, logits.detach().clone(), mask)
    assert kl.item() == pytest.approx(0.0, abs=1e-5)


def test_kl_to_ref_positive_for_shift():
    mask = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    a = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    b = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
    kl = kl_to_ref(a, b, mask)
    assert kl.item() > 0.01


def test_kl_to_ref_ignores_illegal_actions():
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    a = torch.tensor([[1.0, 2.0, 99.0, -99.0]])
    b = torch.tensor([[1.0, 2.0, -99.0, 99.0]])
    # illegal positions (2,3) differ wildly but must not contribute
    kl = kl_to_ref(a, b, mask)
    assert kl.item() == pytest.approx(0.0, abs=1e-5)


# ---------------------------------------------------------------------------
# build_history_indices (temporal history windows)
# ---------------------------------------------------------------------------


def _make_records(lengths):
    class _Step:
        def __init__(self):
            pass

    class _Rec:
        def __init__(self, n):
            self.steps = [_Step() for _ in range(n)]

    return [_Rec(n) for n in lengths]


def test_history_indices_basic_window():
    recs = _make_records([5])
    idx = build_history_indices(recs, context_len=3)
    assert idx.shape == (5, 3)
    # step 0: no history -> all pad (-1)
    assert idx[0].tolist() == [-1, -1, -1]
    # step 1: history = [0]
    assert idx[1].tolist() == [-1, -1, 0]
    # step 2: history = [0,1]
    assert idx[2].tolist() == [-1, 0, 1]
    # step 4: history = [1,2,3]
    assert idx[4].tolist() == [1, 2, 3]


def test_history_indices_game_boundary_no_cross():
    """Windows must never cross game boundaries: game 2 starts fresh."""
    recs = _make_records([2, 2])
    idx = build_history_indices(recs, context_len=3)
    assert idx.shape == (4, 3)
    # game 1 (flat 0..1)
    assert idx[0].tolist() == [-1, -1, -1]
    assert idx[1].tolist() == [-1, -1, 0]
    # game 2 (flat 2..3) — step 3's history is [2], NOT [1,2] (no cross)
    assert idx[2].tolist() == [-1, -1, -1]
    assert idx[3].tolist() == [-1, -1, 2]


def test_history_indices_matches_reference_implementation():
    """The vectorized rewrite must be identical to the original loop."""
    rng = np.random.default_rng(0)
    lengths = rng.integers(1, 30, size=20)
    recs = _make_records(lengths.tolist())

    def _reference(records, context_len):
        idx = []
        off = 0
        for rec in records:
            L = len(rec.steps)
            for i in range(L):
                row = np.full(context_len, -1, dtype=np.int64)
                lo = max(i - context_len, 0)
                for k in range(i - lo):
                    row[context_len - 1 - k] = off + (i - 1 - k)
                idx.append(row)
            off += L
        return np.stack(idx)

    got = build_history_indices(recs, context_len=17).numpy()
    want = _reference(recs, 17)
    assert got.shape == want.shape
    assert (got == want).all()


def test_history_indices_empty():
    recs = _make_records([0, 0])
    idx = build_history_indices(recs, context_len=4)
    assert idx.shape == (0, 4)


# ---------------------------------------------------------------------------
# gather_history
# ---------------------------------------------------------------------------


def test_gather_history_pads_and_masks():
    embs = torch.arange(12, dtype=torch.float32).reshape(4, 3)  # 4 turns, d=3
    hist = torch.tensor([[2, 1, 0], [-1, 3, 2]])  # (2,3)
    gathered, mask = gather_history(embs, hist, torch.device("cpu"))
    assert gathered.shape == (2, 3, 3)
    assert mask.shape == (2, 3)
    # first row: all real -> all True, exact embeds
    assert mask[0].all()
    assert torch.equal(gathered[0, 0], embs[2])
    # second row: leading pad -> False, zeroed embed
    assert not mask[1, 0]
    assert gathered[1, 0].abs().sum() == 0.0
    assert mask[1, 1:].all()
    assert torch.equal(gathered[1, 2], embs[2])
