"""Unit tests for multi-character training balance:
1. EpisodeDist.partition_envs (dedicated host slots per lineup)
2. PPOConfig.adv_norm_by_lineup (per-lineup advantage normalization)
3. PPOConfig.balance_lineup_loss (equal-lineup policy loss weighting)
"""
from __future__ import annotations

import numpy as np

from spire.actor import EpisodeDist, EpisodeSampler, validate_distribution
from spire.learner import _normalize_advantages
from spire.vocab import Vocab, make_synthetic_vocab


def test_partition_envs_deterministic_slots() -> None:
    vocab = Vocab(make_synthetic_vocab())
    dist = EpisodeDist(
        lineups=(("IRONCLAD", 1.0), ("DEFECT", 1.0)),
        ascensions=((0, 1.0),),
        partition_envs=True,
    )
    # validate_distribution preserves partition_envs
    dist2 = validate_distribution({}, vocab, dist)
    assert dist2.partition_envs is True

    sampler = EpisodeSampler(dist, vocab, seed=42)
    for _ in range(20):
        assert sampler.next_job(0).lineup == "IRONCLAD"
        assert sampler.next_job(1).lineup == "DEFECT"
        assert sampler.next_job(2).lineup == "IRONCLAD"
        assert sampler.next_job(3).lineup == "DEFECT"


def test_adv_norm_by_lineup_removes_scale_and_mean_bias() -> None:
    rng = np.random.default_rng(0)
    n_a, n_b = 800, 200
    # Group A (e.g. IRONCLAD): large scale & positive mean
    adv_a = rng.normal(loc=5.0, scale=10.0, size=n_a).astype(np.float32)
    # Group B (e.g. DEFECT): tiny scale & negative mean
    adv_b = rng.normal(loc=-0.5, scale=0.1, size=n_b).astype(np.float32)
    adv = np.concatenate([adv_a, adv_b])
    pol = np.ones(n_a + n_b, dtype=np.bool_)
    chars = np.zeros((n_a + n_b, 4), dtype=np.int32)
    chars[:n_a, 0] = 2
    chars[n_a:, 0] = 3

    out = _normalize_advantages(
        adv, pol, chars, adv_norm=True, by_lineup=True, balance_loss=False
    )
    assert abs(float(out[:n_a].mean())) < 1e-5
    assert abs(float(out[:n_a].std()) - 1.0) < 1e-4
    assert abs(float(out[n_a:].mean())) < 1e-5
    assert abs(float(out[n_a:].std()) - 1.0) < 1e-4


def test_balance_lineup_loss_equalizes_total_weight() -> None:
    n_a, n_b = 800, 200
    adv = np.ones(n_a + n_b, dtype=np.float32)
    pol = np.ones(n_a + n_b, dtype=np.bool_)
    chars = np.zeros((n_a + n_b, 4), dtype=np.int32)
    chars[:n_a, 0] = 2
    chars[n_a:, 0] = 3

    out = _normalize_advantages(
        adv, pol, chars, adv_norm=False, by_lineup=False, balance_loss=True
    )
    # Total policy loss weight sum for each group must be equal (500 each)
    assert np.isclose(float(out[:n_a].sum()), 500.0, rtol=1e-5)
    assert np.isclose(float(out[n_a:].sum()), 500.0, rtol=1e-5)


def test_small_group_falls_back_to_global_norm() -> None:
    adv = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 100.0, 101.0], dtype=np.float32)
    pol = np.ones_like(adv, dtype=np.bool_)
    chars = np.zeros((len(adv), 4), dtype=np.int32)
    chars[:10, 0] = 2
    chars[10:, 0] = 3  # only 2 samples (< min_group=8)

    out = _normalize_advantages(
        adv, pol, chars, adv_norm=True, by_lineup=True, balance_loss=False, min_group=8
    )
    assert np.isfinite(out).all()
    assert abs(float(out[:10].mean())) < 1e-5
    # Group 3 fell back to global stats
    g_mean = float(adv.mean())
    g_std = float(adv.std()) + 1e-8
    expected_tail = (adv[10:] - g_mean) / g_std
    np.testing.assert_allclose(out[10:], expected_tail, rtol=1e-5)
