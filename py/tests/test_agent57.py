"""Unit tests for Agent57-PPO components and integration with rollout/GAE/config."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from spire.agent57 import (
    RND_OBS_DIM,
    Agent57Config,
    Agent57Schedule,
    RNDModule,
    SlidingWindowUCB,
    extract_rnd_obs,
)
from spire.rewards import Facts
from spire.rollout import EpisodeMeta, GAEConfig, Segment, SegmentEnd, build_batch, gae
from spire.train import load_config


def test_agent57_schedule_monotonic() -> None:
    cfg = Agent57Config(enabled=True, n_policies=8, gamma_min=0.97, gamma_max=0.999, beta_max=0.3)
    sched = Agent57Schedule(cfg)
    assert len(sched) == 8
    assert sched.beta(0) == 0.0
    assert abs(sched.beta(7) - 0.3) < 1e-9
    assert abs(sched.gamma(0) - 0.999) < 1e-9
    assert abs(sched.gamma(7) - 0.97) < 1e-9
    # Monotonic: gamma decreases, beta increases with policy_id
    for j in range(7):
        assert sched.gamma(j) > sched.gamma(j + 1)
        assert sched.beta(j) <= sched.beta(j + 1)


def test_rnd_module_learns_and_reduces_error() -> None:
    torch.manual_seed(0)
    rnd = RNDModule(in_dim=RND_OBS_DIM, hidden=32, out_dim=16)
    opt = torch.optim.Adam(rnd.predictor.parameters(), lr=1e-2)
    facts = [
        Facts(msg_type=1, result=0, kind=1, total_floor=i, room_type=2, in_combat=(i % 2 == 0),
              hp_frac=0.8, n_actions=4, overflow=False, gold=100.0 + i * 5, deck_count=12.0,
              n_relics=2.0, n_potions=1.0)
        for i in range(32)
    ]
    obs_np = extract_rnd_obs(facts, char_id=1)
    assert obs_np.shape == (32, RND_OBS_DIM)
    obs = torch.as_tensor(obs_np)
    rew0, mse0 = rnd.intrinsic_rewards(obs, update_stats=True)
    assert rew0.shape == (32,)
    assert mse0 > 0.0
    for _ in range(40):
        opt.zero_grad()
        loss = rnd.loss(obs, update_proportion=1.0)
        loss.backward()
        opt.step()
    _, mse1 = rnd.intrinsic_rewards(obs, update_stats=False)
    assert mse1 < mse0 * 0.2


def test_sliding_window_ucb_prefers_best_policy() -> None:
    ucb = SlidingWindowUCB(4, window=80, beta=0.5, eps=0.0, seed=42)
    # Warmup visits all 4 policies
    seen = {ucb.select() for _ in range(4)}
    assert seen == {0, 1, 2, 3}
    for _ in range(20):
        ucb.update(0, 0.1)
        ucb.update(1, 0.2)
        ucb.update(2, 0.9)
        ucb.update(3, 0.3)
    picks = [ucb.select() for _ in range(10)]
    assert all(p == 2 for p in picks)


def test_per_segment_gamma_gae_and_build_batch() -> None:
    def make_seg(gamma: float, beta: float, pid: int) -> Segment:
        n = 6
        return Segment(
            meta=EpisodeMeta(env_id=pid, episode_uid=pid, characters=(1,), ascension=0,
                             policy_id=pid, a57_gamma=gamma, a57_beta=beta),
            start=0,
            end=SegmentEnd.TERMINAL,
            samples=[],
            actions=np.zeros(n, np.int64),
            logp=np.zeros(n, np.float32),
            values=np.zeros(n, np.float32),
            kinds=np.zeros(n, np.int8),
            n_legal=np.full(n, 3, np.int16),
            policy_version=np.zeros(n, np.int64),
            bootstrap_value=0.0,
            bootstrap_sample=None,
            rewards=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], np.float32),
            combat_id=np.full(n, -1, np.int32),
            hp_post=np.zeros(n, np.float32),
            hp_mask=np.zeros(n, bool),
            win=np.ones(n, np.float32),
            win_mask=np.ones(n, bool),
            floors_left=np.zeros(n, np.float32),
            pref_values=np.zeros(n, np.float32),
            pref_bootstrap=0.0,
            rnd_obs=np.zeros((n, RND_OBS_DIM), np.float32),
        )

    s_long = make_seg(0.999, 0.0, 0)
    s_short = make_seg(0.90, 0.3, 1)
    cfg = GAEConfig(gamma=0.9998, lam=0.95, macro_micro=True, lam_macro=0.95, lam_micro=0.95)
    int_rew = np.full(12, 0.5, np.float32)
    rb = build_batch([s_long, s_short], cfg, current_version=1, with_samples=False,
                     int_rewards=int_rew, int_gamma=0.99)
    # Step 0 of long-horizon segment should discount the step-5 reward much less than short-horizon
    assert rb.advantages[0] > rb.advantages[6]
    assert rb.a57_beta is not None
    assert float(rb.a57_beta[0]) == 0.0
    assert abs(float(rb.a57_beta[6]) - 0.3) < 1e-6
    assert rb.pref_advantages is not None and rb.pref_returns is not None


def test_exp15_config_loads() -> None:
    path = Path(__file__).resolve().parents[2] / "refactor" / "exp15_agent57_500u.json"
    cfg = load_config(path)
    assert cfg.run_name == "EXP-15-agent57-500u"
    assert cfg.ppo.agent57.enabled is True
    assert cfg.ppo.agent57.n_policies == 8
    assert cfg.model.pref_value_head is True


def test_exp16_config_preserves_comparison_settings() -> None:
    root = Path(__file__).resolve().parents[2] / "refactor"
    old = json.loads((root / "exp15_agent57_500u.json").read_text())
    new = json.loads((root / "exp16_agent57_500u.json").read_text())
    assert new.pop("run_name") == "EXP-16-agent57-500u"
    old.pop("run_name")
    assert new["ppo"]["agent57"].pop("ucb_beta") == 0.15
    old["ppo"]["agent57"].pop("ucb_beta")
    assert new == old
    assert load_config(root / "exp16_agent57_500u.json").ppo.agent57.rnd_warmup_updates == 3


def test_rnd_checkpoint_restores_rewards_and_next_optimizer_step(tmp_path, vocab) -> None:
    from spire.learner import Learner, PPOConfig
    from spire.model import ModelConfig, SpireNet
    from spire.tokenize import Tokenizer

    tok = Tokenizer(vocab)
    model = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8, d_cond=8, d_static=16,
                        pref_value_head=True)
    cfg = PPOConfig(agent57=Agent57Config(enabled=True, rnd_hidden=16, rnd_out=8))
    learner = Learner(SpireNet(tok.layout, model), tok, cfg, device="cpu")
    obs = torch.linspace(-1, 1, 32 * RND_OBS_DIM).reshape(32, RND_OBS_DIM)

    def step(which):
        which.rnd_opt.zero_grad(set_to_none=True)
        which.rnd.loss(obs, update_proportion=0.25).backward()
        which.rnd_opt.step()

    learner.rnd.intrinsic_rewards(obs)
    step(learner)
    before, mse = learner.rnd.intrinsic_rewards(obs, update_stats=False)
    path = tmp_path / "agent57.pt"
    learner.save(path)
    step(learner)

    restored = Learner(SpireNet(tok.layout, model), tok, cfg, device="cpu")
    restored.load(path)
    after, restored_mse = restored.rnd.intrinsic_rewards(obs, update_stats=False)
    assert restored_mse == mse
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    step(restored)
    for actual, expected in zip(restored.rnd.parameters(), learner.rnd.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    bad = restored.state()
    del bad["rnd_opt"]
    torch.save(bad, path)
    with pytest.raises(RuntimeError, match="incompatible Agent57 checkpoint"):
        restored.load(path)


def test_rnd_identical_observations_do_not_saturate_and_categories_are_one_hot() -> None:
    torch.manual_seed(5)
    rnd = RNDModule()
    fact = Facts(1, 0, 1, 3, 2, False, 1.0, 2, False)
    variants = [fact, fact._replace(kind=2), fact._replace(kind=9), fact._replace(room_type=8)]
    obs = extract_rnd_obs(variants, char_id=7)
    np.testing.assert_array_equal(np.square(obs[1:] - obs[0]).sum(axis=1), [2, 2, 2])
    assert np.square(extract_rnd_obs([fact], char_id=2)[0] - obs[0]).sum() == 2
    rewards, mse = rnd.intrinsic_rewards(torch.as_tensor(np.repeat(obs[:1], 2048, axis=0)))
    assert mse > 0.0
    assert torch.all((rewards > 0.0) & (rewards < 1.01))


def test_eval_actor_uses_training_policy_zero_global_slots(vocab) -> None:
    from spire.actor import Actor, ActorConfig, EpisodeDist, EpisodeSampler, UniformPolicy
    from spire.rewards import RoomIds
    from spire.rollout import RolloutStore
    from spire.synth import FakeHost, FakeHostConfig
    from spire.tokenize import Tokenizer

    class CapturePolicy(UniformPolicy):
        needs_samples = True

        def launch(self, samples, n_actions, rng=None, greedy_rows=None):
            if not hasattr(self, "first"):
                self.first = samples[0].raw[0].copy()
            return super().launch(samples, n_actions, rng, greedy_rows)

    tok = Tokenizer(vocab)
    cfg = Agent57Config(enabled=True)
    rows = []
    for mode in ("train", "eval"):
        store = RolloutStore(lambda _: None, RoomIds.from_vocab(vocab)) if mode == "train" else None
        policy = CapturePolicy()
        host = FakeHost(vocab, seed=57, config=FakeHostConfig(mean_decisions=30))
        Actor([host], policy, tok, EpisodeSampler(EpisodeDist(), vocab, 57),
              ActorConfig(mode=mode), store=store, agent57=cfg).run(max_decisions=1)
        rows.append(policy.first)
    slots = [tok.a57_gamma_slot, tok.a57_beta_slot]
    np.testing.assert_array_equal(rows[0][slots], [1, 0])
    np.testing.assert_array_equal(rows[0][slots], rows[1][slots])


def test_ucb_updates_role_baseline_after_scoring() -> None:
    ucb = SlidingWindowUCB(8)
    ucb.update(0, 0.4, char_id=2)
    ucb.update(0, 0.2, char_id=3)
    ucb.update(1, 0.5, char_id=2)
    assert ucb.stats()["a57_p0_ret"] == 0.0
    assert ucb.stats()["a57_p1_ret"] == pytest.approx(0.1)
    assert ucb.char_ema == pytest.approx({2: 0.405, 3: 0.2})


def test_agent57_lineup_balance_applies_once_after_beta():
    from types import SimpleNamespace

    from spire.learner import Learner, PPOConfig, _normalize_advantages

    external = np.tile(np.arange(8, dtype=np.float32), 5)
    intrinsic = -external
    beta = np.array([0.0] * 8 + [0.3] * 32, dtype=np.float32)
    characters = np.zeros((40, 4), dtype=np.int16)
    characters[:16, 0] = 1
    characters[16:, 0] = 2
    pol = np.ones(40, dtype=bool)
    in_combat = np.zeros(40, dtype=bool)
    in_combat[8:16] = True
    rb = SimpleNamespace(n_legal=np.full(40, 2), characters=characters, pref_advantages=intrinsic,
                         a57_beta=beta, in_combat=in_combat)
    learner = SimpleNamespace(cfg=PPOConfig(adv_norm_by_lineup=True, balance_lineup_loss=True),
                              _policy_advantages=lambda rb, plan_bonus: external)
    adv, ratio = Learner._fused_advantages(learner, rb, 0.0)
    ext_norm = _normalize_advantages(external, pol, characters, adv_norm=True, by_lineup=True, balance_loss=False)
    beta_mask = (beta > 0) & (~in_combat)
    expected = ext_norm.copy()
    p_centered = intrinsic[beta_mask] - intrinsic[beta_mask].mean()
    expected[beta_mask] += beta[beta_mask] * p_centered
    weight = np.repeat([40 / 32, 40 / 48], [16, 24])
    np.testing.assert_allclose(adv, expected * weight, atol=1e-6)
    # Scaling down intrinsic advantages must proportionally scale down ratio (no unit-var amplification)
    rb.pref_advantages = intrinsic * 0.1
    _, ratio_small = Learner._fused_advantages(learner, rb, 0.0)
    assert ratio_small == pytest.approx(ratio * 0.1, rel=1e-5)
    # Combat steps and beta==0 steps must remain unaffected by intrinsic advantages
    rb.pref_advantages = None
    ext_only, _ = Learner._fused_advantages(learner, rb, 0.0)
    np.testing.assert_array_equal(adv[:16], ext_only[:16])


@pytest.mark.parametrize("invalid", ["head", "fast", "prepare"])
def test_agent57_config_rejects_unsupported_paths(invalid):
    from dataclasses import replace

    from spire.train import LearnerSection, check_agent57

    cfg = load_config(Path(__file__).resolve().parents[2] / "refactor" / "exp16_agent57_500u.json")
    if invalid == "head":
        cfg = replace(cfg, model=replace(cfg.model, pref_value_head=False))
    else:
        cfg = replace(cfg, learner=LearnerSection(fast=invalid != "fast", pipeline_prepare=invalid == "prepare"))
    with pytest.raises(ValueError, match="Agent57 requires"):
        check_agent57(cfg)
