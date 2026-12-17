from __future__ import annotations

import copy
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from ppo_stubs import StubNet, StubSample, StubTokenizer, obs_frame
from spire.agent57 import Agent57Config
from spire.learner import Learner, PPOConfig
from spire.macro_vtrace import MacroEpisodeAssembler
from spire.model import ModelConfig, SpireNet
from spire.rollout import EpisodeMeta, GAEConfig, Segment, SegmentEnd
from spire.schema import Kind
from spire.tokenize import Tokenizer
from spire.vocab import Vocab


def _segment(meta: EpisodeMeta, start: int, end: SegmentEnd, samples: list, rewards: list[float],
             combat_id: list[int], logp: float) -> Segment:
    n = len(samples)
    return Segment(meta=meta, start=start, samples=samples,
                   actions=np.ones(n, np.int64), logp=np.full(n, logp, np.float32), values=np.zeros(n, np.float32),
                   kinds=np.where(np.array(combat_id) >= 0, Kind.COMBAT, Kind.EVENT).astype(np.int8),
                   n_legal=np.full(n, 2, np.int16), policy_version=np.zeros(n, np.int64), end=end,
                   rewards=np.asarray(rewards, np.float32), combat_id=np.asarray(combat_id, np.int32),
                   win=np.zeros(n, np.float32), win_mask=np.zeros(n, bool), floors_left=np.zeros(n, np.float32),
                   hp_post=np.zeros(n, np.float32), hp_mask=np.zeros(n, bool))


def _learner(min_steps: int) -> tuple[Learner, StubSample]:
    torch.manual_seed(21)
    tok = StubTokenizer()
    model = StubNet(tok.n_features)
    with torch.no_grad():
        model.pi.bias[0] = math.log(4.0)  # pi = (.8, .2) on the two legal actions
    cfg = PPOConfig(epochs=1, minibatch=8, micro_batch=2, macro_top1_mask_prob=0.2,
                    gae=GAEConfig(macro_micro=True, macro_vtrace=True, macro_vtrace_min_steps=min_steps))
    sample = StubSample(np.zeros(tok.n_features, np.float32), n_actions=2)
    return Learner(model, tok, cfg, device="cpu"), sample


def test_macro_only_waits_for_ready_steps_and_uses_masked_behavior_logp() -> None:
    learner, sample = _learner(min_steps=3)
    meta = EpisodeMeta(0, 0, (1,), 0)
    masked_logp = math.log(0.36)  # .8 * pi(action=1) + .2 when the top action is masked
    before = [p.detach().clone() for p in learner.model.parameters()]

    cut = _segment(meta, 0, SegmentEnd.CUT, [sample], [0.25], [-1], masked_logp)
    end = _segment(meta, 1, SegmentEnd.TERMINAL, [sample], [1.0], [-1], masked_logp)
    for segment in (cut, end):
        metrics = learner.update([segment])
        assert metrics["macro_vt_steps"] == 0
        assert not learner.opt.state
        assert all(torch.equal(p, old) for p, old in zip(learner.model.parameters(), before))

    other = _segment(replace(meta, episode_uid=1), 0, SegmentEnd.TERMINAL, [sample], [0.5], [-1], masked_logp)
    metrics = learner.update([other])
    assert metrics["macro_vt_steps"] == 3 and metrics["macro_vt_episodes"] == 2
    assert metrics["macro_vt_mean_len"] == 1.5
    assert metrics["macro_vt_rho_mean"] == pytest.approx(1.0, abs=1e-6)
    assert learner.opt.state
    assert any(not torch.equal(p, old) for p, old in zip(learner.model.parameters(), before))


def test_waiting_macro_advantage_and_action_do_not_leak_into_micro_update() -> None:
    a, sample = _learner(min_steps=512)
    b, _ = _learner(min_steps=512)
    meta = EpisodeMeta(0, 0, (1,), 0)
    original = _segment(meta, 0, SegmentEnd.TERMINAL, [sample] * 3, [1.0, 0.0, 0.5], [-1, 0, 0],
                        math.log(0.2))
    changed = replace(original, rewards=np.array([-100.0, 0.0, 0.5], np.float32),
                      actions=np.array([0, 1, 1], np.int64))
    ma, mb = a.update([original]), b.update([changed])
    assert ma["macro_vt_steps"] == mb["macro_vt_steps"] == 0
    assert a.opt.state and b.opt.state
    assert ma["loss_pi"] == mb["loss_pi"] and ma["loss_v"] == mb["loss_v"]
    for pa, pb in zip(a.model.parameters(), b.model.parameters()):
        torch.testing.assert_close(pa, pb, rtol=0, atol=0)


def test_macro_agent57_updates_external_and_intrinsic_popart_targets(vocab: Vocab) -> None:
    # Supply precomputed RND rewards to exercise the macro-only update on CPU.
    torch.manual_seed(21)
    tok = Tokenizer(vocab)
    model = SpireNet(tok.layout, ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8, d_cond=8,
                                             d_static=16, pref_value_head=True))
    cfg = PPOConfig(micro_batch=1, agent57=Agent57Config(enabled=True, gamma_int=0.3),
                    gae=GAEConfig(macro_micro=True, macro_vtrace=True))
    learner = Learner(model, tok, cfg, device="cpu")
    obs = tok.encode(obs_frame(Kind.EVENT, 1, 1, False, [100]))
    with torch.no_grad():
        out = model(tok.collate([obs]))
        logp = float(out["logits"].log_softmax(-1)[0, 1])
    meta = EpisodeMeta(0, 0, (1,), 0, policy_id=1, a57_gamma=0.5, a57_beta=0.25)
    seg = _segment(meta, 0, SegmentEnd.TERMINAL, [obs] * 3, [0.25, 0.5, 1.25], [-1, 0, -1], logp)
    trajectories = MacroEpisodeAssembler(cfg.gae.gamma, max_len=96).ingest(
        [seg], rnd_rewards=np.array([4.0, 10.0, 2.0]), pref_active=np.ones(3, dtype=bool),
    )

    metrics = learner._macro_update(trajectories)

    assert metrics["macro_vt_rho_mean"] == pytest.approx(1.0, abs=1e-6)
    assert torch.all(model.popart_inited)
    # TD(1) targets: external (.25 + .5*.5 + .5**2*1.25, 1.25), intrinsic (4 + .3*2, 2).
    torch.testing.assert_close(model.popart_mean, torch.tensor([1.03125, 3.3]))
    assert learner.opt.state


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_macro_cuda_graph_update_matches_eager(vocab: Vocab, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(23)
    tok = Tokenizer(vocab)
    net = SpireNet(tok.layout, ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8, d_cond=8,
                                           d_static=16, pref_value_head=True))
    cfg = PPOConfig(micro_batch=2, bf16=False, ent_normalize=True, normalize_returns=True,
                    exploration_by_kind=((int(Kind.EVENT), 0.2),), exploration_choice_uniform=True,
                    macro_top1_mask_prob=0.2, agent57=Agent57Config(enabled=True, gamma_int=0.7),
                    gae=GAEConfig(macro_micro=True, macro_vtrace=True, macro_vtrace_loss_coef=0.6))
    fast = Learner(copy.deepcopy(net), tok, cfg, device="cuda", graphs=True)
    eager = Learner(net, tok, cfg, device="cuda", graphs=True)
    eager.stepper = None  # Keep the same fused optimizer while selecting the eager macro update.

    kinds = np.array([Kind.EVENT, Kind.EVENT, Kind.TREASURE, Kind.EVENT, Kind.EVENT,
                      Kind.TREASURE, Kind.EVENT, Kind.EVENT], np.int8)
    legal = np.array([3, 1, 2, 6, 2, 4, 3, 2], np.int16)
    samples = [tok.encode(obs_frame(int(kind), i + 1, 1, False, [90 - i], n_actions=int(n), context=i))
               for i, (kind, n) in enumerate(zip(kinds, legal))]
    meta = EpisodeMeta(0, 0, (1,), 0, policy_id=1, a57_gamma=0.8, a57_beta=0.25)
    seg = _segment(meta, 0, SegmentEnd.TERMINAL, samples, [0.1, -0.25, 0.4, 0.9, -0.2, 0.2, 0.1, 1.0],
                   [-1] * len(samples), math.log(0.32))
    seg = replace(seg, actions=np.array([2, 0, 0, 4, 1, 1, 0, 0], np.int64), kinds=kinds, n_legal=legal)
    trajectories = MacroEpisodeAssembler(cfg.gae.gamma, max_len=3).ingest(
        [seg], rnd_rewards=np.array([0.4, 0.2, 0.7, -0.1, 0.3, 0.9, 0.8, -0.4], np.float32),
        pref_active=np.array([True, False, True, True, True, False, True, True]),
    )
    assert len(trajectories) == 3 and trajectories[0].bootstrap_sample is not None

    def fail_eager_forward(*args: object, **kwargs: object) -> None:
        pytest.fail("macro CUDA fast path called the generic forward")

    monkeypatch.setattr(fast, "_forward", fail_eager_forward)
    ref_metrics = eager._macro_update(trajectories)
    fast_metrics = fast._macro_update(trajectories)
    assert fast_metrics["macro_vt_fast_path"] is True
    assert fast.stepper is not None and fast.stepper.captures > 0
    assert fast_metrics["macro_vt_steps"] == ref_metrics["macro_vt_steps"] == len(samples)
    for key in ("macro_vt_rho_mean", "macro_vt_rho_clip_frac", "macro_vt_ev", "a57_int_ext_ratio"):
        assert fast_metrics[key] == pytest.approx(ref_metrics[key], rel=2e-4, abs=2e-5), key
    for key in ("popart_mean", "popart_std", "popart_sq"):
        torch.testing.assert_close(getattr(fast.model, key), getattr(eager.model, key), rtol=2e-4, atol=2e-5)

    assert fast.ema_steps == eager.ema_steps == 1
    assert fast.model.training and eager.model.training
    for p_fast, p_eager in zip(fast.model.parameters(), eager.model.parameters()):
        state_eager = eager.opt.state.get(p_eager)
        if state_eager:
            state_fast = fast.opt.state[p_fast]
            assert int(state_fast["step"]) == int(state_eager["step"]) == 1
            torch.testing.assert_close(state_fast["exp_avg"], state_eager["exp_avg"], rtol=2e-3, atol=3e-6)
