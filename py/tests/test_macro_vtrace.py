from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from spire.macro_vtrace import MacroEpisodeAssembler, MacroReadyQueue, compute_vtrace
from spire.rollout import EpisodeMeta, GAEConfig, Segment, SegmentEnd, gae
from spire.tokenize import Sample, SampleBlock


@pytest.mark.parametrize("terminal", [False, True])
def test_on_policy_vtrace_matches_td1(terminal: bool) -> None:
    rewards = np.array([0.2, -0.1, 0.3, 0.4])
    discounts = np.array([0.95, 0.95 ** 8, 0.99, 0.8])
    logp = np.array([-0.1, -0.3, -0.7, -1.5])
    values = np.array([0.1, 0.0, 0.25, -0.25])
    targets, advantages = compute_vtrace(rewards, discounts, logp, values, logp, terminal, bootstrap=0.5)
    expected = np.empty_like(rewards)
    next_value = 0.0 if terminal else 0.5
    for t in reversed(range(len(rewards))):
        next_value = expected[t] = rewards[t] + discounts[t] * next_value
    np.testing.assert_allclose(targets, expected, rtol=0, atol=1e-6)
    np.testing.assert_allclose(advantages, expected - values, rtol=0, atol=1e-6)


def test_off_policy_vtrace_clips_rho_and_c_separately() -> None:
    logp_beh = np.log([0.5, 0.8])
    logp_curr = np.log([1.0, 0.2])
    values = np.array([1.0, 2.0])
    rewards = np.array([0.0, 4.0])
    discounts = np.array([0.5, 0.7])
    targets, adv = compute_vtrace(rewards, discounts, logp_curr, values, logp_beh, True, rho_bar=0.75, c_bar=0.4)
    # rho = (.75, .25), c = (.4, .25), first importance-weighted one-step TD error = 0.
    np.testing.assert_allclose(targets, [1.1, 2.5])
    np.testing.assert_allclose(adv, [0.1875, 0.5])
    targets, adv = compute_vtrace(rewards, discounts, logp_curr, values, logp_beh, True, rho_bar=0.75, c_bar=0)
    np.testing.assert_allclose(targets, [1.0, 2.5])
    np.testing.assert_allclose(adv, [0.1875, 0.5])


def test_vtrace_clamps_extreme_log_ratios() -> None:
    targets, adv = compute_vtrace(np.ones(2), np.zeros(2), np.array([1e4, -1e4]),
                                  np.zeros(2), np.zeros(2), True, rho_bar=1e9)
    np.testing.assert_allclose(targets, np.exp([20.0, -20.0]))
    np.testing.assert_array_equal(adv, targets)


def _segment(meta: EpisodeMeta, start: int, end: SegmentEnd, rewards: np.ndarray,
             combat_id: np.ndarray) -> Segment:
    n = len(rewards)
    steps = np.arange(start, start + n, dtype=np.int64)
    return Segment(meta, start, steps.tolist(), steps % 2, -steps.astype(np.float32) / 1000,
                   steps.astype(np.float32) / 100, np.zeros(n, np.int8), np.full(n, 2, np.int16),
                   steps // 128, end=end, rewards=rewards.astype(np.float32), combat_id=combat_id.astype(np.int32),
                   pref_values=steps.astype(np.float32) / 500)


def test_assembler_folds_three_full_segments_like_stitched_gae() -> None:
    gamma = 0.985
    meta = EpisodeMeta(4, 7, (1,), 3, policy_id=2, a57_gamma=gamma, a57_beta=0.1)
    rewards = np.linspace(-1, 2, 384).astype(np.float32)
    rnd = np.linspace(0, 1, 384).astype(np.float32)
    active = np.ones(384, dtype=bool)
    cid = np.zeros(384, dtype=np.int32)
    macro = [3, 260, 261, 365]
    cid[macro] = -1
    segments = [
        _segment(meta, t, end, rewards[t:t + 128], cid[t:t + 128])
        for t, end in zip(range(0, 384, 128), [SegmentEnd.CUT, SegmentEnd.CUT, SegmentEnd.TERMINAL])
    ]
    assembler = MacroEpisodeAssembler(0.9, max_len=96)
    assert assembler.ingest(segments[:1], rnd_rewards=rnd[:128], pref_active=active[:128]) == []
    assert assembler.ingest(segments[1:2], rnd_rewards=rnd[128:256], pref_active=active[128:256]) == []
    (trajectory,) = assembler.ingest(segments[2:], rnd_rewards=rnd[256:], pref_active=active[256:])
    assert trajectory.terminal and trajectory.bootstrap_sample is None and trajectory.bootstrap_value == 0.0
    assert trajectory.meta is meta
    assert [step.sample for step in trajectory.steps] == macro
    for step, start, end in zip(trajectory.steps, macro, [*macro[1:], 384]):
        assert step.reward == pytest.approx(sum(gamma ** i * float(r) for i, r in enumerate(rewards[start:end])),
                                            rel=0, abs=1e-12)
        assert step.discount == gamma ** (end - start)
        assert step.rnd_reward == float(rnd[start]) and step.pref_active
        assert step.action == start % 2 and step.policy_version == start // 128
        assert step.logp_beh == float(segments[start // 128].logp[start % 128])

    _, stitched_returns = gae(segments, GAEConfig(gamma=gamma, macro_micro=True, lam_macro=1.0, stitch_segments=True))
    logp = np.array([step.logp_beh for step in trajectory.steps])
    targets, _ = compute_vtrace(np.array([step.reward for step in trajectory.steps]),
                                np.array([step.discount for step in trajectory.steps]),
                                logp, np.array([step.value for step in trajectory.steps]), logp, trajectory.terminal)
    np.testing.assert_allclose(targets.astype(np.float32), stitched_returns[macro], rtol=0, atol=1e-6)


def test_assembler_discards_gap_without_polluting_interleaved_episode() -> None:
    assembler = MacroEpisodeAssembler(0.9, max_len=96)
    lost = EpisodeMeta(4, 7, (1,), 3)
    complete = replace(lost, env_id=5)
    start = np.zeros(128)
    start[0] = -1
    later = np.full(128, -1)
    rewards = np.ones(128)
    assert assembler.ingest([_segment(lost, 0, SegmentEnd.CUT, rewards, start),
                             _segment(complete, 0, SegmentEnd.CUT, rewards, start)]) == []
    (trajectory,) = assembler.ingest([_segment(lost, 256, SegmentEnd.CUT, rewards, later),
                                      _segment(lost, 384, SegmentEnd.TERMINAL, rewards, later),
                                      _segment(complete, 128, SegmentEnd.TERMINAL, rewards, start)])
    assert trajectory.meta == complete
    assert [step.sample for step in trajectory.steps] == [0, 128]
    assert all(step.discount == 0.9 ** 128 for step in trajectory.steps)


def test_assembler_evicts_oldest_open_episode() -> None:
    assembler = MacroEpisodeAssembler(0.9, max_len=96, max_open_episodes=1)
    first = EpisodeMeta(4, 7, (1,), 3)
    second = replace(first, episode_uid=8)
    reward = np.array([1.0])
    macro = np.array([-1])
    assert assembler.ingest([_segment(first, 0, SegmentEnd.CUT, reward, macro),
                             _segment(second, 0, SegmentEnd.CUT, reward, macro)]) == []
    (trajectory,) = assembler.ingest([_segment(first, 1, SegmentEnd.TERMINAL, reward, macro),
                                      _segment(second, 1, SegmentEnd.TERMINAL, reward, macro)])
    assert trajectory.meta == second


def test_macro_cap_keeps_intervening_combat_and_continues_with_bootstrap() -> None:
    assembler = MacroEpisodeAssembler(0.5, max_len=2)
    meta = EpisodeMeta(4, 7, (1,), 3)
    first = _segment(meta, 0, SegmentEnd.CUT, np.array([0.5, 1.0, 2.0]), np.array([-1, -1, 3]))
    last = _segment(meta, 3, SegmentEnd.TERMINAL, np.array([4.0, 8.0, 0.25]), np.array([3, 3, -1]))
    assert assembler.ingest([first]) == []
    capped, terminal = assembler.ingest([last])
    assert not capped.terminal and capped.bootstrap_sample == 5
    assert capped.bootstrap_value == float(last.values[-1])
    assert capped.pref_bootstrap == float(last.pref_values[-1])
    assert [step.reward for step in capped.steps] == [0.5, 4.0]
    assert [step.discount for step in capped.steps] == [0.5, 0.5 ** 4]
    assert terminal.terminal and terminal.bootstrap_sample is None
    assert not capped.continuation and terminal.continuation
    assert [step.sample for step in terminal.steps] == [5]

    queue = MacroReadyQueue()
    queue.extend([capped])
    assert queue.steps == 2 and queue.pop_ready(3) == []
    queue.extend([terminal])
    assert queue.steps == 3 and queue.pop_ready(3) == [capped, terminal]
    assert queue.steps == 0 and queue.pop_ready(3) == []


@pytest.mark.parametrize("lengths, min_steps, max_steps, first_batch", [
    ((2, 3, 4, 2), 4, 6, 2),
    ((7, 3), 3, 5, 1),  # a trajectory larger than the budget runs alone
])
def test_macro_ready_queue_caps_fifo_prefix(lengths: tuple[int, ...], min_steps: int,
                                            max_steps: int, first_batch: int) -> None:
    assembler = MacroEpisodeAssembler(0.9, max_len=96)
    trajectories = assembler.ingest([
        _segment(EpisodeMeta(0, uid, (1,), 0), 0, SegmentEnd.TERMINAL, np.zeros(n), np.full(n, -1))
        for uid, n in enumerate(lengths)
    ])
    queue = MacroReadyQueue()
    assert queue.pop_ready(min_steps, max_steps=max_steps) == []
    queue.extend(trajectories)
    assert queue.pop_ready(min_steps, max_steps=max_steps) == trajectories[:first_batch]
    assert queue.steps == sum(lengths[first_batch:])
    assert queue.pop_ready(min_steps, max_steps=max_steps) == trajectories[first_batch:]
    assert queue.steps == 0


def test_truncated_episode_releases_owned_macro_and_bootstrap_samples() -> None:
    sample = Sample(np.array([1], np.int8), np.ones((1, 20), np.int16), np.ones((1, 3), np.int16),
                    np.ones((1, 3), np.int16), np.ones(6, np.int16), (1, 0, 0, 0),
                    np.ones(3, np.int16), np.ones(4, np.int16))
    block = SampleBlock.from_samples([sample, sample])
    segment = _segment(EpisodeMeta(4, 7, (1,), 3), 0, SegmentEnd.TRUNCATED, np.array([1.0]), np.array([-1]))
    segment.samples = [block[0]]
    segment.bootstrap_sample = block[1]
    segment.bootstrap_value = 3.0
    segment.pref_bootstrap = 4.0

    (trajectory,) = MacroEpisodeAssembler(0.5, max_len=96).ingest([segment])
    assert not trajectory.terminal and trajectory.bootstrap_value == 3.0 and trajectory.pref_bootstrap == 4.0
    for owned in (trajectory.steps[0].sample, trajectory.bootstrap_sample):
        for attr in ("types", "raw", "rel", "edges", "cond", "history", "ban_cards"):
            np.testing.assert_array_equal(getattr(owned, attr), getattr(sample, attr))
            assert not np.shares_memory(getattr(owned, attr), getattr(block, attr))
