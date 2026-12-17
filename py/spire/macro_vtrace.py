"""Assemble learner-side macro trajectories and estimate their off-policy targets."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .rollout import F64, EpisodeMeta, Floats, Segment, SegmentEnd
from .tokenize import Sample


@dataclass(slots=True)
class MacroStep:
    sample: Any
    action: int
    logp_beh: float
    kind: int
    n_legal: int
    policy_version: int
    value: float
    pref_value: float
    t_keep: float
    t_add: float
    reward: float  # includes the discounted rewards of subsequent combat decisions
    rnd_reward: float
    pref_active: bool
    discount: float = 0.0


@dataclass(slots=True)
class MacroTrajectory:
    meta: EpisodeMeta
    steps: list[MacroStep]
    terminal: bool
    bootstrap_sample: Any
    bootstrap_value: float
    pref_bootstrap: float
    continuation: bool = False

    def __len__(self) -> int:
        return len(self.steps)


@dataclass(slots=True)
class _OpenEpisode:
    meta: EpisodeMeta
    prev_end: int
    gamma: float
    steps: list[MacroStep] = field(default_factory=list)
    s_acc: float = 0.0
    dist: int = 0
    continuation: bool = False

    def settle(self) -> None:
        last = self.steps[-1]
        last.reward += self.gamma * self.s_acc
        last.discount = self.gamma ** (1 + self.dist)
        self.s_acc = 0.0
        self.dist = 0


def _own_sample(sample: Any) -> Any:
    # SampleBlock and actor bootstrap samples are views. Saving one otherwise keeps their full backing arrays alive.
    if isinstance(sample, Sample):
        return Sample(sample.types.copy(), sample.raw.copy(), sample.rel.copy(), sample.edges.copy(),
                      sample.cond.copy(), sample.counts, sample.history.copy(),
                      None if sample.ban_cards is None else sample.ban_cards.copy())
    return sample


class MacroEpisodeAssembler:
    """Join consecutive segments by episode and fold combat transitions into the preceding macro action.

    A length-capped trajectory settles at the next macro state, which supplies the bootstrap and starts a
    new trajectory. This preserves every inter-macro reward even when the cap falls just before a combat.
    """

    def __init__(self, gamma: float, max_len: int, max_open_episodes: int = 256) -> None:
        if max_len < 1 or max_open_episodes < 1:
            raise ValueError("macro trajectory length and cache capacity must be positive")
        self.gamma = gamma
        self.max_len = max_len
        self.max_open_episodes = max_open_episodes
        self._open: OrderedDict[tuple[int, int], _OpenEpisode] = OrderedDict()

    def ingest(self, segments: Sequence[Segment], *, rewards: Floats | None = None,
               rnd_rewards: Floats | None = None, pref_active: np.ndarray | None = None) -> list[MacroTrajectory]:
        """Return trajectories completed by this batch. Overrides are flat in segment order."""
        ready: list[MacroTrajectory] = []
        offset = 0
        for seg in segments:
            stop = offset + len(seg)
            ext = seg.rewards if rewards is None else rewards[offset:stop]
            rnd = None if rnd_rewards is None else rnd_rewards[offset:stop]
            active = None if pref_active is None else pref_active[offset:stop]
            offset = stop

            meta = seg.meta
            key = (meta.env_id, meta.episode_uid)
            episode = self._open.get(key)
            if episode is not None and (episode.prev_end != seg.start or episode.meta != meta):
                del self._open[key]
                continue
            if episode is None:
                # A noninitial fragment with no prefix was dropped by the ring or evicted from this cache.
                if seg.start != meta.fork_start:
                    continue
                episode = _OpenEpisode(meta, seg.start, meta.a57_gamma if meta.a57_gamma > 0.0 else self.gamma)

            for i, (cid, reward) in enumerate(zip(seg.combat_id, ext, strict=True)):
                if cid >= 0:
                    if episode.steps:
                        episode.s_acc += episode.gamma ** episode.dist * float(reward)
                        episode.dist += 1
                    continue

                sample = _own_sample(seg.samples[i])
                value = float(seg.values[i])
                pref_value = 0.0 if seg.pref_values is None else float(seg.pref_values[i])
                if episode.steps:
                    episode.settle()
                if len(episode.steps) == self.max_len:
                    ready.append(MacroTrajectory(meta, episode.steps, False, sample, value, pref_value,
                                                 episode.continuation))
                    episode.steps = []
                    episode.continuation = True
                episode.steps.append(MacroStep(
                    sample=sample, action=int(seg.actions[i]), logp_beh=float(seg.logp[i]),
                    kind=int(seg.kinds[i]), n_legal=int(seg.n_legal[i]), policy_version=int(seg.policy_version[i]),
                    value=value, pref_value=pref_value, t_keep=1.0 if seg.t_keep is None else float(seg.t_keep[i]),
                    t_add=0.0 if seg.t_add is None else float(seg.t_add[i]), reward=float(reward),
                    rnd_reward=0.0 if rnd is None else float(rnd[i]), pref_active=active is not None and bool(active[i]),
                ))

            if seg.end == SegmentEnd.CUT:
                episode.prev_end = seg.start + len(seg)
                self._open[key] = episode
                if len(self._open) > self.max_open_episodes:
                    self._open.popitem(last=False)
            else:
                self._open.pop(key, None)
                if episode.steps:
                    episode.settle()
                    terminal = seg.end == SegmentEnd.TERMINAL
                    ready.append(MacroTrajectory(meta, episode.steps, terminal,
                                                 None if terminal else _own_sample(seg.bootstrap_sample),
                                                 0.0 if terminal else seg.bootstrap_value,
                                                 0.0 if terminal else seg.pref_bootstrap, episode.continuation))
        return ready


class MacroReadyQueue:
    def __init__(self) -> None:
        self._trajectories: list[MacroTrajectory] = []
        self.steps = 0

    def extend(self, trajectories: Sequence[MacroTrajectory]) -> None:
        self._trajectories.extend(trajectories)
        self.steps += sum(map(len, trajectories))

    def pop_ready(self, min_steps: int, *, max_steps: int | None = None) -> list[MacroTrajectory]:
        """Once ready, take a FIFO prefix of whole trajectories within the step budget.

        An oversized first trajectory runs by itself so it cannot block the queue.
        """
        if self.steps < min_steps:
            return []
        if max_steps is not None and self.steps > max_steps:
            steps = 0
            for i, trajectory in enumerate(self._trajectories):
                next_steps = steps + len(trajectory)
                if i and next_steps > max_steps:
                    ready = self._trajectories[:i]
                    del self._trajectories[:i]
                    self.steps -= steps
                    return ready
                steps = next_steps
        ready, self._trajectories = self._trajectories, []
        self.steps = 0
        return ready


def compute_vtrace(rewards: Sequence[float] | Floats, discounts: Sequence[float] | Floats,
                   logp_curr: Floats, values_curr: Floats, logp_beh: Floats, terminal: bool,
                   *, bootstrap: float = 0.0, rho_bar: float = 1.0,
                   c_bar: float = 1.0) -> tuple[F64, F64]:
    """Return V-trace critic targets and policy advantages for one trajectory and reward stream."""
    log_ratio = np.asarray(logp_curr, np.float64) - np.asarray(logp_beh, np.float64)
    ratio = np.exp(np.clip(log_ratio, -20.0, 20.0))
    rho = np.minimum(rho_bar, ratio)
    c = np.minimum(c_bar, ratio)
    targets = np.empty(len(rewards), np.float64)
    advantages = np.empty_like(targets)
    v_next = trace_next = 0.0 if terminal else float(bootstrap)
    correction_next = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        value = float(values_curr[t])
        reward = float(rewards[t])
        discount = float(discounts[t])
        advantages[t] = rho[t] * (reward + discount * trace_next - value)
        delta = rho[t] * (reward + discount * v_next - value)
        correction_next = delta + discount * c[t] * correction_next
        trace_next = targets[t] = value + correction_next
        v_next = value
    return targets, advantages
