"""Agent57-PPO components: (gamma, beta) policy schedule, RND intrinsic curiosity, and Sliding-Window UCB.

Reference: Badia et al., "Agent57: Outperforming the Atari Human Benchmark" (ICML 2020),
adapted cleanly for on-policy PPO with PopArt dual-head Critic + dual-stream GAE.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor, nn

from .schema import Kind, VOCAB_UNK
from .vocab import CHARACTERS, _NAMED

F32 = NDArray[np.float32]

_KIND_DIM = max(Kind) + 1
_ROOM_DIM = 2 + len(_NAMED["enum:RoomType"])
_CHAR_DIM = 2 + len(CHARACTERS)
RND_OBS_DIM = 11 + _KIND_DIM + _ROOM_DIM + _CHAR_DIM


@dataclass(frozen=True)
class Agent57Config:
    """Configuration for the full Agent57-PPO paradigm."""

    enabled: bool = False
    n_policies: int = 8
    gamma_min: float = 0.97
    gamma_max: float = 0.999
    beta_max: float = 0.3
    gamma_int: float = 0.99
    rnd_hidden: int = 128
    rnd_out: int = 64
    rnd_lr: float = 1e-4
    rnd_update_proportion: float = 0.25
    rnd_warmup_updates: int = 3
    ucb_window: int = 160
    ucb_beta: float = 1.0
    ucb_eps: float = 0.1

    def __post_init__(self) -> None:
        if not 0.0 <= self.rnd_update_proportion <= 1.0 or self.rnd_warmup_updates < 0:
            raise ValueError("Agent57 requires an RND update proportion in [0, 1] and nonnegative warmup")
        if self.n_policies < 1:
            raise ValueError(f"Agent57Config.n_policies must be >= 1, got {self.n_policies}")
        if not (0.0 < self.gamma_min <= self.gamma_max < 1.0):
            raise ValueError(f"Need 0 < gamma_min <= gamma_max < 1, got ({self.gamma_min}, {self.gamma_max})")
        if self.beta_max < 0.0:
            raise ValueError(f"beta_max must be >= 0, got {self.beta_max}")


class Agent57Schedule:
    """Monotonic (gamma_j, beta_j) policy family following Badia et al. (2020).

    Policy 0 is pure exploitation (beta = 0, gamma = gamma_max).
    Policy N-1 is maximum exploration (beta = beta_max, gamma = gamma_min).
    """

    def __init__(self, cfg: Agent57Config) -> None:
        self.cfg = cfg
        n = cfg.n_policies
        if n == 1:
            self.gammas: tuple[float, ...] = (float(cfg.gamma_max),)
            self.betas: tuple[float, ...] = (0.0,)
            return
        gammas: list[float] = []
        betas: list[float] = []
        log_min = math.log(1.0 - cfg.gamma_max)
        log_max = math.log(1.0 - cfg.gamma_min)
        for j in range(n):
            u = j / (n - 1)
            # Log-linear interpolation in (1 - gamma): higher j -> shorter horizon
            g = 1.0 - math.exp(log_min + u * (log_max - log_min))
            gammas.append(g)
            # Sigmoid-shaped beta schedule with exact endpoints 0 and beta_max
            if j == 0:
                b = 0.0
            elif j == n - 1:
                b = float(cfg.beta_max)
            else:
                sig = 1.0 / (1.0 + math.exp(-10.0 * (2.0 * u - 1.0)))
                b = float(cfg.beta_max) * sig
            betas.append(b)
        self.gammas = tuple(gammas)
        self.betas = tuple(betas)

    def __len__(self) -> int:
        return len(self.gammas)

    def gamma(self, policy_id: int) -> float:
        return self.gammas[int(policy_id) % len(self.gammas)]

    def beta(self, policy_id: int) -> float:
        return self.betas[int(policy_id) % len(self.betas)]


def extract_rnd_obs(facts: Sequence[object], char_id: int = 0) -> F32:
    """Extract a compact (m, RND_OBS_DIM) float32 state summary from decision Facts.

    Captures macro progression, resource profile, combat state, and character identity
    without any domain-specific reward shaping.
    """
    m = len(facts)
    out = np.zeros((m, RND_OBS_DIM), dtype=np.float32)
    char_index = char_id if 0 <= char_id < _CHAR_DIM else VOCAB_UNK
    out[:, 11 + _KIND_DIM + _ROOM_DIM + char_index] = 1.0
    for i, f in enumerate(facts):
        floor = float(getattr(f, "total_floor", 0))
        out[i, 0] = floor / 55.0
        out[i, 1] = float(int(floor) // 17) / 3.0
        out[i, 2] = float(getattr(f, "hp_frac", 0.0))
        out[i, 3] = math.log1p(max(0.0, float(getattr(f, "gold", 0.0)))) / 7.0
        out[i, 4] = float(getattr(f, "deck_count", 0.0)) / 30.0
        out[i, 5] = float(getattr(f, "n_relics", 0.0)) / 15.0
        out[i, 6] = float(getattr(f, "n_potions", 0.0)) / 5.0
        out[i, 7] = float(getattr(f, "elites_won", 0)) / 10.0
        out[i, 8] = float(getattr(f, "bosses_won", 0)) / 3.0
        out[i, 9] = float(getattr(f, "combats_won", 0)) / 30.0
        out[i, 10] = 1.0 if getattr(f, "in_combat", False) else 0.0
        kind = int(getattr(f, "kind", 0))
        room = int(getattr(f, "room_type", 0))
        if 0 <= kind < _KIND_DIM:
            out[i, 11 + kind] = 1.0
        room_index = room if 0 <= room < _ROOM_DIM else VOCAB_UNK
        out[i, 11 + _KIND_DIM + room_index] = 1.0
    return out


class RunningMeanStd(nn.Module):
    """Welford running mean/variance stored as persistent buffers for checkpointing."""

    def __init__(self, shape: tuple[int, ...] = (), eps: float = 1e-4) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(eps, dtype=torch.float64))

    @torch.no_grad()
    def update(self, x: Tensor) -> None:
        if x.numel() == 0:
            return
        x_f = x.detach().float()
        if self.mean.ndim == 0:
            x_f = x_f.reshape(-1)
            batch_count = x_f.shape[0]
            batch_mean = x_f.mean()
            batch_var = x_f.var(unbiased=False) if batch_count > 1 else torch.zeros_like(batch_mean)
        else:
            batch_count = x_f.shape[0]
            batch_mean = x_f.mean(dim=0)
            batch_var = x_f.var(dim=0, unbiased=False) if batch_count > 1 else torch.zeros_like(batch_mean)
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count).float()
        m_a = self.var * self.count.float()
        m_b = batch_var * float(batch_count)
        m2 = m_a + m_b + delta.square() * (self.count * batch_count / tot_count).float()
        self.mean.copy_(new_mean)
        self.var.copy_((m2 / tot_count.float()).clamp_min(1e-6))
        self.count.copy_(tot_count)


class RNDModule(nn.Module):
    """Random Network Distillation (Burda et al. 2018) for lifelong state novelty."""

    def __init__(self, in_dim: int = RND_OBS_DIM, hidden: int = 128, out_dim: int = 64) -> None:
        super().__init__()
        self.obs_rms = RunningMeanStd((in_dim,))
        self.rew_rms = RunningMeanStd(())
        self.target = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, out_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )
        for p in self.target.parameters():
            p.requires_grad_(False)

    def _norm_obs(self, obs: Tensor) -> Tensor:
        return ((obs.float() - self.obs_rms.mean) / self.obs_rms.var.sqrt().clamp_min(1e-3)).clamp(-5.0, 5.0)

    @torch.no_grad()
    def intrinsic_rewards(self, obs: Tensor, *, update_stats: bool = True) -> tuple[Tensor, float]:
        """Compute normalized RND intrinsic rewards (B,) and raw mean squared error."""
        if obs.shape[0] == 0:
            return obs.new_zeros(0), 0.0
        if update_stats:
            self.obs_rms.update(obs)
        x = self._norm_obs(obs)
        t = self.target(x)
        p = self.predictor(x)
        raw_err = (p - t).square().mean(dim=-1)
        if update_stats:
            self.rew_rms.update(raw_err)
        scale = (self.rew_rms.mean.square() + self.rew_rms.var).sqrt().clamp_min(1e-3)
        norm_rew = (raw_err / scale).clamp(0.0, 5.0)
        return norm_rew, float(raw_err.mean().item())

    def loss(self, obs: Tensor, *, update_proportion: float = 0.25) -> Tensor:
        """Predictor MSE loss on a random fraction of the batch to prevent overfitting."""
        x = self._norm_obs(obs)
        with torch.no_grad():
            t = self.target(x)
        p = self.predictor(x)
        err = (p - t).square().mean(dim=-1)
        if 0.0 < update_proportion < 1.0:
            mask = (torch.rand(err.shape, device=err.device) < update_proportion).float()
            return (err * mask).sum() / mask.sum().clamp_min(1.0)
        return err.mean()


class SlidingWindowUCB:
    """Non-stationary Sliding-Window UCB meta-controller over Agent57 policies.

    Tracks only *extrinsic* episode returns per policy_id and dynamically shifts
    sampling budget toward whichever (gamma_j, beta_j) currently achieves the
    highest real game performance.
    """

    def __init__(self, n_policies: int, *, window: int = 160, beta: float = 1.0,
                 eps: float = 0.1, seed: int = 0) -> None:
        self.n_policies = int(n_policies)
        self.window = max(int(n_policies), int(window))
        self.beta = float(beta)
        self.eps = float(eps)
        self.rng = np.random.default_rng(seed)
        self._history: deque[tuple[int, float]] = deque(maxlen=self.window)
        self._counts = np.zeros(self.n_policies, dtype=np.int64)
        self._sums = np.zeros(self.n_policies, dtype=np.float64)
        self._total_pulls = 0
        self.char_ema: dict[int, float] = {}

    def select(self) -> int:
        # Round-robin until every policy has at least 1 completed episode in the window
        zeros = np.flatnonzero(self._counts == 0)
        if len(zeros) > 0:
            pid = int(zeros[self._total_pulls % len(zeros)])
            self._total_pulls += 1
            return pid
        if self.eps > 0.0 and float(self.rng.random()) < self.eps:
            self._total_pulls += 1
            return int(self.rng.integers(0, self.n_policies))
        n_total = max(1, len(self._history))
        means = self._sums / np.maximum(self._counts, 1)
        bonus = self.beta * np.sqrt(math.log(n_total + 1.0) / np.maximum(self._counts, 1))
        scores = means + bonus
        self._total_pulls += 1
        return int(np.argmax(scores))

    def update(self, policy_id: int, ext_return: float, *, char_id: int | None = None) -> None:
        pid = int(policy_id) % self.n_policies
        val = float(ext_return)
        if char_id is not None:
            baseline = self.char_ema.get(char_id, val)
            val -= baseline
            self.char_ema[char_id] = baseline + 0.05 * val
        if len(self._history) == self._history.maxlen:
            old_pid, old_val = self._history.popleft()
            self._counts[old_pid] -= 1
            self._sums[old_pid] -= old_val
        self._history.append((pid, val))
        self._counts[pid] += 1
        self._sums[pid] += val

    def stats(self) -> dict[str, float]:
        n_total = max(1, len(self._history))
        out: dict[str, float] = {}
        for j in range(self.n_policies):
            out[f"a57_p{j}_frac"] = float(self._counts[j]) / n_total
            if self._counts[j] > 0:
                out[f"a57_p{j}_ret"] = float(self._sums[j] / self._counts[j])
        return out
