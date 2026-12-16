"""Segment blobs and the shared-memory segment ring (in-process and across a spawned process)."""
from __future__ import annotations

import multiprocessing as mp
from dataclasses import replace

import numpy as np
import pytest
import torch

from spire.actor import Actor, ActorConfig, EpisodeDist, EpisodeSampler, UniformPolicy
from spire.ipc import ShmRing, decode_segment, pack_segment
from spire.rewards import RoomIds
from spire.rollout import RolloutConfig, RolloutStore, Segment, SegmentEnd
from spire.synth import FakeHost, FakeHostConfig
from spire.tokenize import Tokenizer
from spire.vocab import Vocab, make_synthetic_vocab


def collect_segments(vocab: Vocab, n_decisions: int = 1500, seg_len: int = 24) -> list[Segment]:
    segs: list[Segment] = []
    store = RolloutStore(segs.append, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=seg_len))
    hosts = [FakeHost(vocab, seed=i, config=FakeHostConfig(mean_decisions=60, hashes=False)) for i in range(4)]
    Actor(hosts, UniformPolicy(0), Tokenizer(vocab), EpisodeSampler(EpisodeDist(), vocab, 0), ActorConfig(),
          store=store).run(max_decisions=n_decisions)
    return segs


def assert_same(a: Segment, b: Segment) -> None:
    assert a.meta == b.meta and a.start == b.start and a.end == b.end and a.bootstrap_value == b.bootstrap_value
    for name in ("actions", "logp", "values", "kinds", "n_legal", "policy_version", "rewards", "combat_id", "win",
                 "win_mask", "floors_left", "hp_post", "hp_mask"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and np.array_equal(x, y), name
    pairs = list(zip(a.samples, b.samples))
    if a.bootstrap_sample is not None:
        pairs.append((a.bootstrap_sample, b.bootstrap_sample))
    else:
        assert b.bootstrap_sample is None
    assert len(a.samples) == len(b.samples)
    for x, y in pairs:
        assert x.counts == y.counts
        for f in ("types", "raw", "rel", "edges", "cond"):
            assert np.array_equal(getattr(x, f), getattr(y, f)) and getattr(x, f).dtype == getattr(y, f).dtype


@pytest.fixture(scope="module")
def segs(vocab: Vocab) -> list[Segment]:
    s = collect_segments(vocab)
    assert {SegmentEnd.CUT, SegmentEnd.TERMINAL} <= {x.end for x in s}
    return s


def test_blob_roundtrip_and_collate(segs: list[Segment], vocab: Vocab) -> None:
    tok = Tokenizer(vocab)
    for s in segs:
        b = decode_segment(pack_segment(s))
        assert_same(s, b)
        np.testing.assert_array_equal(s.combat_hp_loss, b.combat_hp_loss)
        np.testing.assert_array_equal(s.combat_hp_loss_room, b.combat_hp_loss_room)
    a, b = segs[0], decode_segment(pack_segment(segs[0]))
    ca, cb = tok.collate(a.samples), tok.collate(b.samples)
    assert all(np.array_equal(ca[k].numpy(), cb[k].numpy()) for k in ca)


def test_ring_wraps_and_drops_when_full(segs: list[Segment]) -> None:
    sizes = [len(pack_segment(s)) for s in segs[:6]]
    owner, spec = ShmRing.create(int(max(sizes) * 2.5))
    rx, tx = mp.Pipe(duplex=False)
    prod, cons = ShmRing.attach(spec, tx), ShmRing.attach(spec, rx)
    try:
        for _ in range(3):  # many laps around a ring that holds ~2 blobs: exercises the wrap
            for s in segs[:6]:
                assert prod.put(s)
                assert_same(s, cons.get(rx.recv()))
        assert prod.put(segs[0]) and prod.put(segs[1])
        full = prod.stats.dropped
        ok = prod.put(segs[2], timeout=0.05) and prod.put(segs[3], timeout=0.05)
        assert not ok and prod.stats.dropped == full + 1  # counted, never silent
        assert_same(segs[0], cons.get(rx.recv()))
        assert_same(segs[1], cons.get(rx.recv()))
        st = prod.stats.take()
        assert st["segments"] >= 20 and st["bytes"] > 0 and prod.stats.segments == 0
    finally:
        prod.close()
        cons.close()
        owner.close()


def _producer(spec, conn, n: int) -> None:  # type: ignore[no-untyped-def]
    vocab = Vocab(make_synthetic_vocab())
    ring = ShmRing.attach(spec, conn)
    for s in collect_segments(vocab, 400, 16)[:n]:
        assert ring.put(s)
    conn.send(("done", ring.stats.segments))
    ring.close()


def test_ring_across_processes(vocab: Vocab) -> None:
    ctx = mp.get_context("spawn")
    owner, spec = ShmRing.create(32 << 20)
    rx, tx = ctx.Pipe(duplex=False)
    cons = ShmRing.attach(spec, rx)
    p = ctx.Process(target=_producer, args=(spec, tx, 10))
    p.start()
    try:
        got = []
        while True:
            assert rx.poll(120)
            msg = rx.recv()
            if msg[0] == "done":
                break
            got.append(cons.get(msg))
        p.join(30)
        assert p.exitcode == 0 and msg[1] == len(got) == 10
        ref = collect_segments(vocab, 400, 16)[:10]  # same deterministic fake run
        for a, b in zip(ref, got):
            assert_same(a, b)
    finally:
        if p.is_alive():
            p.kill()
        cons.close()
        owner.close()


def _agent57_producer(spec, conn):
    from spire.agent57 import RND_OBS_DIM

    vocab = Vocab(make_synthetic_vocab())
    segments = collect_segments(vocab, 400, 16)
    rng = np.random.default_rng(57)
    with_agent57 = []
    for boundary in (SegmentEnd.CUT, SegmentEnd.TERMINAL):
        seg = next(s for s in segments if s.end == boundary and len(s) > 1)
        seg.meta = replace(seg.meta, policy_id=7, a57_gamma=0.97, a57_beta=0.3)
        seg.pref_bootstrap = 0.25 if boundary == SegmentEnd.CUT else 0.0
        seg.pref_values = np.full(len(seg), 0.125, dtype=np.float32)
        seg.rnd_obs = rng.random((len(seg), RND_OBS_DIM), dtype=np.float32)
        seg.rnd_valid = np.ones(len(seg), dtype=np.bool_)
        if boundary == SegmentEnd.TERMINAL:
            seg.rnd_valid[-1] = False
            seg.rnd_obs[-1] = np.nan  # deliberate poison: none of the RND consumers may see it
        with_agent57.append(seg)

    ring = ShmRing.attach(spec, conn)
    try:
        for seg in with_agent57:
            assert ring.put(seg)
    finally:
        ring.close()


@pytest.fixture(scope="module")
def a57_wire_segments():
    ctx = mp.get_context("spawn")
    owner, spec = ShmRing.create(4 << 20)
    rx, tx = ctx.Pipe(duplex=False)
    ring = ShmRing.attach(spec, rx)
    child = ctx.Process(target=_agent57_producer, args=(spec, tx))
    child.start()
    tx.close()
    try:
        batch = []
        for _ in range(2):
            assert rx.poll(30)
            batch.append(ring.get(rx.recv()))
        child.join(30)
        assert child.exitcode == 0
        return batch
    finally:
        if child.is_alive():
            child.kill()
            child.join()
        ring.close()
        owner.close()


def test_agent57_shm_roundtrip_and_discount(a57_wire_segments):
    from spire.agent57 import RND_OBS_DIM
    from spire.rollout import GAEConfig, build_batch

    cut, terminal = a57_wire_segments
    assert cut.end == SegmentEnd.CUT and terminal.end == SegmentEnd.TERMINAL
    rng = np.random.default_rng(57)
    for seg in (cut, terminal):
        assert (seg.meta.policy_id, seg.meta.a57_gamma, seg.meta.a57_beta) == (7, 0.97, 0.3)
        assert seg.pref_bootstrap == (0.25 if seg is cut else 0.0)
        np.testing.assert_array_equal(seg.pref_values, np.full(len(seg), 0.125, dtype=np.float32))
        obs = rng.random((len(seg), RND_OBS_DIM), dtype=np.float32)
        mask = np.ones(len(seg), dtype=np.bool_)
        if seg is terminal:
            obs[-1] = np.nan
            mask[-1] = False
        assert seg.rnd_valid.dtype == np.bool_
        np.testing.assert_array_equal(seg.rnd_obs, obs)
        np.testing.assert_array_equal(seg.rnd_valid, mask)
    base = build_batch(a57_wire_segments, GAEConfig(), current_version=0)
    long = [replace(s, meta=replace(s.meta, a57_gamma=0.999)) for s in a57_wire_segments]
    assert not np.allclose(base.advantages, build_batch(long, GAEConfig(), current_version=0).advantages)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Agent57 learner fast path requires CUDA")
def test_agent57_cuda_update_on_shm_rollouts(a57_wire_segments, vocab):
    from spire.agent57 import Agent57Config
    from spire.learner import Learner, PPOConfig
    from spire.model import ModelConfig, SpireNet

    tok = Tokenizer(vocab)
    model = SpireNet(tok.layout, ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8,
                                             d_cond=8, d_static=16, pref_value_head=True))
    cfg = PPOConfig(epochs=1, minibatch=32, micro_batch=16, bf16=False,
                    agent57=Agent57Config(enabled=True, rnd_warmup_updates=1, rnd_update_proportion=1.0))
    learner = Learner(model, tok, cfg, device="cuda", graphs=True)
    with pytest.raises(RuntimeError, match="Agent57 rollout missing"):
        learner.update([replace(a57_wire_segments[0], rnd_obs=None)])

    params = [p.detach().clone() for p in learner.rnd.predictor.parameters()]
    warmup = learner.update(a57_wire_segments)
    assert warmup["r_int_mean"] == 0.0
    assert all(torch.equal(a, b) for a, b in zip(params, learner.rnd.predictor.parameters()))
    prepared = learner.prepare(a57_wire_segments, learner.version)
    assert np.all(prepared.rb.pref_rewards[~prepared.rb.rnd_valid] == 0.0)
    assert np.all(prepared.rb.pref_rewards[prepared.rb.rnd_valid] > 0.0)
    expected_count = 2 * sum(s.rnd_valid.sum() for s in a57_wire_segments) + 1e-4
    assert learner.rnd.obs_rms.count.item() == pytest.approx(expected_count)
    assert learner.rnd.rew_rms.count.item() == pytest.approx(expected_count)
    metrics = learner.update_prepared(prepared)
    assert metrics["fast_path"] and metrics["rnd_mse"] > 0 and metrics["r_int_mean"] > 0
    assert any(not torch.equal(a, b) for a, b in zip(params, learner.rnd.predictor.parameters()))
    assert all(torch.isfinite(p).all() for p in learner.rnd.predictor.parameters())


def test_agent57_prepare_masks_invalid_wire_observations_on_cpu(a57_wire_segments, vocab, monkeypatch):
    from spire.agent57 import Agent57Config
    from spire.learner import Learner, PPOConfig
    from spire.model import ModelConfig, SpireNet
    from spire.tokenize import SampleBlock

    tok = Tokenizer(vocab)
    model = SpireNet(tok.layout, ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8,
                                             d_cond=8, d_static=16, pref_value_head=True))
    cfg = PPOConfig(agent57=Agent57Config(enabled=True, rnd_warmup_updates=0))
    learner = Learner(model, tok, cfg, device="cpu")
    with pytest.raises(RuntimeError, match="Agent57 rollout missing"):
        learner.prepare([replace(a57_wire_segments[0], pref_values=None)], 0)
    with pytest.raises(RuntimeError, match="requires the fast path"):
        learner.prepare(a57_wire_segments, 0)

    # Exercise the portable preparation math with a packed batch. PPO graph execution is tested separately on CUDA.
    monkeypatch.setattr(learner, "_block", lambda segments: SampleBlock.concat([s.samples for s in segments]))
    prepared = learner.prepare(a57_wire_segments, 0)
    valid = prepared.rb.rnd_valid
    assert prepared.rnd_mse > 0.0
    assert np.all(np.isfinite(prepared.rb.pref_returns))
    assert np.all(prepared.rb.pref_rewards[valid] > 0.0)
    assert np.all(prepared.rb.pref_rewards[~valid] == 0.0)
    assert learner.rnd.obs_rms.count.item() == pytest.approx(valid.sum() + 1e-4)
    assert learner.rnd.rew_rms.count.item() == pytest.approx(valid.sum() + 1e-4)
